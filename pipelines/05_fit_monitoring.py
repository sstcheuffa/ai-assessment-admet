"""Fit the applicability domain and drift reference on ADMET-AI's training corpus.

The reference set is the union of every molecule in the 41 TDC ADMET datasets
ADMET-AI trains on, as produced by the authors' own
``scripts/prepare_tdc_admet_all.py``. That is the right reference: the question
an applicability domain answers is "has *this model* seen anything like this",
so the reference has to be the model's training corpus and not a convenient
proxy.

Writes ``artifacts/applicability_domain.npz``, ``artifacts/drift_reference.npz``
and ``artifacts/validation_policy.json``, each small enough to version next to
the model, plus a JSON summary of the calibration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from admet_assess.applicability import ApplicabilityDomain  # noqa: E402
from admet_assess.chem import elements, formal_charge, num_fragments  # noqa: E402
from admet_assess.drift import DriftMonitor  # noqa: E402
from admet_assess.provenance import sha256_file  # noqa: E402
from admet_assess.validation import DEFAULT_ALLOWED_ELEMENTS, ValidationPolicy  # noqa: E402

COMMON_ORGANIC = DEFAULT_ALLOWED_ELEMENTS


def corpus_composition(smiles: list[str]) -> dict:
    """What is actually in the training corpus.

    Worth measuring before trusting any corpus-derived threshold: if the corpus
    contains dummy atoms and transition metals, an element whitelist read off
    the corpus permits them too, which defeats the point of having one.
    """
    off_whitelist: dict[str, int] = {}
    n_dummy = n_multi = n_charged = n_unparseable = 0
    for smi in smiles:
        els = elements(smi)
        if els is None:
            n_unparseable += 1
            continue
        extra = els - set(COMMON_ORGANIC)
        for e in extra:
            off_whitelist[e] = off_whitelist.get(e, 0) + 1
        if "*" in els:
            n_dummy += 1
        if num_fragments(smi) > 1:
            n_multi += 1
        charge = formal_charge(smi)
        if charge is not None and abs(charge) > 2:
            n_charged += 1
    n_off = sum(1 for smi in smiles if (elements(smi) or set()) - set(COMMON_ORGANIC))
    return {
        "n_molecules": len(smiles),
        "n_unparseable": n_unparseable,
        "n_with_element_outside_common_organic_set": n_off,
        "frac_with_element_outside_common_organic_set": round(n_off / max(len(smiles), 1), 5),
        "element_counts_outside_common_organic_set": dict(
            sorted(off_whitelist.items(), key=lambda kv: -kv[1])
        ),
        "n_with_dummy_atom": n_dummy,
        "n_multi_fragment": n_multi,
        "n_formal_charge_above_2": n_charged,
        "common_organic_set": sorted(COMMON_ORGANIC),
    }


def load_corpus(corpus_dir: Path) -> tuple[list[str], dict]:
    files = sorted(corpus_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSVs under {corpus_dir}")
    frames = []
    per_file = {}
    for path in files:
        df = pd.read_csv(path)
        col = "smiles" if "smiles" in df.columns else df.columns[0]
        frames.append(df[[col]].rename(columns={col: "smiles"}))
        per_file[path.name] = {"rows": int(len(df)), "sha256": sha256_file(path)}
    allsmiles = pd.concat(frames)["smiles"].dropna().astype(str)
    unique = sorted(set(allsmiles))
    return unique, {
        "n_files": len(files),
        "n_rows_total": int(len(allsmiles)),
        "n_unique_smiles": len(unique),
        "files": per_file,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="data/tdc_admet_all")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="results/monitoring_calibration.json")
    ap.add_argument("--flag-percentile", type=float, default=5.0)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    art = Path(args.artifacts)
    art.mkdir(parents=True, exist_ok=True)

    smiles, corpus_meta = load_corpus(Path(args.corpus_dir))
    print(f"reference corpus: {corpus_meta['n_unique_smiles']:,} unique molecules "
          f"from {corpus_meta['n_files']} datasets", flush=True)

    composition = corpus_composition(smiles)
    print(
        f"corpus composition: {composition['n_with_element_outside_common_organic_set']} molecules "
        f"({composition['frac_with_element_outside_common_organic_set']:.3%}) contain an element "
        f"outside the common organic set; {composition['n_with_dummy_atom']} contain a dummy atom; "
        f"{composition['n_multi_fragment']} are multi-fragment",
        flush=True,
    )

    # Size and charge bounds come from the corpus; the element whitelist does
    # not. Reading the whitelist off the corpus would admit every transition
    # metal and the dummy atom, because the corpus contains those - see
    # `composition` above. The curated organic set is used instead, and the
    # molecules it excludes are reported rather than hidden.
    policy = ValidationPolicy.from_reference(
        smiles,
        quantile=0.99,
        allowed_elements=DEFAULT_ALLOWED_ELEMENTS,
        source=(
            "size, weight and charge bounds from the central 99% of the union of the 41 TDC "
            "ADMET datasets ADMET-AI trains on; element whitelist curated (common organic set), "
            "not corpus-derived, because the corpus itself contains organometallics and dummy atoms"
        ),
    )
    policy.save(art / "validation_policy.json")
    print(f"validation policy: {policy.to_dict()}", flush=True)

    domain = ApplicabilityDomain(k=args.k, flag_percentile=args.flag_percentile)
    domain.fit(smiles)
    domain.save(art / "applicability_domain.npz")
    print(f"applicability domain: {json.dumps(domain.calibration, indent=2)}", flush=True)

    monitor = DriftMonitor(n_bins=10)
    monitor.fit_molecules(smiles)
    monitor.save(art / "drift_reference.npz")
    print(f"drift reference features: {monitor.feature_names}", flush=True)

    summary = {
        "corpus": corpus_meta,
        "corpus_composition": composition,
        "validation_policy": policy.to_dict(),
        "applicability_domain": domain.calibration,
        "drift_reference_features": list(monitor.feature_names),
        "artifacts": {
            name: {"sha256": sha256_file(art / name), "bytes": (art / name).stat().st_size}
            for name in ("validation_policy.json", "applicability_domain.npz", "drift_reference.npz")
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
