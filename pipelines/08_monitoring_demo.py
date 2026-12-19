"""Run the guarded service over three batches and show what the guards catch.

The batches are chosen to separate the three failure modes a deployed property
model has, so that each guard can be shown firing for the right reason:

``drugbank``   The 2,845 approved small-molecule drugs ADMET-AI ships as its own
               reference set. A realistic production batch, and largely inside
               the training distribution. This is the control: if the guards fire
               on this, they are mis-calibrated.

``peptides``   Linear oligopeptides of 3 to 12 residues, built from 19 of the
               proteinogenic amino acids with a fixed seed (proline is omitted;
               see SIDE_CHAINS).
               A modality teams genuinely screen, and one the corpus barely
               covers. Expected to trip the applicability domain and, for the
               longer members, the size bounds.

``malformed``  Inputs that a real intake pipeline produces: unparseable strings,
               valence errors, salts and mixtures, R-group placeholders,
               organometallics, inorganics, a bare ion, a tiny fragment.
               Expected to be refused by validation before the model runs.

The point is not that the model is bad on peptides - no one claims it is good
on peptides. The point is that without these guards the model returns confident
numbers for all three batches and nothing in the output distinguishes them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from admet_assess.applicability import ApplicabilityDomain  # noqa: E402
from admet_assess.drift import DriftMonitor  # noqa: E402
from admet_assess.provenance import ModelIdentity, summarise_trail, verify_trail  # noqa: E402
from admet_assess.service import GuardedADMETService, admet_ai_predict_fn  # noqa: E402
from admet_assess.validation import ValidationPolicy  # noqa: E402

#: Side chains attached to the alpha carbon, in standard peptide SMILES form.
#: Glycine has none and is written out separately; proline is left out because
#: its backbone nitrogen is part of a ring and cannot be assembled the same way,
#: and nothing here depends on having it.
SIDE_CHAINS = {
    "A": "C",
    "V": "C(C)C",
    "L": "CC(C)C",
    "I": "[C@@H](C)CC",
    "S": "CO",
    "T": "[C@H](O)C",
    "C": "CS",
    "M": "CCSC",
    "D": "CC(=O)O",
    "E": "CCC(=O)O",
    "N": "CC(N)=O",
    "Q": "CCC(N)=O",
    "K": "CCCCN",
    "R": "CCCNC(N)=N",
    "H": "Cc1c[nH]cn1",
    "F": "Cc1ccccc1",
    "Y": "Cc1ccc(O)cc1",
    "W": "Cc1c[nH]c2ccccc12",
}

MALFORMED = [
    ("", "empty string"),
    ("not_a_smiles", "nonsense token"),
    ("c1ccccc", "truncated ring"),
    ("C(C)(C)(C)(C)C", "pentavalent carbon"),
    ("N(=O)(=O)(=O)C", "valence error on nitrogen"),
    ("CC(=O)Oc1ccccc1C(=O)O.[Na+]", "salt form"),
    ("CCO.CC(=O)O", "two-component mixture"),
    ("c1ccccc1[*:1]", "R-group placeholder"),
    ("[Pt](Cl)(Cl)([NH3])[NH3]", "cisplatin, organometallic"),
    ("[Fe+2].[C-]#N.[C-]#N.[C-]#N.[C-]#N.[C-]#N.[C-]#N", "inorganic complex"),
    ("[Na+]", "bare counter-ion"),
    ("C", "methane, below the size floor"),
    ("O=[N+]([O-])c1ccccc1" * 12, "absurdly large concatenation"),
    ("CC(=O)Oc1ccccc1C(=O)[O-]", "deprotonated acid"),
    ("C[C@H](N)C(=O)N[C@@H](Cc1ccccc1)C(=O)O", "a dipeptide, for contrast"),
]


def build_peptides(seed: int = 7, per_length: int = 12) -> list[str]:
    """Deterministically build linear oligopeptides from standard residues.

    Sequences are drawn with a fixed seed, so the batch is identical on every
    run and the monitoring numbers in the write-up are reproducible.
    """
    from rdkit import Chem

    rng = np.random.default_rng(seed)
    residues = list(SIDE_CHAINS) + ["G"]
    out: list[str] = []
    for length in range(3, 13):
        for _ in range(per_length):
            seq = "".join(rng.choice(residues, size=length))
            smiles = _link(seq)
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                out.append(Chem.MolToSmiles(mol))
    return sorted(set(out))


def _link(sequence: str) -> str:
    """Write a linear peptide as a SMILES string, N-terminus to C-terminus."""
    parts = []
    for residue in sequence:
        if residue == "G":
            parts.append("NCC(=O)")
        else:
            parts.append(f"N[C@@H]({SIDE_CHAINS[residue]})C(=O)")
    return "".join(parts) + "O"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--drugbank", required=True, help="path to admet_ai drugbank_approved.csv")
    ap.add_argument("--out", default="results/monitoring_demo.json")
    ap.add_argument("--audit-dir", default="results/audit")
    ap.add_argument("--model-dir", required=True, help="admet_ai/resources/models directory")
    ap.add_argument("--dataset-manifest", default="data/tdc_group/manifest.json")
    ap.add_argument("--endpoints", nargs="+", default=["BBB_Martins", "hERG", "Caco2_Wang", "DILI"])
    ap.add_argument("--limit-drugbank", type=int, default=1000)
    args = ap.parse_args()

    art = Path(args.artifacts)
    policy = ValidationPolicy.load(art / "validation_policy.json")
    domain = ApplicabilityDomain.load(art / "applicability_domain.npz")
    monitor = DriftMonitor.load(art / "drift_reference.npz")

    from admet_ai import ADMETModel

    model = ADMETModel()
    predict_fn = admet_ai_predict_fn(model)
    models = [
        ModelIdentity.from_directory(
            "admet_ai_v2_classification",
            Path(args.model_dir) / "admet_classification",
            notes="checkpoints distributed inside the admet_ai package",
        ),
        ModelIdentity.from_directory(
            "admet_ai_v2_regression",
            Path(args.model_dir) / "admet_regression",
            notes="checkpoints distributed inside the admet_ai package",
        ),
    ]

    drugbank = pd.read_csv(args.drugbank)["smiles"].dropna().astype(str).tolist()
    rng = np.random.default_rng(11)
    if args.limit_drugbank and len(drugbank) > args.limit_drugbank:
        drugbank = [drugbank[i] for i in rng.choice(len(drugbank), args.limit_drugbank, replace=False)]
    peptides = build_peptides()
    malformed = [s for s, _ in MALFORMED]

    batches = {"drugbank": drugbank, "peptides": peptides, "malformed": malformed}
    print({k: len(v) for k, v in batches.items()}, flush=True)

    report: dict[str, dict] = {}
    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    for name, smiles in batches.items():
        audit_path = audit_dir / f"{name}.jsonl"
        if audit_path.exists():
            audit_path.unlink()
        service = GuardedADMETService(
            predict_fn,
            policy=policy,
            domain=domain,
            models=models,
            audit_path=audit_path,
            dataset_manifest=args.dataset_manifest,
            endpoints=args.endpoints,
            run_label=f"monitoring demo batch: {name}",
        )
        results = service.predict(smiles)
        summary = service.batch_summary(results)

        # Drift of the batch's inputs, and of its predictions where released.
        released = [r for r in results if r.released]
        extra = {}
        for endpoint in args.endpoints:
            vals = [r.predictions.get(endpoint) for r in released if endpoint in r.predictions]
            if len(vals) >= 20:
                extra[f"prediction::{endpoint}"] = vals
        drifts = monitor.compare_molecules([r.smiles for r in released]) if released else []
        drift_report = monitor.report(drifts)

        service.close({"batch": name, **summary, "input_drift": drift_report["overall"]})

        report[name] = {
            "n_inputs": len(smiles),
            "guard_summary": summary,
            "input_drift": drift_report,
            "prediction_summary": {
                endpoint: {
                    "n": int(len(v)),
                    "mean": round(float(np.mean(v)), 4),
                    "sd": round(float(np.std(v)), 4),
                }
                for endpoint, v in (
                    (e, [r.predictions[e] for r in released if e in r.predictions]) for e in args.endpoints
                )
                if v
            },
            "audit_trail": {
                "path": str(audit_path),
                "verification": verify_trail(audit_path),
                "release_summary": summarise_trail(audit_path),
            },
            "examples_rejected": [
                {"smiles": r.smiles, "reason": r.reason}
                for r in results
                if not r.released
            ][:15],
            "examples_out_of_domain": [
                {
                    "smiles": r.smiles,
                    "knn_similarity": r.domain.knn_similarity if r.domain else None,
                    "reasons": list(r.domain.reasons) if r.domain else [],
                }
                for r in results
                if r.released and r.domain is not None and not r.domain.in_domain
            ][:10],
        }
        print(
            f"{name:10s} released={summary['n_released']:5d} rejected={summary['n_rejected']:4d} "
            f"out-of-domain={summary['n_released_out_of_domain']:5d} drift={drift_report['overall']}",
            flush=True,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
