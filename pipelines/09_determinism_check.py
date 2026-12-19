"""Print a content digest of the model's predictions on a fixed molecule set.

Run this in two environments and compare the digests. Same digest means the
inference path is reproducible across those environments; different digests
mean a prediction depends on something the pins do not control, which has to be
found before any number from the model is quoted.

    # host virtualenv
    python pipelines/09_determinism_check.py --out results/determinism_host.json
    # container
    docker run --rm -v "$PWD/results:/opt/assess/results" admet-assess:model \\
        python pipelines/09_determinism_check.py --out results/determinism_container.json

The probe set is fixed in this file rather than sampled, so the digest is
comparable across machines and across time.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from admet_assess.provenance import TRACKED_PACKAGES, sha256_text  # noqa: E402

PROBE = [
    "CC(=O)Oc1ccccc1C(=O)O",                      # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",               # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                 # ibuprofen
    "CC(=O)Nc1ccc(O)cc1",                         # paracetamol
    "CN1CCC[C@H]1c1cccnc1",                       # nicotine
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc21",         # a benzodiazepine core
    "CC(C)NCC(O)COc1cccc2ccccc12",                # propranolol
    "CCOC(=O)c1ccccc1NC(=O)c1cc(Cl)ccc1OC",       # a benzamide
    "OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O",  # adenosine
    "CC1=C(C(=O)Nc2ccccc2)C(c2ccccc2)NC(C)=C1C(=O)OC",    # a dihydropyridine
]

ENDPOINTS = ["BBB_Martins", "hERG", "DILI", "AMES", "Caco2_Wang", "Solubility_AqSolDB"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/determinism.json")
    ap.add_argument("--decimals", type=int, default=6)
    args = ap.parse_args()

    from admet_ai import ADMETModel

    model = ADMETModel()
    frame = model.predict(smiles=list(PROBE))
    frame = frame[~frame.index.duplicated(keep="first")]

    values = {}
    for endpoint in ENDPOINTS:
        col = frame[endpoint].reindex(PROBE)
        values[endpoint] = [round(float(v), args.decimals) for v in col]

    payload = json.dumps(values, sort_keys=True)
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None

    report = {
        "probe_sha256": sha256_text("\n".join(PROBE)),
        "prediction_sha256": sha256_text(payload),
        "decimals": args.decimals,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "predictions": values,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"probe      {report['probe_sha256']}")
    print(f"prediction {report['prediction_sha256']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
