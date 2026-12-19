"""Break down applicability-domain flags by which criterion fired.

Reads the audit trails written by ``08_monitoring_demo.py``. The two criteria are
there because they catch different molecules, and this is the evidence for that
claim: if one of them never fires independently, it is not earning its place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def breakdown(path: Path) -> dict:
    sim_only = desc_only = both = in_domain = 0
    sims: list[float] = []
    mahas: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("record_type") != "prediction" or not rec.get("released"):
            continue
        ad = rec.get("applicability_domain") or {}
        if ad.get("knn_similarity") is not None:
            sims.append(float(ad["knn_similarity"]))
            mahas.append(float(ad["mahalanobis"]))
        if ad.get("in_domain") is False:
            reasons = " ".join(ad.get("reasons", []))
            by_sim = "ECFP4 similarity" in reasons
            by_desc = "descriptor-space distance" in reasons
            if by_sim and by_desc:
                both += 1
            elif by_sim:
                sim_only += 1
            elif by_desc:
                desc_only += 1
        elif ad.get("in_domain") is True:
            in_domain += 1
    return {
        "n_released_with_a_domain_score": len(sims),
        "n_in_domain": in_domain,
        "flagged_by_similarity_only": sim_only,
        "flagged_by_descriptor_distance_only": desc_only,
        "flagged_by_both": both,
        "knn_similarity": {
            "median": round(float(np.median(sims)), 4) if sims else None,
            "min": round(float(min(sims)), 4) if sims else None,
            "max": round(float(max(sims)), 4) if sims else None,
        },
        "mahalanobis": {
            "median": round(float(np.median(mahas)), 3) if mahas else None,
            "max": round(float(max(mahas)), 3) if mahas else None,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default="results/audit")
    ap.add_argument("--calibration", default="results/monitoring_calibration.json")
    ap.add_argument("--out", default="results/domain_breakdown.json")
    args = ap.parse_args()

    cal = json.loads(Path(args.calibration).read_text())["applicability_domain"]
    out = {
        "thresholds": {
            "similarity_threshold": cal["similarity_threshold"],
            "mahalanobis_threshold": cal["mahalanobis_threshold"],
            "flag_percentile": cal["flag_percentile"],
            "k": cal["k"],
        },
        "batches": {},
    }
    for path in sorted(Path(args.audit_dir).glob("*.jsonl")):
        out["batches"][path.stem] = breakdown(path)
        print(path.stem, json.dumps(out["batches"][path.stem]), flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
