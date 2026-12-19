"""Compare the ADMET-AI authors' own released benchmark figures with our measurements.

The paper cites its per-dataset TDC benchmark-group results to a supplementary
table that is not in the open-access full text. The authors do, however, release
the underlying workbook: ``docs/reproduce.md`` at tag ``v_1.4.0`` of the ADMET-AI
repository points at a public Google Sheet, consumed by
``scripts/plot_tdc_results.py``.

This script reads that workbook and emits a dataset-by-dataset comparison of

* ``Leaderboard Mean``/``Leaderboard Standard Deviation`` (the single-model figure,
  which is bit-for-bit the TDC leaderboard's Chemprop-RDKit entry),
* ``Leaderboard Ensemble`` (the ensemble figure, which is not on the leaderboard),
* our re-score of the distributed checkpoints on the official test molecules, and
* our own five-seed scaffold-split runs.

Download the workbook first::

    curl -L -o results/TDC_ADMET_Results.xlsx \\
      "https://docs.google.com/spreadsheets/d/1bh9FEHqhbfHKF-Nxjad0Cpy2p5ztH__p0pijB43yc94/export?format=xlsx"

Then::

    python pipelines/11_compare_authors_reported.py \\
      --workbook results/TDC_ADMET_Results.xlsx
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import openpyxl

SUMMARY_SHEETS = ("TDC Leaderboard Regression", "TDC Leaderboard Classification")
METRIC_FIELD = {"MAE": "mae", "Spearman": "spearman", "AUROC": "roc_auc", "AUPRC": "prc_auc"}
LOWER_IS_BETTER = {"MAE"}


def sheet_rows(ws) -> list[dict]:
    data = list(ws.iter_rows(values_only=True))
    header = ["" if c is None else str(c).strip() for c in data[0]]
    return [
        dict(zip(header, row))
        for row in data[1:]
        if not all(c is None for c in row)
    ]


def read_authors(workbook: Path) -> dict[str, dict]:
    wb = openpyxl.load_workbook(workbook, data_only=True)
    out: dict[str, dict] = {}
    for name in SUMMARY_SHEETS:
        for row in sheet_rows(wb[name]):
            out[row["Dataset"]] = {
                "metric": row["Leaderboard Metric"],
                "single_model_mean": row["Leaderboard Mean"],
                "single_model_std": row["Leaderboard Standard Deviation"],
                "ensemble": row["Leaderboard Ensemble"],
            }
    # Cross-check: the single-model columns should match the per-dataset
    # leaderboard snapshot sheets' Chemprop-RDKit row exactly.
    mismatches = []
    for dataset, rec in out.items():
        if dataset not in wb.sheetnames:
            continue
        for row in sheet_rows(wb[dataset]):
            if str(row.get("Model", "")).strip() != "Chemprop-RDKit":
                continue
            cell = str(list(row.values())[-1])
            mean_s, _, std_s = cell.partition("±")
            try:
                mean, std = float(mean_s.strip()), float(std_s.strip())
            except ValueError:
                mismatches.append((dataset, cell))
                break
            if (
                abs(mean - rec["single_model_mean"]) > 5e-4
                or abs(std - rec["single_model_std"]) > 5e-4
            ):
                mismatches.append((dataset, cell))
            break
    out["_chemprop_rdkit_cross_check"] = {
        "datasets_checked": len([k for k in out if not k.startswith("_")]),
        "mismatches": mismatches,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--panel", type=Path, default=Path("results/panel_results.json"))
    parser.add_argument("--shipped", type=Path, default=Path("results/shipped_model_eval.json"))
    parser.add_argument("--out", type=Path, default=Path("results/authors_reported_comparison.json"))
    args = parser.parse_args()

    authors = read_authors(args.workbook)
    cross_check = authors.pop("_chemprop_rdkit_cross_check")

    panel = json.loads(args.panel.read_text())
    shipped = json.loads(args.shipped.read_text())["datasets"]
    tdc_to_key = {v["column"]: k for k, v in shipped.items()}

    panel_by: dict[tuple[str, str], list[dict]] = {}
    for run in panel["per_run"]:
        panel_by.setdefault((run["arm"], run["dataset"]), []).append(run)

    rows = []
    for dataset, rec in authors.items():
        key = tdc_to_key.get(dataset)
        field = METRIC_FIELD[rec["metric"]]
        row = {
            "dataset": dataset,
            "our_key": key,
            "metric": rec["metric"],
            "authors_single_model": rec["single_model_mean"],
            "authors_single_model_std": rec["single_model_std"],
            "authors_ensemble": rec["ensemble"],
        }
        measured = shipped.get(key, {}).get("measured_on_official_test_split") if key else None
        if measured is not None and measured.get(field) is not None:
            row["our_shipped_checkpoints_on_official_test"] = round(measured[field], 4)
        for arm in ("scaffold", "random"):
            values = [
                r[field]
                for r in panel_by.get((arm, key), [])
                if r.get(field) is not None
            ]
            if values:
                row[f"our_{arm}_mean"] = round(st.mean(values), 4)
                row[f"our_{arm}_std"] = round(
                    st.stdev(values) if len(values) > 1 else 0.0, 4
                )
        rows.append(row)

    lower = LOWER_IS_BETTER
    ens_better = ens_equal = ens_worse = 0
    ship_more_optimistic = 0
    for r in rows:
        single, ens, metric = r["authors_single_model"], r["authors_ensemble"], r["metric"]
        is_lower = metric in lower
        if abs(ens - single) < 1e-9:
            ens_equal += 1
        elif (ens < single) == is_lower:
            ens_better += 1
        else:
            ens_worse += 1
        rescored = r.get("our_shipped_checkpoints_on_official_test")
        if rescored is not None and (rescored < ens) == is_lower:
            ship_more_optimistic += 1

    payload = {
        "workbook": str(args.workbook),
        "chemprop_rdkit_cross_check": cross_check,
        "summary": {
            "ensemble_vs_single_model": {
                "better": ens_better,
                "equal": ens_equal,
                "worse": ens_worse,
            },
            "rescored_more_optimistic_than_authors_ensemble": ship_more_optimistic,
            "datasets_with_a_rescore": sum(
                1 for r in rows if "our_shipped_checkpoints_on_official_test" in r
            ),
        },
        "datasets": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=2))
    print(f"cross-check mismatches: {cross_check['mismatches']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
