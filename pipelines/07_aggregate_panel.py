"""Aggregate the panel runs: scaffold split vs random split, per dataset.

For each (dataset, arm, seed) this reads the chemprop test predictions, scores
them against the true labels, and reports mean +/- standard deviation over the
five seeds. It then reports the gap between the two arms, which is the number a
reviewer needs: how much of a headline metric is attributable to the split
rather than to the model.

Classification is scored with ROC-AUC and PR-AUC, regression with MAE, R-squared
and Spearman, matching what TDC and ADMET-AI report. Spearman is included
because for several of these endpoints rank order is what a project team
actually uses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SEEDS = (1, 2, 3, 4, 5)


def score(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> dict:
    if task == "classification":
        return {
            "roc_auc": float(roc_auc_score(y_true, y_pred)),
            "prc_auc": float(average_precision_score(y_true, y_pred)),
        }
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(pd.Series(y_true).corr(pd.Series(y_pred), method="spearman")),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", default="work/models")
    ap.add_argument("--data-root", default="data/tdc_group")
    ap.add_argument("--random-root", default="work/random_splits")
    ap.add_argument("--out", default="results/panel_results.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from importlib import import_module

    panel_mod = import_module("04_train_panel")
    panel = panel_mod.PANEL

    model_root = Path(args.model_root)
    per_run: list[dict] = []

    for arm in ("scaffold", "random"):
        for dataset, task in panel.items():
            for seed in SEEDS:
                run_dir = model_root / arm / dataset / str(seed)
                if not (run_dir / "RUN_COMPLETE.json").exists():
                    continue
                preds_path = run_dir / "model_0" / "test_predictions.csv"
                if not preds_path.exists():
                    continue
                data_path = (
                    Path(args.data_root) / dataset / str(seed) / "data.csv"
                    if arm == "scaffold"
                    else Path(args.random_root) / dataset / str(seed) / "data.csv"
                )
                truth = pd.read_csv(data_path)
                truth = truth[truth["split"] == "test"].reset_index(drop=True)
                preds = pd.read_csv(preds_path)
                # chemprop writes test rows in the order it read them, which is
                # the order of the test rows in the input file. Verify rather
                # than assume: a silent misalignment would look like a bad model.
                if len(preds) != len(truth) or not (preds["Drug"].to_numpy() == truth["Drug"].to_numpy()).all():
                    raise SystemExit(f"prediction/truth misalignment for {arm}/{dataset}/{seed}")
                metrics = score(truth["Y"].to_numpy(dtype=float), preds["Y"].to_numpy(dtype=float), task)
                per_run.append({"arm": arm, "dataset": dataset, "task_type": task, "seed": seed, **metrics})

    if not per_run:
        raise SystemExit("no completed runs found")

    df = pd.DataFrame(per_run)
    metric_cols = [c for c in df.columns if c not in {"arm", "dataset", "task_type", "seed"}]
    agg = (
        df.groupby(["dataset", "task_type", "arm"])[metric_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # Flatten for a readable table and compute the scaffold-vs-random gap.
    rows = []
    for (dataset, task), sub in df.groupby(["dataset", "task_type"]):
        row: dict = {"dataset": dataset, "task_type": task}
        for arm in ("scaffold", "random"):
            part = sub[sub["arm"] == arm]
            row[f"n_seeds_{arm}"] = int(len(part))
            for m in metric_cols:
                if part[m].notna().any():
                    row[f"{arm}_{m}_mean"] = round(float(part[m].mean()), 4)
                    row[f"{arm}_{m}_std"] = round(float(part[m].std(ddof=1)), 4) if len(part) > 1 else None
        for m in metric_cols:
            a, b = row.get(f"random_{m}_mean"), row.get(f"scaffold_{m}_mean")
            if a is not None and b is not None:
                row[f"gap_{m}_random_minus_scaffold"] = round(a - b, 4)
        rows.append(row)

    table = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "per_run": per_run,
                "per_dataset": rows,
                "n_runs": len(per_run),
                "note": (
                    "Both arms use identical data, architecture, epochs and chemprop version. "
                    "The only difference is how the test set was drawn: TDC's official scaffold "
                    "split, or a uniform random split of the same molecules at the same sizes."
                ),
            },
            indent=2,
        )
    )
    table.to_csv(out_path.with_suffix(".csv"), index=False)
    agg.to_csv(out_path.with_name("panel_results_raw.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(table.to_string(index=False))
    print(f"\n{len(per_run)} runs aggregated -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
