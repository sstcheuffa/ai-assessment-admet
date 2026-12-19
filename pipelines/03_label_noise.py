"""Bound the accuracy any structure-based model can reach on these test sets.

Several TDC ADMET datasets contain the same molecule more than once with
different labels. A model takes a structure and returns one number, so it
cannot distinguish those rows: whatever it predicts, it is wrong about at least
one of them. The disagreement therefore puts a floor under the achievable error
and a ceiling over the achievable R-squared, independent of the model.

This script computes that bound on the *official test split* by treating each
group of identical molecules as repeated measurements and scoring the best
possible structure-based predictor, which predicts the group mean (for MAE, the
group median) for every member of the group.

The result is not a criticism of any model. It is the number a reviewer needs
in order to read a reported metric: a reported R-squared of 0.6 against a
ceiling of 0.98 means something quite different from the same 0.6 against a
ceiling of 0.65.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from admet_assess.chem import canonical_smiles  # noqa: E402

TASK_TYPE = {
    "caco2_wang": "regression",
    "clearance_hepatocyte_az": "regression",
    "clearance_microsome_az": "regression",
    "half_life_obach": "regression",
    "ld50_zhu": "regression",
    "lipophilicity_astrazeneca": "regression",
    "ppbr_az": "regression",
    "solubility_aqsoldb": "regression",
    "vdss_lombardo": "regression",
}


def ceiling_for(df: pd.DataFrame) -> dict:
    """Best achievable error on this frame for any function of structure."""
    y = df["Y"].to_numpy(dtype=float)
    key = df["canonical"].fillna(df["Drug"]).to_numpy()
    frame = pd.DataFrame({"key": key, "y": y})
    grouped = frame.groupby("key")["y"]

    # Best MAE predictor is the per-group median; best MSE/R2 predictor is the mean.
    pred_mae = frame["key"].map(grouped.median()).to_numpy()
    pred_mse = frame["key"].map(grouped.mean()).to_numpy()

    mae_floor = float(np.abs(y - pred_mae).mean())
    ss_res = float(((y - pred_mse) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2_ceiling = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    sizes = grouped.size()
    return {
        "n_rows": int(len(frame)),
        "n_distinct_molecules": int(frame["key"].nunique()),
        "n_repeated_molecules": int((sizes > 1).sum()),
        "n_rows_in_repeated_groups": int(sizes[sizes > 1].sum()),
        "frac_rows_repeated": round(float(sizes[sizes > 1].sum()) / len(frame), 4),
        "mae_floor": round(mae_floor, 4),
        "r2_ceiling": round(r2_ceiling, 4),
        "label_sd_within_repeated_groups_mean": (
            round(float(grouped.std().loc[sizes > 1].mean()), 4) if (sizes > 1).any() else 0.0
        ),
        "y_sd_overall": round(float(y.std()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/tdc_group")
    ap.add_argument("--out", default="results/label_noise.json")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out: dict[str, dict] = {}
    rows = []
    for name, task in sorted(TASK_TYPE.items()):
        path = Path(args.data_root) / name / str(args.seed) / "data.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["canonical"] = [canonical_smiles(s) for s in df["Drug"]]
        test = df[df["split"] == "test"]
        pool = df[df["split"].isin(["train", "val"])]
        out[name] = {
            "task_type": task,
            "test_split": ceiling_for(test),
            "train_pool": ceiling_for(pool),
        }
        t = out[name]["test_split"]
        rows.append(
            {
                "dataset": name,
                "n_test": t["n_rows"],
                "frac_test_rows_repeated": t["frac_rows_repeated"],
                "mae_floor": t["mae_floor"],
                "r2_ceiling": t["r2_ceiling"],
                "y_sd": t["y_sd_overall"],
            }
        )
        print(
            f"{name:28s} repeated={t['frac_rows_repeated']:.3f} "
            f"MAE floor={t['mae_floor']:.4f}  R2 ceiling={t['r2_ceiling']:.4f}",
            flush=True,
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
