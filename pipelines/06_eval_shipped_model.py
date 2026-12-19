"""Evaluate the *distributed* ADMET-AI model against its own published table.

ADMET-AI ships ten model checkpoints inside the Python package and a table of
per-endpoint accuracy figures (``admet_ai/resources/data/admet.csv``) that the
web UI displays next to every prediction. Those figures were produced by
``scripts/train_tdc_admet_all.py`` + ``scripts/evaluate_tdc_admet_all_multitask.py``,
which train on the merged all-TDC multitask corpus using ``chemprop train``'s
*default random* split and evaluate on that run's own random test partition.

This script asks the question a QA engineer asks on day one: take the model as
distributed, run it over the TDC benchmark group's official held-out test
molecules, and see what accuracy you measure. Those molecules are inside the
corpus the distributed checkpoints were trained on, so the measurement is
expected to be optimistic; the point is to quantify by how much, and to compare
it against both the shipped table and the published leaderboard entry.

It also measures run-to-run determinism of the inference path, which is the
cheapest reproducibility property to check and the one most often assumed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

from admet_assess.provenance import sha256_text  # noqa: E402

#: TDC benchmark-group name -> column name in ADMET-AI's prediction frame and
#: row id in its shipped accuracy table.
DATASET_TO_COLUMN = {
    "caco2_wang": "Caco2_Wang",
    "hia_hou": "HIA_Hou",
    "pgp_broccatelli": "Pgp_Broccatelli",
    "bioavailability_ma": "Bioavailability_Ma",
    "lipophilicity_astrazeneca": "Lipophilicity_AstraZeneca",
    "solubility_aqsoldb": "Solubility_AqSolDB",
    "bbb_martins": "BBB_Martins",
    "ppbr_az": "PPBR_AZ",
    "vdss_lombardo": "VDss_Lombardo",
    "cyp2d6_veith": "CYP2D6_Veith",
    "cyp3a4_veith": "CYP3A4_Veith",
    "cyp2c9_veith": "CYP2C9_Veith",
    "cyp2d6_substrate_carbonmangels": "CYP2D6_Substrate_CarbonMangels",
    "cyp3a4_substrate_carbonmangels": "CYP3A4_Substrate_CarbonMangels",
    "cyp2c9_substrate_carbonmangels": "CYP2C9_Substrate_CarbonMangels",
    "half_life_obach": "Half_Life_Obach",
    "clearance_microsome_az": "Clearance_Microsome_AZ",
    "clearance_hepatocyte_az": "Clearance_Hepatocyte_AZ",
    "herg": "hERG",
    "ames": "AMES",
    "dili": "DILI",
    "ld50_zhu": "LD50_Zhu",
}

TASK_TYPE = {
    "caco2_wang": "regression",
    "lipophilicity_astrazeneca": "regression",
    "solubility_aqsoldb": "regression",
    "ppbr_az": "regression",
    "vdss_lombardo": "regression",
    "half_life_obach": "regression",
    "clearance_microsome_az": "regression",
    "clearance_hepatocyte_az": "regression",
    "ld50_zhu": "regression",
}


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> dict:
    if task == "classification":
        return {
            "roc_auc": round(float(roc_auc_score(y_true, y_pred)), 4),
            "prc_auc": round(float(average_precision_score(y_true, y_pred)), 4),
        }
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "spearman": round(float(pd.Series(y_true).corr(pd.Series(y_pred), method="spearman")), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/tdc_group")
    ap.add_argument("--out", default="results/shipped_model_eval.json")
    ap.add_argument("--shipped-table", required=True, help="path to admet_ai/resources/data/admet.csv")
    ap.add_argument("--determinism-repeats", type=int, default=3)
    args = ap.parse_args()

    from admet_ai import ADMETModel

    shipped = pd.read_csv(args.shipped_table).set_index("id")

    model = ADMETModel()
    results: dict[str, dict] = {}
    determinism: dict[str, dict] = {}

    for name, column in DATASET_TO_COLUMN.items():
        path = Path(args.data_root) / name / "1" / "data.csv"
        if not path.exists():
            print(f"skip {name}: no prepared split")
            continue
        df = pd.read_csv(path)
        test = df[df["split"] == "test"].reset_index(drop=True)
        task = TASK_TYPE.get(name, "classification")

        smiles = list(test["Drug"])
        t0 = time.time()
        preds = model.predict(smiles=smiles)
        elapsed = time.time() - t0

        # ADMET-AI indexes its output frame by the input SMILES, so look the
        # values up by key rather than assuming row order is preserved. Several
        # TDC test sets contain the same SMILES twice, which collapses to one
        # row here, so drop duplicate index entries before reindexing.
        preds = preds[~preds.index.duplicated(keep="first")]
        y_pred = preds[column].reindex(smiles).to_numpy(dtype=float)
        y_true = test["Y"].to_numpy(dtype=float)

        # ADMET-AI drops molecules it cannot featurise, without raising. Those
        # come back as NaN here. Count them rather than letting them vanish:
        # a service that silently returns nothing for some inputs is a
        # monitoring problem in its own right.
        missing = int(np.isnan(y_pred).sum())
        keep = ~np.isnan(y_pred)
        measured = metrics_for(y_true[keep], y_pred[keep], task)

        row = shipped.loc[column] if column in shipped.index else None
        published = {}
        if row is not None:
            if task == "classification":
                published = {
                    "roc_auc": None if pd.isna(row["AUROC"]) else round(float(row["AUROC"]), 4),
                    "prc_auc": None if pd.isna(row["AUPRC"]) else round(float(row["AUPRC"]), 4),
                }
            else:
                published = {
                    "mae": None if pd.isna(row["MAE"]) else round(float(row["MAE"]), 4),
                    "r2": None if pd.isna(row["R^2"]) else round(float(row["R^2"]), 4),
                }

        results[name] = {
            "column": column,
            "task_type": task,
            "n_test": int(len(test)),
            "n_test_without_a_prediction": missing,
            "measured_on_official_test_split": measured,
            "shipped_accuracy_table": published,
            "seconds": round(elapsed, 2),
            "prediction_sha256": sha256_text(",".join(f"{v:.8f}" for v in y_pred[keep])),
        }
        print(f"{name:32s} measured={measured} shipped={published}", flush=True)

        # Determinism: re-predict a fixed subsample and compare bit patterns.
        if args.determinism_repeats > 1:
            sub = smiles[:200]
            digests = []
            arrays = []
            for _ in range(args.determinism_repeats):
                frame = model.predict(smiles=sub)
                frame = frame[~frame.index.duplicated(keep="first")]
                p = np.nan_to_num(frame[column].reindex(sub).to_numpy(dtype=float), nan=-999.0)
                arrays.append(p)
                digests.append(sha256_text(",".join(f"{v:.12f}" for v in p)))
            max_abs_diff = float(np.max([np.max(np.abs(a - arrays[0])) for a in arrays]))
            determinism[name] = {
                "n_molecules": len(sub),
                "repeats": args.determinism_repeats,
                "identical_digests": len(set(digests)) == 1,
                "max_abs_difference": max_abs_diff,
            }

    out = {
        "note": (
            "measured_on_official_test_split uses the distributed ADMET-AI checkpoints "
            "against TDC's official held-out scaffold test molecules. Those molecules are "
            "inside the corpus the distributed checkpoints were trained on, so these numbers "
            "are not a held-out evaluation and must not be read as one."
        ),
        "shipped_table_provenance": (
            "admet_ai/resources/data/admet.csv, produced by scripts/train_tdc_admet_all.py "
            "(chemprop train with its default random split of the merged multitask corpus) "
            "and scripts/evaluate_tdc_admet_all_multitask.py"
        ),
        "datasets": results,
        "inference_determinism": determinism,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
