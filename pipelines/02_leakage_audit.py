"""Audit the TDC ADMET benchmark splits for duplicate and near-duplicate leakage.

Three questions, in order of how damaging a positive answer is:

1. **Exact duplicates across the split boundary.** Is a test molecule present
   verbatim in the training pool? If so the model can score it from memory.
2. **Same-molecule-different-form duplicates.** Same heavy-atom skeleton
   (InChIKey connectivity block), or same desalted/uncharged parent, appearing
   on both sides. These are the same compound as far as any ADMET endpoint is
   concerned, but string comparison misses them.
3. **Near duplicates.** Test molecules whose nearest training neighbour is at
   ECFP4 Tanimoto >= 0.9 (and >= 0.7, >= 0.5). A scaffold split is supposed to
   prevent this; measuring it says how much separation the split actually buys.

It also reports **label inconsistency**: rows that are the same molecule but
carry different ``Y`` values. Those cap the achievable accuracy and, where they
straddle the split, make part of the test set unanswerable.

Output is one JSON file per dataset plus a combined summary table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from admet_assess.chem import (  # noqa: E402
    canonical_smiles,
    inchikey_skeleton,
    max_tanimoto_to_reference,
    morgan_matrix,
    parent_smiles,
)

SIM_BINS = (0.5, 0.7, 0.9, 0.99)


def audit_dataset(path: Path) -> dict:
    """Audit one prepared split file (seed 1 is enough: the test split is fixed)."""
    df = pd.read_csv(path)
    dataset = str(df["dataset"].iloc[0])

    df["canonical"] = [canonical_smiles(s) for s in df["Drug"]]
    df["skeleton"] = [inchikey_skeleton(s) for s in df["Drug"]]
    df["parent"] = [parent_smiles(s) for s in df["Drug"]]

    n_unparseable = int(df["canonical"].isna().sum())
    pool = df[df["split"].isin(["train", "val"])]
    test = df[df["split"] == "test"]

    def overlap(col: str) -> dict:
        left = set(pool[col].dropna())
        right_values = test[col].dropna()
        hits = [v for v in right_values if v in left]
        return {
            "n_test_with_match_in_train_pool": len(hits),
            "frac_test": round(len(hits) / max(len(test), 1), 4),
            "n_distinct_matched": len(set(hits)),
        }

    # Within-split duplication, which inflates both sides independently.
    def internal_dupes(frame: pd.DataFrame, col: str) -> dict:
        counts = Counter(frame[col].dropna())
        dup_groups = {k: v for k, v in counts.items() if v > 1}
        return {
            "n_rows": int(len(frame)),
            "n_distinct": len(counts),
            "n_duplicate_rows": int(sum(dup_groups.values()) - len(dup_groups)),
            "n_duplicate_groups": len(dup_groups),
        }

    # Label inconsistency among rows that are the same molecule.
    label_conflicts: dict[str, dict] = {}
    for col in ("canonical", "skeleton", "parent"):
        groups = defaultdict(list)
        for key, y, split in zip(df[col], df["Y"], df["split"]):
            if isinstance(key, str):
                groups[key].append((y, split))
        conflicting = 0
        conflicting_across_split = 0
        max_spread = 0.0
        for key, rows in groups.items():
            ys = [r[0] for r in rows]
            if len(set(np.round(ys, 10))) > 1:
                conflicting += 1
                max_spread = max(max_spread, float(max(ys) - min(ys)))
                sides = {("test" if s == "test" else "pool") for _, s in rows}
                if len(sides) > 1:
                    conflicting_across_split += 1
        label_conflicts[col] = {
            "n_groups_with_conflicting_labels": conflicting,
            "n_such_groups_spanning_the_split": conflicting_across_split,
            "max_label_spread": round(max_spread, 4),
        }

    # Near-duplicate analysis on ECFP4.
    pool_fps, pool_kept = morgan_matrix(list(pool["Drug"]))
    test_fps, test_kept = morgan_matrix(list(test["Drug"]))
    sims, argmax = max_tanimoto_to_reference(test_fps, pool_fps)
    near = {
        f"frac_test_nn_sim_ge_{t}": round(float((sims >= t).mean()), 4) if len(sims) else None
        for t in SIM_BINS
    }
    near["nn_sim_mean"] = round(float(sims.mean()), 4) if len(sims) else None
    near["nn_sim_median"] = round(float(np.median(sims)), 4) if len(sims) else None
    near["nn_sim_quantiles"] = (
        {str(q): round(float(np.percentile(sims, q)), 4) for q in (10, 25, 50, 75, 90, 95)}
        if len(sims)
        else None
    )

    # Worst offenders, for a human to eyeball.
    examples = []
    if len(sims):
        worst = np.argsort(-sims)[:10]
        pool_smiles = list(pool["Drug"])
        test_smiles = list(test["Drug"])
        pool_y = list(pool["Y"])
        test_y = list(test["Y"])
        for i in worst:
            ti = int(test_kept[i])
            pi = int(pool_kept[int(argmax[i])])
            examples.append(
                {
                    "tanimoto": round(float(sims[i]), 4),
                    "test_smiles": test_smiles[ti],
                    "test_y": float(test_y[ti]),
                    "nearest_train_smiles": pool_smiles[pi],
                    "nearest_train_y": float(pool_y[pi]),
                }
            )

    return {
        "dataset": dataset,
        "source_file": str(path),
        "n_rows_total": int(len(df)),
        "n_unparseable_smiles": n_unparseable,
        "n_train_pool": int(len(pool)),
        "n_test": int(len(test)),
        "cross_split_overlap": {
            "exact_canonical_smiles": overlap("canonical"),
            "inchikey_skeleton": overlap("skeleton"),
            "desalted_uncharged_parent": overlap("parent"),
        },
        "within_split_duplication": {
            "train_pool_canonical": internal_dupes(pool, "canonical"),
            "test_canonical": internal_dupes(test, "canonical"),
            "train_pool_skeleton": internal_dupes(pool, "skeleton"),
            "test_skeleton": internal_dupes(test, "skeleton"),
        },
        "label_consistency": label_conflicts,
        "near_duplicates_ecfp4": near,
        "nearest_neighbour_examples": examples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/tdc_group")
    ap.add_argument("--out-dir", default="results/leakage")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    rows = []
    for name in datasets:
        path = data_root / name / str(args.seed) / "data.csv"
        if not path.exists():
            continue
        report = audit_dataset(path)
        (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2))
        rows.append(
            {
                "dataset": name,
                "n_test": report["n_test"],
                "n_train_pool": report["n_train_pool"],
                "exact_dupes_in_test": report["cross_split_overlap"]["exact_canonical_smiles"][
                    "n_test_with_match_in_train_pool"
                ],
                "skeleton_dupes_in_test": report["cross_split_overlap"]["inchikey_skeleton"][
                    "n_test_with_match_in_train_pool"
                ],
                "parent_dupes_in_test": report["cross_split_overlap"]["desalted_uncharged_parent"][
                    "n_test_with_match_in_train_pool"
                ],
                "frac_test_nn_ge_0.9": report["near_duplicates_ecfp4"]["frac_test_nn_sim_ge_0.9"],
                "frac_test_nn_ge_0.7": report["near_duplicates_ecfp4"]["frac_test_nn_sim_ge_0.7"],
                "frac_test_nn_ge_0.5": report["near_duplicates_ecfp4"]["frac_test_nn_sim_ge_0.5"],
                "nn_sim_median": report["near_duplicates_ecfp4"]["nn_sim_median"],
                "dup_rows_in_train_pool": report["within_split_duplication"]["train_pool_canonical"][
                    "n_duplicate_rows"
                ],
                "dup_rows_in_test": report["within_split_duplication"]["test_canonical"]["n_duplicate_rows"],
                "label_conflict_groups": report["label_consistency"]["canonical"][
                    "n_groups_with_conflicting_labels"
                ],
                "label_conflicts_across_split": report["label_consistency"]["canonical"][
                    "n_such_groups_spanning_the_split"
                ],
            }
        )
        print(f"{name:34s} test={rows[-1]['n_test']:5d} exact={rows[-1]['exact_dupes_in_test']:4d} "
              f"skel={rows[-1]['skeleton_dupes_in_test']:4d} nn>=0.9={rows[-1]['frac_test_nn_ge_0.9']}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(f"\nwrote {len(rows)} dataset reports -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
