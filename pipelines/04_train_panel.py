"""Train Chemprop on a panel of TDC ADMET datasets under two split regimes.

Two arms, identical in every other respect:

``scaffold``  TDC's official held-out scaffold test split, with TDC's own 5-fold
              train/validation resplit of the remaining pool. This is the
              protocol behind the TDC ADMET leaderboard and behind ADMET-AI's
              published benchmark-group results.

``random``    The same molecules and the same train/validation/test *sizes*, but
              the test set drawn uniformly at random. This is the protocol
              behind the per-dataset accuracy figures ADMET-AI ships in
              ``admet_ai/resources/data/admet.csv`` and displays in its web UI,
              which come from ``chemprop train``'s default random split of the
              merged multitask corpus.

Everything else - architecture, epochs, metrics, chemprop version - is left at
the defaults ADMET-AI's own ``scripts/train_tdc_admet_group.py`` uses, so the
only variable between arms is the split.

The driver is resumable: each run writes a sentinel and finished runs are
skipped, so the panel can be worked through in bounded chunks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (1, 2, 3, 4, 5)

#: Panel chosen to span every TDC ADMET category and both task types while
#: staying inside a CPU-only compute budget. The six largest datasets
#: (CYP2C9/2D6/3A4_Veith, Solubility_AqSolDB, AMES and LD50_Zhu, 7k-13k molecules
#: each) are excluded for cost, not for results; see docs/CASE_STUDY.md for what
#: that does and does not let the panel support.
PANEL: dict[str, str] = {
    "caco2_wang": "regression",
    "hia_hou": "classification",
    "pgp_broccatelli": "classification",
    "bioavailability_ma": "classification",
    "lipophilicity_astrazeneca": "regression",
    "bbb_martins": "classification",
    "ppbr_az": "regression",
    "vdss_lombardo": "regression",
    "cyp2d6_substrate_carbonmangels": "classification",
    "cyp3a4_substrate_carbonmangels": "classification",
    "cyp2c9_substrate_carbonmangels": "classification",
    "half_life_obach": "regression",
    "clearance_microsome_az": "regression",
    "clearance_hepatocyte_az": "regression",
    "herg": "classification",
    "dili": "classification",
}

METRICS = {
    "classification": ["--metrics", "roc", "prc"],
    "regression": ["--metrics", "mae", "rmse", "r2"],
}


def build_random_split(src: Path, dest: Path, seed: int) -> None:
    """Rewrite a prepared split file with a random test set of the same size."""
    df = pd.read_csv(src)
    n_train = int((df["split"] == "train").sum())
    n_val = int((df["split"] == "val").sum())
    n_test = int((df["split"] == "test").sum())
    rng = np.random.default_rng(1000 + seed)
    order = rng.permutation(len(df))
    labels = np.empty(len(df), dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train : n_train + n_val]] = "val"
    labels[order[n_train + n_val : n_train + n_val + n_test]] = "test"
    assert not pd.isna(labels).any()
    df = df.copy()
    df["split"] = labels
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)


def run_one(
    dataset: str,
    task_type: str,
    seed: int,
    arm: str,
    data_root: Path,
    work_root: Path,
    model_root: Path,
    chemprop: str,
) -> dict:
    src = data_root / dataset / str(seed) / "data.csv"
    if arm == "scaffold":
        data_path = src
    else:
        data_path = work_root / "random_splits" / dataset / str(seed) / "data.csv"
        if not data_path.exists():
            build_random_split(src, data_path, seed)

    save_dir = model_root / arm / dataset / str(seed)
    done = save_dir / "RUN_COMPLETE.json"
    if done.exists():
        return json.loads(done.read_text())

    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        chemprop,
        "train",
        "-i",
        str(data_path),
        "--task-type",
        task_type,
        "--splits-column",
        "split",
        "--smiles-columns",
        "Drug",
        "--target-columns",
        "Y",
        *METRICS[task_type],
        "--save-dir",
        str(save_dir),
        "--num-workers",
        "0",
        "--pytorch-seed",
        str(seed),
    ]
    start = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start
    (save_dir / "train_stdout.log").write_text(proc.stdout[-200000:])
    (save_dir / "train_stderr.log").write_text(proc.stderr[-200000:])
    record = {
        "dataset": dataset,
        "task_type": task_type,
        "seed": seed,
        "arm": arm,
        "returncode": proc.returncode,
        "seconds": round(elapsed, 1),
        "command": cmd,
        "data_path": str(data_path),
    }
    if proc.returncode == 0:
        done.write_text(json.dumps(record, indent=2))
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/tdc_group")
    ap.add_argument("--work-root", default="work")
    ap.add_argument("--model-root", default="work/models")
    ap.add_argument("--chemprop", default="chemprop")
    ap.add_argument("--arms", nargs="+", default=["scaffold", "random"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--budget-seconds", type=float, default=float("inf"),
                    help="stop launching new runs once this much wall time has elapsed")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    work_root = Path(args.work_root)
    model_root = Path(args.model_root)
    datasets = args.datasets or list(PANEL)

    started = time.time()
    # Dataset-major, arms interleaved: if the run is cut short, the completed
    # work is still paired across arms and therefore still comparable.
    todo = [
        (ds, PANEL[ds], seed, arm)
        for ds in datasets
        for seed in SEEDS
        for arm in args.arms
    ]
    remaining = 0
    for ds, task_type, seed, arm in todo:
        if (model_root / arm / ds / str(seed) / "RUN_COMPLETE.json").exists():
            continue
        if time.time() - started > args.budget_seconds:
            remaining += 1
            continue
        rec = run_one(ds, task_type, seed, arm, data_root, work_root, model_root, args.chemprop)
        status = "ok" if rec["returncode"] == 0 else f"FAILED rc={rec['returncode']}"
        print(f"{arm:9s} {ds:34s} seed={seed} {rec['seconds']:7.1f}s {status}", flush=True)
        if rec["returncode"] != 0:
            print(Path(model_root / arm / ds / str(seed) / "train_stderr.log").read_text()[-2000:])
            return 1

    done = sum(
        1
        for ds, _, seed, arm in todo
        if (model_root / arm / ds / str(seed) / "RUN_COMPLETE.json").exists()
    )
    print(f"\n{done}/{len(todo)} runs complete; {remaining} deferred by budget")
    return 0 if done == len(todo) else 2


if __name__ == "__main__":
    sys.exit(main())
