"""Materialise the TDC ADMET Benchmark Group splits as CSVs, with checksums.

Run inside the ``tdc`` environment (PyTDC pins dependencies that conflict with
chemprop, so the two live in separate virtualenvs / container stages).

For every benchmark dataset this writes, under ``--out-dir``:

    <dataset>/<seed>/data.csv   columns: Drug_ID, Drug, Y, split, dataset, seed

``split`` is ``train`` / ``val`` / ``test``. The test rows are TDC's official
held-out scaffold split and are identical across seeds; ``train``/``val`` is
TDC's own 5-fold resplit of the remaining ``train_val`` pool. This is the same
layout ADMET-AI's ``scripts/prepare_tdc_admet_group.py`` produces, so a run of
this pipeline is directly comparable to the authors' own.

It also writes ``manifest.json`` recording, for each file, a SHA-256 digest and
the row counts, plus the PyTDC version and the digest of the downloaded TDC
archive. Nothing downstream is reproducible without those, and TDC datasets do
get revised between releases.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import pandas as pd

TARGET_COLUMN = "Y"
SMILES_COLUMN = "Drug"
SEEDS = (1, 2, 3, 4, 5)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(raw_dir: str = "data/tdc_raw", out_dir: str = "data/tdc_group", manifest: str = "data/tdc_group/manifest.json") -> None:
    from importlib.metadata import version as _pkg_version

    from tdc.benchmark_group import admet_group

    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    group = admet_group(path=str(raw_path))
    names = list(group.dataset_names)
    print(f"{len(names)} benchmark datasets: {names}")

    files: dict[str, dict] = {}
    datasets: dict[str, dict] = {}

    for name in names:
        benchmark = group.get(name)
        train_val = benchmark["train_val"].copy()
        test = benchmark["test"].copy()
        test["split"] = "test"

        datasets[name] = {
            "n_train_val": int(len(train_val)),
            "n_test": int(len(test)),
            "n_total": int(len(train_val) + len(test)),
            "y_min": float(pd.concat([train_val, test])[TARGET_COLUMN].min()),
            "y_max": float(pd.concat([train_val, test])[TARGET_COLUMN].max()),
            "n_unique_smiles": int(pd.concat([train_val, test])[SMILES_COLUMN].nunique()),
        }

        for seed in SEEDS:
            train, valid = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)
            tv = train_val.copy()
            tv["split"] = "train"
            tv.loc[valid.index, "split"] = "val"
            combined = pd.concat([tv, test]).reset_index(drop=True)
            combined["dataset"] = name
            combined["seed"] = seed

            dest = out_path / name / str(seed)
            dest.mkdir(parents=True, exist_ok=True)
            csv_path = dest / "data.csv"
            combined.to_csv(csv_path, index=False)
            rel = str(csv_path.relative_to(out_path))
            files[rel] = {
                "sha256": sha256_file(csv_path),
                "rows": int(len(combined)),
                "n_train": int((combined["split"] == "train").sum()),
                "n_val": int((combined["split"] == "val").sum()),
                "n_test": int((combined["split"] == "test").sum()),
            }
        print(f"  {name}: {datasets[name]}")

    archives = sorted(p for p in raw_path.rglob("*") if p.is_file() and p.suffix in {".zip", ".tab", ".csv", ".pkl"})
    manifest_obj = {
        "generator": "pipelines/01_prepare_data.py",
        "pytdc_version": _pkg_version("PyTDC"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas_version": pd.__version__,
        "seeds": list(SEEDS),
        "split_note": (
            "test rows are TDC's official held-out scaffold split, identical across seeds; "
            "train/val is TDC's 5-fold resplit of train_val via get_train_valid_split(split_type='default')"
        ),
        "datasets": datasets,
        "files": files,
        "raw_artifacts": {
            str(p.relative_to(raw_path)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in archives
        },
    }
    Path(manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest).write_text(json.dumps(manifest_obj, indent=2, sort_keys=True))
    print(f"\nwrote {len(files)} split files and manifest -> {manifest}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/tdc_raw")
    p.add_argument("--out-dir", default="data/tdc_group")
    p.add_argument("--manifest", default="data/tdc_group/manifest.json")
    args = p.parse_args()
    main(args.raw_dir, args.out_dir, args.manifest)
