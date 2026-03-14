"""
01_download_datasets.py — Download and cache OpenML CC-18 benchmark datasets
============================================================================
Downloads all 72 binary/multi-class classification datasets from the
OpenML CC-18 suite (study ID 99) and saves them as parquet files for
reproducible offline use.

Usage:
    python 01_download_datasets.py [--output_dir data/] [--binary_only]
"""

from __future__ import annotations
import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from tqdm import tqdm

# OpenML CC-18 study ID
CC18_STUDY_ID = 99


def get_cc18_task_ids() -> list[int]:
    """Return the list of OpenML task IDs in the CC-18 benchmark suite."""
    suite = openml.study.get_suite(CC18_STUDY_ID)
    return list(suite.tasks)


def download_dataset(
    task_id: int,
    output_dir: Path,
    binary_only: bool = False,
) -> dict | None:
    """
    Download a single OpenML task and save as parquet.

    Returns a metadata dict or None if skipped.
    """
    try:
        task = openml.tasks.get_task(task_id)
        dataset = task.get_dataset()
        X, y, categorical_mask, _ = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format="dataframe",
        )
    except Exception as e:
        print(f"  [skip] task {task_id}: {e}")
        return None

    n_classes = y.nunique()

    if binary_only and n_classes != 2:
        print(f"  [skip] task {task_id} {dataset.name} — {n_classes} classes, binary_only=True")
        return None

    # Encode target to 0/1 (binary) or integer labels
    y_enc = pd.Categorical(y).codes
    df = X.copy()
    df["__target__"] = y_enc

    # Save
    out_path = output_dir / f"task_{task_id}_{dataset.name}.parquet"
    df.to_parquet(out_path, index=False)

    meta = {
        "task_id": task_id,
        "name": dataset.name,
        "n_rows": len(df),
        "n_features": X.shape[1],
        "n_classes": int(n_classes),
        "n_categorical": int(sum(categorical_mask)),
        "n_numeric": int(sum(~np.array(categorical_mask))),
        "path": str(out_path),
    }
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/cc18", type=str)
    parser.add_argument("--binary_only", action="store_true",
                        help="Skip multi-class datasets (paper uses binary)")
    parser.add_argument("--task_ids", nargs="*", type=int, default=None,
                        help="Specific task IDs to download (default: all CC-18)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory : {output_dir.resolve()}")
    print(f"Binary only      : {args.binary_only}")

    if args.task_ids:
        task_ids = args.task_ids
    else:
        print("Fetching CC-18 task list from OpenML ...")
        task_ids = get_cc18_task_ids()
        print(f"CC-18 suite contains {len(task_ids)} tasks.")

    metadata = []
    for task_id in tqdm(task_ids, desc="Downloading"):
        meta = download_dataset(task_id, output_dir, binary_only=args.binary_only)
        if meta is not None:
            metadata.append(meta)
            tqdm.write(f"  ✓ task {task_id:6d}  {meta['name']:<30s}  "
                       f"{meta['n_rows']:6d} rows  {meta['n_features']:4d} feats  "
                       f"{meta['n_classes']} classes")

    # Save index
    index_path = output_dir / "index.json"
    with open(index_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDownloaded {len(metadata)} datasets → {output_dir}")
    print(f"Index saved  → {index_path}")

# Main guard
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
