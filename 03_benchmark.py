"""
03_benchmark.py — Main FAVI benchmark: 6 methods × datasets × seeds
====================================================================

  - 6 initialisation methods: Xavier, He, Orthogonal, Laor, Box, FAVI
  - 72 CC-18 binary classification datasets
  - 3 random seeds
  - Fine-tuning mode: last_k
  - Metrics: test accuracy (ep) and epochs to 95% of plateau (ep95)

The script:
  1. Loads a pre-trained backbone checkpoint (from 02_pretrain_backbone.py)
  2. Applies the fine-tuning mode (freeze backbone, re-init head)
  3. Applies the initialisation method
  4. Trains for --epochs epochs, recording accuracy per epoch
  5. Computes ep95 = first epoch where acc >= 0.95 * plateau_acc

Usage:
    python 03_benchmark.py --data_dir data/cc18 --ckpt_dir checkpoints/ \
        --output_dir results/ --epochs 200 --seeds 0 1 2

Output:
    results/benchmark_results.csv
    results/benchmark_summary.csv
"""

from __future__ import annotations
import argparse
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from favi import apply_init, favi_calibrate, METHODS
from tabula_model import TabuLaModel, apply_finetune_mode, TABULA_MODEL_NAME


# Training utilities
def make_loaders(
    X_tr, y_tr, X_te, y_te, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    tr = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
        batch_size=batch_size, shuffle=True,
    )
    te = DataLoader(
        TensorDataset(torch.tensor(X_te), torch.tensor(y_te)),
        batch_size=batch_size, shuffle=False,
    )
    return tr, te


def train_epoch(model, loader, opt, criterion, device):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = criterion(model(xb).squeeze(), yb)
        loss.backward()
        opt.step()


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = (torch.sigmoid(model(xb).squeeze()) > 0.5).float()
        correct += (preds == yb).sum().item()
        total += len(yb)
    return correct / total


def epochs_to_95(acc_curve: list[float]) -> int:
    """First epoch where acc >= 0.95 * plateau (mean of last 5 epochs)."""
    plateau = np.mean(acc_curve[-5:])
    threshold = 0.95 * plateau
    for ep, acc in enumerate(acc_curve, start=1):
        if acc >= threshold:
            return ep
    return len(acc_curve)


# Single run
def run_one(
    task_meta: dict,
    method: str,
    seed: int,
    ckpt_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    finetune_mode: str,
    last_k: int,
    calib_frac: float,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    task_id = task_meta["task_id"]

    # Load data
    df = pd.read_parquet(task_meta["path"])
    y = df["__target__"].values.astype(np.float32)
    X_df = df.drop(columns=["__target__"])
    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)

    # 60/20/20 pretrain / finetune / test split
    n = len(X)
    perm = np.random.permutation(n)
    n_pre  = int(0.6 * n)
    n_ft   = int(0.2 * n)
    X_ft   = X[perm[n_pre:n_pre + n_ft]]
    y_ft   = y[perm[n_pre:n_pre + n_ft]]
    X_te   = X[perm[n_pre + n_ft:]]
    y_te   = y[perm[n_pre + n_ft:]]

    scaler = StandardScaler()
    X_ft  = scaler.fit_transform(X_ft).astype(np.float32)
    X_te  = scaler.transform(X_te).astype(np.float32)

    # Load backbone checkpoint (trained on pooled source, same input dim)
    ckpt_path = ckpt_dir / f"backbone_task{task_id}_seed{seed}.pt"
    if not ckpt_path.exists():
        # Fallback: load any available checkpoint and adapt first layer
        available = list(ckpt_dir.glob(f"backbone_task*_seed{seed}.pt"))
        if not available:
            raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
        ckpt_path = available[0]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    meta_ckpt    = ckpt.get("meta", {})
    model_name   = meta_ckpt.get("model_name",    TABULA_MODEL_NAME)
    head_hidden  = meta_ckpt.get("head_hidden",   256)
    head_layers  = meta_ckpt.get("head_layers",   2)
    ckpt_feats   = meta_ckpt.get("feature_names", feature_names)

    model = TabuLaModel(
        feature_names=ckpt_feats,
        model_name=model_name,
        head_hidden=head_hidden,
        head_layers=head_layers,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    # Apply fine-tuning mode FIRST (freeze backbone)
    apply_finetune_mode(model, mode=finetune_mode, last_k=last_k)

    # FAVI calibration on frozen backbone output
    v = None
    if method == "FAVI":
        n_calib = max(64, int(calib_frac * len(X_ft)))
        X_calib = X_ft[:n_calib]
        v = favi_calibrate(model, X_calib, device)

    # Apply init to trainable layers only
    apply_init(model, method=method, v=v, activation="relu", trainable_only=True)

    # Fine-tuning
    tr_loader, te_loader = make_loaders(X_ft, y_ft, X_te, y_te, batch_size)
    optimiser = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    criterion = nn.BCEWithLogitsLoss()

    acc_curve = []
    for _ in range(epochs):
        train_epoch(model, tr_loader, optimiser, criterion, device)
        acc_curve.append(accuracy(model, te_loader, device))

    final_acc = float(np.mean(acc_curve[-5:]))
    ep95 = epochs_to_95(acc_curve)

    return {
        "task_id": task_id,
        "dataset": task_meta["name"],
        "method": method,
        "seed": seed,
        "acc": final_acc,
        "ep95": ep95,
        "acc_curve": acc_curve,
    }


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    default="data/cc18",   type=str)
    parser.add_argument("--ckpt_dir",    default="checkpoints", type=str)
    parser.add_argument("--output_dir",  default="results",     type=str)
    parser.add_argument("--epochs",      default=200, type=int)
    parser.add_argument("--batch_size",  default=8,   type=int)
    parser.add_argument("--lr",          default=1e-4, type=float)
    parser.add_argument("--seeds",       nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--methods",     nargs="+", default=METHODS)
    parser.add_argument("--finetune_mode", default="last_k",
                        choices=["head_only", "last_k", "full"])
    parser.add_argument("--last_k",      default=1, type=int)
    parser.add_argument("--calib_frac",  default=0.3, type=float,
                        help="Fraction of fine-tune data used for FAVI calibration")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = Path(args.data_dir) / "index.json"
    with open(index_path) as f:
        index = json.load(f)
    index = [m for m in index if m["n_classes"] == 2]
    print(f"Datasets : {len(index)}")
    print(f"Methods  : {args.methods}")
    print(f"Seeds    : {args.seeds}")
    print(f"Epochs   : {args.epochs}")
    print(f"Device   : {device}\n")

    records = []
    total = len(index) * len(args.methods) * len(args.seeds)

    with tqdm(total=total, desc="Benchmark") as pbar:
        for task_meta in index:
            for method in args.methods:
                for seed in args.seeds:
                    try:
                        result = run_one(
                            task_meta=task_meta,
                            method=method,
                            seed=seed,
                            ckpt_dir=Path(args.ckpt_dir),
                            device=device,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            lr=args.lr,
                            finetune_mode=args.finetune_mode,
                            last_k=args.last_k,
                            calib_frac=args.calib_frac,
                        )
                        records.append(result)
                    except Exception as e:
                        tqdm.write(f"  [error] {method} task={task_meta['task_id']} seed={seed}: {e}")
                        records.append({
                            "task_id": task_meta["task_id"],
                            "dataset": task_meta["name"],
                            "method": method,
                            "seed": seed,
                            "acc": float("nan"),
                            "ep95": float("nan"),
                        })
                    pbar.update(1)

    # Save raw results (without acc_curve for CSV compatibility)
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "acc_curve"} for r in records])
    raw_path = output_dir / "benchmark_results.csv"
    df.to_csv(raw_path, index=False)
    print(f"\nRaw results → {raw_path}")

    # Summary table
    summary = (
        df.groupby("method")
        .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), ep95_mean=("ep95", "mean"))
        .reset_index()
        .sort_values("acc_mean", ascending=False)
    )
    summary_path = output_dir / "benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Summary      → {summary_path}\n")
    print(summary.to_string(index=False))

# Main guard
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
