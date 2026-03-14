"""
08_ablation_optimizer.py 
========================================================
Tests whether FAVI's convergence advantage holds across different
optimisers (Adam, AdamW, SGD with momentum, RMSprop).

For each optimizer the experiment runs all 6 init methods, comparing
accuracy and ep95 averaged over N datasets × 3 seeds.

Usage:
    python 08_ablation_optimizer.py --data_dir data/cc18 --ckpt_dir checkpoints/ \
        --output_dir results/ --epochs 200 --seeds 0 1 2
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


def build_optimizer(
    name: str,
    params,
    lr: float,
) -> torch.optim.Optimizer:
    """Instantiate an optimizer by name."""
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    elif name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    elif name in ("sgd", "sgd_momentum"):
        return torch.optim.SGD(params, lr=lr * 10, momentum=0.9, nesterov=True)
    elif name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


# Training helpers
def train_epoch(model, loader, opt, criterion, device):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        criterion(model(xb).squeeze(), yb).backward()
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


def epochs_to_95(acc_curve):
    plateau = np.mean(acc_curve[-5:])
    for ep, acc in enumerate(acc_curve, 1):
        if acc >= 0.95 * plateau:
            return ep
    return len(acc_curve)


# Single run
def run_one(task_meta, method, seed, optimizer_name, ckpt_dir, device, epochs, batch_size, lr):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    df = pd.read_parquet(task_meta["path"])
    y    = df["__target__"].values.astype(np.float32)
    X_df = df.drop(columns=["__target__"])
    feature_names = list(X_df.columns)
    X  = X_df.values.astype(np.float32)

    n = len(X)
    perm  = np.random.permutation(n)
    n_ft  = int(0.2 * n)
    X_ft  = X[perm[int(0.6*n):int(0.6*n)+n_ft]]
    y_ft  = y[perm[int(0.6*n):int(0.6*n)+n_ft]]
    X_te  = X[perm[int(0.6*n)+n_ft:]]
    y_te  = y[perm[int(0.6*n)+n_ft:]]

    scaler = StandardScaler()
    X_ft = scaler.fit_transform(X_ft).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    available = list(ckpt_dir.glob(f"backbone_task*_seed{seed}.pt"))
    if not available:
        raise FileNotFoundError(f"No checkpoint for seed={seed}")
    ckpt = torch.load(available[0], map_location="cpu")
    meta_ckpt   = ckpt.get("meta", {})
    model_name  = meta_ckpt.get("model_name",    TABULA_MODEL_NAME)
    head_hidden = meta_ckpt.get("head_hidden",   256)
    head_layers = meta_ckpt.get("head_layers",   2)
    ckpt_feats  = meta_ckpt.get("feature_names", feature_names)

    model = TabuLaModel(
        feature_names=ckpt_feats,
        model_name=model_name,
        head_hidden=head_hidden,
        head_layers=head_layers,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    apply_finetune_mode(model, mode="last_k", last_k=1)

    v = favi_calibrate(model, X_ft, device) if method == "FAVI" else None
    apply_init(model, method=method, v=v, activation="relu", trainable_only=True)

    tr = DataLoader(TensorDataset(torch.tensor(X_ft), torch.tensor(y_ft)),
                    batch_size=batch_size, shuffle=True)
    te = DataLoader(TensorDataset(torch.tensor(X_te), torch.tensor(y_te)),
                    batch_size=batch_size, shuffle=False)

    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    opt  = build_optimizer(optimizer_name, trainable_params, lr=lr)
    crit = nn.BCEWithLogitsLoss()

    acc_curve = []
    for _ in range(epochs):
        train_epoch(model, tr, opt, crit, device)
        acc_curve.append(accuracy(model, te, device))

    return {
        "task_id":   task_meta["task_id"],
        "dataset":   task_meta["name"],
        "method":    method,
        "optimizer": optimizer_name,
        "seed":      seed,
        "acc":       float(np.mean(acc_curve[-5:])),
        "ep95":      epochs_to_95(acc_curve),
    }


# Main
OPTIMIZERS = ["adam", "adamw", "sgd", "rmsprop"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    default="data/cc18",   type=str)
    parser.add_argument("--ckpt_dir",    default="checkpoints", type=str)
    parser.add_argument("--output_dir",  default="results",     type=str)
    parser.add_argument("--epochs",      default=200, type=int)
    parser.add_argument("--batch_size",  default=8,   type=int)
    parser.add_argument("--lr",          default=1e-3, type=float)
    parser.add_argument("--seeds",       nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--optimizers",  nargs="+", default=OPTIMIZERS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.data_dir) / "index.json") as f:
        index = [m for m in json.load(f) if m["n_classes"] == 2]

    print(f"Datasets   : {len(index)}")
    print(f"Optimizers : {args.optimizers}")
    print(f"Methods    : {METHODS}")
    print(f"Seeds      : {args.seeds}")
    print(f"Device     : {device}\n")

    records = []
    total = len(index) * len(args.optimizers) * len(METHODS) * len(args.seeds)

    with tqdm(total=total, desc="Optimizer ablation") as pbar:
        for task_meta in index:
            for opt_name in args.optimizers:
                for method in METHODS:
                    for seed in args.seeds:
                        try:
                            r = run_one(
                                task_meta=task_meta, method=method, seed=seed,
                                optimizer_name=opt_name, ckpt_dir=Path(args.ckpt_dir),
                                device=device, epochs=args.epochs,
                                batch_size=args.batch_size, lr=args.lr,
                            )
                            records.append(r)
                        except Exception as e:
                            tqdm.write(f"  [error] {method}/{opt_name} task={task_meta['task_id']} seed={seed}: {e}")
                        pbar.update(1)

    df = pd.DataFrame(records)
    raw_path = output_dir / "ablation_optimizer_results.csv"
    df.to_csv(raw_path, index=False)
    print(f"\nRaw results → {raw_path}")

    # Table 5 style: optimizer × method
    summary = (
        df.groupby(["optimizer", "method"])
        .agg(acc_mean=("acc", "mean"), ep95_mean=("ep95", "mean"))
        .reset_index()
    )
    table = summary.pivot(index="optimizer", columns="method", values="acc_mean")
    print("\nTable 5 — Accuracy by optimizer × init method:")
    print(table.round(4).to_string())

    # Also show FAVI rank per optimizer
    print("\nFAVI rank per optimizer (1=best):")
    for opt_name in args.optimizers:
        sub = summary[summary["optimizer"] == opt_name].sort_values("acc_mean", ascending=False)
        rank = list(sub["method"]).index("FAVI") + 1 if "FAVI" in sub["method"].values else "N/A"
        print(f"  {opt_name:<12}  rank {rank} / {len(METHODS)}")

    summary.to_csv(output_dir / "ablation_optimizer_summary.csv", index=False)

# Main guard
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
