"""
02_pretrain_backbone.py - Pre-train MLP backbone on source datasets
====================================================================
Pre-trains a shared MLP backbone on the union of all source datasets
(excluding the hold-out target dataset), producing a checkpoint for
downstream fine-tuning experiments.

This implements the pre-training phase described in Section 3 of the paper:
  - Source datasets: all CC-18 binary datasets except the leave-one-out target
  - Architecture: 3-layer MLP [d_in → 128 → 128 → 128]
  - Loss: Binary cross-entropy
  - Backbone weights are frozen during fine-tuning (Section 3.2)

Usage:
    python 02_pretrain_backbone.py --target_task 37 --data_dir data/cc18 \
        --output_dir checkpoints/ --epochs 100
"""

from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from tabula_model import TabuLaModel, TABULA_MODEL_NAME


# Data loading
def load_parquet(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_parquet(path)
    y = df["__target__"].values.astype(np.float32)
    X_df = df.drop(columns=["__target__"])
    return X_df.values.astype(np.float32), y, list(X_df.columns)


def load_source_datasets(
    index: list[dict],
    target_task_id: int,
    max_rows_per_dataset: int = 5000,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Pool all source datasets (excluding target task) into a single array."""
    Xs, ys, all_feature_names = [], [], None
    for meta in index:
        if meta["task_id"] == target_task_id:
            continue
        if meta["n_classes"] != 2:
            continue
        X, y, feat_names = load_parquet(Path(meta["path"]))
        if len(X) > max_rows_per_dataset:
            idx = np.random.choice(len(X), max_rows_per_dataset, replace=False)
            X, y = X[idx], y[idx]
        Xs.append(X)
        ys.append(y)
        if all_feature_names is None:
            all_feature_names = feat_names

    if not Xs:
        raise ValueError(f"No source datasets found (excluding task {target_task_id}).")

    # Pad to common dimension (max d_in) by zero-padding shorter datasets
    max_d = max(x.shape[1] for x in Xs)
    Xs_padded = [np.pad(x, ((0, 0), (0, max_d - x.shape[1]))) for x in Xs]

    # Extend feature names to max_d
    feature_names = (all_feature_names or [])[:max_d]
    while len(feature_names) < max_d:
        feature_names.append(f"feature_{len(feature_names)}")

    return np.vstack(Xs_padded), np.concatenate(ys), feature_names


# Training loop
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimiser.zero_grad()
        loss = criterion(model(xb).squeeze(), yb)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * len(xb)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = (torch.sigmoid(model(xb).squeeze()) > 0.5).float()
        correct += (preds == yb).sum().item()
        total += len(yb)
    return correct / total


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_task", type=int, required=True,
                        help="Task ID to leave out (held-out target dataset)")
    parser.add_argument("--data_dir", default="data/cc18", type=str)
    parser.add_argument("--output_dir", default="checkpoints", type=str)
    parser.add_argument("--model_name", default=TABULA_MODEL_NAME, type=str)
    parser.add_argument("--head_hidden", type=int, default=256)
    parser.add_argument("--head_layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load index
    index_path = Path(args.data_dir) / "index.json"
    with open(index_path) as f:
        index = json.load(f)

    print(f"Pre-training backbone  (leave-out task = {args.target_task})")
    print(f"Device: {device}")

    # Pool source data
    X, y, feature_names = load_source_datasets(index, target_task_id=args.target_task)
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    # Train/val split (80/20)
    n = len(X)
    perm = np.random.permutation(n)
    split = int(0.8 * n)
    X_tr, y_tr = X[perm[:split]], y[perm[:split]]
    X_val, y_val = X[perm[split:]], y[perm[split:]]

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
        batch_size=args.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
        batch_size=args.batch_size, shuffle=False,
    )

    model = TabuLaModel(
        feature_names=feature_names,
        model_name=args.model_name,
        head_hidden=args.head_hidden,
        head_layers=args.head_layers,
    ).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    best_val_acc = 0.0
    best_ckpt_path = output_dir / f"backbone_task{args.target_task}_seed{args.seed}.pt"

    for epoch in tqdm(range(1, args.epochs + 1), desc="Pre-training"):
        loss = train_epoch(model, tr_loader, optimiser, criterion, device)
        val_acc = evaluate(model, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "meta": {
                        "model_name":   args.model_name,
                        "head_hidden":  args.head_hidden,
                        "head_layers":  args.head_layers,
                        "feature_names": feature_names,
                        "target_task":  args.target_task,
                        "seed":         args.seed,
                        "epoch":        epoch,
                        "val_acc":      val_acc,
                    },
                },
                best_ckpt_path,
            )

        if epoch % 10 == 0:
            tqdm.write(f"  ep {epoch:3d}  loss={loss:.4f}  val_acc={val_acc:.3f}  best={best_val_acc:.3f}")

    print(f"\nPre-training complete.")
    print(f"Best val acc : {best_val_acc:.4f}")
    print(f"Checkpoint   : {best_ckpt_path}")

# Main guard
if __name__ == "__main__":
    main()
