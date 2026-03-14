"""
04_variance_stability.py — Activation variance across layers
========================================================================
Measures per-layer activation variance immediately after initialisation,
before any training, to demonstrate that FAVI maintains unit-variance
signal propagation while baselines exhibit explosion or collapse.

Experimental design:
  - Single dataset (configurable; default: nomao, task_id=9977)
  - 6 initialisation methods
  - 5 seeds → mean ± std band
  - 3-layer MLP backbone; variance measured at output of each Linear layer

Usage:
    python 04_variance_stability.py --task_id 9977 --data_dir data/cc18 \
        --output_dir results/figures/
"""

from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from favi import apply_init, favi_calibrate, METHODS
from tabula_model import TabuLaModel, TABULA_MODEL_NAME


# Variance measurement (hook-based)
def measure_layer_variances(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
) -> list[float]:
    """
    Record variance at the output of each Linear layer in model.backbone.
    Returns list of length = number of Linear layers in backbone.
    """
    model.eval()
    layer_outputs: list[torch.Tensor] = []
    hooks = []

    def make_hook():
        def hook(module, inp, out):
            layer_outputs.append(out.detach().cpu())
        return hook

    for layer in model.head:
        if isinstance(layer, nn.Linear):
            hooks.append(layer.register_forward_hook(make_hook()))

    with torch.no_grad():
        xb = torch.tensor(X[:batch_size], dtype=torch.float32).to(device)
        model(xb)

    for h in hooks:
        h.remove()

    return [float(out.var().item()) for out in layer_outputs]


# Main
METHOD_COLORS = {
    "Xavier":     "#1f77b4",
    "He":         "#ff7f0e",
    "Orthogonal": "#2ca02c",
    "Laor":       "#d62728",
    "Box":        "#9467bd",
    "FAVI":       "#e377c2",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id",    default=9977, type=int,
                        help="Target dataset task ID (default: nomao)")
    parser.add_argument("--data_dir",   default="data/cc18", type=str)
    parser.add_argument("--output_dir", default="results/figures", type=str)
    parser.add_argument("--n_seeds",    default=5, type=int)
    parser.add_argument("--model_name", default=TABULA_MODEL_NAME, type=str)
    parser.add_argument("--head_hidden", default=256, type=int)
    parser.add_argument("--head_layers", default=2,   type=int)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    index_path = Path(args.data_dir) / "index.json"
    with open(index_path) as f:
        index = json.load(f)
    meta = next((m for m in index if m["task_id"] == args.task_id), None)
    if meta is None:
        raise ValueError(f"Task {args.task_id} not found in index.")

    df = pd.read_parquet(meta["path"])
    y = df["__target__"].values.astype(np.float32)
    X_df = df.drop(columns=["__target__"])
    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)
    X = StandardScaler().fit_transform(X).astype(np.float32)

    print(f"Dataset  : {meta['name']} (task {args.task_id})")
    print(f"Shape    : {X.shape}")
    print(f"Device   : {device}\n")

    results: dict[str, list[list[float]]] = {m: [] for m in METHODS}

    for seed in range(args.n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        for method in METHODS:
            model = TabuLaModel(
                feature_names=feature_names,
                model_name=args.model_name,
                head_hidden=args.head_hidden,
                head_layers=args.head_layers,
            ).to(device)

            v = None
            if method == "FAVI":
                v = favi_calibrate(model, X, device)

            apply_init(model, method=method, v=v, activation="relu", trainable_only=False)
            variances = measure_layer_variances(model, X, device)
            results[method].append(variances)

    n_layers = len(next(iter(results.values()))[0])
    layer_labels = [f"Layer {i+1}" for i in range(n_layers)]
    x = np.arange(n_layers)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, label="Unit variance")

    for method in METHODS:
        arr = np.array(results[method])          # (n_seeds, n_layers)
        mean = arr.mean(axis=0)
        std  = arr.std(axis=0)
        color = METHOD_COLORS[method]
        lw = 2.5 if method == "FAVI" else 1.5
        ax.plot(x, mean, marker="o", color=color, linewidth=lw, label=method)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(layer_labels)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Activation Variance")
    ax.set_title(f"Variance Stability — {meta['name']}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = output_dir / f"fig2_variance_stability_{meta['name']}.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Figure saved → {out_path}")

    records = []
    for method in METHODS:
        arr = np.array(results[method])
        for seed_idx, row in enumerate(arr):
            for layer_idx, var in enumerate(row):
                records.append({"method": method, "seed": seed_idx,
                                 "layer": layer_idx + 1, "variance": var})
    pd.DataFrame(records).to_csv(
        output_dir / f"variance_stability_{meta['name']}.csv", index=False
    )

# Main guard
if __name__ == "__main__":
    main()
