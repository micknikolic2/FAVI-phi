"""
05_gradient_flow.py 
=========================================================================
Measures gradient norm statistics after a single backward pass,
immediately after initialisation (before any training updates).

Experimental design:
  - Single dataset (configurable; default: nomao, task_id=9977)
  - 6 initialisation methods
  - 10 seeds → mean ± std CV
  - Gradient CV = std(per-layer grad norms) / mean(per-layer grad norms)

Usage:
    python 05_gradient_flow.py --task_id 9977 --data_dir data/cc18 \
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

from favi import apply_init, favi_calibrate, measure_gradient_flow, METHODS
from tabula_model import TabuLaModel, TABULA_MODEL_NAME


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
    parser.add_argument("--task_id",    default=9977, type=int)
    parser.add_argument("--data_dir",   default="data/cc18", type=str)
    parser.add_argument("--output_dir", default="results/figures", type=str)
    parser.add_argument("--n_seeds",     default=10, type=int)
    parser.add_argument("--model_name",  default=TABULA_MODEL_NAME, type=str)
    parser.add_argument("--head_hidden", default=256, type=int)
    parser.add_argument("--head_layers", default=2,   type=int)
    parser.add_argument("--batch_size",  default=8,   type=int)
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

    criterion = nn.BCEWithLogitsLoss()

    cv_results: dict[str, list[float]] = {m: [] for m in METHODS}
    per_layer_results: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}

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

            stats = measure_gradient_flow(
                model, X, y, device, criterion, batch_size=args.batch_size
            )
            cv_results[method].append(stats["cv"])
            per_layer_results[method].append(np.array(stats["per_layer"]))

    print(f"\n{'Method':<12}  {'Mean CV':>8}  {'Std CV':>8}")
    print("-" * 32)
    for method in METHODS:
        cvs = cv_results[method]
        print(f"{method:<12}  {np.mean(cvs):8.4f}  {np.std(cvs):8.4f}")

    # FAVI vs best baseline CV reduction
    favi_cv = np.mean(cv_results["FAVI"])
    baseline_cvs = {m: np.mean(cv_results[m]) for m in METHODS if m != "FAVI"}
    best_baseline = min(baseline_cvs, key=baseline_cvs.get)
    best_cv = baseline_cvs[best_baseline]
    reduction = (best_cv - favi_cv) / best_cv * 100
    print(f"\nFAVI CV reduction vs {best_baseline}: {reduction:.1f}%")
    print(f"(Paper claims: 28–35% lower gradient variance dispersion)")

    fig, ax = plt.subplots(figsize=(7, 4))
    means = [np.mean(cv_results[m]) for m in METHODS]
    stds  = [np.std(cv_results[m])  for m in METHODS]
    colors = [METHOD_COLORS[m] for m in METHODS]
    bars = ax.bar(METHODS, means, yerr=stds, color=colors, alpha=0.85,
                  capsize=4, error_kw={"linewidth": 1.2})
    ax.set_ylabel("Gradient CV (std/mean)")
    ax.set_title(f"Gradient Flow Consistency — {meta['name']}")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    out_a = output_dir / f"fig3a_gradient_cv_{meta['name']}.png"
    fig.savefig(out_a, dpi=220)
    plt.close(fig)
    print(f"Figure A → {out_a}")

    n_layers_actual = len(per_layer_results[METHODS[0]][0])
    x = np.arange(n_layers_actual)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in METHODS:
        arr = np.array(per_layer_results[method])   # (n_seeds, n_layers)
        mean = arr.mean(axis=0)
        std  = arr.std(axis=0)
        lw = 2.5 if method == "FAVI" else 1.5
        ax.plot(x, mean, marker="o", color=METHOD_COLORS[method],
                linewidth=lw, label=method)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15,
                        color=METHOD_COLORS[method])

    ax.set_xticks(x)
    ax.set_xticklabels([f"Layer {i+1}" for i in x])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Gradient Norm")
    ax.set_title(f"Per-layer Gradient Norms — {meta['name']}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_b = output_dir / f"fig3b_gradient_norms_{meta['name']}.png"
    fig.savefig(out_b, dpi=220)
    plt.close(fig)
    print(f"Figure B → {out_b}")

    records = []
    for method in METHODS:
        for seed_idx, (cv, pl) in enumerate(
            zip(cv_results[method], per_layer_results[method])
        ):
            for layer_idx, gn in enumerate(pl):
                records.append({
                    "method": method, "seed": seed_idx,
                    "layer": layer_idx + 1, "grad_norm": gn, "cv": cv,
                })
    pd.DataFrame(records).to_csv(
        output_dir / f"gradient_flow_{meta['name']}.csv", index=False
    )

# Main guard
if __name__ == "__main__":
    main()
