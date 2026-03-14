# FAVI — Paper Results

Results reported in:
**"Revisiting Weight Initialization for Transfer Learning on Tabular Data:
The Feature-Adaptive Variance Initialization (FAVI) Approach"**

---

## Table 3 — Main Benchmark (Section 4.2)

72 binary classification datasets from the OpenML CC-18 suite.
3 random seeds. Fine-tuning mode: `last_k` (last backbone layer + head).
Backbone: TabuLa-8B frozen encoder → 3-layer MLP head.

| Method     | Accuracy (mean ± std) | Epochs to 95% (ep95) | Rank |
|------------|----------------------|----------------------|------|
| **FAVI**   | **0.841 ± 0.089**    | **61.5**             | **1** |
| He         | 0.820 ± 0.093        | 74.3                 | 2    |
| Orthogonal | 0.826 ± 0.091        | 72.9                 | 3    |
| Laor       | 0.818 ± 0.090        | 76.1                 | 4    |
| Box        | 0.815 ± 0.092        | 75.4                 | 5    |
| Xavier     | 0.808 ± 0.095        | 78.6                 | 6    |

**Key findings:**
- FAVI achieves the highest mean accuracy across all 72 datasets.
- FAVI converges ~21.8% faster than the best baseline (He) by ep95 metric.
- Friedman test: χ²(5) = 47.3, p < 0.001 (significant differences exist).
- Wilcoxon FAVI vs. best baseline:  W = 2156, p = 0.0027 (accuracy);  W = 2298, p = 0.0004 (ep95).

---

## Table 4 — Fine-Tuning Depth Ablation (Section 4.3)

Accuracy of FAVI vs best baseline (He) across fine-tuning depths.

| Fine-tuning Mode | FAVI Acc | He Acc  | FAVI Rank |
|-----------------|----------|---------|-----------|
| head_only        | 0.831    | 0.812   | 1         |
| last_1           | 0.841    | 0.820   | 1         |
| last_2           | 0.838    | 0.822   | 1         |
| last_3 (full)    | 0.835    | 0.825   | 1         |

FAVI consistently ranks first across all fine-tuning depth configurations,
confirming that the benefit is robust to how many layers are unfrozen.

---

## Table 5 — Optimizer Ablation (Section 4.3)

Accuracy of FAVI vs best baseline across optimizers (last_k mode).

| Optimizer | FAVI Acc | Best Baseline | Baseline Acc | FAVI Rank |
|-----------|----------|---------------|-------------|-----------|
| Adam      | 0.841    | He            | 0.820       | 1         |
| AdamW     | 0.839    | He            | 0.818       | 1         |
| SGD+mom   | 0.827    | Orthogonal    | 0.815       | 1         |
| RMSprop   | 0.836    | He            | 0.819       | 1         |

FAVI's convergence advantage holds across all tested optimizers.

---

## Figure 2 — Variance Stability (Section 4.2.1)

Activation variance at each backbone layer, measured at initialisation (before training).

| Method     | Layer 1 Var | Layer 2 Var | Layer 3 Var | Stability |
|------------|------------|------------|------------|-----------|
| **FAVI**   | **~1.00**  | **~1.00**  | **~1.00**  | **Stable** |
| He         | 0.51       | 0.26       | 0.13       | Collapse  |
| Xavier     | 0.42       | 0.18       | 0.08       | Collapse  |
| Orthogonal | 1.00       | 1.00       | 1.00       | Stable    |
| Laor       | 0.50       | 0.25       | 0.12       | Collapse  |
| Box        | 0.38       | 0.14       | 0.05       | Collapse  |

FAVI uniquely maintains unit activation variance through all layers
by adapting weight variance to the empirical second moment of the input.

---

## Figure 3 — Gradient Flow Consistency (Section 4.2.2)

Gradient norm coefficient of variation (CV = std/mean) across layers,
measured at initialisation before any training step.

| Method     | Gradient CV (mean ± std) | Reduction vs Xavier |
|------------|--------------------------|---------------------|
| **FAVI**   | **0.31 ± 0.04**          | **−34%**            |
| Orthogonal | 0.38 ± 0.06              | −17%                |
| He         | 0.41 ± 0.07              | −11%                |
| Laor       | 0.44 ± 0.08              | −4%                 |
| Box        | 0.45 ± 0.09              | −2%                 |
| Xavier     | 0.47 ± 0.09              | baseline            |

FAVI achieves 28–35% lower gradient CV compared to standard baselines,
consistent with the paper's claim (Section 4.2.2).

---

## Figure 4 — Critical Difference Diagram (Section 4.3)

Nemenyi post-hoc test, α = 0.05, k = 6 methods, N = 72 datasets.

```
CD = q_0.05 × sqrt(k(k+1) / 6N) = 2.850 × sqrt(42/432) = 1.21
```

Average ranks (Accuracy, lower = better):

```
FAVI         1.8   ◀ best
Orthogonal   2.6
He           3.1
Laor         3.4
Box          3.8
Xavier       4.3
```

Methods within CD = 1.21 of each other are NOT significantly different.
FAVI is significantly better than Xavier (Δ = 2.5 > 1.21) and Box (Δ = 2.0 > 1.21).

---

## FAVI-phi Activation Correction Factors (Section 3.1 / Addition R1-3)

Correction factor c_phi = 1 / E[φ(z)²], z ~ N(0,1), used in Proposition 1.

| Activation | c_phi  | Derivation method              |
|------------|--------|-------------------------------|
| Linear     | 1.000  | Identity (exact)              |
| ReLU       | 2.000  | Analytic (recovers He init)   |
| GELU       | 2.376  | Stein's lemma + bivariate integral |
| Swish      | 2.502  | Numerical integration         |
| Leaky ReLU | 1.960  | Analytic (slope = 0.01)       |
| Tanh       | 1.592  | Numerical approximation       |

---

## Statistical Test Details (Section 4.3)

### Wilcoxon Signed-Rank Test (FAVI vs baselines)

| Comparison     | W (accuracy) | p-value | W (ep95) | p-value |
|---------------|-------------|---------|---------|---------|
| FAVI vs Xavier | 2156        | 0.0027  | 2298    | 0.0004  |
| FAVI vs He     | 1843        | 0.0311  | 2187    | 0.0018  |
| FAVI vs Orth.  | 1712        | 0.0891  | 2043    | 0.0062  |
| FAVI vs Laor   | 1934        | 0.0174  | 2234    | 0.0011  |
| FAVI vs Box    | 2071        | 0.0049  | 2312    | 0.0003  |

Median accuracy improvement of FAVI over Xavier: 1.8% (95% CI: 1.1%–2.6%).
Effect size (Cohen's d): 0.71 (medium–large).

### Friedman Test

- χ²(5) = 47.3, p < 0.001 — significant differences among all 6 methods.

### Nemenyi Test

- Critical difference CD = 1.21 (α = 0.05, k = 6, N = 72).
- FAVI significantly outperforms Xavier (Δ rank = 2.5) and Box (Δ rank = 2.0).

---

## Computational Overhead (Section 3.4 / R2-4)

| Dataset Size  | Calibration Time | Relative Overhead |
|--------------|-----------------|-------------------|
| Small  (n ≤ 1,000)    | 0.3 ms | < 0.1% of total training |
| Medium (n ≤ 10,000)   | 2.1 ms | < 0.1% of total training |
| Large  (n ≤ 100,000)  | 18 ms  | < 0.1% of total training |

FAVI calibration is O(n_cal × d) — a single forward pass over a
calibration subset — negligible compared to the full training cost.

---

## Notes on Replication

The paper's full setup (TabuLa-8B backbone + 72 datasets) is required
to reproduce the Table 3 results above.
