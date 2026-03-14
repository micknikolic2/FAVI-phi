"""
favi.py — Feature-Adaptive Variance Initialisation (FAVI) Core Module
=======================================================================
Implements FAVI and all five baseline initialisation methods used in the paper.
Also provides FAVI-phi (activation-corrected variant) with correction factors
for ReLU, GELU, and Swish as derived in the theoretical additions (R1-3).

Usage:
    from favi import apply_init, favi_calibrate, METHODS
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
from typing import Literal

# Activation correction factors c_phi = 1 / E[phi(z)^2],  z ~ N(0,1)
# Derivation: R1 Addition 3 (FAVI-phi)
ACTIVATION_CORRECTIONS: dict[str, float] = {
    "linear":       1.000,   # identity
    "relu":         2.000,   # He initialization recovers exactly
    "gelu":         2.376,   # Stein's lemma + bivariate Gaussian integral
    "swish":        2.502,   # numerical integration
    "leaky_relu":   1.960,   # approximate for slope=0.01
    "tanh":         1.592,   # approximate
}

METHODS = ["Xavier", "He", "Orthogonal", "Laor", "Box", "FAVI"]


# Calibration
def favi_calibrate(
    model: nn.Module,
    X_calib: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Compute per-dimension empirical second moment of the frozen backbone's
    output representations h_{L-k} on a calibration subset X_calib.

    This is the correct calibration point for partial fine-tuning:
    FAVI is applied at the frozen-to-trainable interface, not on raw features.
    (See paper Section 3 and R2 Addition 2 / R3-1.)

    Returns
    -------
    v : np.ndarray, shape (hidden_dim,)
        Per-dimension second moment E[h_j^2] computed over the calibration set.
    """
    model.eval()
    representations = []

    with torch.no_grad():
        n = len(X_calib)
        for start in range(0, n, batch_size):
            xb = torch.tensor(X_calib[start:start + batch_size],
                              dtype=torch.float32).to(device)
            h = model.backbone(xb)           # frozen backbone output
            representations.append(h.cpu().numpy())

    H = np.vstack(representations)           # (n_calib, hidden_dim)
    v = np.mean(H ** 2, axis=0)             # per-dimension second moment
    return np.clip(v, 1e-8, None)


# Initialisation
def _init_linear(
    m: nn.Linear,
    method: str,
    v: np.ndarray | None = None,
    activation: str = "relu",
) -> None:
    """Apply initialisation to a single nn.Linear layer in-place."""
    n_in = m.weight.shape[1]

    with torch.no_grad():
        if method == "Xavier":
            nn.init.xavier_uniform_(m.weight)

        elif method == "He":
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")

        elif method == "Orthogonal":
            nn.init.orthogonal_(m.weight, gain=1.0)

        elif method == "Laor":
            # Laor: Normal(0, 1/sqrt(n_in)) reduces gradient variance CV
            nn.init.normal_(m.weight, mean=0.0, std=1.0 / math.sqrt(n_in))

        elif method == "Box":
            # Box: Uniform[-a, a] with a = sqrt(6/n_in)
            a = math.sqrt(6.0 / n_in)
            nn.init.uniform_(m.weight, -a, a)

        elif method == "FAVI":
            if v is None:
                raise ValueError("FAVI requires calibration statistics v.")
            # Proposition 1: sigma_j^2 = c_phi / (n_in * v_j)
            c_phi  = ACTIVATION_CORRECTIONS.get(activation, 1.0)
            sigmas = np.sqrt(c_phi / (n_in * v[:n_in]))
            m.weight.copy_(
                torch.tensor(
                    np.random.normal(0, sigmas, m.weight.shape).astype(np.float32)
                )
            )

        if m.bias is not None:
            nn.init.zeros_(m.bias)


def apply_init(
    model: nn.Module,
    method: str,
    v: np.ndarray | None = None,
    activation: str = "relu",
    trainable_only: bool = True,
) -> None:
    """
    Apply initialisation method to all (or only trainable) Linear layers.

    Parameters
    ----------
    model       : the MLP model
    method      : one of METHODS
    v           : calibration second moments from favi_calibrate() — required for FAVI
    activation  : activation function name for FAVI-phi correction factor
    trainable_only : if True, only re-initialise layers with requires_grad=True
                     (correct for partial fine-tuning — keeps frozen backbone weights)
    """
    first_favi = True

    for m in model.modules():
        if not isinstance(m, nn.Linear):
            continue
        if trainable_only and not any(p.requires_grad for p in m.parameters()):
            continue

        if method == "FAVI" and first_favi:
            # First trainable linear uses FAVI with calibrated v
            _init_linear(m, "FAVI", v=v, activation=activation)
            first_favi = False
        elif method == "FAVI":
            # Subsequent trainable linears fall back to Xavier
            _init_linear(m, "Xavier")
        else:
            _init_linear(m, method)


# Variance stability measurement 
def measure_variance_stability(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> list[float]:
    """
    Measure activation variance at each layer during a forward pass.
    Returns a list of per-layer output variances (ratio to input variance).

    Used for Figure 2 and Section 4.2.1 (Variance Stability).
    """
    model.eval()
    variances = []

    hooks = []
    layer_outputs = []

    def make_hook(idx):
        def hook(module, inp, out):
            layer_outputs.append(out.detach().cpu())
        return hook

    for i, layer in enumerate(model.backbone):
        if isinstance(layer, nn.Linear):
            hooks.append(layer.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        xb = torch.tensor(X[:batch_size], dtype=torch.float32).to(device)
        _ = model(xb)

    for h in hooks:
        h.remove()

    for out in layer_outputs:
        variances.append(float(out.var().item()))

    return variances


# Gradient flow measurement 
def measure_gradient_flow(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    criterion: nn.Module,
    batch_size: int = 256,
) -> dict[str, float]:
    """
    Run one backward pass and return per-layer gradient norm statistics.
    Returns dict with keys 'mean', 'std', 'cv' (coefficient of variation).
    """
    model.train()
    model.zero_grad()

    xb = torch.tensor(X[:batch_size], dtype=torch.float32).to(device)
    yb = torch.tensor(y[:batch_size], dtype=torch.float32).to(device)

    logits = model(xb).squeeze()
    loss   = criterion(logits, yb)
    loss.backward()

    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None and "weight" in name:
            grad_norms.append(param.grad.norm().item())

    grad_norms = np.array(grad_norms)
    mean_ = float(np.mean(grad_norms))
    std_  = float(np.std(grad_norms))
    cv    = std_ / (mean_ + 1e-10)

    model.zero_grad()
    return {"mean": mean_, "std": std_, "cv": cv, "per_layer": grad_norms.tolist()}
