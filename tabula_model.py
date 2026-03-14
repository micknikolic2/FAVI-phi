"""
tabula_model.py — TabuLa-8B model wrapper shared across all experiment scripts
"""

from __future__ import annotations
import torch
import torch.nn as nn

TABULA_MODEL_NAME = "mlfoundations/tabula-8b"
TABULA_HIDDEN_DIM = 4096   # LLaMA-3-8B hidden size


class TabuLaBackbone(nn.Module):
    """
    Wraps the TabuLa-8B transformer as a frozen feature extractor.

    Accepts float tensors (batch, n_features), serialises each row to a
    comma-separated text string, tokenises with the model's tokenizer, runs
    a forward pass through the transformer, and returns the last-token hidden
    state as a float32 tensor of shape (batch, TABULA_HIDDEN_DIM).

    This is the frozen-to-trainable interface at which FAVI is calibrated
    (paper Section 3, R2 Addition 2).
    """

    def __init__(
        self,
        feature_names: list[str],
        model_name: str = TABULA_MODEL_NAME,
        max_length: int = 512,
    ):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer  = AutoTokenizer.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.bfloat16
        )
        self.feature_names = feature_names
        self.max_length    = max_length
        self.hidden_dim    = self.transformer.config.hidden_size

    def _serialize(self, x: torch.Tensor) -> list[str]:
        rows = x.cpu().float().numpy()
        return [
            ", ".join(f"{name}: {val:.4f}"
                      for name, val in zip(self.feature_names, row))
            for row in rows
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        texts = self._serialize(x)
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(x.device)
        out    = self.transformer(**enc)
        hidden = out.last_hidden_state                          # (batch, seq, dim)
        lens   = enc["attention_mask"].sum(dim=1) - 1
        pooled = hidden[torch.arange(len(hidden), device=hidden.device), lens]
        return pooled.float()                                   # (batch, hidden_dim)


class TabuLaModel(nn.Module):
    """
    TabuLa-8B backbone + MLP head for binary classification.

    backbone : TabuLaBackbone — frozen TabuLa-8B transformer
               output shape : (batch, 4096)
    head     : MLP [4096 → head_hidden → head_hidden → 1]
               re-initialised per FAVI / baseline method
    """

    def __init__(
        self,
        feature_names: list[str],
        model_name: str  = TABULA_MODEL_NAME,
        head_hidden: int = 256,
        head_layers: int = 2,
        max_length: int  = 512,
    ):
        super().__init__()
        self.backbone = TabuLaBackbone(feature_names, model_name, max_length)
        in_dim = self.backbone.hidden_dim
        layers: list[nn.Module] = []
        for _ in range(head_layers):
            layers += [nn.Linear(in_dim, head_hidden), nn.ReLU()]
            in_dim  = head_hidden
        layers.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def apply_finetune_mode(
    model: TabuLaModel,
    mode: str,
    last_k: int = 1,
) -> None:
    """
    Freeze/unfreeze parameters according to fine-tuning mode.

    Modes:
      head_only : only model.head is trainable
      last_k    : last k transformer decoder layers + head are trainable
      last_1    : last 1 transformer decoder layer  + head (paper default)
      last_2    : last 2 transformer decoder layers + head
      last_3    : last 3 transformer decoder layers + head
      full      : all parameters trainable
    """
    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    if mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        return

    # Always unfreeze head
    for p in model.head.parameters():
        p.requires_grad = True

    if mode == "head_only":
        return

    # Resolve k
    if mode == "last_k":
        k = last_k
    else:
        k = int(mode.replace("last_", ""))

    # Access transformer decoder layers (LLaMA-3 architecture)
    transformer = model.backbone.transformer
    if hasattr(transformer, "model") and hasattr(transformer.model, "layers"):
        decoder_layers = transformer.model.layers
    elif hasattr(transformer, "layers"):
        decoder_layers = transformer.layers
    else:
        raise AttributeError(
            "Cannot locate transformer decoder layers for last_k unfreezing. "
            "Expected transformer.model.layers or transformer.layers."
        )

    for layer in decoder_layers[-k:]:
        for p in layer.parameters():
            p.requires_grad = True
