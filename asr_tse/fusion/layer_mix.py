"""Learned softmax-weighted mix over cached annotation layers (P2, step a).

Input hiddens are [B, L, T, D] (L selected Qwen layers). This collapses the L
axis to a single [B, T, D] stream. Three modes, selected by config so each
ablation is a config, not a branch:

    - "learned":   softmax over L learnable scalars (ablation 3, the primary path)
    - "last_only": use only the last selected layer (ablation 2)
    - "fixed":     fixed uniform (or provided) weights, not trained

The Qwen stack is frozen; only these L mixing scalars train here.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedLayerMix(nn.Module):
    def __init__(self, num_layers: int, mode: str = "learned",
                 fixed_weights: list[float] | None = None):
        super().__init__()
        self.num_layers = num_layers
        self.mode = mode

        if mode == "learned":
            # softmax-normalised at forward; init uniform
            self.logits = nn.Parameter(torch.zeros(num_layers))
        elif mode == "fixed":
            w = torch.full((num_layers,), 1.0 / num_layers) if fixed_weights is None \
                else torch.tensor(fixed_weights, dtype=torch.float32)
            self.register_buffer("weights", w / w.sum())
        elif mode == "last_only":
            pass
        else:
            raise ValueError(f"unknown layer_mix mode: {mode!r}")

    def weights_(self, device, dtype) -> torch.Tensor:
        if self.mode == "learned":
            return F.softmax(self.logits, dim=0).to(device=device, dtype=dtype)
        if self.mode == "fixed":
            return self.weights.to(device=device, dtype=dtype)
        # last_only
        w = torch.zeros(self.num_layers, device=device, dtype=dtype)
        w[-1] = 1.0
        return w

    def forward(self, hiddens: torch.Tensor) -> torch.Tensor:
        """[B, L, T, D] -> [B, T, D]."""
        B, L, T, D = hiddens.shape
        if L != self.num_layers:
            raise ValueError(f"got {L} layers, configured for {self.num_layers}")
        w = self.weights_(hiddens.device, hiddens.dtype)  # [L]
        return torch.einsum("bltd,l->btd", hiddens, w)
