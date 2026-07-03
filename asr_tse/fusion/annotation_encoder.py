"""Annotation encoder: cached hiddens/tokens -> fusion-width KV frames (P2, steps a+b).

Two conditioning pathways, per the dual-conditioning spec:
  - hiddens  (PRIMARY):   layer-mix over L layers -> linear projection to fusion width
  - tokens   (SECONDARY): transcript token embedding -> projection (top-down /
                          human-supplied transcript at inference)

Independent cue-dropout on each pathway (10-20% by default) so the masker learns
acoustic fallback and either pathway can be absent. "zeros" degradation is applied
here; "wrong_utterance" degradation is supplied by the dataloader (it swaps in
another sample's cached annotation) and needs no special handling here.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layer_mix import LearnedLayerMix


class AnnotationEncoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        fusion_width: int,
        layer_mix_mode: str = "learned",
        use_transcript_tokens: bool = False,
        vocab_size: int = 151936,
        hiddens_dropout_p: float = 0.15,
        tokens_dropout_p: float = 0.15,
    ):
        super().__init__()
        self.use_transcript_tokens = use_transcript_tokens
        self.hiddens_dropout_p = hiddens_dropout_p
        self.tokens_dropout_p = tokens_dropout_p

        # PRIMARY: hiddens pathway
        self.layer_mix = LearnedLayerMix(num_layers, mode=layer_mix_mode)
        self.hidden_proj = nn.Linear(hidden_dim, fusion_width)

        # SECONDARY: transcript-token pathway
        if use_transcript_tokens:
            self.token_embed = nn.Embedding(vocab_size, fusion_width)
            self.token_proj = nn.Linear(fusion_width, fusion_width)

    def _pathway_dropout(self, frames: torch.Tensor, p: float,
                         generator: torch.Generator | None) -> torch.Tensor:
        """Per-sample cue-dropout: zero a fraction of the batch's cue frames."""
        if not self.training or p <= 0:
            return frames
        B = frames.shape[0]
        keep = (torch.rand(B, generator=generator, device=frames.device) >= p)
        return frames * keep.view(B, *([1] * (frames.ndim - 1))).to(frames.dtype)

    def forward(
        self,
        hiddens: torch.Tensor,                    # [B, L, T, D]
        tokens: torch.Tensor | None = None,       # [B, S] int64 (if token pathway on)
        generator: torch.Generator | None = None,
    ) -> dict:
        mixed = self.layer_mix(hiddens)           # [B, T, D]
        hidden_frames = self.hidden_proj(mixed)   # [B, T, W]
        hidden_frames = self._pathway_dropout(hidden_frames, self.hiddens_dropout_p, generator)

        out = {"hidden_frames": hidden_frames}

        if self.use_transcript_tokens:
            if tokens is None:
                raise ValueError("use_transcript_tokens=True but tokens=None")
            tok = self.token_proj(self.token_embed(tokens))   # [B, S, W]
            tok = self._pathway_dropout(tok, self.tokens_dropout_p, generator)
            out["token_frames"] = tok

        return out
