"""Cross-attention fusion of annotation frames into the extractor stream (P2, step c).

Replaces ClearerVoice's `F.interpolate(visual, K) -> cat -> av_conv` upsample/concat
path. Extractor frames are QUERIES, annotation frames are KEYS/VALUES. The two
streams live at DIFFERENT frame rates (audio-encoder rate vs. Qwen audio-token
rate); alignment happens *inside* attention via time-aware positional encodings
keyed on absolute time in seconds — the annotation hiddens are never resampled.

Extractor-stream convention follows ClearerVoice: [B, C, K] (channels, frames).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _sinusoidal_time_pe(times_s: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal positional encoding on absolute time (seconds).

    times_s: [B, N] float seconds -> [B, N, dim]. Because both streams are encoded
    from the SAME physical clock, queries and keys land in a shared positional
    frame regardless of their (differing) frame rates.
    """
    device = times_s.device
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half - 1))
    )
    ang = times_s.unsqueeze(-1).float() * freqs  # [B, N, half]
    pe = torch.zeros(*times_s.shape, dim, device=device, dtype=torch.float32)
    pe[..., 0::2] = torch.sin(ang)[..., : pe[..., 0::2].shape[-1]]
    pe[..., 1::2] = torch.cos(ang)[..., : pe[..., 1::2].shape[-1]]
    return pe


class CrossAttentionFusion(nn.Module):
    def __init__(self, width: int, nhead: int = 8, dropout: float = 0.0,
                 time_pe: bool = True):
        super().__init__()
        self.width = width
        self.time_pe = time_pe
        self.attn = nn.MultiheadAttention(
            width, nhead, dropout=dropout, batch_first=True
        )
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.norm_out = nn.LayerNorm(width)

    def forward(
        self,
        extractor: torch.Tensor,      # [B, C=width, K] extractor frames (queries)
        annotation: torch.Tensor,     # [B, T, width]    annotation frames (keys/values)
        extractor_hz: float,
        annotation_hz: float,
        annotation_key_padding_mask: torch.Tensor | None = None,  # [B, T] True=pad
    ) -> torch.Tensor:
        """Returns fused extractor stream, same shape [B, width, K], residual-added."""
        B, C, K = extractor.shape
        assert C == self.width, f"extractor width {C} != {self.width}"

        q = extractor.transpose(1, 2)  # [B, K, width]
        q_in = self.norm_q(q)
        kv_in = self.norm_kv(annotation)

        if self.time_pe:
            # absolute time of each frame's center, in seconds, from its own rate
            t_q = (torch.arange(K, device=q.device) + 0.5) / extractor_hz
            t_kv = (torch.arange(annotation.shape[1], device=q.device) + 0.5) / annotation_hz
            q_in = q_in + _sinusoidal_time_pe(t_q.expand(B, -1), self.width).to(q_in.dtype)
            kv_in = kv_in + _sinusoidal_time_pe(t_kv.expand(B, -1), self.width).to(kv_in.dtype)

        attn_out, _ = self.attn(
            q_in, kv_in, kv_in,
            key_padding_mask=annotation_key_padding_mask,
            need_weights=False,
        )
        fused = self.norm_out(q + attn_out)   # residual into the extractor stream
        return fused.transpose(1, 2)          # back to [B, width, K]
