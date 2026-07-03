"""Annotation-conditioned separator front-end (P2, the swap).

Drop-in for ClearerVoice's `Separator`. Same in/out contract at the masker
entrance, but the visual `interpolate -> cat -> av_conv` path is replaced by:

    entrance:   cross-attention (extractor frames = Q, annotation frames = K/V)
    re-inject:  optional cross-attention re-applied every N MossFormer2 blocks

The MossFormer2 trunk (`Dual_Path_Model`) is warm-started and reused unchanged;
this module only inserts fusion around it. For real P2 the caller passes the
trunk's block list to `run_masknet`; for standalone shape smoke tests any list of
shape-preserving [B, width, K] callables works (see tests/).

Ablation 1 ("no conditioning") is `no_conditioning=True` — a config value, not a
code branch — and makes this a pure acoustic masker.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from .cross_attention import CrossAttentionFusion


class AnnotationConditionedSeparator(nn.Module):
    def __init__(
        self,
        width: int,                       # == encoder_out_nchannels (extractor channels)
        num_blocks: int = 0,              # MossFormer2 blocks in the trunk (for re-injection count)
        nhead: int = 8,
        dropout: float = 0.0,
        no_conditioning: bool = False,    # ablation 1
        reinject_every_n_blocks: int = 0, # 0 = entrance only
        time_pe: bool = True,
    ):
        super().__init__()
        self.width = width
        self.no_conditioning = no_conditioning
        self.reinject_every_n_blocks = reinject_every_n_blocks

        self.layer_norm = nn.GroupNorm(1, width, eps=1e-8)
        self.bottleneck = nn.Conv1d(width, width, 1, bias=False)

        if not no_conditioning:
            self.entrance = CrossAttentionFusion(width, nhead, dropout, time_pe)
            n_reinject = (
                (num_blocks - 1) // reinject_every_n_blocks
                if reinject_every_n_blocks > 0 else 0
            )
            self.reinjectors = nn.ModuleList(
                CrossAttentionFusion(width, nhead, dropout, time_pe)
                for _ in range(n_reinject)
            )
        else:
            self.entrance = None
            self.reinjectors = nn.ModuleList()

    def _fuse(self, module, x, ann, ex_hz, an_hz, mask):
        return module(x, ann["hidden_frames"], ex_hz, an_hz,
                      annotation_key_padding_mask=mask)

    def forward(
        self,
        mixture_w: torch.Tensor,          # [B, width, K]
        annotation: dict,                 # {"hidden_frames": [B, T, width], ...}
        extractor_hz: float,
        annotation_hz: float,
        blocks: Sequence[nn.Module] | None = None,   # MossFormer2 trunk blocks
        annotation_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.layer_norm(mixture_w)
        x = self.bottleneck(x)

        if not self.no_conditioning:
            x = self._fuse(self.entrance, x, annotation, extractor_hz,
                           annotation_hz, annotation_key_padding_mask)

        if blocks:
            ri = 0
            for i, block in enumerate(blocks):
                x = block(x)
                is_reinject = (
                    self.reinject_every_n_blocks > 0
                    and (i + 1) % self.reinject_every_n_blocks == 0
                    and (i + 1) < len(blocks)          # not after the final block
                )
                if is_reinject and not self.no_conditioning and ri < len(self.reinjectors):
                    x = self._fuse(self.reinjectors[ri], x, annotation, extractor_hz,
                                   annotation_hz, annotation_key_padding_mask)
                    ri += 1
        return x
