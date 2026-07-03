"""Frozen annotation-service contract (P1).

The annotator wraps our fine-tuned TS-ASR Qwen. It is FROZEN everywhere: it is
never trained. This module defines the fixed I/O contract that the rest of the
codebase (fusion, cache, dataloader) is written against, so P1 and P2 can be
built and smoke-tested before the real Qwen weights arrive. The stub in
`stub.py` and the (future) real Qwen wrapper both satisfy `Annotator`.

Three values are UNKNOWN until the checkpoint drops and are therefore never
hardcoded — they live in config and flow through this contract as attributes:
    - hidden_dim (D):     Qwen hidden width
    - frame_rate (Hz):    audio-token frame rate (time alignment to the mixture)
    - speaker_embedding:  identity/dim of Qwen's PINNED input embedding extractor
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch


@dataclass
class AnnotationOutput:
    """Time-aligned annotations for a single mixture, from the frozen TS-ASR Qwen.

    Shapes are for ONE utterance (the dataloader/cache adds a batch dim). The
    annotation stream is aligned to the mixture at `frame_rate` Hz; alignment to
    the extractor's own frame rate is handled downstream *inside* cross-attention
    — hiddens are never resampled.
    """

    # (a) hidden states at audio-token positions, from a configurable layer set.
    hiddens: torch.Tensor          # [L, T, D]  L=len(layer_ids), T=frames, D=hidden_dim
    layer_ids: list[int]           # which Qwen layers `hiddens` came from, in order

    # (b) decoded target transcript + per-token confidence.
    tokens: torch.Tensor           # [S]  int64 decoded token ids
    token_logprobs: torch.Tensor   # [S]  float per-token logprob (P4 confidence filter)

    # time alignment
    frame_rate: float              # Hz, audio-token frame rate of `hiddens`

    # optional: token -> audio-frame index, if the annotator exposes alignment.
    token_frame_index: torch.Tensor | None = None  # [S] int64 in [0, T)

    # free-form provenance (model id, layer selection request, decoding params...)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        L, T, D = self.hiddens.shape
        assert len(self.layer_ids) == L, (
            f"layer_ids ({len(self.layer_ids)}) must match hiddens L-dim ({L})"
        )
        assert self.tokens.ndim == 1 and self.token_logprobs.shape == self.tokens.shape, (
            "tokens and token_logprobs must be 1-D and equal length"
        )

    @property
    def num_frames(self) -> int:
        return self.hiddens.shape[1]

    @property
    def hidden_dim(self) -> int:
        return self.hiddens.shape[2]


class Annotator(ABC):
    """A frozen annotation service. Never trained. Real impl wraps TS-ASR Qwen.

    Implementations expose `hidden_dim`, `frame_rate`, `num_layers`, and
    `speaker_embedding_dim` so downstream modules size themselves from config,
    not constants. `annotate` runs the LLM once; training must read from the
    cache instead (see `cache.py`) — the LLM is never called online in the loop.
    """

    #: dimensionality D of the hidden states (Qwen hidden width). Config value.
    hidden_dim: int
    #: audio-token frame rate in Hz. Config value.
    frame_rate: float
    #: number of transformer layers available to select from.
    num_layers: int
    #: dim of the speaker embedding this annotator was fine-tuned to ingest
    #: (Qwen's PINNED input extractor — a hard constraint, not our choice).
    speaker_embedding_dim: int

    @abstractmethod
    def annotate(
        self,
        mixture_wav: torch.Tensor,       # [T_samples] or [1, T_samples], 16 kHz mono
        speaker_embedding: torch.Tensor,  # [speaker_embedding_dim]
        layer_ids: list[int] | None = None,  # None -> all layers
    ) -> AnnotationOutput:
        """Annotate one mixture for one target speaker. FROZEN — no grad, no train."""
        raise NotImplementedError
