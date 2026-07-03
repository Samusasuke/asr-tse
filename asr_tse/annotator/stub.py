"""Stub annotator (P1/P2 development before Qwen weights arrive).

Produces correctly-shaped, dummy annotations so the whole P2 fusion path can be
built and smoke-tested end-to-end. Shapes are driven entirely by config
placeholders (hidden_dim D, frame_rate, speaker_embedding_dim) — the exact three
values that change on weight-drop day. Swapping in the real Qwen wrapper must not
touch any downstream code.
"""
from __future__ import annotations

import torch

from .base import Annotator, AnnotationOutput


class StubAnnotator(Annotator):
    """Deterministic-per-seed random annotator with the real I/O contract."""

    def __init__(
        self,
        hidden_dim: int,
        frame_rate: float,
        num_layers: int,
        speaker_embedding_dim: int,
        vocab_size: int = 151936,   # Qwen3 vocab (placeholder; only affects token id range)
        seed: int = 0,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.frame_rate = frame_rate
        self.num_layers = num_layers
        self.speaker_embedding_dim = speaker_embedding_dim
        self.vocab_size = vocab_size
        self._seed = seed

    def annotate(
        self,
        mixture_wav: torch.Tensor,
        speaker_embedding: torch.Tensor,
        layer_ids: list[int] | None = None,
        sample_rate: int = 16000,
    ) -> AnnotationOutput:
        if speaker_embedding.shape[-1] != self.speaker_embedding_dim:
            raise ValueError(
                f"speaker_embedding dim {tuple(speaker_embedding.shape)} != "
                f"expected {self.speaker_embedding_dim}"
            )
        if layer_ids is None:
            layer_ids = list(range(self.num_layers))

        n_samples = mixture_wav.shape[-1]
        # T frames = duration (s) * frame_rate. No resampling: this IS the grid.
        T = max(1, int(round(n_samples / sample_rate * self.frame_rate)))
        L, D = len(layer_ids), self.hidden_dim

        # A stable-but-content-varying generator: depends on config seed + length,
        # so repeated calls on the same clip are reproducible (Math.random-free).
        g = torch.Generator().manual_seed(self._seed * 1_000_003 + n_samples)

        hiddens = torch.randn(L, T, D, generator=g)
        # crude token count ~ speech rate; keep small and correct-shaped
        S = max(1, T // 4)
        tokens = torch.randint(0, self.vocab_size, (S,), generator=g)
        token_logprobs = -torch.rand(S, generator=g) * 2.0  # in (-2, 0]

        return AnnotationOutput(
            hiddens=hiddens,
            layer_ids=list(layer_ids),
            tokens=tokens,
            token_logprobs=token_logprobs,
            frame_rate=self.frame_rate,
            token_frame_index=torch.sort(
                torch.randint(0, T, (S,), generator=g)
            ).values,
            meta={"annotator": "stub", "seed": self._seed},
        )
