"""On-disk annotation cache (P1 deliverable).

Hard constraint: training must NOT call the LLM online. The annotator runs once,
offline, over the dataset; results land here; the dataloader reads from here.

Layout:  <cache_dir>/<key[:2]>/<key>.pt   (sharded by key prefix to avoid huge dirs)
Each file is a dict of tensors + metadata. Hiddens are stored fp16 to keep the
cache small (L x T x D per utterance is the bulk); everything else is exact.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .base import AnnotationOutput

_CACHE_VERSION = 1


def make_key(utterance_id: str, speaker_id: str, layer_ids: list[int]) -> str:
    """Stable content-addressed key. Same (utt, speaker, layers) -> same file."""
    raw = f"v{_CACHE_VERSION}|{utterance_id}|{speaker_id}|{','.join(map(str, layer_ids))}"
    return hashlib.sha1(raw.encode()).hexdigest()


class AnnotationCache:
    def __init__(self, cache_dir: str | Path, hidden_store_dtype: torch.dtype = torch.float16):
        self.cache_dir = Path(cache_dir)
        self.hidden_store_dtype = hidden_store_dtype

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.pt"

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    def write(self, key: str, ann: AnnotationOutput) -> Path:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _CACHE_VERSION,
            "hiddens": ann.hiddens.to(self.hidden_store_dtype).contiguous(),
            "layer_ids": torch.tensor(ann.layer_ids, dtype=torch.int64),
            "tokens": ann.tokens.to(torch.int64).contiguous(),
            "token_logprobs": ann.token_logprobs.to(torch.float32).contiguous(),
            "frame_rate": float(ann.frame_rate),
            "token_frame_index": (
                None if ann.token_frame_index is None
                else ann.token_frame_index.to(torch.int64).contiguous()
            ),
            "meta": ann.meta,
        }
        # atomic-ish write
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        return path

    def read(self, key: str, compute_dtype: torch.dtype = torch.float32) -> AnnotationOutput:
        payload = torch.load(self._path(key), map_location="cpu")
        return AnnotationOutput(
            hiddens=payload["hiddens"].to(compute_dtype),
            layer_ids=payload["layer_ids"].tolist(),
            tokens=payload["tokens"],
            token_logprobs=payload["token_logprobs"],
            frame_rate=payload["frame_rate"],
            token_frame_index=payload["token_frame_index"],
            meta=payload.get("meta", {}),
        )
