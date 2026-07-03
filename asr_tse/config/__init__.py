"""Config loader with `_base` inheritance, so every ablation is a thin override.

    cfg = load_config("asr_tse/config/ablations/a3_learned_layer_mix.yaml")

Each ablation file names its parent via `_base:` and overrides only what differs.
Dicts merge recursively; scalars/lists replace. Returned as an attribute-style
namespace matching ClearerVoice's `args.network_audio.encoder_out_nchannels` access.
"""
from __future__ import annotations

from pathlib import Path

import yaml


class Namespace(dict):
    """dict with attribute access, recursively, for ClearerVoice-style `args.x.y`."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Namespace(v) if isinstance(v, dict) else v

    def __setattr__(self, k, v):
        self[k] = v


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> Namespace:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base_name = raw.pop("_base", None)
    if base_name:
        base = load_config(path.parent / base_name)
        raw = _deep_merge(base, raw)
    return Namespace(raw)
