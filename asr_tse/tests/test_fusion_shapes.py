"""Smoke tests: the full P2 fusion path is shape-correct on dummy annotations.

No Qwen weights, no data, no GPU. Proves the visual-branch swap is sound before
weight-drop day: annotations at a DIFFERENT frame rate than the extractor fuse in
without resampling, cue-dropout runs, re-injection runs, and every ablation config
instantiates. Run: `pytest` (or `.venv/bin/python -m pytest`).
"""
import torch
import torch.nn as nn

from asr_tse.annotator import StubAnnotator, AnnotationCache, make_key
from asr_tse.fusion import AnnotationEncoder, AnnotationConditionedSeparator
from asr_tse.config import load_config

# --- dummy dims (deliberately NOT the config defaults, to catch hardcoding) ---
B, WIDTH, K = 2, 512, 187        # extractor: batch, channels, frames
L, D = 4, 256                    # annotation: layers, hidden dim
EXTRACTOR_HZ = 50.0              # audio-encoder frame rate (kernel 16, stride 8 @ 16k)
ANNOT_HZ = 25.0                  # Qwen audio-token rate — intentionally different


def _dummy_annotation_frames(T=93):
    """Encoder output: layer-mixed, projected hiddens as KV frames [B, T, WIDTH]."""
    enc = AnnotationEncoder(num_layers=L, hidden_dim=D, fusion_width=WIDTH,
                            layer_mix_mode="learned", hiddens_dropout_p=0.0)
    hiddens = torch.randn(B, L, T, D)
    return enc, enc(hiddens)


def test_stub_annotator_contract():
    ann = StubAnnotator(hidden_dim=D, frame_rate=ANNOT_HZ, num_layers=L,
                        speaker_embedding_dim=192)
    wav = torch.randn(16000 * 3)                 # 3 s @ 16 kHz
    out = ann.annotate(wav, torch.randn(192))
    assert out.hiddens.shape == (L, int(round(3 * ANNOT_HZ)), D)
    assert out.tokens.shape == out.token_logprobs.shape
    assert out.hidden_dim == D and out.frame_rate == ANNOT_HZ


def test_cache_roundtrip(tmp_path):
    ann = StubAnnotator(hidden_dim=D, frame_rate=ANNOT_HZ, num_layers=L,
                        speaker_embedding_dim=192)
    out = ann.annotate(torch.randn(16000), torch.randn(192))
    cache = AnnotationCache(tmp_path)
    key = make_key("utt0", "spkA", out.layer_ids)
    cache.write(key, out)
    assert cache.has(key)
    back = cache.read(key)
    assert back.hiddens.shape == out.hiddens.shape
    assert torch.equal(back.tokens, out.tokens)
    # fp16 store -> allow tolerance
    assert torch.allclose(back.hiddens, out.hiddens, atol=1e-2)


def test_entrance_fusion_preserves_extractor_shape():
    enc, ann_frames = _dummy_annotation_frames(T=93)
    sep = AnnotationConditionedSeparator(width=WIDTH, nhead=8)
    x = torch.randn(B, WIDTH, K)
    y = sep(x, ann_frames, EXTRACTOR_HZ, ANNOT_HZ)   # differing frame rates
    assert y.shape == (B, WIDTH, K)                   # extractor stream unchanged in shape


def test_reinjection_runs():
    enc, ann_frames = _dummy_annotation_frames(T=93)
    num_blocks = 6
    sep = AnnotationConditionedSeparator(
        width=WIDTH, num_blocks=num_blocks, reinject_every_n_blocks=2)
    # shape-preserving stand-in blocks for the real MossFormer2 trunk
    blocks = [nn.Conv1d(WIDTH, WIDTH, 1) for _ in range(num_blocks)]
    x = torch.randn(B, WIDTH, K)
    y = sep(x, ann_frames, EXTRACTOR_HZ, ANNOT_HZ, blocks=blocks)
    assert y.shape == (B, WIDTH, K)
    assert len(sep.reinjectors) == (num_blocks - 1) // 2


def test_no_conditioning_ablation_ignores_cue():
    enc, ann_frames = _dummy_annotation_frames(T=93)
    sep = AnnotationConditionedSeparator(width=WIDTH, no_conditioning=True)
    assert sep.entrance is None and len(sep.reinjectors) == 0
    x = torch.randn(B, WIDTH, K)
    y = sep(x, ann_frames, EXTRACTOR_HZ, ANNOT_HZ)
    assert y.shape == (B, WIDTH, K)


def test_cue_dropout_zeros_some_samples():
    enc = AnnotationEncoder(num_layers=L, hidden_dim=D, fusion_width=WIDTH,
                            hiddens_dropout_p=1.0)   # force-drop all
    enc.train()
    frames = enc(torch.randn(B, L, 40, D))["hidden_frames"]
    assert torch.count_nonzero(frames) == 0          # fully dropped -> acoustic fallback


def test_transcript_token_pathway():
    enc = AnnotationEncoder(num_layers=L, hidden_dim=D, fusion_width=WIDTH,
                            use_transcript_tokens=True, vocab_size=1000,
                            tokens_dropout_p=0.0)
    out = enc(torch.randn(B, L, 40, D), tokens=torch.randint(0, 1000, (B, 12)))
    assert out["token_frames"].shape == (B, 12, WIDTH)


def test_all_ablation_configs_load():
    import pathlib
    d = pathlib.Path(__file__).parent.parent / "config" / "ablations"
    for f in sorted(d.glob("*.yaml")):
        cfg = load_config(f)
        # every ablation inherits the three weight-drop placeholders
        assert cfg.network_annotation.hidden_dim == 2048
        assert cfg.network_annotation.frame_rate == 25
        assert cfg.network_annotation.speaker_embedding.dim == 192
        assert cfg.network_audio.encoder_out_nchannels == 512
