# Design — ASR-annotation-conditioned TSE

Fork of ClearerVoice-Studio's AV-TSE (`av_mossformer2`) that swaps the lip-video
conditioning branch for time-aligned annotations from a frozen TS-ASR Qwen.

## The swap, precisely

ClearerVoice conditions the MossFormer2 masker on lip video. The relevant seams in
the upstream repo (`ClearerVoice-Studio/train/target_speaker_extraction/`, an ignored
external reference we adapt from):

| Upstream location | What it does | Our replacement |
|---|---|---|
| `networks.py` `network_wrapper.forward` → `ref = self.ref_encoder(ref)` | ResNet visual encoder → `[B, emb, T_v]` | `AnnotationEncoder`: layer-mix over cached Qwen hiddens → linear projection → `[B, T, W]` |
| `models/av_mossformer2/av_mossformer2.py` `Separator.forward`: `F.interpolate(visual, K)` → `cat` → `av_conv` | upsample + concat visual onto audio | `AnnotationConditionedSeparator`: cross-attention (extractor=Q, annotation=K/V) at entrance + optional re-injection |
| `dataloader/dataset_lip.py` returns `(a_mix, a_tgt, ref_tgt=video)` | loads lip `.mp4` | (P2-real) load cached annotation for `ref_tgt` |
| `solver.py` loss = SI-SDR | unchanged | unchanged (spec: keep losses) |

Everything else — audio encoder, MossFormer2 trunk, decoder, SI-SDR loss — is reused
and **warm-started** from the released AV checkpoint.

## Modules (this repo, `asr_tse/`)

- `annotator/base.py` — **fixed I/O contract** (`Annotator`, `AnnotationOutput`):
  `hiddens [L,T,D]` + `layer_ids` + `tokens [S]` + `token_logprobs [S]` + `frame_rate`.
  Both the stub and the (future) real Qwen wrapper satisfy it.
- `annotator/stub.py` — `StubAnnotator`: correctly-shaped random annotations so P2 is
  built/tested before weights arrive. Shapes come from config, never constants.
- `annotator/cache.py` — on-disk cache. **Training reads here; the LLM is never called
  online.** Hiddens stored fp16.
- `fusion/layer_mix.py` — softmax-weighted mix over layers (`learned`/`last_only`/`fixed`).
- `fusion/cross_attention.py` — extractor=Q, annotation=K/V. **Frame-rate alignment lives
  here** via time-aware (seconds) positional encodings; hiddens are never resampled.
- `fusion/annotation_encoder.py` — layer-mix → projection (primary hiddens pathway) +
  transcript-token embedding (secondary pathway); independent cue-dropout on each.
- `fusion/annotation_separator.py` — drop-in `Separator`: entrance fusion + re-injection
  every N blocks; `no_conditioning` for ablation 1.

## The three weight-drop unknowns (config, never constants)

Set in `config/base.yaml` under `network_annotation`, with placeholder defaults:

1. `hidden_dim` (D) — Qwen hidden width. Default `2048`.
2. `frame_rate` — audio-token rate in Hz. Default `25`.
3. `speaker_embedding.{name,dim}` — Qwen's **pinned** input extractor. Default dim `192`.

Weight-drop day = edit these lines. Nothing downstream hardcodes them (the smoke tests
deliberately use *different* values to catch any that do).

## Ablations = configs (`config/ablations/`)

| # | file | change |
|---|---|---|
| 1 | `a1_no_conditioning` | `no_conditioning: true` — the floor |
| 2 | `a2_last_layer_only` | `layer_mix: last_only` |
| 3 | `a3_learned_layer_mix` | `layer_mix: learned` (primary) |
| 4 | `a4_transcript_tokens` | `use_transcript_tokens: true` |
| 5 | `a5_shuffled_control` | `shuffle_annotations: true` — must NOT beat #1 |

Loader (`config/__init__.py`) merges each onto `base.yaml` via `_base:`.

## Status

- **Done (this scaffold):** contract, stub, cache, all fusion modules, config schema +
  ablations, 8 passing CPU smoke tests.
- **Blocks on Qwen weights:** real annotator wrapper (`annotator: qwen_tsasr`), annotation
  caching over real data, real P2 training runs.
- **Next unblocked work:** P0 baseline repro (remote GPU); dataloader that reads the cache;
  wiring `AnnotationConditionedSeparator` into a vendored MossFormer2 trunk with warm-start.

## Open items flagged for review

- **Ablation 4 wiring.** `use_transcript_tokens` produces `token_frames`, but the separator
  currently cross-attends `hidden_frames`. Feeding tokens *instead of* hiddens as the KV
  stream (true "tokens not hiddens") is a dataloader/separator wiring choice — see the
  note in `a4_transcript_tokens.yaml`. Not yet finalized.
- **Re-injection into the real trunk.** The mechanism is implemented against a generic
  block list; hooking it into `Dual_Path_Model`'s actual block loop is P2-real work.
- **`overlap_and_add` hardcodes `.cuda()`** upstream (decoder) — must be de-CUDA'd for any
  CPU/MPS run; our smoke tests avoid the decoder so they pass regardless.
