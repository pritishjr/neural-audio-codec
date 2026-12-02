# Architecture

## Core Sections (Required)

### 1) Architectural Style

- **Primary style:** Dual-system isolated modular ML pipeline (PyTorch training/modeling stack `src/rvq_codec/` separated from a PyTorch-free real-time runtime `runtime/`), organized internally by domain/pipeline subsystem (`data`, `models`, `streaming`, `losses`, `training`, `utils`).
- **Why this classification:** Packaging (`pyproject.toml`), AST tests (`tests/unit/test_runtime_isolation.py`), and CI (`.github/workflows/ci.yaml`) enforce a hard boundary between training (`src/rvq_codec/`) and inference/transport (`runtime/`). Within `src/rvq_codec/`, components compose cleanly along the audio-to-loss-to-optimizer pipeline with explicit tensor and state contracts.
- **Primary constraints:**
  1. **Zero PyTorch in `runtime/`:** Core dependencies are limited to `numpy`, `onnxruntime`, and `sounddevice` (`pyproject.toml`, `docs/decisions.md` D2–D3).
  2. **Block-causal 1-hop (`320`-sample / `20 ms`) constraint with unified explicit-state streaming:** Every causal convolution uses left-only padding `P = (k - 1)*d + 1 - s` (`D4`) and exposes explicit-state `step(x, state) -> (y, next_state)` such that `forward(x)` equals chunked streaming (`D5`, `D7`), preparing clean ONNX export in P7 (`D11`).
  3. **Strict config & reproducibility guarantees:** All YAML configs load through strict dataclass validation (`utils/config.py`), datasets use per-item deterministic RNG seeding (`data/dataset.py`), and every checkpoint embeds its serialized config (`training/checkpoint.py`).

### 2) System Flow

Currently implemented end-to-end flow (P0–P4 Stage A reconstruction training):

```text
CLI (scripts/train.py)
  -> Config & Seeding (utils/config.py, utils/seed.py)
  -> Data Pipeline (data/manifest.py -> data/transforms.py -> data/dataset.py)
  -> Codec Model (models/encoder.py -> models/quantizer/residual_vq.py -> models/decoder.py)
  -> Masked Losses (losses/reconstruction.py + losses/commitment.py)
  -> Stage A Trainer (training/trainer.py -> training/checkpoint.py + JSONL / optional wandb)
```

Step-by-step trace:
1. **Entry & Config (`scripts/train.py`, `src/rvq_codec/utils/config.py`):** `main()` parses CLI args, loads `StageAConfig` and `DataConfig` from YAML (rejecting unknown or missing required keys), and seeds Python, NumPy, and PyTorch RNGs via `seed_everything()`.
2. **Data Loading & Context Masking (`src/rvq_codec/data/`):** `manifest.py` scans LibriSpeech 16 kHz mono `.flac`/`.wav` splits into JSON manifests and verifies zero speaker overlap (`verify_speaker_disjoint`). `SpeechCodecDataset.__getitem__` reads audio via `soundfile`, trims leading/trailing silence (`trim_silence`), normalizes RMS to `-20 dBFS` (`normalize_loudness`), crops `context_samples (2,880) + scored_samples (32,000)` (`crop_with_context`) with a boolean `loss_mask` (`False` on leading 2,880-sample context > 2,662-sample RF, `True` on scored span), and applies per-item seeded gain/noise augmentation (`apply_augmentation`).
3. **Block-Causal Encoding (`src/rvq_codec/models/encoder.py`, `conv.py`):** `Codec.forward()` validates `T > 0` and `T % hop_size == 0` (`hop_size = 320` for strides `(2, 4, 5, 8)`). `Encoder` maps `(B, 1, T)` → `(B, 128, T/320)` through `CausalConv(1->32, k=7)`, 4 stages of dilated `CausalResBlock(d in (1,3,9))` + `ELU` + strided `CausalConv(C->2C, k=2s, s=s)` (`C: 32->64->128->256->512`), and `CausalConv(512->128, k=3)`.
4. **Residual Vector Quantization (`src/rvq_codec/models/quantizer/`):** `Codec` transposes latents to `(B, T', 128)`. `ResidualVQ` runs `num_active_stages` (`1..8`, sampled uniformly per batch by `training/quantizer_dropout.py`) `VQLayer` stages. Each `VQLayer` performs first-batch data initialization (`CodebookEMA.init_from_data`), vectorized squared-L2 nearest-neighbor search, Laplace-smoothed EMA codebook update (`ema` default) or MSE codebook loss (`gradient`), and dead-code revival after `dead_code_patience` unused batches. `ResidualVQ` detaches per-stage outputs during residual subtraction and applies a single-pass `1×` straight-through estimator `z_q_acc + (z - z.detach())`, returning `(z_q, codes, aux_loss, stats)`.
5. **Block-Causal Decoding (`src/rvq_codec/models/decoder.py`, `conv.py`):** Transposed `z_q` `(B, 128, T')` passes through `CausalConv(128->512, k=7)`, 4 mirrored upsampling stages of `ELU` + `CausalConvTranspose(k=2s, s=s)` (right-trimmed by `k - s`) + dilated `CausalResBlock(d in (9,3,1))`, and `CausalConv(32->1, k=7)`, returning `(B, 1, T)`.
6. **Loss, Optimization & Persistence (`src/rvq_codec/losses/`, `training/trainer.py`, `checkpoint.py`):** `StageATrainer.train_step` computes masked `ReconstructionLoss` (5-scale STFT `(128..2048)` with silence-safe `power=2.0 + sqrt(spec + 1e-12)` + waveform L1) plus `CommitmentLoss`, clips gradients (`grad_clip_norm`), steps `AdamW`, emits JSONL (and optional `wandb`) logs, validates rolling per-stage codebook utilization and residual norms, and atomically writes `.pt` checkpoints embedding the serialized `StageAConfig`.

**Streaming path (implemented at layer/codec level in P2; wrapper/ONNX/runtime pending P6–P10):**
`Codec.init_encoder_states()` / `init_decoder_states()` allocate explicit zero state tensors; `encode_step(chunk, enc_states)` → `rvq(...)` → `decode_step(z_q, dec_states)` threads states through `step_sequential()` in `models/conv.py`, matching `Codec.forward()` within `< 1e-5` (`tests/unit/test_causal_streaming.py`).

### 3) Layer/Module Responsibilities

| Layer or module | Owns | Must not own | Evidence |
|-----------------|------|--------------|----------|
| `src/rvq_codec/models/conv.py` | Causal conv/transpose/resblock math, `weight_norm`, explicit streaming state shapes & `step_sequential` | Encoder/decoder topology, quantization, training state | `src/rvq_codec/models/conv.py` |
| `src/rvq_codec/models/{encoder,decoder,codec}.py` | Model topology, hop validation, unified `forward` + `encode_step`/`decode_step` composition | Loss calculation, optimizers, dataset I/O | `src/rvq_codec/models/codec.py` |
| `src/rvq_codec/models/quantizer/` | VQ nearest-neighbor lookup, EMA/gradient updates, data init, dead-code revival, multi-stage RVQ + STE | Convolutional layers, quantizer dropout scheduling | `src/rvq_codec/models/quantizer/residual_vq.py` |
| `src/rvq_codec/models/discriminator.py` | Adversarial waveform discriminator (`NonCausalDiscriminator` prototype; Stage B Patch MSD + MS-STFT-D in P5) | Inference/export path (excluded from ONNX) | `src/rvq_codec/models/discriminator.py` |
| `src/rvq_codec/streaming/receptive_field.py` | Analytical cumulative-stride receptive field calculation (`2,662` samples for default encoder) | Tensor/layer execution | `src/rvq_codec/streaming/receptive_field.py` |
| `src/rvq_codec/data/` | Manifest generation, speaker-disjoint checks, 16 kHz mono loading/preprocessing, context cropping, deterministic DataLoader | Model/loss definitions | `src/rvq_codec/data/dataset.py`, `manifest.py`, `transforms.py` |
| `src/rvq_codec/losses/` | Masked multi-scale STFT + L1 reconstruction loss, commitment loss wrapper, hinge + feature-matching adversarial losses | Optimizer stepping, checkpointing | `src/rvq_codec/losses/reconstruction.py`, `commitment.py`, `adversarial.py` |
| `src/rvq_codec/training/` | Stage A training/validation loop, quantizer dropout sampling, atomic checkpointing, JSONL/W&B logging | CLI parsing, audio decoding | `src/rvq_codec/training/trainer.py`, `checkpoint.py`, `quantizer_dropout.py` |
| `src/rvq_codec/utils/` | Strict YAML-to-dataclass loader, deterministic RNG seeder, stderr logger factory | Domain/model logic | `src/rvq_codec/utils/config.py`, `seed.py`, `logging.py` |
| `runtime/` | PyTorch-free real-time inference, bitstream packing, UDP transport, jitter buffer, PLC, audio pipeline (unimplemented stubs) | Any `torch`, `torchaudio`, or `rvq_codec` imports | `runtime/pipeline.py`, `tests/unit/test_runtime_isolation.py` |

### 4) Reused Patterns

| Pattern | Where found | Why it exists |
|---------|-------------|---------------|
| Unified explicit-state `step(x, state) -> (y, next_state)` + `step_sequential` | `src/rvq_codec/models/conv.py`, `encoder.py`, `decoder.py`, `codec.py` | Eliminates offline/streaming drift by construction and exposes explicit tensor state shapes required for P7 ONNX export |
| `prev_frame` caching in `CausalConvTranspose` (`[..., trim_left : trim_left + out_len]`) | `src/rvq_codec/models/conv.py` | Avoids overlap-add double-bias corruption across streaming chunk boundaries |
| Frozen dataclass config schemas + strict `load_config` / `from_dict` | `src/rvq_codec/utils/config.py`, `data/dataset.py`, `training/trainer.py` | Prevents silent hyperparameter typos by rejecting unknown or missing keys at startup |
| Weight normalization (`torch.nn.utils.parametrizations.weight_norm`) | `src/rvq_codec/models/conv.py`, `discriminator.py` | Stabilizes convolutional/GAN training (must be stripped before P7 ONNX export) |
| Atomic file write (`tempfile.mkstemp` + `os.replace`) | `src/rvq_codec/training/checkpoint.py` | Prevents corrupted checkpoints on crash/interruption |
| Deterministic per-item RNG derivation (`seed + epoch * P1 + index * P2`) | `src/rvq_codec/data/dataset.py` | Guarantees bit-identical DataLoader batches across seeded runs regardless of access order |

### 5) Known Architectural Risks

- **Legacy discriminator still in tree:** `src/rvq_codec/models/discriminator.py` implements the pre-P5 single-scale global-pooled `NonCausalDiscriminator`, which does not match D10 (Patch MSD + MS-STFT-D).
- **Unimplemented runtime boundary:** `runtime/` consists only of two 0-byte stub files (`__init__.py`, `pipeline.py`), so real-time ONNX inference, bitstream framing, UDP transport, jitter buffering, and PLC remain unvalidated until P7–P10.
- **No checkpoint resume or LR schedule in `StageATrainer`:** `load_checkpoint()` exists in `checkpoint.py` but is not wired into `StageATrainer` or `scripts/train.py`, and `AdamW` runs at a constant LR with no scheduler.
- **Default Stage A batch size vs. codebook size:** With `configs/data/librispeech_100.yaml` (`context=2880` + `scored=32000` → `109` frames/clip) and `configs/training/stage_a_reconstruction.yaml` (`batch_size=8`), a training batch has `872` frames — fewer than `num_embeddings=1024`, causing `CodebookEMA.init_from_data()` to sample with replacement (duplicate initial codes) on batch 1.
- **`weight_norm` export prerequisite:** Every conv/transposed conv uses `weight_norm` parametrizations, which must be stripped (`remove_parametrizations`) and re-verified for streaming equivalence during P7 ONNX export.

### 6) Evidence

- `scripts/train.py`
- `src/rvq_codec/models/conv.py`
- `src/rvq_codec/models/encoder.py`
- `src/rvq_codec/models/decoder.py`
- `src/rvq_codec/models/codec.py`
- `src/rvq_codec/models/quantizer/vq_layer.py`
- `src/rvq_codec/models/quantizer/codebook_ema.py`
- `src/rvq_codec/models/quantizer/residual_vq.py`
- `src/rvq_codec/streaming/receptive_field.py`
- `src/rvq_codec/data/dataset.py`
- `src/rvq_codec/losses/reconstruction.py`
- `src/rvq_codec/training/trainer.py`
- `src/rvq_codec/training/checkpoint.py`
- `docs/decisions.md`
