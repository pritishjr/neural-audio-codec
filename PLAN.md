# Stream-VQ: Build Plan for a Causal RVQ Speech Codec

**Project:** Stream-VQ (`rvq_codec`) · **Status:** Baseline Locked (v2.1, 2026-11-30) · **Reader:** coding agent.

Build Stream-VQ as two isolated systems — a PyTorch **training stack** (`src/rvq_codec/`) and a **PyTorch-free real-time runtime** (`runtime/`) — across 13 gated phases (P0–P12). Finish and verify each phase's **Gate** before starting any dependent phase.

> **Decision log pointer:** Read [`docs/decisions.md`](docs/decisions.md) before changing any locked architecture parameter, causal padding/RF math, quantizer update rule, ONNX boundary, wire-format choice, or Space deployment design (D1–D13). Record every new plan change there with date and rationale before editing code.
> **Phase register:** Log each completed phase (timestamp, commits, what changed, gate results) in [`docs/phase_register.md`](docs/phase_register.md).

---

## 1. Scope & Working Rules

**Goal.** Build a real-time causal neural speech codec that:
1. Compresses `16 kHz` speech with a **block-causal** convolutional encoder (`hop = 320`, `20 ms` frames).
2. Quantizes latents with a from-scratch Residual Vector Quantizer (RVQ) supporting variable bitrate (`1..8` stages).
3. Reconstructs speech with a mirrored causal transposed-convolutional decoder.
4. Streams packed codes over UDP with jitter buffering and packet-loss concealment (PLC) inside a `≤ 100 ms` codec-side latency budget.

**Out of scope for MVP:** music/general audio, sample rates above `16 kHz`, SRTP/NAT traversal/congestion control, entropy coding, mobile/browser/native-C++ clients.

**Execution rules:**
- Implement one phase at a time; advance only after its **Gate** passes.
- Write unit/gate tests in the same change as each component.
- Keep all reusable logic inside `src/rvq_codec/` or `runtime/`; keep `scripts/` to thin CLI wrappers.
- Keep `runtime/` strictly **PyTorch-free** — it imports only `numpy`, `onnxruntime`, `sounddevice`, and Python stdlib (zero imports from `torch` or `src/rvq_codec`).
- Keep hyperparameters in `configs/` YAML files loaded via `utils/config.py`; checkpoints always save their config alongside weights.

---

## 2. Architecture & Contracts

### 2.1 System Boundary

```text
TRAINING STACK (src/rvq_codec/, PyTorch, GPU/MPS)

 waveform       Encoder        Z           ResidualVQ          Zq          Decoder       waveform
 (B,1,T)  ---> (causal)  ---> (B,T',D) ---> N stages   ---> (B,T',D) ---> (causal) ---> (B,1,T)
                                                |
                                                +--> codes (B,T',N), aux_loss, stats

 Discriminators: Patch MSD + MS-STFT-D (Stage B only; discarded before export)

                                       |
             export (P7): encoder_step.onnx, decoder_step.onnx, codebooks.npy, manifest.json
                                       v

RUNTIME (runtime/, Python + ONNX Runtime + NumPy + sounddevice — PyTorch-free)

 SENDER:   mic -> chunker (320) -> encoder_step (ONNX) -> NumPy RVQ -> packetizer -> UDP
                                                                                      |
                                                                                   network
                                                                                      |
 RECEIVER: speaker <- decoder_step (ONNX) <- NumPy dequant/PLC <- jitter buffer <- depacketizer <- UDP
                                                      ^
                                                playout clock
```

### 2.2 Locked Reference Parameters (Single Source of Truth)

| Parameter | Symbol | Value | Notes |
|---|---|---|---|
| Sample rate | `fs` | `16,000 Hz` | Speech only (LibriSpeech `train-clean-100`, CC BY 4.0) |
| Downsampling strides | `strides` | `(2, 4, 5, 8)` | Total hop `h = 320` samples; Decoder uses `(8, 5, 4, 2)` |
| Residual dilations | `dilations` | `(1, 3, 9)` | Decoder uses `(9, 3, 1)` |
| Frame duration / rate | `h / fs`, `fs / h` | `20 ms` / `50 Hz` | 1 algorithmic-delay frame |
| Base / bottleneck channels | `C` | `32` → `512` | Doubles per encoder stride stage; halves per decoder stage |
| Latent dimension | `D` | `128` | |
| RVQ stages × codebook | `N × K` | `8 × 1024` | `10 bits/code` → `80 bits/frame` → `4.0 kbps` payload |
| Commitment weight | `beta` | `0.25` | |
| Receptive field (default) | `RF` | `2,662` samples (`166 ms`) | Training crop leading context: `2,880` samples (`9 × h`) |
| Packet size (8 stages) | | `18 bytes` | `8 B` header + `10 B` payload (`46 B` / `18.4 kbps` with IPv4+UDP) |
| Jitter buffer / PLC limit | | `3 frames (60 ms)` / `3 repeats` | Fade to silence after 3 consecutive lost frames |
| Latency budget (codec-side) | | `≤ 100 ms` | `20 ms` frame + `≤ 10 ms` enc + `60 ms` jitter + `≤ 10 ms` dec (ITU-T G.114 target `≤ 150 ms` one-way) |
| Target RTF device | | Apple Silicon M-series CPU | Single-threaded ONNX Runtime CPU: encode RTF `< 0.5`, decode RTF `< 0.5` |
| Stage B quality targets | | `WB-PESQ ≥ 3.0`, `STOI ≥ 0.90` | Measured at `4 kbps` (`8` stages) on LibriSpeech `test-clean` |

### 2.3 Tensor & Interface Contracts

| Interface | Shape / Type | Contract |
|---|---|---|
| Input waveform | `(B, 1, T)` `float32` | `T` is a positive multiple of `h = 320` |
| Encoder output | `(B, D, T')` `float32` | `T' = T // h` |
| Quantizer I/O | `(B, T', D)` `float32` | Transpose `(1, 2)` around quantizer |
| Codes | `(B, T', N_active)` `int64` | Values in `[0, K - 1]` |
| Decoder output | `(B, 1, T)` `float32` | Exact input length `T` |
| `ResidualVQ.forward` | `(z_q, codes, aux_loss, stats)` | Accepts `num_active_stages: int \| None = None` (`1 <= n <= N`); missing stages add zero; `aux_loss` is scalar tensor; `stats` reports per-stage utilization and residual norm |
| Explicit-state `step` | `(y, next_state)` | Every causal layer implements `step(x, state)`; `forward(x)` equals `step(x, init_state(B))[0]` |

### 2.4 Model & Streaming Specifications

**Causal primitives (`models/conv.py` — unified offline + streaming):**
- **`CausalConv`:** Effective kernel span `K = (k - 1) * d + 1` with `assert K >= s`. Left-only padding `P = K - s` (equals `(k - 1) * d` for `s = 1`, `k - s` for strided downsampling with `d = 1`). WeightNorm or GroupNorm (never BatchNorm).
  - State: last `P` input samples `(B, C_in, P)`. Update: `cat(state, x)[..., -P:]`. Guard `P == 0` (`1×1` convs carry no state).
- **`CausalConvTranspose` (`k = 2s`):** Trim `k - s` samples from the right in `forward`.
  - State: last `1` input frame `(B, C_in, 1)` initialized to zeros. `step(x, prev_frame)` runs `conv_transpose(cat(prev_frame, x))` and slices the middle `L * s` samples `[..., s : s + L * s]`, avoiding double-bias overlap-add bugs and matching `forward` bit-for-bit from chunk 0.
- **`CausalResBlock`:** `ELU -> CausalConv(k=3, d=d) -> ELU -> CausalConv(k=1)` + residual skip (`Identity` or `1×1 CausalConv` if `in_dim != out_dim`). `step(x, states)` threads state through stateful convs in fixed order.
- **Receptive field (`streaming/receptive_field.py`):** Single formula computed from config:
  `RF = 1 + sum_l (k_l - 1) * d_l * prod_{i < l} s_i` (`2,662` samples for default encoder config).
- **Streaming wrapper (`streaming/streaming_wrapper.py`):** Buffers audio to hop multiples, flattens/exposes explicit state shapes for `manifest.json`, and contains zero layer math.

**Encoder, Decoder & Codec (`models/encoder.py`, `models/decoder.py`, `models/codec.py`):**
- Encoder: `CausalConv(1 -> C, k=7)` → per stride `s`: dilated `CausalResBlock(curr, curr, d)` for `d in dilations`, `ELU`, `CausalConv(curr -> 2*curr, k=2s, s=s)` → `ELU`, `CausalConv(curr -> D, k=3)`.
- Decoder: `CausalConv(D -> bottleneck, k=7)` → per reversed stride `s`: `ELU`, `CausalConvTranspose(curr -> curr//2, k=2s, s=s)`, dilated `CausalResBlock(out_ch, out_ch, d)` for `d in reversed(dilations)` → `ELU`, `CausalConv(C -> 1, k=7)`. Receives only `z_q`.
- `Codec` (`models/codec.py`): single authoritative composition of `Encoder`, `ResidualVQ`, and `Decoder` imported by both trainer and exporter; exposes `encode_step` and `decode_step`.

**Quantizer (`models/quantizer/`):**
- `vq_layer.py`: codebook `(K, D)`, vectorized squared Euclidean distance `||z||^2 - 2 z·e^T + ||e||^2`, `argmin` + gather, first-batch data initialization from stage inputs, dead-code revival (reset codes unused for `dead_code_patience` batches to random encoder outputs), and config-selectable update mode (`ema` default via `codebook_ema.py`, or `gradient` via `||sg[r] - z_hat||^2 + beta * ||r - sg[z_hat]||^2`).
- `residual_vq.py`: `ModuleList` of `N` `VQLayer` instances, stateless across time, inline single-pass STE on the accumulated sum (`z + (z_q_acc - z).detach()`) with detached per-stage residual subtraction so every active stage's commitment loss flows into `z` with `1×` STE Jacobian.

**Discriminators (`models/discriminator.py` — Stage B training only):**
- Patch-level **Multi-Scale Waveform Discriminator (MSD)** (3 scales via strided average pooling, returning per-frame patch logits + intermediate feature maps) paired with a **Multi-Resolution STFT Discriminator (MS-STFT-D)**. Non-causal; excluded from ONNX export.

### 2.5 Runtime & Wire Specification (`runtime/`)

| Module | File | Responsibility |
|---|---|---|
| Bitstream | `runtime/bitstream/packetizer.py` | Pack/unpack codes ↔ network-order bytes |
| Transport | `runtime/transport/udp_socket.py` | Non-blocking UDP send/recv (`< 1200 B`), clean close |
| Simulator | `runtime/transport/network_sim.py` | Seeded random loss, burst loss, jitter, reorder, duplicates |
| Jitter buffer | `runtime/jitter_buffer/buffer.py` | Sequence-keyed ring buffer with modular uint16 arithmetic |
| Playout clock | `runtime/jitter_buffer/playout_clock.py` | Monotonic `20 ms` frame clock pulling one slot per tick |
| PLC | `runtime/jitter_buffer/plc.py` | Shared PLC interface: v1 audio-repeat fade, v2 latent-repeat/damp; fade to silence after 3 missing frames |
| Pipeline | `runtime/pipeline.py` | Wire mic (`sounddevice`) → `encoder_step` (ONNX) → NumPy RVQ → UDP → jitter/PLC → NumPy dequant → `decoder_step` (ONNX) → speaker |

**Wire format (big-endian / network byte order):**
`version (1B, =1)` · `seq_num (2B, uint16 wrap)` · `timestamp (4B, uint32 frame index)` · `stages_present (1B, 1..N)` · `payload (ceil(stages_present * bits_per_code / 8) B, MSB-first)`. `bits_per_code` comes from `manifest.json`.

**Receiver invariants:**
1. Receive thread only reads UDP bytes, calls `unpack`, and inserts into the jitter buffer (decoding runs exclusively on the playout thread).
2. Unpack failure increments `parse_errors` and is treated as a lost frame without crashing.
3. The monotonic playout clock drives playback cadence.
4. Late packets and duplicates (compared via modular uint16 arithmetic) are discarded and counted.

---

## 3. Repository Layout

```text
Neural-Audio-Codec/          # Project: Stream-VQ
├── pyproject.toml           # requires-python >= 3.12 (.python-version = 3.13); runtime core + [train] + [dev]
├── app.py                   # Root Gradio CPU-only HF Space demo (P12; PyTorch-free)
├── requirements.txt         # HF Space runtime-only dependencies (P12; zero torch/sounddevice)
├── Makefile                 # targets: test, lint, train, export
├── .pre-commit-config.yaml
├── .github/workflows/       # ci.yaml, deploy_space.yaml (tag/manual sync to HF Space)
├── docker/                  # Dockerfile.train (CUDA+PyTorch), Dockerfile.runtime (PyTorch-free)
├── configs/
│   ├── model/               # codec.yaml, discriminator.yaml
│   ├── data/                # librispeech_100.yaml
│   ├── training/            # stage_a_reconstruction.yaml, stage_b_adversarial.yaml
│   └── export/              # onnx_int8.yaml
├── src/rvq_codec/
│   ├── models/              # conv.py, encoder.py, decoder.py, codec.py, discriminator.py, quantizer/
│   ├── streaming/           # receptive_field.py, streaming_wrapper.py
│   ├── data/                # dataset.py, manifest.py, transforms.py
│   ├── losses/              # reconstruction.py, commitment.py, adversarial.py
│   ├── training/            # trainer.py, quantizer_dropout.py, checkpoint.py
│   ├── evaluation/          # metrics.py, evaluate.py
│   ├── export/              # onnx_export.py, quantize_weights.py
│   └── utils/               # config.py, seed.py, logging.py
├── runtime/                 # PyTorch-free; zero imports from src/rvq_codec
│   ├── bitstream/           # packetizer.py
│   ├── transport/           # udp_socket.py, network_sim.py
│   ├── jitter_buffer/       # buffer.py, playout_clock.py, plc.py
│   ├── inference.py         # ONNX Runtime session + NumPy RVQ quantize/dequantize
│   └── pipeline.py
├── scripts/                 # Thin CLI entry points (train.py, evaluate.py, export.py, run_realtime_demo.py)
├── tests/
│   ├── unit/
│   ├── integration/
│   └── network/
├── docs/                    # decisions.md, architecture.md, real_time_design.md, model_card.md
├── data/                    # gitignored
└── checkpoints/             # gitignored
```

---

## 4. Phased Build Plan & Gates

| Phase | Name | Depends On | Track |
|---|---|---|---|
| P0 | Foundation & tooling | — | Shared |
| P1 | Quantizer core | P0 | A (Model) |
| P2 | Causal encoder, decoder, codec & RF | P1 | A |
| P3 | Data pipeline (LibriSpeech 16 kHz) | P0 | A |
| P4 | Stage A training (reconstruction) | P2, P3 | A |
| P5 | Stage B training (adversarial) & eval | P4 | A |
| P6 | Streaming wrapper & equivalence | P2 (full gate re-run after P5) | A |
| P7 | ONNX export & int8 optimization | P5, P6 | A |
| P8 | Runtime bitstream & UDP transport | P0 | B (Runtime) |
| P9 | Jitter buffer & PLC | P8 | B |
| P10 | End-to-end integration & latency | P7, P9 | Join |
| P11 | Hardening & release | P10 | Join |
| P12 | Public demo & deployment (HF Space) | P11 | Release |

*Track B (P8–P9) depends only on integer codes and runs in parallel with Track A using a stub codec.*

---

### P0 — Foundation & Tooling
**Build:**
- Migrate existing verified prototype modules into `src/rvq_codec/` and `tests/unit/`, removing stale root package directories (`encoder/`, `decoder/`, `quantizer/`, `GAN/`, `losses/`, `convolution/`, `model.py`).
- Update `pyproject.toml` (`requires-python = ">=3.12"`, `.python-version = "3.13"`): runtime core deps (`numpy`, `onnxruntime`, `sounddevice`), `[train]` extra (`torch`, `torchaudio`, `pyyaml`, `wandb`, `pesq`, `pystoi`, `onnx`, `onnxscript`), `[dev]` extra (`pytest`, `ruff`, `mypy`, `pre-commit`).
- Add `Makefile` (`test`, `lint`, `train`, `export`), `.pre-commit-config.yaml`, `.github/workflows/ci.yaml`, and `.gitignore` entries (`data/`, `checkpoints/`, `wandb/`, `*.pt`, `*.ckpt`, `.pytest_cache/`).
- Implement `utils/config.py` (typed YAML loader rejecting unknown keys), `utils/seed.py`, and `utils/logging.py`.

**Gate:**
- `make lint` (`ruff` + `mypy`) and `make test` (`pytest`) exit `0` on a clean environment.
- Loading a YAML config containing an unknown key raises `ValueError`.
- Installing without `[train]` imports `runtime` with zero `torch` dependency.

---

### P1 — Quantizer Core
**Build:**
- `src/rvq_codec/models/quantizer/{vq_layer,codebook_ema,residual_vq}.py` matching §2.3–2.4: vectorized distance, first-batch data init, dead-code revival, config-selectable `ema` (default) and `gradient` update modes, inline STE, `num_active_stages`, and 4-tuple `(z_q, codes, aux_loss, stats)`.

**Gate (all unit tests pass on random tensors, no audio):**
- Every quantized vector equals its indexed codebook row (`torch.equal`).
- Encoder input receives finite, non-zero gradients with `1×` STE Jacobian across `num_active_stages ∈ {1, 4, 8}`.
- **Gradient mode:** codebook receives non-zero gradients exclusively from codebook loss (zero from decoder reconstruction loss).
- **EMA mode:** codebook updates across training steps while `codebook.grad is None`.
- On data-initialized codebooks, `||z - z_q||` decreases monotonically as `num_active_stages` grows from `1` to `N`.
- Dead-code revival resets codes unused past patience to active encoder outputs.
- Stages `> num_active_stages` contribute exact zero; `num_active_stages < 1` raises `ValueError`.

---

### P2 — Causal Encoder, Decoder, Codec & Receptive Field
**Build:**
- `src/rvq_codec/models/{conv,encoder,decoder,codec}.py` with unified `step(x, state)` and `P = K - s` padding (`K >= s`, `P == 0` guard) and `CausalConvTranspose` `prev_frame` caching (§2.4).
- `src/rvq_codec/streaming/receptive_field.py` implementing the strided RF formula.

**Gate (on default `hop=320` config, untrained model):**
- **Shape:** `(B, 1, T)` → encoder `(B, 128, T/320)` → decoder `(B, 1, T)` for `T ∈ {320, 640, 3200}`.
- **Block-causality:** perturbing `x[:, :, t:]` at any hop boundary `t = k * 320` leaves `x_hat[:, :, :t]` bit-identical (`torch.equal`).
- **No-waste alignment:** gradient probe confirms latent frame `j` has non-zero gradient w.r.t. input sample `(j + 1) * 320 - 1` and exact zero gradient w.r.t. `(j + 1) * 320`.
- **Receptive field:** `receptive_field.py` equals the measured impulse/gradient span (`2,662` samples for default config).
- **Per-layer streaming:** every stateful layer's `forward(x)` matches chunked `step(x, state)` within `1e-5`.

---

### P3 — Data Pipeline
**Build:**
- `src/rvq_codec/data/{manifest,transforms,dataset}.py` + `configs/data/librispeech_100.yaml`.
- Build speaker-disjoint train/val/test JSON manifests for LibriSpeech (`train-clean-100`, `dev-clean`, `test-clean`).
- Verify `16 kHz` mono, normalize loudness, trim leading/trailing silence, crop `1–3 s` clips whose scored length is a multiple of `320`, and prepend `2,880` samples (`9 × hop`) of leading context (with a loss mask excluding the leading context). Optional gain + low-level noise augmentation.

**Gate:**
- Zero speaker ID intersection across train, val, and test manifests.
- All yielded batch tensors match `(B, 1, T_ctx + T_scored)` with `T_scored % 320 == 0` and `float32`.
- Two seeded DataLoader runs yield bit-identical batches.

---

### P4 — Stage A Training (Reconstruction Only)
**Build:**
- `src/rvq_codec/losses/reconstruction.py`: multi-scale STFT loss at 16 kHz FFTs `(128, 256, 512, 1024, 2048)` (spectral convergence + log-magnitude L1) + waveform L1, respecting the leading-context loss mask.
- `src/rvq_codec/losses/commitment.py`: RVQ auxiliary loss wrapper.
- `src/rvq_codec/training/{trainer,quantizer_dropout,checkpoint}.py` + `configs/training/stage_a_reconstruction.yaml`.
- Uniformly sample `num_active_stages ∈ [1, N]` per batch (quantizer dropout); log all loss terms, per-stage codebook utilization, and per-stage residual norm (`wandb` + structured local logs); save config inside every checkpoint.

**Gate:**
- Spectral + L1 loss equals `0.0` (within `1e-7`) for identical waveforms and stays finite on silence.
- **Single-clip overfit test:** training on one 2 s speech clip drives reconstruction loss below `0.1` and produces intelligible audio.
- Rolling codebook utilization `≥ 50%` on every stage during Stage A validation.
- Mean residual norm decreases monotonically from stage `1` to stage `N`.

---

### P5 — Stage B Training (Adversarial) & Evaluation
**Build:**
- `src/rvq_codec/models/discriminator.py`: patch-level MSD + MS-STFT-D.
- `src/rvq_codec/losses/adversarial.py`: discriminator/generator hinge losses + L1 feature-matching loss across all sub-discriminators.
- `configs/training/stage_b_adversarial.yaml` (initializes generator from Stage A checkpoint; configurable loss weights and gradient clipping).
- `src/rvq_codec/evaluation/{metrics,evaluate}.py`: pure-function `WB-PESQ`, `STOI`, and log-mel distance; full `test-clean` evaluation sweeping `num_active_stages = 1..8` (reporting quality and bitrate at each step).

**Gate:**
- Stage B `WB-PESQ` and `STOI` improve over Stage A and meet targets at `4 kbps` (`8` stages): **`WB-PESQ ≥ 3.0`, `STOI ≥ 0.90`**.
- Stage sweep (`1..8` stages) shows monotonic quality improvement with zero collapse at `1` stage (`0.5 kbps`).
- Block-causality and no-waste gates pass on the **trained** Stage B checkpoint.
- Manual listening check on held-out `test-clean` samples signed off.

---

### P6 — Streaming Wrapper & Equivalence
**Build:**
- `src/rvq_codec/streaming/streaming_wrapper.py`: hop-aligned chunking, flat state management, and state-shape metadata matching P7's `manifest.json`.

**Gate (permanent CI regression test):**
- Across `≥ 20` utterances (random + real speech), offline `Codec.forward` and chunked streaming (`encode_step` → RVQ → `decode_step`) agree with max abs diff `< 1e-5` (`float32`) for chunk sizes `320`, `640`, and `960`.
- Passes on both untrained and trained Stage B checkpoints.

---

### P7 — ONNX Export & Int8 Optimization
**Build:**
- `src/rvq_codec/export/onnx_export.py`: strip `weight_norm` parametrizations (`remove_parametrizations`), verify streaming equivalence after removal, and export:
  - `encoder_step.onnx`: `(audio_chunk, *enc_states) -> (z, *next_enc_states)`
  - `decoder_step.onnx`: `(z_q, *dec_states) -> (audio_chunk, *next_dec_states)`
  - `codebooks.npy`: float32 `(N, K, D)` array
  - `manifest.json`: `protocol_version`, `sample_rate`, `hop`, `N`, `K`, `D`, `bits_per_code`, `encoder_state_shapes`, `decoder_state_shapes`, `checkpoint_commit`.
- `src/rvq_codec/export/quantize_weights.py`: separate int8 conv-weight quantization step producing `encoder_step_int8.onnx` and `decoder_step_int8.onnx` alongside the `fp32` graphs (codebooks remain float32).
- `runtime/inference.py`: ONNX Runtime CPU loader + NumPy RVQ quantize/dequantize.
- Benchmark RTF on **Apple Silicon M-series CPU (single-threaded ONNX Runtime)**.

**Gate:**
- ONNX `encoder_step`/`decoder_step` + NumPy RVQ match PyTorch streaming within `1e-4` (`float32`).
- Single-threaded Apple Silicon CPU RTF `< 0.5` for encode (`< 10 ms/frame`) and `< 0.5` for decode (`< 10 ms/frame`).
- Int8 quantization PESQ/STOI delta measured, reported, and accepted; streaming equivalence passes after quantization.

---

### P8 — Runtime Bitstream & UDP Transport
**Build:**
- `runtime/bitstream/packetizer.py`: implement §2.5 wire format from scratch (split `header.py` only if readability warrants it).
- `runtime/transport/udp_socket.py`: non-blocking UDP socket, `< 1200 B` MTU check, clean close, frame-paced sender (1 packet per `20 ms`, no bursts), and receive loop obeying §2.5 receiver invariants.
- `runtime/transport/network_sim.py`: seeded random loss, burst loss, jitter, reordering, and duplicate injection.
- Counters: `packets_sent`, `packets_received`, `parse_errors`, `dropped_late`, `dropped_duplicate`.

**Gate:**
- `tests/unit/test_packetizer.py` passes: round-trip (`1..8` stages), out-of-range code rejection, truncated/oversized packet rejection, invalid version rejection, and `uint16` `seq_num` wraparound.
- `localhost` UDP loopback delivers 100% of frames in order at 0% loss.
- Fuzzing receiver with random/truncated bytes causes zero crashes and increments `parse_errors`.
- `network_sim.py` produces identical drop/delay schedules for identical seeds.

---

### P9 — Jitter Buffer & PLC
**Build:**
- `runtime/jitter_buffer/buffer.py`: `seq_num`-keyed ring buffer (`3` frames / `60 ms` depth) using modular `uint16` comparison, rejecting late and duplicate frames.
- `runtime/jitter_buffer/playout_clock.py`: monotonic `20 ms` ticker pulling one slot per tick.
- `runtime/jitter_buffer/plc.py`: common PLC interface implementing **v1** (repeat last decoded audio with crossfade) and **v2** (repeat/damp last `z_q` latent fed to `decoder_step`), fading to silence after `3` consecutive missing frames.
- Tested with a deterministic stub codec (no trained weights required).

**Gate (under 5% random loss, 15% random loss, and 5-frame burst loss):**
- Zero stalls or crashes; output emits exactly one `320`-sample frame per clock tick.
- `plc_invocations == missing_slots`; consecutive loss `> 3` produces smooth fade to silence.
- Late packets never overwrite an already-played slot (`dropped_late` increments instead).

---

### P10 — End-to-End Integration & Latency Validation
**Build:**
- `runtime/pipeline.py`: connects `sounddevice` capture/playback (imported lazily inside `pipeline.py` so headless servers without PortAudio can import other `runtime/` modules), `runtime/inference.py`, packetizer, UDP transport, jitter buffer, playout clock, and PLC.
- `scripts/run_realtime_demo.py`: two-process `localhost` demo (supports both live mic/speaker via `sounddevice` and deterministic WAV-file loopback for automated tests).
- Monotonic-timestamp latency harness (sender/receiver `time.monotonic_ns()` keyed by `uint32` `frame_index`).
- Network impairment suite via `network_sim.py` (plus macOS `dnctl`/`pfctl` locally or Linux `tc netem` inside the P11 runtime Docker container).

**Gate:**
- Measured **codec-side delay ≤ 100 ms** (p95 across loopback run).
- 10-minute continuous run at `5%` loss finishes with zero crashes and zero buffer underruns.
- Received-audio `WB-PESQ` and `STOI` reported at `0%`, `5%`, and `15%` packet loss.

---

### P11 — Hardening & Release
**Build:**
- `docs/architecture.md`, `docs/real_time_design.md`, and `docs/model_card.md` (dataset, metrics, bitrate sweep, known limits).
- `docker/Dockerfile.train` (CUDA + PyTorch) and `docker/Dockerfile.runtime` (PyTorch-free runtime image).
- CI running lint, unit tests, block-causality + no-waste tests, streaming equivalence regression test, and deterministic network/jitter-buffer tests.

**Gate:**
- Fresh clone passes `make lint && make test`.
- `docker/Dockerfile.runtime` fails `python -c "import torch"` (`ModuleNotFoundError`) and passes `tests/network/` + WAV loopback.
- Training run is reproducible from a committed config + git SHA + seed.

---

### P12 — Public Demo & Deployment (Hugging Face Space)
**Build:**
- Upload P7 artifacts (`encoder_step.onnx`, `decoder_step.onnx`, `encoder_step_int8.onnx`, `decoder_step_int8.onnx`, `codebooks.npy`, `manifest.json`) plus 2–3 short LibriSpeech `test-clean` (CC BY 4.0) WAV example clips to a dedicated HF Model Repo (`pritishjr/stream-vq-onnx`) so zero weights or audio binaries live in git.
- Root `app.py` (Gradio CPU-only): downloads & caches artifacts + example clips via `huggingface_hub` at startup; accepts mic/upload via `gr.Audio(type="numpy")`, downmixes to mono + resamples to `16 kHz` (`scipy.signal.resample_poly`), caps clips at `10 s`, and runs PyTorch-free `runtime/inference.py` + `network_sim.py` + `buffer.py` + `plc.py`.
- Full diagnostic controls & outputs: RVQ stages (`1..8`), packet loss (`0–15%`), burst-loss toggle, jitter/reordering slider, PLC mode (`Off` / `v1 Audio Repeat` / `v2 Latent Repeat`), precision (`int8` default / `fp32`), deterministic seed; outputs reconstructed audio, stats table (bitrate, encode/decode RTF, simulated codec-side latency, frames lost/late/concealed), and side-by-side waveform + log-mel spectrogram comparison (`matplotlib`).
- Root `requirements.txt` (PyTorch-free, no `sounddevice`: `gradio`, `numpy`, `onnxruntime`, `scipy`, `matplotlib`, `huggingface_hub`), `README.md` YAML frontmatter (`sdk: gradio`, `app_file: app.py`, `python_version: 3.13`), and `.github/workflows/deploy_space.yaml` syncing to HF Space on release tags (`v*`) + manual `workflow_dispatch` via `HF_TOKEN`.

**Gate:**
- Headless smoke test executes `app.py`'s inference handler end-to-end on CPU for both `int8` and `fp32` with zero `torch` and zero `sounddevice` imports.
- CI verifies `requirements.txt` contains neither `torch` nor `sounddevice`.
- Live Hugging Face Space URL verified on free CPU hardware: bundled example clip reconstructs cleanly with playable audio, diagnostic plots, and RTF/latency stats.

---

## 5. Post-MVP Backlog

- Entropy coding of RVQ tokens.
- Adaptive jitter buffer depth & dynamic `stages_present` adaptation under high loss.
- Forward error correction (FEC) & multi-frame packetization (2 frames/packet to halve IPv4+UDP header overhead at +20 ms delay).
- Learned PLC model.
- SRTP encryption, NAT traversal, and congestion control.
- Per-stage heterogeneous codebook sizes (requires protocol v2 header).
- Noisy / multi-speaker robustness & native C++/Rust runtime port.
