# Stream-VQ Architecture

Stream-VQ is a strictly causal neural speech codec for `16 kHz` mono audio operating on `20 ms` (`320`-sample) frames with variable-bitrate Residual Vector Quantization (`0.5–4.0 kbps`).

## End-to-End Topology

```text
x (B, 1, T) [16 kHz, T % 320 == 0]
  │
  ▼  CausalEncoder (strides 2, 4, 5, 8 → hop = 320; C: 32 → 64 → 128 → 256 → 512 → D=128)
z (B, 128, T/320) [50 Hz latent frames]
  │
  ▼  ResidualVQ (N = 8 stages, K = 1024 entries/stage, 10 bits/code, EMA + dead-code revival)
z_q (B, 128, T/320), codes (B, T/320, N_active)
  │
  ▼  CausalDecoder (mirror strides 8, 5, 4, 2 → hop = 320; C: 512 → 256 → 128 → 64 → 32 → 1)
x_hat (B, 1, T)
```

## Causality & Streaming State Design

All temporal layers live in [`src/rvq_codec/models/conv.py`](../src/rvq_codec/models/conv.py) and share a unified explicit-state interface (`state_shape`, `init_state`, `step(x, state) -> (y, next_state)`):

- **Block-causality (`P = K - s`):** Every `CausalConv` pads on the left by `P = K_eff - s` (requiring `K_eff >= s`), guaranteeing exact zero future lookahead across `320`-sample hop boundaries and zero wasted samples (latent frame `j` depends on samples up to `(j + 1) * 320 - 1` and has exact zero gradient from `(j + 1) * 320`).
- **Causal transposed convolution (`CausalConvTranspose`):** Uses `kernel_size = 2 * s, stride = s`, caches the previous input frame (`prev_frame`), concatenates `[prev_frame, x]`, runs unpadded `ConvTranspose1d`, and slices `[..., s : s + L * s]`.
- **Receptive field:** Computed analytically in [`src/rvq_codec/streaming/receptive_field.py`](../src/rvq_codec/streaming/receptive_field.py) and verified against gradient span: **`2,662` samples (`166.4 ms`)** for the default config (`strides=(2, 4, 5, 8)`, `dilations=(1, 3, 9)`).
- **Training leading context:** Training clips prepend `2,880` samples (`9 × hop`, exceeding the `2,662`-sample RF) excluded from reconstruction and adversarial losses via `loss_mask`, eliminating zero-padding boundary bias.
- **Offline/streaming equivalence:** [`StreamingCodecWrapper`](../src/rvq_codec/streaming/streaming_wrapper.py) manages flat state lists matching the ONNX contract. CI verifies `< 1e-5` (`float32`) max absolute difference between `Codec.forward` and chunked `encode_step` → RVQ → `decode_step` across chunk sizes `{320, 640, 960}`.

## Quantizer (RVQ)

Implemented in [`src/rvq_codec/models/quantizer/`](../src/rvq_codec/models/quantizer/):

- **8 stages × 1,024 codes × 128 dims** (`10 bits/code`, `50 Hz` frame rate): `0.5 kbps` per active stage (`4.0 kbps` at `N = 8`).
- **EMA updates (`CodebookEMA`):** First-batch data initialization, Laplace-smoothed exponential moving average (`decay = 0.99`), and dead-code revival after `dead_code_patience = 50` unused batches.
- **Straight-through estimator:** `z_q_raw.detach() + (z - z.detach())` with `1×` Jacobian; quantizer math stays in `float32` under `bf16` AMP.
- **Quantizer dropout:** During training, `num_active_stages` is sampled uniformly from `[1, 8]` per batch so one model serves `0.5–4.0 kbps` without retraining.

## Two-Stage Training

- **Stage A (Reconstruction):** [`StageATrainer`](../src/rvq_codec/training/trainer.py) + [`configs/training/stage_a_reconstruction.yaml`](../configs/training/stage_a_reconstruction.yaml). Multi-scale STFT loss at 16 kHz FFTs `(128, 256, 512, 1024, 2048)` (silence-safe `power=2` + `sqrt(spec + 1e-12)`) + waveform L1 + commitment loss.
- **Stage B (Adversarial):** [`StageBTrainer`](../src/rvq_codec/training/stage_b.py) + [`configs/training/stage_b_adversarial.yaml`](../configs/training/stage_b_adversarial.yaml). Initializes generator from Stage A and trains jointly against `CodecDiscriminator` (`7.51M` params: 3-scale patch MSD + 4-resolution 2D complex MS-STFT-D) using hinge adversarial + L1 feature-matching losses.

## ONNX Export & Runtime Split

[`src/rvq_codec/export/onnx_export.py`](../src/rvq_codec/export/onnx_export.py) strips `weight_norm` parametrizations, verifies `< 1e-5` streaming parity, and exports:

| Artifact | Contents | Precision |
|---|---|---|
| `encoder_step.onnx` / `encoder_step_int8.onnx` | `(audio_chunk, *enc_states) -> (z, *next_enc_states)` | FP32 / dynamic QUInt8 conv weights |
| `decoder_step.onnx` / `decoder_step_int8.onnx` | `(z_q, *dec_states) -> (audio_chunk, *next_dec_states)` | FP32 / dynamic QUInt8 conv weights |
| `codebooks.npy` | `(N, K, D)` RVQ codebook tensor | FP32 |
| `manifest.json` | Protocol version, `sample_rate`, `hop`, `N`, `K`, `D`, `bits_per_code`, state shapes, `checkpoint_commit` | JSON |

Everything under [`runtime/`](../runtime/) is strictly PyTorch-free (enforced in CI by `tests/unit/test_runtime_isolation.py` and `docker/Dockerfile.runtime`).
