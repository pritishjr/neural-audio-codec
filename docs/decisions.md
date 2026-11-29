# Architecture & Design Decisions (`Stream-VQ`)

Authoritative record of locked design decisions for **Stream-VQ** (`rvq_codec`). Consult this log before changing parameters, tensor contracts, causal padding/RF math, quantizer rules, ONNX boundaries, or runtime protocols in [`PLAN.md`](../PLAN.md).

## Decision Index

| ID | Date | Decision | Affects |
|---|---|---|---|
| [D1](#d1-audio--bitrate-specification) | 2026-11-29 | 16 kHz speech-only, `hop=320` (20 ms, 50 Hz), `8×1024`, `D=128`, 4 kbps payload | P1–P10 |
| [D2](#d2-repository-layout-naming--runtime-isolation) | 2026-11-29 | `src/rvq_codec/` + PyTorch-free `runtime/` layout; project name `Stream-VQ` | P0, P8–P11 |
| [D3](#d3-python-version--dependency-separation) | 2026-11-29 | `requires-python >= 3.12`, `.python-version = 3.13`, core runtime vs `[train]`/`[dev]` | P0, P5, P7, P10 |
| [D4](#d4-causal-strided-padding-rule) | 2026-11-29 | `CausalConv` left pad `P = (k - 1)·d + 1 - s` (`K >= s`, `P == 0` guard) | P2, P6 |
| [D5](#d5-block-causality--no-waste-alignment-gate) | 2026-11-29 | Block-causal on hop boundaries (`k * 320`) + no-waste gradient test | P2, P5, P11 |
| [D6](#d6-strided-receptive-field-formula) | 2026-11-29 | Cumulative-stride RF formula (`2,662` samples / `166 ms` default) | P2, P3 |
| [D7](#d7-unified-explicit-state-streaming-layers) | 2026-11-29 | Single `step(x, state)` layer classes; `prev_frame` cache in `CausalConvTranspose` | P2, P6, P7 |
| [D8](#d8-quantizer-update-modes-ste--interface) | 2026-11-29 | EMA default + gradient option in P1, data init, dead-code revival, inline STE, 4-tuple | P1, P4 |
| [D9](#d9-dataset--masked-leading-context) | 2026-11-29 | LibriSpeech `train-clean-100` (CC BY 4.0) + `2,880`-sample masked leading context | P3, P4, P5 |
| [D10](#d10-stage-b-discriminators--quality-targets) | 2026-11-29 | Patch-level MSD + MS-STFT-D; `WB-PESQ >= 3.0`, `STOI >= 0.90` at 4 kbps | P5 |
| [D11](#d11-onnx-export-boundary--target-device) | 2026-11-29 | ONNX `encoder_step`/`decoder_step` + NumPy RVQ; Apple Silicon CPU RTF `< 0.5` | P7, P9, P10 |
| [D12](#d12-wire-timestamp-runtime-stack--network-testing) | 2026-11-29 | `uint32` frame-index `timestamp`, fresh `packetizer.py`, Python + `sounddevice` | P8–P11 |
| [D13](#d13-public-hugging-face-space-demo--artifact-hosting) | 2026-11-30 | Root Gradio `app.py` Space (CPU-only, `requirements.txt`), HF Model Repo weights/examples, tag-triggered sync | P7, P10, P12 |

---

## D1. Audio & Bitrate Specification
- **Decision:** Lock sample rate to `16 kHz` (speech-only), `hop = 320` (`strides = (2, 4, 5, 8)` → `20 ms` frame, `50 Hz`), `N = 8` stages, `K = 1024` (`10 bits/code`), `D = 128`, yielding `4.0 kbps` payload bitrate (`80 bits × 50 Hz`).
- **Reason:** Resolves the mismatch between early code comments (`24 kHz` / `13.33 ms`) and `PLAN.md` (`16 kHz` / `20 ms`). `16 kHz` cuts training compute, matches native LibriSpeech without resampling, and aligns directly with wideband PESQ/STOI evaluation.

## D2. Repository Layout, Naming & Runtime Isolation
- **Decision:** Migrate the flat root prototype (`model.py`, `encoder/`, `decoder/`, `quantizer/`, `GAN/`, `losses/`, `convolution/`) into `src/rvq_codec/`, `runtime/`, `configs/`, `scripts/`, `tests/{unit,integration,network}`, and `docs/`. Standardize project naming to **Stream-VQ** (package `rvq_codec`), retiring `Residua` and uppercase `GAN/`.
- **Reason:** Enforces a hard packaging boundary so `runtime/` ships without PyTorch, eliminates implicit namespace-package ambiguity (missing `__init__.py`), and separates unit, integration, and network test suites cleanly.

## D3. Python Version & Dependency Separation
- **Decision:** Set `requires-python = ">=3.12"` and `.python-version = "3.13"` (already installed locally). Place runtime-only packages (`numpy`, `onnxruntime`, `sounddevice`) in `[project.dependencies]`, training/eval packages (`torch`, `torchaudio`, `pyyaml`, `wandb`, `pesq`, `pystoi`, `onnx`, `onnxscript`) in `[project.optional-dependencies].train`, and tooling (`pytest`, `ruff`, `mypy`, `pre-commit`) in `dev`.
- **Reason:** `pyproject.toml` previously pinned `>=3.14` in a single flat list, risking missing C-extension wheels (notably `pesq` and `onnxruntime`) and pulling PyTorch into the runtime environment. (If `pesq` lacks a Python 3.13 arm64 wheel during P0/P5 setup, fall back `.python-version` to `3.12` via `uv`.)

## D4. Causal Strided Padding Rule
- **Decision:** Set `CausalConv.causal_padding = (k - 1) * d + 1 - s` with `assert K >= s` (where `K = (k - 1) * d + 1`). Guard `P == 0` (`1×1` convs require zero padding and carry no streaming state). Keep `CausalConvTranspose` right-trim of `k - s` samples.
- **Reason:** Previous padding `(k - 1) * d` wasted `s - 1` samples per strided layer; compounded across `[2, 4, 5, 8]`, latent frame `j` saw only the first sample of its 320-sample block and left 319 samples for frame `j + 1`, forcing the decoder to extrapolate 20 ms of unseen audio. `P = K - s` (EnCodec/SEANet causal striding) preserves exact output length `T / s` with zero wasted samples and leaves stride-1 layers unchanged.

## D5. Block-Causality & No-Waste Alignment Gate
- **Decision:** Define codec causality as **block-causal with one hop (`320` samples / `20 ms`) of algorithmic delay**: perturbing `x[:, :, t:]` at any hop-aligned `t = k * 320` leaves `x_hat[:, :, :t]` bit-identical (`torch.equal`). Pair this in P2 with a **no-waste test** verifying latent frame `j` depends on input sample `(j + 1) * 320 - 1` and has zero gradient w.r.t. `(j + 1) * 320`.
- **Reason:** Strict intra-frame sample causality is incompatible with a 320-sample hop without adding an extra 20 ms of hidden delay. Block-causality matches the 20 ms frame-accumulation budget in `PLAN.md` §2.2.

## D6. Strided Receptive Field Formula
- **Decision:** Compute encoder receptive field in `streaming/receptive_field.py` using:
  $$RF = 1 + \sum_l (k_l - 1)\, d_l \prod_{i < l} s_i$$
- **Reason:** Draft 1's unstrided formula `1 + sum(d_l * (k_l - 1))` yields `146` samples for the default encoder when the true gradient-measured receptive field is **`2,662` samples** (`166 ms` at `16 kHz`). The cumulative-stride formula matches measured impulse/gradient spans exactly.

## D7. Unified Explicit-State Streaming Layers
- **Decision:** Implement offline and streaming execution inside one layer set (`models/conv.py`) via explicit state tensors: `step(x, state) -> (y, next_state)` with `forward(x) = step(x, init_state(B))[0]`. Retire separate `streaming/causal_conv.py` mirror classes and avoid hidden mutable layer buffers.
  - `CausalConv`: caches last `P = K - s` input samples (`cat(state, x)[..., -P:]`; stateless when `P == 0`).
  - `CausalConvTranspose` (`k = 2s`): caches last `1` input frame (`zeros` at `t = 0`), runs `conv_transpose(cat(prev_frame, x))`, and slices `[..., s : s + L * s]`.
- **Reason:** Eliminates code/weight drift between P2 and P6, guarantees offline/streaming equivalence by construction, exposes explicit state tensor shapes for P7 ONNX export, and avoids the overlap-add double-bias bug in `CausalConvTranspose` (PyTorch adds bias once per output index, so slicing the middle `L * s` samples is bit-exact from chunk 0).

## D8. Quantizer Update Modes, STE & Interface
- **Decision:** Build both `ema` (default) and `gradient` codebook update modes in P1 (selectable via config), paired with first-batch data initialization and dead-code revival. Keep STE inline in `residual_vq.py` (drop separate `straight_through.py`), detach per-stage outputs during residual subtraction, and apply a single final STE (`z + (z_q_acc - z).detach()`). Return the 4-tuple `(z_q, codes, aux_loss, stats)` with argument `num_active_stages`.
- **Reason:** Plain gradient-descent VQ under AdamW is prone to codebook collapse in neural audio codecs; defaulting to EMA + data init + dead-code revival matches SoundStream/EnCodec/Mimi while keeping gradient mode available and verified by unit tests. Inline single-pass STE preserves a `1×` Jacobian w.r.t. `z` while allowing every active stage's commitment loss to train the encoder.

## D9. Dataset & Masked Leading Context
- **Decision:** Standardize on **LibriSpeech `train-clean-100`** (CC BY 4.0) with official speaker-disjoint `dev-clean` (validation) and `test-clean` (test) splits. Prepend `2,880` samples (`9 × hop = 180 ms`) of leading context to every training crop and mask those samples out of reconstruction/adversarial losses.
- **Reason:** Native `16 kHz` speech with explicit speaker IDs and permissive CC BY 4.0 licensing; `2,880` samples strictly exceeds the `2,662`-sample encoder receptive field so every scored sample sees full past context without zero-padding edge artifacts.

## D10. Stage B Discriminators & Quality Targets
- **Decision:** Replace the single-scale global-pooled `NonCausalDiscriminator` with a **patch-level Multi-Scale Waveform Discriminator (MSD)** plus a **Multi-Resolution STFT Discriminator (MS-STFT-D)**. Set Stage B acceptance targets on `test-clean` at `4 kbps` (`8` stages) to **`WB-PESQ >= 3.0`** and **`STOI >= 0.90`**, with smooth degradation across `1..8` stages. Expand Stage A multi-scale STFT FFT sizes to `(128, 256, 512, 1024, 2048)` plus waveform L1.
- **Reason:** Global pooling misses localized spectral/phase artifacts; combining patch-level MSD and MS-STFT-D suppresses metallic speech buzz at zero inference cost (discriminators are discarded before P7 export).

## D11. ONNX Export Boundary & Target Device
- **Decision:** Strip `weight_norm` parametrizations (`remove_parametrizations`) before exporting `encoder_step.onnx` (`(audio, *state) -> (z, *state)`) and `decoder_step.onnx` (`(z_q, *state) -> (audio, *state)`). Export codebooks separately as float32 `codebooks.npy` and run RVQ quantize/dequantize in NumPy inside `runtime/inference.py`. Target **Apple Silicon M-series CPU (single-threaded ONNX Runtime CPU)** for `RTF < 0.5` on both encode and decode; apply int8 weight quantization to conv weights only.
- **Reason:** Keeping RVQ lookup in NumPy avoids dynamic stage-count control flow in ONNX, prevents int8 quantization from corrupting codebook nearest-neighbor distances, and lets PLC v2 damp/interpolate `z_q` directly before `decoder_step` (~0.1 ms overhead per frame).

## D12. Wire Timestamp, Runtime Stack & Network Testing
- **Decision:** Keep the Python + ONNX Runtime + `sounddevice` stack for the MVP runtime. Lock wire header `timestamp` to `uint32` frame index (`0, 1, 2, ...`) and implement `runtime/bitstream/packetizer.py` cleanly from the §2.5 spec (no pre-existing draft in repo). Measure loopback latency in P10 via monotonic sender/receiver timestamps (`time.monotonic_ns()`) keyed by `frame_index`. Run deterministic impairment tests with `network_sim.py`, using macOS `dnctl`/`pfctl` locally or Linux `tc netem` inside `docker/Dockerfile.runtime` for OS-level impairment tests.
- **Reason:** Frame-index timestamps eliminate clock-drift ambiguity against jitter-buffer slots (wrapping only after ~2.7 years at 50 Hz); `sounddevice` delivers zero-copy float32 NumPy callbacks at `320`-sample blocks on macOS; and noting `dnctl`/`pfctl` vs `tc netem` avoids a Linux-only surprise on Apple Silicon.

## D13. Public Hugging Face Space Demo & Artifact Hosting
- **Decision:** Deploy a public, free CPU-only Gradio proof-of-work Space in **P12** by placing `app.py`, `requirements.txt` (PyTorch-free, no `sounddevice`), and `README.md` YAML frontmatter (`sdk: gradio`, `app_file: app.py`, `python_version: 3.13`) at the repo root so GitHub mirrors directly to Hugging Face Spaces via a release-tag (`v*`) / `workflow_dispatch` GitHub Action (`.github/workflows/deploy_space.yaml`). Host exported `fp32` + `int8` ONNX graphs, `codebooks.npy`, `manifest.json`, and 2–3 LibriSpeech `test-clean` (CC BY 4.0) WAV example clips on a separate HF Model Repo (`pritishjr/stream-vq-onnx`) fetched via `huggingface_hub` at startup. Keep `sounddevice` lazily imported inside `runtime/pipeline.py` only so headless servers without PortAudio never fail on `import runtime`. Preprocess mic/uploaded clips to 16 kHz mono via `scipy.signal.resample_poly` with a 10 s cap, and expose full diagnostics (RVQ stages `1..8`, packet loss `0–15%`, burst-loss toggle, jitter/reordering slider, PLC mode `Off / v1 / v2`, `int8` default / `fp32` precision toggle, stats table, and side-by-side waveform/log-mel spectrogram comparison via `matplotlib`).
- **Reason:** Keeps the git repository lightweight with zero model or audio binaries, proves end-to-end PyTorch-free CPU inference + network impairment resilience interactively to any reviewer with one click, and prevents headless Linux PortAudio crashes by isolating `sounddevice` to the live audio pipeline.
