# Neural-Audio Codec — Repository Audit & Vision Report

> **Audit Date:** 2026-11-30 (updated after P0 foundation & tooling migration)
> **Repository Root:** `Neural-Audio-Codec` (Project: **Stream-VQ**, package `rvq_codec`)
> **Audit Scope:** All source, test, config, and scaffold files in the repository, verified against `make lint` (`ruff` + `mypy`, 0 issues) and `make test` (`15/15` passing in `1.88s`).
> **Authoritative Plan & Decisions:** See [`PLAN.md`](PLAN.md) and [`docs/decisions.md`](docs/decisions.md) (D1–D12).

---

## 1. Executive Summary & Health Scorecard

**Overall Status: P0 Foundation Complete (`src/rvq_codec/` + PyTorch-free `runtime/` Packaging Verified; Ready for P1–P11)**

All original syntax, shape, and gradient bugs are resolved, and **P0 (Foundation & Tooling)** is complete: the prototype modules live under `src/rvq_codec/`, the package installs cleanly without `[train]` so `runtime/` has zero `torch` dependency, Python is pinned to `3.13` (`requires-python >= 3.12`), typed YAML config loading + seeding + logging live under `src/rvq_codec/utils/`, and `make lint` + `make test` pass (`15/15`).

What remains is executing **P1–P11** in [`PLAN.md`](PLAN.md): EMA/data-init/dead-code RVQ (P1), `P = K - s` causal padding + explicit-state streaming + RF module (P2/P6), LibriSpeech 16 kHz pipeline (P3), Stage A/B training & multi-scale/STFT discriminators (P4–P5), ONNX export (P7), and the UDP streaming runtime (P8–P11).

### Issue Count Summary

| Severity | Remaining | Resolved | Key Remaining Items |
|---|---:|---:|---|
| **Blocker (Syntax / Import Crash)** | **0** | 5 | — |
| **Critical (Runtime Crash / Broken Math / Zero Gradients)** | **0** | 13 | — |
| **Major (Incomplete Subsystems / ML Quality Gaps)** | **5** | 2 | Empty `README.md`; empty `runtime/` (`pipeline.py`, `bitstream/`, `jitter_buffer/`, `transport/`); single-step prototype `scripts/train.py` (replaced in P4); gradient-descent VQ without EMA/dead-code reset (P1); single-scale global-pooled discriminator (P5) |
| **Minor / Hygiene** | **2** | 10 | Redundant `nn.Sequential` in `NonCausalDiscriminator` (replaced in P5); `.vscode/settings.json` local `pip` setting (gitignored) |

---

## 2. Target Architecture (Locked by [`docs/decisions.md`](docs/decisions.md))

> **Build Stream-VQ: an end-to-end, block-causal, low-latency, variable-bitrate (VBR) `16 kHz` neural speech codec (`src/rvq_codec/`) paired with a PyTorch-free real-time UDP streaming runtime (`runtime/`).**

### Intended System Architecture

```mermaid
flowchart LR
    subgraph Sender["Sender / Causal Encoder Side"]
        A["Raw Speech Waveform\n(B, 1, T) @ 16 kHz"] --> B["Causal Encoder\nConv1d + Dilated ResBlocks\nstrides: 2, 4, 5, 8\nhop = 320 (20 ms)"]
        B --> C["Residual Vector Quantizer\n8 stages x 1024 entries\n10 bits/stage (VBR: 0.5-4.0 kbps)"]
        C -.-> BS["runtime/bitstream/\nToken Packing & Framing"]
        BS -.-> TR["runtime/transport/\nUDP Packet Transport"]
    end

    subgraph Receiver["Receiver / Causal Decoder Side"]
        TR -.-> JB["runtime/jitter_buffer/\nJitter Buffer & PLC"]
        JB -.-> D["Causal Decoder\nTransposed Convs + ResBlocks\nstrides: 8, 5, 4, 2"]
        C --> D
        D --> OUT["Reconstructed Speech\n(B, 1, T)"]
    end

    subgraph Training["Training-Only Objectives"]
        OUT --> DISC["Patch MSD + MS-STFT-D\n(src/rvq_codec/models/discriminator.py)\nLogits + Feature Maps"]
        A --> DISC
        DISC --> HINGE["Hinge GAN Loss +\nFeature Matching L1"]
        OUT --> MSSTFT["Multi-Scale STFT + Wave L1\n(128..2048 FFTs)"]
        A --> MSSTFT
        C --> VQLOSS["VQ EMA/Gradient +\nCommitment MSE Loss"]
    end
```

### Locked Technical Specifications (Single Source of Truth: [`PLAN.md`](PLAN.md) §2.2)

| Parameter | Locked Value | Implication |
|---|---|---|
| **Sample Rate** | `16 kHz` (D1) | Speech-only; matches native LibriSpeech `train-clean-100` and WB-PESQ/STOI |
| **Downsampling Strides** | `(2, 4, 5, 8)` | Total hop size `H = 2 × 4 × 5 × 8 = 320` samples |
| **Frame Rate / Algorithmic Latency** | `16,000 / 320 = 50 Hz` (`20 ms` / frame) | Block-causal with 1 hop algorithmic delay (D5) |
| **Latent Dimension (`D`)** | `128` | Compact frame embedding fed into RVQ |
| **RVQ Configuration** | `8` stages × `1024` entries (`10 bits` / stage) | `50 frames/s × 10 bits × N stages` → **`0.5 kbps` (1 stage) to `4.0 kbps` (8 stages)** VBR |
| **Causality Strategy** | Left-only causal padding `P = (k - 1)·d + 1 - s` in P2 (D4); non-causal discriminators during Stage B training | Zero future lookahead beyond 1 frame at inference |
| **Training Objective** | Stage A: Multi-Scale STFT + waveform L1 + RVQ aux loss; Stage B: + Hinge GAN + Feature Matching L1 | Clean reconstruction baseline before adversarial fine-tuning |
| **Runtime Stack** | `runtime/` (`numpy`, `onnxruntime`, `sounddevice`, stdlib only) | Strictly PyTorch-free, verified by CI & AST test |

---

## 3. Automated Check Results

Verified live via `make lint && make test`:
- `uv run ruff check src runtime scripts tests`: **0 errors**
- `uv run mypy src runtime scripts`: **0 issues across 20 source files**
- `uv run pytest`: **15/15 tests passed in 1.88s**
- Clean runtime-only venv install (without `[train]`): installs `9` packages, imports `runtime`, and confirms `torch` is absent.

### Master File & Directory Matrix

| Path | Lines | Automated Check | Verdict |
|---|---:|---|---|
| [`src/rvq_codec/models/codec.py`](src/rvq_codec/models/codec.py) | 56 L | Round-trip, causality, & VBR tests pass | **Healthy (P2 updates pending)** |
| [`src/rvq_codec/models/conv.py`](src/rvq_codec/models/conv.py) | 107 L | Causality, length, & channel-skip tests pass | **Healthy (P2 padding/step pending)** |
| [`src/rvq_codec/models/encoder.py`](src/rvq_codec/models/encoder.py) | 73 L | Tested via `Codec` round-trip & causality | **Healthy (P2 step pending)** |
| [`src/rvq_codec/models/decoder.py`](src/rvq_codec/models/decoder.py) | 70 L | Tested via `Codec` round-trip & causality | **Healthy (P2 step pending)** |
| [`src/rvq_codec/models/quantizer/vq_layer.py`](src/rvq_codec/models/quantizer/vq_layer.py) | 44 L | `cdist` match, non-contiguous, & grad tests pass | **Healthy (EMA/revival in P1)** |
| [`src/rvq_codec/models/quantizer/residual_vq.py`](src/rvq_codec/models/quantizer/residual_vq.py) | 58 L | `1×` STE Jacobian, per-stage grads, & validation pass | **Healthy (4-tuple/stats in P1)** |
| [`src/rvq_codec/models/discriminator.py`](src/rvq_codec/models/discriminator.py) | 90 L | Tested via trainer step | **Healthy (MSD + MS-STFT-D in P5)** |
| [`src/rvq_codec/losses/adversarial.py`](src/rvq_codec/losses/adversarial.py) | 29 L | Hinge sign, grad direction, & empty-list guard pass | **Healthy** |
| [`src/rvq_codec/losses/reconstruction.py`](src/rvq_codec/losses/reconstruction.py) | 79 L | Scalar, stereo, gradient, & silence stability pass | **Healthy (16 kHz FFTs/mask in P4)** |
| [`src/rvq_codec/utils/config.py`](src/rvq_codec/utils/config.py) | 65 L | Valid YAML, nested dataclasses, unknown/missing key rejection pass | **Healthy** |
| [`src/rvq_codec/utils/seed.py`](src/rvq_codec/utils/seed.py) | 18 L | Deterministic Python/NumPy/PyTorch seeding passes | **Healthy** |
| [`src/rvq_codec/utils/logging.py`](src/rvq_codec/utils/logging.py) | 16 L | Idempotent stderr logger passes | **Healthy** |
| [`scripts/train.py`](scripts/train.py) | 91 L | `parse_args` & single `training_step` pass | **Prototype (replaced in P4)** |
| [`tests/unit/test_codec.py`](tests/unit/test_codec.py) | 166 L | `8/8` unit tests pass | **Healthy** |
| [`tests/unit/test_utils.py`](tests/unit/test_utils.py) | 75 L | `6/6` config/seed/logging tests pass | **Healthy** |
| [`tests/unit/test_runtime_isolation.py`](tests/unit/test_runtime_isolation.py) | 20 L | `1/1` AST isolation guard passes | **Healthy** |
| [`runtime/__init__.py`](runtime/__init__.py) / [`runtime/pipeline.py`](runtime/pipeline.py) | 0 L | Importable without `torch` | **Stub (P8–P10)** |
| `runtime/{bitstream,jitter_buffer,transport}/` | — | Empty directories | **Unimplemented (P8–P9)** |
| [`pyproject.toml`](pyproject.toml) / [`uv.lock`](uv.lock) / [`.python-version`](.python-version) | 56 L | `requires-python >= 3.12`, pinned `3.13`, split core/`[train]`/`[dev]` | **Healthy** |
| [`Makefile`](Makefile) / [`.pre-commit-config.yaml`](.pre-commit-config.yaml) / [`.github/workflows/ci.yaml`](.github/workflows/ci.yaml) | — | `make lint` & `make test` green | **Healthy** |
| [`.gitignore`](.gitignore) | 27 L | Covers caches, `data/`, `checkpoints/`, `wandb/`, `*.pt`/`*.ckpt` | **Healthy** |
| [`README.md`](README.md) | 0 L | Empty file | **Pending (P11)** |

---

## 4. Component Status Notes

- **Core codec (`src/rvq_codec/models/{codec,conv,encoder,decoder}.py`):** Prototype forward/backward passes, shape symmetry, and causality are verified. P2 will switch `CausalConv` left-padding to `P = K - s` (D4), add unified explicit-state `step(x, state)` (D7), and add `src/rvq_codec/streaming/receptive_field.py` (D6).
- **Quantizer (`src/rvq_codec/models/quantizer/{vq_layer,residual_vq}.py`):** Gradient-descent VQ with `1×` inline STE passes unit tests; marked `# shortcut: gradient-descent codebook without EMA/dead-code reset; upgraded in P1`. P1 adds EMA updates (default), first-batch data init, dead-code revival, and 4-tuple stats output (D8).
- **Losses & Discriminator (`src/rvq_codec/losses/`, `src/rvq_codec/models/discriminator.py`):** Hinge, feature-matching, and MS-STFT math are verified. P4 expands MS-STFT FFTs to `(128..2048)` + waveform L1 + leading-context masking; P5 replaces single-scale `NonCausalDiscriminator` with patch-level MSD + MS-STFT-D (D10).
- **Training (`scripts/train.py`):** Prototype single-step `RVQTRAINER` works and is unit-tested; full Stage A/B training loop, DataLoader, checkpointing, and `wandb` logging belong to P3–P5.
- **Utilities (`src/rvq_codec/utils/{config,seed,logging}.py`):** Typed dataclass YAML loader rejecting unknown/missing keys, reproducible RNG seeding, and idempotent logging are implemented and tested.

---

## 5. Remaining Cross-Cutting Gaps (Tracked in [`PLAN.md`](PLAN.md))

1. **Quantizer Collapse Protection (P1):** Add EMA updates, first-batch data initialization, and dead-code revival.
2. **Causal Strided Padding & Explicit-State Streaming (P2 / P6):** Apply `P = K - s` (D4) and `step(x, state)` (D7) so offline and chunked streaming match within `1e-5`.
3. **Training Stack & Multi-Scale Discriminators (P3–P5):** Add LibriSpeech 16 kHz manifests/DataLoader with `2,880`-sample masked context, Stage A reconstruction training, and Stage B patch MSD + MS-STFT-D adversarial training.
4. **ONNX Export & Real-Time UDP Runtime (P7–P11):** Export `encoder_step.onnx` / `decoder_step.onnx` + `codebooks.npy`, build `runtime/` (`bitstream`, `transport`, `jitter_buffer`, `inference`, `pipeline`), and add release docs (`README.md`, `docs/{architecture,real_time_design,model_card}.md`).

---

## 6. Completed Remediation & Active Roadmap

- [x] **Original P0–P2 Audit Fixes:** Resolved all 5 syntax/import blockers and 13 critical tensor-shape/math/gradient bugs across encoder, decoder, convblocks, VQ/RVQ, discriminator, losses, and prototype trainer.
- [x] **Plan P0 — Foundation & Tooling:** Migrated modules into `src/rvq_codec/` and `tests/unit/`, removed stale root packages, updated `pyproject.toml`/`.python-version`/`.gitignore`, added `Makefile`/pre-commit/CI, implemented `utils/{config,seed,logging}.py`, and verified `make lint`, `make test` (`15/15`), and PyTorch-free `runtime` installation.
- [ ] **Plan P1–P11:** Follow the gated phases in [`PLAN.md`](PLAN.md).
