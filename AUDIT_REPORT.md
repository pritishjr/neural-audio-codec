# Neural-Audio Codec — Repository Audit & Vision Report

> **Audit Date:** 2026-11-29 (updated after P0–P2 fixes & repo relocation)  
> **Repository Root:** `Neural-Audio-Codec` (`main` @ `447cdec`, with uncommitted working-tree changes)  
> **Audit Scope:** All source, test, config, and scaffold files in the repository, verified against `.venv/bin/python -m unittest discover -s tests -v` (`8/8` passing).

---

## 1. Executive Summary & Health Scorecard

**Overall Status: Runnable Core Prototype (Core Codec, Losses, & Single-Step Trainer Verified; Full Training Loop & Streaming Runtime Pending)**

All **P0 blockers** and **P1/P2 critical math, shape, and gradient bugs** from the initial 2026-11-28 audit have been resolved, the repository and `.venv` have been moved out of OneDrive to `/Users/pritish/REPOS/Neural-Audio-Codec`, and an automated unit test suite ([tests/test_codec.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/tests/test_codec.py)) now verifies end-to-end forward/backward passes, causality, VBR stage selection, codebook gradients, loss signs, and a single adversarial training step.

What remains before real training and real-time deployment are **architectural completeness items**: dataset/DataLoader/checkpointing in `scripts/train.py`, EMA/dead-code protection in `VectorQuantizer`, multi-scale/STFT discriminators, stateful conv caching + streaming subsystems under `runtime/`, and repo packaging/docs hygiene.

### Issue Count Summary

| Severity | Remaining | Resolved Since 2026-11-28 | Key Remaining Items |
|---|---:|---:|---|
| **Blocker (Syntax / Import Crash)** | **0** | 5 | — |
| **Critical (Runtime Crash / Broken Math / Zero Gradients)** | **0** | 13 | — |
| **Major (Incomplete Subsystems / ML Quality Gaps)** | **5** | 2 | Empty `README.md`; empty `runtime/` (`pipeline.py`, `bitstream/`, `jitter_buffer/`, `transport/`); single-step-only `scripts/train.py` (no `DataLoader`/checkpointing/CLI loop); gradient-descent VQ without EMA/dead-code reset; single-scale global-pooled discriminator |
| **Minor / Hygiene** | **6** | 6 | Missing `__init__.py` in 6 packages; redundant `nn.Sequential` + uppercase `GAN` package; placeholder `pyproject.toml` description & missing build/dev config (`pytest` not installed); `.gitignore` missing `wandb/` & checkpoints; `.vscode/settings.json` sets `pip` instead of `uv`; uncommitted working-tree fixes |

---

## 2. What We Are Trying to Achieve

Synthesizing the codebase architecture, inline comments, module names, directory scaffolds, and dependencies reveals a clear engineering goal:

> **Build an end-to-end, causal, low-latency, variable-bitrate (VBR) Neural Audio Codec with a real-time streaming transport stack — compressing raw 24 kHz audio into discrete multi-stage tokens for low-latency transmission over packet networks and reconstructing high-fidelity audio on the receiver.**

### Intended System Architecture

```mermaid
flowchart LR
    subgraph Sender["Sender / Causal Encoder Side"]
        A["Raw Audio Waveform\n(B, 1, T) @ 24 kHz"] --> B["Causal Encoder\nConv1d + Dilated ResBlocks\nstrides: 2, 4, 5, 8\nhop = 320 (13.33 ms)"]
        B --> C["Residual Vector Quantizer\n8 stages x 1024 entries\n10 bits/stage (VBR: 0.75-6.0 kbps)"]
        C -.-> BS["runtime/bitstream/\nToken Packing & Framing"]
        BS -.-> TR["runtime/transport/\nPacketized Network Transport"]
    end

    subgraph Receiver["Receiver / Causal Decoder Side"]
        TR -.-> JB["runtime/jitter_buffer/\nJitter & Packet Loss Buffering"]
        JB -.-> D["Causal Decoder\nTransposed Convs + ResBlocks\nstrides: 8, 5, 4, 2"]
        C --> D
        D --> OUT["Reconstructed Audio\n(B, 1, T)"]
    end

    subgraph Training["Training-Only Objectives"]
        OUT --> DISC["Non-Causal 1D Discriminator\n(GAN/discriminator.py)\nLogits + Feature Maps"]
        A --> DISC
        DISC --> HINGE["Hinge GAN Loss +\nFeature Matching L1"]
        OUT --> MSSTFT["Multi-Scale STFT Loss\n(512 / 1024 / 2048)\nSpectral Conv + Log-Mag L1"]
        A --> MSSTFT
        C --> VQLOSS["VQ Codebook +\nCommitment MSE Loss"]
    end
```

### Target Technical Specifications (Inferred from Code & Comments)

| Parameter | Value in Code | Implication |
|---|---|---|
| **Sample Rate** | 24 kHz ([encoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py#L28) comment) | Standard wideband/speech+audio codec rate (matches EnCodec 24 kHz & Mimi) |
| **Downsampling Strides** | `(2, 4, 5, 8)` | Total hop size `H = 2 × 4 × 5 × 8 = 320` samples |
| **Frame Rate / Algorithmic Latency** | `24,000 / 320 = 75 Hz` (`13.33 ms` / frame) | Low-latency streaming frame duration; strict causality prevents future lookahead |
| **Latent Dimension (`D`)** | `128` | Compact frame embedding fed into RVQ |
| **RVQ Configuration** | `8` stages × `1024` codebook entries (`10 bits` / stage) | `75 frames/s × 10 bits × N stages` → **0.75 kbps (1 stage) up to 6.0 kbps (8 stages)** Variable Bitrate (VBR) |
| **Causality Strategy** | Left-only causal padding `(k - 1) * d` in Encoder/Decoder; **non-causal** discriminator during training | Zero future lookahead at inference while giving the generator rich bidirectional phase/temporal feedback during training |
| **Training Objective** | Multi-Scale STFT (spectral convergence + log-magnitude L1) + Adversarial Hinge Loss + Feature Matching L1 + VQ Codebook/Commitment MSE | Standard SoundStream / EnCodec perceptual + adversarial reconstruction objective |
| **Planned Runtime Stack** | `runtime/pipeline.py`, `runtime/bitstream/`, `runtime/transport/`, `runtime/jitter_buffer/` | Real-time streaming audio pipeline (encode → pack bitstream → transmit packets → absorb network jitter → decode) |
| **Experiment Tracking** | `wandb>=0.28.1` in [pyproject.toml](file:///Users/pritish/REPOS/Neural-Audio-Codec/pyproject.toml#L11) | Planned training metrics & audio reconstruction logging |

---

## 3. Automated Check Results

Verified live via `.venv/bin/python -m unittest discover -s tests -v`: **8/8 tests passed in 5.42s** (note: `pytest` is not installed in `.venv`).

### Master File & Directory Matrix

| Path | Git Status | Lines / Size | Automated Check | Verdict |
|---|---|---:|---|---|
| [model.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py) | Modified (Uncommitted) | 76 L / 2,184 B | Imports & round-trip/causality/VBR tests pass | **Healthy** |
| [convolution/convblocks.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py) | Modified (Uncommitted) | 126 L / 3,502 B | Causality, length, & mismatched-channel tests pass | **Healthy** |
| [encoder/encoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py) | Modified (Uncommitted) | 96 L / 2,689 B | Tested via `Codec` round-trip & causality | **Healthy** |
| [decoder/decoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py) | Modified (Uncommitted) | 83 L / 2,209 B | Tested via `Codec` round-trip & causality; mode `0o644` | **Healthy** |
| [quantizer/quantize.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py) | Modified (Uncommitted) | 85 L / 2,630 B | Distance (`cdist` match), non-contiguous, & grad tests pass | **Healthy (No EMA)** |
| [quantizer/rvq.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py) | Modified (Uncommitted) | 65 L / 2,363 B | 1× STE Jacobian, per-stage grads, & validation pass | **Healthy** |
| [GAN/\_\_init\_\_.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/GAN/__init__.py) | Tracked | 3 L / 88 B | Imports cleanly | **Healthy** |
| [GAN/discriminator.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/GAN/discriminator.py) | Modified (Uncommitted) | 127 L / 4,725 B | Tested via trainer step; docstring/typing updated | **Healthy (Minor)** |
| [losses/losses.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/losses.py) | Modified (Uncommitted) | 33 L / 1,358 B | Sign, gradient direction, & empty-list guard tests pass | **Healthy** |
| [losses/msstft.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py) | Modified (Uncommitted) | 98 L / 3,297 B | Scalar, stereo, gradient, & silence stability tests pass | **Healthy** |
| [scripts/train.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py) | Untracked (WIP) | 103 L / 3,465 B | `parse_args` & single `training_step` pass | **Runnable (Incomplete)** |
| [tests/test_codec.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/tests/test_codec.py) | Untracked | 154 L / 6,395 B | `8/8` `unittest` cases pass | **Healthy** |
| [runtime/\_\_init\_\_.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/runtime/__init__.py) | Tracked | 0 L / 0 B | Empty file | **Empty Stub** |
| [runtime/pipeline.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/runtime/pipeline.py) | Untracked | 0 L / 0 B | Empty file | **Empty Stub** |
| `runtime/bitstream/` | Empty Dir | — | Empty; no `__init__.py` | **Unimplemented** |
| `runtime/jitter_buffer/` | Empty Dir | — | Renamed from `jitter-buffer`; empty, no `__init__.py` | **Unimplemented** |
| `runtime/transport/` | Empty Dir | — | Empty; no `__init__.py` | **Unimplemented** |
| [README.md](file:///Users/pritish/REPOS/Neural-Audio-Codec/README.md) | Tracked | 0 L / 0 B | Empty file | **Missing Docs** |
| [pyproject.toml](file:///Users/pritish/REPOS/Neural-Audio-Codec/pyproject.toml) | Tracked | 12 L / 253 B | Valid TOML; placeholder description, no build/dev config | **Needs Cleanup** |
| [uv.lock](file:///Users/pritish/REPOS/Neural-Audio-Codec/uv.lock) | Tracked | 87,958 B | Valid TOML (`requires-python = ">=3.14"`) | **Healthy** |
| [.python-version](file:///Users/pritish/REPOS/Neural-Audio-Codec/.python-version) | Tracked | 1 L / 5 B | Pins `3.14` | **Healthy** |
| [.gitignore](file:///Users/pritish/REPOS/Neural-Audio-Codec/.gitignore) | Tracked | 13 L / 127 B | Missing `wandb/`, `*.pt`/`*.ckpt`, trailing newline | **Healthy (Minor)** |
| [.vscode/settings.json](file:///Users/pritish/REPOS/Neural-Audio-Codec/.vscode/settings.json) | Gitignored (Local) | 4 L / 129 B | Valid JSON; sets `pip` while repo uses `uv` | **Minor Mismatch** |

### Environment / Runtime Probe Finding

> **Resolved:** The repository and `.venv` were moved out of OneDrive into `/Users/pritish/REPOS/Neural-Audio-Codec`. PyTorch imports and the full 8-test suite now complete in **5.42s** with no I/O stalls.

---

## 4. File-by-File Detailed Audit

### 4.1 [model.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py) — Top-Level `Codec` Assembly

**Purpose:** Combines `Encoder`, `ResidualVectorQuantizer`, and `Decoder` into a unified `Codec` model (`(B, 1, T)` → `(reconstructed, codebook_indices, rvq_loss)`).

**Status: All prior findings resolved.**
- Fixed base class to `nn.Module` ([L15](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py#L15)).
- Passes `list(reversed(strides))` and `list(reversed(dilations))` to `Decoder` ([L52-L53](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py#L52-L53)).
- `forward` now accepts and forwards `n_active_stages: Optional[int] = None` with accurate tuple return typing ([L56-L67](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py#L56-L67)).
- Replaced mutable list defaults with tuples and removed unused imports. (`VectorQuantizer` now uses `.reshape(-1, D)` so `transpose(1, 2)` at [L65](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py#L65) works without error.)

---

### 4.2 [convolution/convblocks.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py) — Causal Convolution Primitives

**Purpose:** Provides weight-normalized causal 1D building blocks (`CausalConv`, `CausalConvTranspose`, `CausalResBlock`) so the encoder/decoder never leak future audio samples.

**Status: All prior findings resolved.**
- Removed broken `weight_norm(nn.Sequential(...))` wrapper in `CausalResBlock` ([L102](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L102)).
- `CausalConv` now passes `dilation=dilation` to `nn.Conv1d` ([L43](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L43)) and returns `-> torch.Tensor` ([L48](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L48)).
- `CausalResBlock` maps `in_dim -> out_dim -> out_dim` with a `1×1` `CausalConv` skip projection whenever `in_dim != out_dim` ([L104-L122](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L104-L122)).
- Fixed `CausalConvTranspose` docstring ([L56](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L56)).
- **Streaming note (future work):** `CausalConv` still zero-pads on the left each call; frame-by-frame streaming will need stateful conv caches.

---

### 4.3 [encoder/encoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py) — Causal Waveform Encoder

**Purpose:** Downsamples `(B, input_dim, T)` by `hop_size = 320` into `(B, latent_dim, T // 320)`.

**Status: All prior findings resolved.**
- Sets `self.conv_strides = list(conv_strides)` ([L26](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py#L26)).
- Doubles channels properly via `out_channels = curr_channels * 2` (`32 → 64 → 128 → 256 → 512`) ([L47](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py#L47)).
- Runs dilated `CausalResBlock(curr_channels, curr_channels, dilation=d)` *before* `nn.ELU()` and strided downsampling `CausalConv(curr_channels -> out_channels)` ([L50-L68](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py#L50-L68)).
- Final projection uses `kernel_size=3, dilation=1` ([L75-L80](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py#L75-L80)); fixed `Sequence[int]` typing, tuple defaults, and unused `F` import.

---

### 4.4 [decoder/decoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py) — Causal Waveform Decoder

**Purpose:** Upsamples quantized latent representations `(B, latent_dim, T')` back to `(B, out_channels, T)`.

**Status: All prior findings resolved.**
- Computes `bottleneck_channels` first and projects `latent_dim -> bottleneck_channels` (`128 → 512`) ([L24-L34](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py#L24-L34)).
- Upsamples via `nn.ELU()` → `CausalConvTranspose(curr_channels -> out_ch)` *before* running `CausalResBlock(out_ch, out_ch, dilation=d)` ([L41-L58](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py#L41-L58)).
- File permissions fixed to `0o644`; tuple defaults and unused import cleaned up.

---

### 4.5 [quantizer/quantize.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py) — Single-Stage Vector Quantizer

**Purpose:** Quantizes continuous latents `(B, T, D)` to nearest codebook entries from a `K × D` learnable codebook using Euclidean distance and the Straight-Through Estimator (STE).

**Status: All critical bugs resolved; 1 ML-design shortcut remains.**
- Fixed `c_sq` broadcasting to `(1, K)` ([L46-L49](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L46-L49)), `.reshape(-1, D)` for non-contiguous inputs ([L36](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L36)), uniform `(-1/K, 1/K)` codebook initialization ([L20-L22](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L20-L22)), and `float` typing ([L11](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L11)).
- Moved `codebook_loss` and `commitment_loss` **before** STE ([L71-L76](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L71-L76)) so `self.codebook` receives proper gradients.
- **[Major / ML Design] No EMA or Dead-Code Reset ([L18](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L18)):** Explicitly marked `# shortcut: gradient-descent codebook without EMA/dead-code reset, upgrade to EMA if codebook collapses during real training`. Upgrade to EMA updates + dead-code expiration before long training runs.

---

### 4.6 [quantizer/rvq.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py) — Residual Vector Quantizer

**Purpose:** Stacks `num_stages` `VectorQuantizer` layers sequentially, quantizing the residual at each stage and supporting variable bitrate via `n_active_stages`.

**Status: All prior findings resolved.**
- Fixed `total_aux_loss = z.new_zeros(())` ([L42](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py#L42)) and `self.quantizers[i](residual)` call ([L48](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py#L48)).
- Added `n_active_stages < 1` `ValueError` validation ([L31-L32](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py#L31-L32)) and aligned default `commitment_cost = 0.25` with `model.py` ([L12](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py#L12)).
- Detaches stage outputs during accumulation/residual subtraction and applies a single final STE (`z + (z_q_accumulated - z).detach()`), preserving a `1×` STE Jacobian while letting every active stage's commitment loss flow into `z` ([L51-L57](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py#L51-L57)).

---

### 4.7 [GAN/\_\_init\_\_.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/GAN/__init__.py) & [GAN/discriminator.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/GAN/discriminator.py) — Non-Causal 1D Discriminator

**Purpose:** Provides a training-only non-causal 1D waveform discriminator (`NonCausalDiscriminator`) that inspects both past and future context and returns `(logits, feature_maps)`.

**Findings:**
- **Resolved:** Return type annotation (`-> tuple[torch.Tensor, list[torch.Tensor]]`) and docstring now match `forward` ([L92-L102](file:///Users/pritish/REPOS/Neural-Audio-Codec/GAN/discriminator.py#L92-L102)).
- **[Minor] Redundant `nn.Sequential` Wrapper ([L73-L86](file:///Users/pritish/REPOS/Neural-Audio-Codec/GAN/discriminator.py#L73-L86)):** Each `nn.Sequential` wraps a single `Conv1d` (with `#nn.LeakyReLU` commented out).
- **[Minor] Package Naming (`GAN`):** Uppercase package name violates PEP 8 lowercase convention (can cause import issues on case-sensitive Linux filesystems).
- **[Major / ML Design] Single-Scale Global-Pooled Discriminator:** `AdaptiveAvgPool1d(1)` collapses time to a single scalar score at one waveform scale. Production audio codecs (SoundStream, EnCodec, HiFi-GAN, DAC) use **multi-scale / multi-period / multi-resolution STFT patch discriminators** to catch localized high-frequency metallic/phase artifacts.

---

### 4.8 [losses/losses.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/losses.py) — Adversarial Hinge & Feature Matching Losses

**Purpose:** Implements discriminator hinge loss, generator hinge loss, and L1 feature matching loss across discriminator feature maps.

**Status: All prior findings resolved.**
- Fixed `hinge_loss_discriminator` fake term to `F.relu(1.0 + disc_fake)` ([L10](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/losses.py#L10)).
- Fixed `hinge_loss_generator` to `return torch.mean(F.relu(1.0 - disc_fake))` ([L18](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/losses.py#L18)).
- Added non-empty & matching-length validation in `feature_mapping_loss` ([L22-L23](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/losses.py#L22-L23)) and removed unused `nn` import.

---

### 4.9 [losses/msstft.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py) — Multi-Scale STFT Loss

**Purpose:** Computes spectral convergence and log-magnitude L1 reconstruction loss across multiple FFT resolutions (`(1024, 2048, 512)`).

**Status: All prior findings resolved.**
- Fixed `SyntaxError`, moved accumulation inside the loop, and initialized `total_loss = x.new_zeros(())` ([L90-L97](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py#L90-L97)).
- Fixed `window_fn = torch.hamming_window` default, `win_length: int = 1024`, `self.spectrogram` spelling, `-> torch.Tensor` return typing, and tuple defaults ([L17-L30](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py#L17-L30), [L67-L69](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py#L67-L69)).
- Spectral convergence now averages over batch/channels with `+ 1e-7` epsilon guard ([L53-L55](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py#L53-L55)); inputs flatten via `reshape(-1, x.shape[-1])` for mono & stereo support ([L44-L45](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py#L44-L45)).

---

### 4.10 [scripts/train.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py) — Training Script *(Untracked WIP)*

**Purpose:** Implements adversarial + MS-STFT + RVQ single-step trainer (`RVQTRAINER`) and CLI argument parser.

**Findings:**
- **Resolved:** Fixed `SyntaxError`, completed `parse_args(argv)` without import-time execution ([L18-L26](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L18-L26)), fixed defaults (`lr=3e-4`, `weight_decay=1e-4`), dropped redundant `nn.Module` base & duplicate `model` argument, fixed `spectral_loss` return ([L69](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L69)), and implemented alternating D/G `training_step` ([L71-L103](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L71-L103)).
- **[Major] Training Loop & Infrastructure Missing ([L30](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L30)):** Explicitly marked `# shortcut: single-step trainer without dataset/dataloader/checkpointing loop`. Still missing: audio dataset / `DataLoader` (chunking/resampling), epoch loop, random VBR stage dropout (`n_active_stages`), loss weighting/balancing (all 4 generator loss terms currently summed with weight `1.0`), gradient clipping, device placement (`mps`/`cuda`/`cpu`), checkpointing, `wandb` logging, and `if __name__ == "__main__":` entrypoint.
- **[Minor] Minor Cleanup:** `self.rvq_stages` ([L51](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L51)) and `self.lr` ([L52](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L52)) are unused after init; discriminator parameters accumulate unused gradients during the generator step (cleared at next `opt_dis.zero_grad()`); L3 comment is truncated.

---

### 4.11 Tests & Runtime Scaffolding

| Path | Status | Findings |
|---|---|---|
| [tests/test_codec.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/tests/test_codec.py) | Untracked (`154 L`) | **8/8 `unittest` tests pass:** covers `CausalConv` length/causality, `CausalResBlock` channel projection, `VectorQuantizer` `cdist` equivalence/non-contiguous input/codebook grads, `RVQ` `1×` STE Jacobian/per-stage grads/validation, `Codec` round-trip/causality/VBR, hinge & feature-matching losses, `MultiScaleSTFT` scalar/stereo/silence, and `RVQTRAINER` args + step. Note: uses compact toy hyperparameters (`strides=(2, 4)`) rather than default `hop=320` for fast CPU runs. |
| [runtime/\_\_init\_\_.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/runtime/__init__.py) | Empty (`0 B`, tracked) | Placeholder package marker. |
| [runtime/pipeline.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/runtime/pipeline.py) | Empty (`0 B`, untracked) | Intended streaming encode/decode pipeline; unimplemented. |
| `runtime/bitstream/` | Empty dir | Intended RVQ index bit-packing / framing / entropy coding; unimplemented. |
| `runtime/jitter_buffer/` | Empty dir | **Renamed from `jitter-buffer`** (valid Python identifier now); unimplemented. |
| `runtime/transport/` | Empty dir | Intended real-time network transport (e.g., UDP/RTP/WebRTC); unimplemented. |

---

### 4.12 Configuration, Packaging & Metadata Files

| File | Status | Findings |
|---|---|---|
| [README.md](file:///Users/pritish/REPOS/Neural-Audio-Codec/README.md) | Empty (`0 B`) | No project overview, architecture diagram, installation, or usage instructions. |
| [pyproject.toml](file:///Users/pritish/REPOS/Neural-Audio-Codec/pyproject.toml) | Valid TOML | Placeholder `description = "Add your description here"`. Pins `requires-python = ">=3.14"` and `numpy>=2.5.1`, `torch>=2.13.0`, `torchaudio>=2.11.0`, `wandb>=0.28.1`. Missing `[build-system]` / package layout config and dev dependencies (`pytest`, `ruff`). |
| [uv.lock](file:///Users/pritish/REPOS/Neural-Audio-Codec/uv.lock) | Valid TOML (`87.9 KB`) | Reproducible `uv` lockfile matching `pyproject.toml`. |
| [.python-version](file:///Users/pritish/REPOS/Neural-Audio-Codec/.python-version) | `3.14` | Matches `pyproject.toml`. |
| [.gitignore](file:///Users/pritish/REPOS/Neural-Audio-Codec/.gitignore) | Valid (13 lines) | Ignores `__pycache__/`, `.venv`, `.DS_Store`, `.vscode`, build outputs. Still missing `wandb/`, `*.pt`, `*.pth`, `*.ckpt`, `.pytest_cache/`, and a trailing newline. |
| [.vscode/settings.json](file:///Users/pritish/REPOS/Neural-Audio-Codec/.vscode/settings.json) | Valid JSON (gitignored) | Sets `defaultPackageManager` to `pip` despite the project using `uv` (`uv.lock`). |

---

## 5. Cross-Cutting Engineering & ML Gaps

1. **Missing `__init__.py` Files:** Six directories (`convolution/`, `decoder/`, `encoder/`, `losses/`, `quantizer/`, `scripts/`) still rely on implicit namespace packages. Adding `__init__.py` (or configuring package layout in `pyproject.toml`) makes imports deterministic across runners and packaging tools.
2. **Streaming Inference State (Ring Buffers / Conv Caching):** Offline causality is now verified by unit tests, but `CausalConv` still zero-pads on the left each call (`F.pad(x, (causal_padding, 0))`). True frame-by-frame streaming (`runtime/pipeline.py`) will need stateful causal conv caches storing the last `(k - 1) * d` samples across chunks to avoid boundary clicks every 13.33 ms.
3. **Codebook Collapse & Loss Balancing Risk:** `VectorQuantizer` uses plain gradient descent (`shortcut:` noted in code) without EMA updates, K-means init, or dead-code expiration; `RVQTRAINER.training_step` sums `loss_spec + loss_g_adv + loss_fm + rvq_loss` with unweighted `1.0` coefficients. Both will need attention before full-scale training.
4. **Single-Scale Discriminator:** `NonCausalDiscriminator` pools the entire utterance to a single scalar at one waveform scale; multi-scale / multi-resolution STFT patch discriminators are needed for clean high-frequency reconstruction.
5. **Uncommitted Working Tree:** All 9 fixed source files plus untracked `tests/test_codec.py`, `scripts/train.py`, `runtime/pipeline.py`, and `AUDIT_REPORT.md` are currently uncommitted on top of `447cdec`.

---

## 6. Prioritized Remediation Roadmap

### P0 — Unblock Parsing & Imports *(Complete)*
- [x] Fix `class Codec(nn.Module):` in [model.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py#L15).
- [x] Fix `SyntaxError` and move accumulation inside the loop in [losses/msstft.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py#L90-L97).
- [x] Remove broken `weight_norm(nn.Sequential(...))` wrapper in [convolution/convblocks.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L102).
- [x] Set `self.conv_strides = list(conv_strides)` in [encoder/encoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py#L26).
- [x] Fix `SyntaxError`, `parse_args()`, and import-time execution in [scripts/train.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py#L18-L26).
- [x] Move repo and `.venv` outside OneDrive (`/Users/pritish/REPOS/Neural-Audio-Codec`) so PyTorch & tests run in ~5s.

### P1 — Fix Tensor Shapes & End-to-End Forward Pass *(Complete)*
- [x] Pass `dilation=dilation` to `nn.Conv1d` and fix `CausalResBlock` channel width + skip projection in [convolution/convblocks.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py#L43).
- [x] Fix `Encoder` channel doubling (`out_channels = curr_channels * 2`), resblock channel wiring, and final layer `dilation=1, kernel_size=3` in [encoder/encoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py).
- [x] Fix `Decoder` initial layer (`latent_dim -> bottleneck_channels`), resblock placement/channels, and reverse strides/dilations in [decoder/decoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py) & [model.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py#L52-L53).
- [x] Fix `VectorQuantizer`: `c_sq` shape `(1, K)`, `z.reshape(-1, D)`, and non-zero codebook init in [quantizer/quantize.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py).
- [x] Fix `ResidualVectorQuantizer`: `total_aux_loss = z.new_zeros(())`, `self.quantizers[i](residual)`, validation, and `1×` STE formulation in [quantizer/rvq.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/rvq.py).

### P2 — Fix Loss & Gradient Math *(Complete)*
- [x] Move STE `z_q = z + (z_q - z).detach()` **after** `codebook_loss` and `commitment_loss` in [quantizer/quantize.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py#L71-L76) so `codebook.grad` is non-zero.
- [x] Fix `hinge_loss_discriminator` (`1.0 + disc_fake`) and `hinge_loss_generator` (`return torch.mean(F.relu(1.0 - disc_fake))`) in [losses/losses.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/losses.py#L7-L18).
- [x] Fix `STFTLOSS` (`window_fn = torch.hamming_window`, scalar `.mean()` + `1e-7` eps on spectral convergence, stereo-safe reshape) in [losses/msstft.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/losses/msstft.py).
- [x] Fix `weight_decay` (`1e-4`), `lr` (`3e-4`), and `return` in `spectral_loss` in [scripts/train.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py).

### P3 — Complete Training, Packaging & Tests *(In Progress)*
- [x] Fix `chmod 644` on [decoder/decoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py) and add unit tests in [tests/test_codec.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/tests/test_codec.py) covering causality, shape round-trip, codebook/encoder/RVQ gradients, loss signs, MS-STFT stability, and `RVQTRAINER.training_step`.
- [ ] Add `__init__.py` to package directories, update [pyproject.toml](file:///Users/pritish/REPOS/Neural-Audio-Codec/pyproject.toml) / [.gitignore](file:///Users/pritish/REPOS/Neural-Audio-Codec/.gitignore), populate [README.md](file:///Users/pritish/REPOS/Neural-Audio-Codec/README.md), and commit the verified working-tree fixes.
- [ ] Complete [scripts/train.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/scripts/train.py) with dataset/`DataLoader`, epoch loop, random VBR stage dropout (`n_active_stages`), loss weighting/balancing, gradient clipping, device placement, checkpointing, and `wandb` logging.
- [ ] Upgrade [VectorQuantizer](file:///Users/pritish/REPOS/Neural-Audio-Codec/quantizer/quantize.py) with EMA codebook updates + dead-code reset, and upgrade the discriminator toward multi-scale / multi-resolution STFT patch discriminators.

### P4 — Build the Streaming Runtime *(In Progress)*
- [x] Rename `runtime/jitter-buffer/` → `runtime/jitter_buffer/`.
- [ ] Add stateful streaming cache support to `CausalConv` / `CausalConvTranspose` for seamless chunk-by-chunk 13.33 ms inference.
- [ ] Implement `runtime/bitstream/` (10-bit RVQ index packing + frame headers), `runtime/transport/` (packet framing), `runtime/jitter_buffer/` (playout buffer + packet-loss concealment), and [runtime/pipeline.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/runtime/pipeline.py).
