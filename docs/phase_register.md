# Phase Register (`Stream-VQ`)

Chronological log of completed phases in [`PLAN.md`](../PLAN.md). Append one entry with timestamp, commits, what changed, and gate results when each phase passes.

| Phase | Name | Status | Completed (IST) | Commits |
|---|---|---|---|---|
| P0 | Foundation & Tooling | Done | 2026-11-30 04:26 +0530 | `911cdc1..acf1b37` |
| P1 | Quantizer Core | Done | 2026-11-30 05:45 +0530 | `cbdd5ff..a4e43c6` |
| P2 | Causal Encoder, Decoder, Codec & RF | Done | 2026-11-30 06:16 +0530 | `6b30595..cc27a51` |
| P3 | Data Pipeline (LibriSpeech 16 kHz) | Done | 2026-11-30 06:20 +0530 | `3c8196b..d105b1f` |
| P4–P12 | Remaining phases | Pending | — | — |

---

## P0 — Foundation & Tooling
- **Completed:** `2026-11-30 04:26 +0530` (started `02:40`, committed `04:18–04:26`)
- **Commits:** `911cdc1..acf1b37`
- **What Changed:**
  - Migrated prototype modules into `src/rvq_codec/` (`models/`, `losses/`) and `tests/unit/test_codec.py`, removing old root directories (`encoder/`, `decoder/`, `quantizer/`, `GAN/`, `losses/`, `convolution/`, `model.py`).
  - Updated `pyproject.toml` (`requires-python >= 3.12`, Hatchling packaging `src/rvq_codec` + `runtime`, core PyTorch-free deps + `[train]`/`[dev]` extras), `.python-version` (`3.13`), `uv.lock`, and `.gitignore`.
  - Added `Makefile`, `.pre-commit-config.yaml`, and `.github/workflows/ci.yaml` (lint/test + PyTorch-free `runtime-isolation` job).
  - Implemented `src/rvq_codec/utils/{config,seed,logging}.py` (typed YAML loader rejecting unknown/missing keys) + `tests/unit/{test_utils,test_runtime_isolation}.py`.
  - Locked D13 / P12 (root Gradio HF Space deployment plan) in `docs/decisions.md` and `PLAN.md`, and synced `AUDIT_REPORT.md` / `implementation_plan.md` to post-P0 paths.
- **Gate:** `make lint` (`ruff` + `mypy`, 0 issues), `make test` (`15/15`), clean Python 3.13 install without `[train]` imports `runtime` with `find_spec("torch") is None`.

---

## P1 — Quantizer Core
- **Completed:** `2026-11-30 05:45 +0530` (started `05:25`, committed `05:44–05:45`)
- **Commits:** `cbdd5ff..a4e43c6`
- **What Changed:**
  - Added `src/rvq_codec/models/quantizer/codebook_ema.py` (`CodebookEMA`): first-batch data init, Laplace-smoothed EMA codebook updates on active entries, and dead-code revival after `dead_code_patience` unused batches.
  - Upgraded `src/rvq_codec/models/quantizer/vq_layer.py` (`VQLayer`): config-selectable `ema` (default) and `gradient` modes, bit-exact `z_q_raw.detach() + (z - z.detach())` STE, and batch utilization reporting.
  - Upgraded `src/rvq_codec/models/quantizer/residual_vq.py` (`ResidualVQ`): 4-tuple `(z_q, codes, aux_loss, stats)` (`stage_utilization`, `stage_residual_norm`), `1 <= num_active_stages <= num_stages` validation, and `1×` STE Jacobian.
  - Updated callers (`src/rvq_codec/models/codec.py`, `scripts/train.py`, `tests/unit/test_codec.py`) to `VQLayer`, `ResidualVQ`, and `num_active_stages`.
  - Added `tests/unit/test_quantizer.py` (`16` tests covering all 7 P1 gate criteria).
- **Gate:** `make lint` (`ruff` + `mypy`, 21 files, 0 issues), `make test` (`31/31` in `2.40s`).

---

## P2 — Causal Encoder, Decoder, Codec & Receptive Field
- **Completed:** `2026-11-30 06:16 +0530` (started `06:13`)
- **Commits:** `6b30595..cc27a51`
- **What Changed:**
  - Upgraded `src/rvq_codec/models/conv.py`: switched `CausalConv` to `P = K - s` padding (`K >= s` check, `P == 0` stateless guard), added explicit-state `state_shape`/`init_state`/`step` to `CausalConv`, `CausalConvTranspose` (`prev_frame` caching slicing `[..., s : s + L*s]`), and `CausalResBlock`, plus shared `state_shapes_for`/`init_states_for`/`step_sequential` helpers.
  - Added `state_shapes`/`init_states`/`step` to `src/rvq_codec/models/encoder.py` and `src/rvq_codec/models/decoder.py`, and exposed `hop_size`, `encoder_state_shapes`, `decoder_state_shapes`, `init_encoder_states`, `init_decoder_states`, `encode_step`, `decode_step`, and hop-multiple validation on `src/rvq_codec/models/codec.py`.
  - Added `src/rvq_codec/streaming/receptive_field.py` implementing the strided RF formula (`2,662` samples for default config).
  - Added `tests/unit/test_causal_streaming.py` (`9` tests covering all P2 gate criteria).
- **Gate:** `make lint` (`ruff` + `mypy`, 23 files, 0 issues), `make test` (`40/40` in `3.27s`: `hop=320` shapes, `torch.equal` block-causality, no-waste gradient probe, measured RF `== 2,662`, per-layer & codec streaming diff `< 1e-5`).

---

## P3 — Data Pipeline (LibriSpeech 16 kHz)
- **Completed:** `2026-11-30 06:20 +0530` (started `06:17`)
- **Commits:** `3c8196b..d105b1f` (plus `.gitignore` root-anchor fix `a3ce44a`)
- **What Changed:**
  - Added `soundfile>=0.13.0` to `[train]` in `pyproject.toml` and synced `uv.lock` (`torchaudio 2.11` requires `torchcodec` for `torchaudio.load`; `soundfile` reads LibriSpeech `.flac` + `.wav` headers and waveforms natively).
  - Added `configs/data/librispeech_100.yaml` (`16 kHz`, `hop=320`, `2,880`-sample leading context, `2.0 s` clip in `[1.0, 3.0]`, loudness normalization, silence trim, gain/noise augmentation, official LibriSpeech splits).
  - Implemented `src/rvq_codec/data/manifest.py` (deterministic `.flac`/`.wav` scanner enforcing 16 kHz mono, JSON manifests, and `verify_speaker_disjoint`), `src/rvq_codec/data/transforms.py` (`load_mono_16k`, `trim_silence`, `normalize_loudness`, `crop_with_context` with leading-context `loss_mask`, seeded `apply_augmentation`), and `src/rvq_codec/data/dataset.py` (`DataConfig`, `SpeechCodecDataset` with per-item seeded RNG, `create_dataloader`).
  - Added `tests/unit/test_data_pipeline.py` (`5` tests covering YAML loading, FLAC speaker-disjoint manifests + leakage/format rejection, `(B, 1, T_ctx + T_scored)` + `loss_mask` shapes, and bit-identical seeded DataLoader runs).
- **Gate:** `make lint` (`ruff` + `mypy`, 27 files, 0 issues), `make test` (`45/45` in `3.59s`).
