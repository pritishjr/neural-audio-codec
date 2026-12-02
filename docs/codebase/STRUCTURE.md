# Codebase Structure

## Core Sections (Required)

### 1) Top-Level Map

| Path | Purpose | Evidence |
|------|---------|----------|
| `src/rvq_codec/` | PyTorch training and modeling package (`data`, `losses`, `models`, `streaming`, `training`, `utils`) | `pyproject.toml`, `src/rvq_codec/` |
| `runtime/` | PyTorch-free real-time streaming runtime package (currently empty stubs `__init__.py` and `pipeline.py`; P8–P10 pending) | `pyproject.toml`, `runtime/`, `PLAN.md` |
| `configs/` | YAML hyperparameter and dataset configs (`data/librispeech_100.yaml`, `training/stage_a_reconstruction.yaml`) | `configs/` |
| `scripts/` | Thin CLI entry points (`train.py` for Stage A; `export.py`, `evaluate.py`, `run_realtime_demo.py` not yet created) | `scripts/train.py`, `Makefile`, `PLAN.md` |
| `tests/` | Automated test suite (currently `tests/unit/` with 7 files / 50 tests; `integration/` and `network/` not yet created) | `tests/unit/`, `pyproject.toml` |
| `docs/` | Authoritative decision log (`decisions.md`), completed phase log (`phase_register.md`), and codebase knowledge docs (`codebase/`) | `docs/` |
| `.github/workflows/` | GitHub Actions CI (`ci.yaml` with `lint-and-test` and `runtime-isolation` jobs) | `.github/workflows/ci.yaml` |
| `PLAN.md` | 13-phase (P0–P12) gated build plan and locked architecture contracts | `PLAN.md` |
| `implementation_plan.md` | Detailed P2/P6 causal padding and explicit-state streaming design specification | `implementation_plan.md` |
| `README.md` | Project README (currently empty, 0 bytes; planned for P11/P12) | `README.md` |
| `pyproject.toml`, `uv.lock`, `.python-version` | Package metadata, Hatchling wheel config, dependency lockfile, and Python 3.13 pin | `pyproject.toml`, `uv.lock`, `.python-version` |
| `Makefile`, `.pre-commit-config.yaml`, `.gitignore` | Developer task runners, pre-commit hooks, and ignore rules (`/data/`, `/checkpoints/`, `wandb/`, `*.pt`) | `Makefile`, `.pre-commit-config.yaml`, `.gitignore` |

#### `src/rvq_codec/` Subpackage Layout

| Subpackage | Files | Status (P0–P4) |
|------------|-------|----------------|
| `src/rvq_codec/models/` | `conv.py`, `encoder.py`, `decoder.py`, `codec.py`, `discriminator.py` | Causal conv/encoder/decoder/codec complete (P2); `discriminator.py` is legacy prototype awaiting P5 replacement |
| `src/rvq_codec/models/quantizer/` | `codebook_ema.py`, `vq_layer.py`, `residual_vq.py` | Complete (P1) |
| `src/rvq_codec/streaming/` | `receptive_field.py` | RF math complete (P2); `streaming_wrapper.py` pending P6 |
| `src/rvq_codec/data/` | `manifest.py`, `transforms.py`, `dataset.py` | Complete (P3) |
| `src/rvq_codec/losses/` | `reconstruction.py`, `commitment.py`, `adversarial.py` | Stage A losses complete (P4); `adversarial.py` hinge/FM helpers present from P0 |
| `src/rvq_codec/training/` | `quantizer_dropout.py`, `checkpoint.py`, `trainer.py` | Stage A trainer complete (P4); Stage B adversarial trainer pending P5 |
| `src/rvq_codec/utils/` | `config.py`, `logging.py`, `seed.py` | Complete (P0) |

### 2) Entry Points

- **Main runtime entry:** `runtime/pipeline.py` (currently 0-byte stub; planned in P10).
- **Secondary entry points (CLI/scripts):**
  - `scripts/train.py` (`main()` / `parse_args()`) — active Stage A reconstruction training CLI, invoked via `make train ARGS="..."` or `uv run python scripts/train.py ...`.
  - `scripts/export.py` — referenced by `Makefile` (`export` target), does not exist yet (P7).
- **How entry is selected (script/config):** Selected manually via CLI invocation or `Makefile` targets (`lint`, `test`, `train`, `export`). Training reads `--config` (default `configs/training/stage_a_reconstruction.yaml`), `--data-config` (default `configs/data/librispeech_100.yaml`), required `--train-manifest`, optional `--val-manifest`, and optional `--device`.

### 3) Module Boundaries

| Boundary | What belongs here | What must not be here |
|----------|-------------------|------------------------|
| `src/rvq_codec/` | All reusable PyTorch model, quantizer, streaming, data, loss, training, and utility code | CLI argument parsing (`scripts/`), live UDP/audio runtime (`runtime/`), hardcoded dataset paths |
| `runtime/` | PyTorch-free real-time streaming components (`numpy`, `onnxruntime`, `sounddevice`, stdlib only) | Any import of `torch`, `torchaudio`, or `rvq_codec` (enforced by `tests/unit/test_runtime_isolation.py` and CI) |
| `scripts/` | Thin CLI wrappers wiring `argparse`, `load_config`, and package classes | Core model, loss, dataset, or training-loop logic |
| `configs/` | Declarative YAML hyperparameter and split configurations | Python code or secrets |
| `tests/` | Automated pytest unit (and future integration/network) gate tests | Production code or committed audio/model binaries |

### 4) Naming and Organization Rules

- **File naming pattern:** `snake_case.py` everywhere (e.g., `codebook_ema.py`, `vq_layer.py`, `receptive_field.py`, `quantizer_dropout.py`, `test_stage_a_training.py`). YAML configs use `snake_case.yaml` (`librispeech_100.yaml`, `stage_a_reconstruction.yaml`).
- **Directory organization pattern:** Dual top-level system split (`src/rvq_codec/` vs `runtime/`), organized internally by ML subsystem / pipeline stage (`data`, `models`, `models/quantizer`, `streaming`, `losses`, `training`, `utils`).
- **Import aliasing or path conventions:** No path aliases; `src/rvq_codec` is packaged as `rvq_codec` and `runtime` as `runtime` via Hatchling (`pyproject.toml` `[tool.hatch.build.targets.wheel]`, `mypy_path = "src"`, `ruff` `src = ["src", "."]`). All internal imports use full absolute module paths (e.g., `from rvq_codec.models.conv import CausalConv`). All `__init__.py` files are currently empty (no package-level re-exports).

### 5) Evidence

- `docs/codebase/.codebase-scan.txt`
- `pyproject.toml`
- `Makefile`
- `scripts/train.py`
- `tests/unit/test_runtime_isolation.py`
- `PLAN.md`
- `docs/phase_register.md`
