# Technology Stack

## Core Sections (Required)

### 1) Runtime Summary

| Area | Value | Evidence |
|------|-------|----------|
| Primary language | Python (`requires-python >= 3.12, < 3.14`) | `pyproject.toml` |
| Runtime + version | Python `3.13` pinned (verified `3.13.15` locally) | `.python-version`, `uv run python --version` |
| Package manager | `uv` (with committed lockfile `uv.lock`) | `uv.lock`, `Makefile`, `.github/workflows/ci.yaml` |
| Module/build system | Hatchling (`hatchling.build`), wheel packages `src/rvq_codec` and `runtime` | `pyproject.toml` |

### 2) Production Frameworks and Dependencies

Stream-VQ enforces a strict dependency split between the PyTorch-free core runtime (`[project.dependencies]`) and the PyTorch training/evaluation stack (`[project.optional-dependencies].train`).

#### Core Runtime Dependencies (`[project.dependencies]`, PyTorch-free)

| Dependency | Spec (Locked Local) | Role in system | Evidence |
|------------|---------------------|----------------|----------|
| `numpy` | `>=2.0.0` (`2.5.1`) | Array math, seeding (`utils/seed.py`), and planned NumPy RVQ / runtime DSP (`runtime/`) | `pyproject.toml`, `src/rvq_codec/utils/seed.py` |
| `onnxruntime` | `>=1.20.0` (`1.32.0`) | Planned CPU inference engine for exported `encoder_step`/`decoder_step` ONNX graphs (P7/P10; not yet imported in code) | `pyproject.toml`, `PLAN.md` |
| `sounddevice` | `>=0.5.0` (`0.5.6`) | Planned real-time microphone/speaker audio I/O (P10; not yet imported in code) | `pyproject.toml`, `PLAN.md` |

#### Training & Evaluation Dependencies (`[project.optional-dependencies].train`)

| Dependency | Spec (Locked Local) | Role in system | Evidence |
|------------|---------------------|----------------|----------|
| `torch` | `>=2.5.0,<2.7.0` (`2.6.0+cu124` on Linux via `pytorch-cu124` index) | Causal encoder/decoder, RVQ, losses, Stage A training, checkpoints | `pyproject.toml`, `src/rvq_codec/models/`, `src/rvq_codec/training/` |
| `torchaudio` | `>=2.5.0,<2.7.0` (`2.6.0+cu124` on Linux via `pytorch-cu124` index) | `Spectrogram` transform used inside `STFTLOSS` / `MultiScaleSTFT` | `pyproject.toml`, `src/rvq_codec/losses/reconstruction.py` |
| `soundfile` | `>=0.13.0` (`0.14.0`) | Native `.flac` and `.wav` header inspection and audio loading (used instead of `torchaudio.load`, which requires `torchcodec` in `torchaudio 2.11`) | `pyproject.toml`, `src/rvq_codec/data/manifest.py`, `src/rvq_codec/data/transforms.py`, `docs/phase_register.md` |
| `pyyaml` | `>=6.0.0` (`6.0.3`) | Safe YAML config parsing (`yaml.safe_load`) into strict dataclass schemas | `pyproject.toml`, `src/rvq_codec/utils/config.py` |
| `wandb` | `>=0.19.0` (`0.28.1`) | Optional experiment metric logging in `StageATrainer` (lazily imported when `wandb_enabled: true`) | `pyproject.toml`, `src/rvq_codec/training/trainer.py` |
| `pesq` | `>=0.0.4` (`0.0.4`) | Planned WB-PESQ speech quality evaluation (P5; not yet imported in code) | `pyproject.toml`, `PLAN.md` |
| `pystoi` | `>=0.4.1` (`0.4.1`) | Planned STOI intelligibility evaluation (P5; not yet imported in code) | `pyproject.toml`, `PLAN.md` |
| `onnx` | `>=1.17.0` (`1.23.2`) | Planned ONNX export/verification (P7; not yet imported in code) | `pyproject.toml`, `PLAN.md` |
| `onnxscript` | `>=0.1.0` (`0.7.2`) | Planned PyTorch ONNX exporter backend (P7; not yet imported in code) | `pyproject.toml`, `PLAN.md` |

### 3) Development Toolchain

| Tool | Purpose | Evidence |
|------|---------|----------|
| `pytest` (`>=8.3.0`, `9.2.0`) | Test runner (`testpaths = ["tests"]`) | `pyproject.toml`, `Makefile` |
| `ruff` (`>=0.8.0`, `0.17.6`) | Linter (`E`, `F`, `I`, `UP`, `B`; line-length `100`, target `py312`) and pre-commit formatter (`ruff-format`) | `pyproject.toml`, `.pre-commit-config.yaml`, `Makefile` |
| `mypy` (`>=1.13.0`, `2.4.1`) | Static type checker (`python_version = "3.12"`, `check_untyped_defs = true`, `warn_unused_ignores = true`, `ignore_missing_imports = true`) | `pyproject.toml`, `Makefile` |
| `pre-commit` (`>=4.0.0`, `4.7.0`) | Git hooks (`trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `ruff --fix`, `ruff-format`) | `pyproject.toml`, `.pre-commit-config.yaml` |
| `types-PyYAML` (`>=6.0.12`) | Type stubs for `pyyaml` | `pyproject.toml` |
| GitHub Actions | CI (`lint-and-test` and PyTorch-free `runtime-isolation` jobs on `ubuntu-latest`) | `.github/workflows/ci.yaml` |

### 4) Key Commands

```bash
# Install full training + dev environment
uv sync --extra train --extra dev

# Install PyTorch-free runtime-only environment
uv sync --no-dev

# Lint and static type check
make lint
# (runs: uv run ruff check src runtime scripts tests && uv run mypy src runtime scripts)

# Run tests
make test
# (runs: uv run pytest)

# Run Stage A training CLI
make train ARGS="--train-manifest <path/to/train.json> [--val-manifest <path/to/val.json>]"
# (runs: uv run python scripts/train.py $(ARGS))

# Planned export target (scripts/export.py does not exist yet — P7)
make export ARGS="..."
```

### 5) Environment and Config

- **Config sources:**
  - `configs/data/librispeech_100.yaml` — loaded into `DataConfig` (`src/rvq_codec/data/dataset.py`).
  - `configs/training/stage_a_reconstruction.yaml` — loaded into `StageAConfig` (`src/rvq_codec/training/trainer.py`).
  - Both are validated strictly by `src/rvq_codec/utils/config.py` (rejects unknown or missing required keys).
- **Required env vars:** None directly read in source code (`grep` found zero `os.environ` / `os.getenv` reads, and no `.env.example` exists). When `wandb_enabled: true` is set in training config, `wandb` uses its own SDK authentication (`WANDB_API_KEY` or `~/.netrc`). `[TODO]` Document any deployment/HF Space env vars once P12 (`HF_TOKEN`) is implemented.
- **Deployment/runtime constraints:**
  - `runtime/` must remain strictly PyTorch-free (`torch`, `torchaudio`, and `rvq_codec` imports are forbidden and enforced by CI and `tests/unit/test_runtime_isolation.py`).
  - No Dockerfiles or container configs exist yet (`docker/Dockerfile.train` and `docker/Dockerfile.runtime` are planned in P11).
  - Target training hardware supports CUDA, Apple Silicon MPS, or CPU via `resolve_device()` in `src/rvq_codec/training/trainer.py`; target real-time inference RTF device is single-threaded Apple Silicon M-series CPU (`PLAN.md` §2.2, D11).

### 6) Evidence

- `pyproject.toml`
- `.python-version`
- `uv.lock`
- `Makefile`
- `.pre-commit-config.yaml`
- `.github/workflows/ci.yaml`
- `configs/data/librispeech_100.yaml`
- `configs/training/stage_a_reconstruction.yaml`
- `docs/phase_register.md`
- `docs/codebase/.codebase-scan.txt`
