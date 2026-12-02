# Coding Conventions

## Core Sections (Required)

### 1) Naming Rules

| Item | Rule | Example | Evidence |
|------|------|---------|----------|
| Files | `snake_case.py` (`test_<area>.py` for tests) | `codebook_ema.py`, `receptive_field.py`, `test_stage_a_training.py` | `src/rvq_codec/`, `tests/unit/` |
| Functions/methods | `snake_case`; private helpers prefixed with single `_` | `crop_with_context`, `step_sequential`, `_apply_loss_mask`, `_emit_metrics` | `src/rvq_codec/data/transforms.py`, `losses/reconstruction.py`, `training/trainer.py` |
| Types/classes | `PascalCase` (one legacy exception: `STFTLOSS` in `losses/reconstruction.py`); type aliases in `PascalCase` | `CausalConv`, `ResidualVQ`, `StageATrainer`, `DataConfig`, `UpdateMode` | `src/rvq_codec/models/conv.py`, `quantizer/vq_layer.py`, `losses/reconstruction.py` |
| Constants/env vars | `UPPER_SNAKE_CASE` | `AUDIO_EXTENSIONS`, `FORBIDDEN_ROOTS` | `src/rvq_codec/data/manifest.py`, `tests/unit/test_runtime_isolation.py` |

### 2) Formatting and Linting

- **Formatter:** `ruff-format` (configured in `.pre-commit-config.yaml`, `line-length = 100` in `pyproject.toml`). Note: `ruff format --check` is not currently invoked by `Makefile` or CI.
- **Linter:** `ruff` (`[tool.ruff]` in `pyproject.toml`) and `mypy` (`[tool.mypy]` in `pyproject.toml`).
- **Most relevant enforced rules:**
  - `ruff`: `E` (pycodestyle errors), `F` (Pyflakes), `I` (isort import sorting), `UP` (pyupgrade for Python 3.12+), `B` (flake8-bugbear), `line-length = 100`, `target-version = "py312"`.
  - `mypy`: `python_version = "3.12"`, `check_untyped_defs = true`, `warn_unused_ignores = true`, `ignore_missing_imports = true`, `explicit_package_bases = true`.
  - Modern typing syntax used throughout: PEP 604 unions (`X | None`, `str | Path`), PEP 585 built-in generics (`list[...]`, `tuple[...]`, `collections.abc.Sequence`), and PEP 695 generic functions (`def load_config[T](...)` in `utils/config.py`).
  - Pre-commit hooks also enforce `trailing-whitespace`, `end-of-file-fixer`, and `check-yaml`.
- **Run commands:**
  - `make lint` (`uv run ruff check src runtime scripts tests && uv run mypy src runtime scripts`)
  - `uv run ruff format --check src runtime scripts tests` (optional manual check; pre-commit runs `ruff-format`)

### 3) Import and Module Conventions

- **Import grouping/order:** Standard library → third-party → first-party (`rvq_codec`, `scripts`), sorted alphabetically and enforced by ruff rule `I`.
- **Alias vs relative import policy:** Strictly absolute imports from package roots (`from rvq_codec.models.conv import CausalConv`, `from scripts.train import parse_args`); zero relative imports (`from .foo import ...`) exist anywhere in the codebase. Standard library/ML aliases follow ecosystem norms (`import torch.nn as nn`, `import torch.nn.functional as F`, `import numpy as np`, `import soundfile as sf`).
- **Public exports/barrel policy:** All `__init__.py` files are currently empty (0 bytes); callers import directly from leaf modules. Only `src/rvq_codec/models/discriminator.py` defines `__all__`.

### 4) Error and Logging Conventions

- **Error strategy by layer:** Fail-fast input validation using Python built-in exceptions (`ValueError` for invalid dimensions/ranges/configs/speaker leakage, `TypeError` for invalid schema types, `FileNotFoundError` for missing split directories). No custom exception classes exist.
- **Logging style and required context fields:**
  - Console logs use `get_logger(__name__)` from `src/rvq_codec/utils/logging.py`, writing to `sys.stderr` with format `%(asctime)s | %(levelname)s | %(name)s | %(message)s`, `propagate = False`, and duplicate-handler prevention.
  - Training telemetry is written as structured JSONL records containing `split`, `step`, `epoch`, loss components, `num_active_stages`, `stage_utilization`, and `stage_residual_norm` (`src/rvq_codec/training/trainer.py`).
- **Sensitive-data redaction rules:** None configured (`[TODO]` — no user PII or credentials are logged today; revisit if network/auth telemetry is added in P8–P12).

### 5) Testing Conventions

- **Test file naming/location rule:** All tests live under `tests/unit/test_<subsystem>.py` (configured via `testpaths = ["tests"]` in `pyproject.toml`).
- **Mocking strategy norm:** Avoid mocking internal modules; test real PyTorch/NumPy/soundfile execution on small deterministic synthetic inputs, `tmp_path` directories, and AST inspection (`test_runtime_isolation.py`). Prefer plain `pytest` functions and `@pytest.mark.parametrize` (one older file, `tests/unit/test_codec.py`, still uses `unittest.TestCase`).
- **Coverage expectation:** `[TODO]` No coverage tool or numeric threshold is configured; instead, each phase in `PLAN.md` defines explicit functional **Gate** tests that must pass before advancing.

### 6) Evidence

- `pyproject.toml`
- `.pre-commit-config.yaml`
- `Makefile`
- `src/rvq_codec/utils/config.py`
- `src/rvq_codec/utils/logging.py`
- `src/rvq_codec/models/conv.py`
- `src/rvq_codec/losses/reconstruction.py`
- `src/rvq_codec/training/trainer.py`
- `tests/unit/test_stage_a_training.py`
- `tests/unit/test_codec.py`
