# Testing Patterns

## Core Sections (Required)

### 1) Test Stack and Commands

- **Primary test framework:** `pytest` (`>=8.3.0`, verified `9.2.0` locally; configured in `pyproject.toml` with `testpaths = ["tests"]`).
- **Assertion/mocking tools:** Plain Python `assert`, `pytest.raises`, `pytest.approx`, `pytest.mark.parametrize`, `tmp_path` fixture, and legacy `unittest.TestCase` assertions in `tests/unit/test_codec.py`. Zero mocking libraries (`unittest.mock`, `pytest-mock`) are used.
- **Commands:**

```bash
# Run all tests (currently 50 unit tests; verified 50 passed in 52.99s on CPU)
make test
# or
uv run pytest

# Run a single test module
uv run pytest tests/unit/test_quantizer.py

# Run integration/network tests (not yet created — planned for P8–P10)
# [TODO] tests/integration/ and tests/network/ do not exist yet

# Run coverage (not yet configured)
# [TODO] pytest-cov is not installed in [project.optional-dependencies].dev
```

### 2) Test Layout

- **Test file placement pattern:** Centralized under `tests/unit/` (7 files, 50 collected tests). Planned directories `tests/integration/` and `tests/network/` (`PLAN.md` §3) do not exist yet.
- **Naming convention:** `test_<subsystem>.py` with `test_<behavior>()` functions (and one `TestCodecFixes(unittest.TestCase)` class in `tests/unit/test_codec.py`).
- **Setup files and where they run:** No `conftest.py` or shared fixture module exists; each test file defines its own small inline helper functions (e.g., `_build_synthetic_librispeech`, `_make_speech_like_clip`, `_RootCfg`).

#### Current Test Inventory (50 tests, all passing)

| File | Tests | Phase Gate Covered | Key Assertions |
|------|------:|--------------------|----------------|
| `tests/unit/test_utils.py` | 6 | P0 | Strict YAML dataclass loading, unknown/missing key rejection, RNG seeding determinism, idempotent logger |
| `tests/unit/test_runtime_isolation.py` | 1 | P0 | AST walk ensuring `runtime/**/*.py` imports zero `torch`, `torchaudio`, or `rvq_codec` |
| `tests/unit/test_codec.py` | 8 | P0–P4 | CausalConv/ResBlock shapes, VQ `cdist` match & non-contiguous input, RVQ gradients, Codec VBR round-trip, hinge/FM losses, MS-STFT silence stability, `NonCausalDiscriminator`, `scripts/train.py::parse_args` |
| `tests/unit/test_quantizer.py` | 16 | P1 | Exact codebook gather (`torch.equal`), `1×` STE Jacobian (`1, 4, 8` stages), gradient-mode isolation, EMA updates with `grad is None`, eval freeze, monotonic residual decrease, dead-code revival, inactive-stage exact zero |
| `tests/unit/test_causal_streaming.py` | 9 | P2 | `hop=320` shapes (`320, 640, 3200`), bit-identical block-causality (`torch.equal`), no-waste gradient probe, measured RF `== 2,662`, per-layer & codec chunked `step()` equivalence (`< 1e-5`), validation errors |
| `tests/unit/test_data_pipeline.py` | 5 | P3 | `librispeech_100.yaml` strict load, synthetic FLAC speaker-disjoint manifests & leakage rejection, non-16k/stereo rejection, `(B, 1, T_ctx + T_scored)` + `loss_mask` shapes, bit-identical seeded DataLoader runs, silence trim/norm edge cases |
| `tests/unit/test_stage_a_training.py` | 5 | P4 | `stage_a_reconstruction.yaml` strict load, identical-waveform loss `< 1e-7`, finite forward/backward on silence, masked-context invariance, quantizer dropout + `CommitmentLoss`, checkpoint config/weight round-trip, 120-step 2 s single-clip overfit (`loss_l1 < 0.1`, rolling util `>= 50%`, monotonic residual norm, JSONL + `latest.pt`) |

### 3) Test Scope Matrix

| Scope | Covered? | Typical target | Notes |
|-------|----------|----------------|-------|
| Unit | Yes | Models, quantizer, losses, transforms, manifests, config/seed/logging, AST runtime boundary | 50 tests in `tests/unit/`; verified 50/50 passing via `make test` |
| Integration | Partial | Synthetic FLAC → manifest → DataLoader (`test_data_pipeline.py`) and 120-step `StageATrainer.fit` loop (`test_stage_a_training.py`) | Lives inside `tests/unit/`; no separate `tests/integration/` directory yet; `scripts/train.py::main` is not executed end-to-end |
| E2E / Network | No | Real LibriSpeech training, ONNX parity, UDP loopback, jitter buffer/PLC, HF Space smoke test | Pending P5–P12 |

### 4) Mocking and Isolation Strategy

- **Main mocking approach:** Real-execution testing with deterministic synthetic tensors/waveforms (`torch.manual_seed`), temporary directories (`pytest`'s `tmp_path`), and AST static checks (`test_runtime_isolation.py`). No external service mocks exist.
- **Isolation guarantees:**
  - Tests seed RNGs locally (`torch.manual_seed(...)` or explicit `torch.Generator`).
  - Filesystem tests write exclusively into pytest `tmp_path` directories.
  - CI runs a separate `runtime-isolation` job (`uv sync --no-dev`) that imports `runtime` and asserts `importlib.util.find_spec('torch') is None`.
- **Common failure mode in tests:** Calling `torch.manual_seed` globally can interact with test order if a test omits seeding; additionally, `test_single_clip_overfit_utilization_and_monotonic_residual_norm` relies on optimization convergence over 120 CPU steps, which is sensitive to hyperparameter/init changes and dominates total suite runtime.

### 5) Coverage and Quality Signals

- **Coverage tool + threshold:** `[TODO]` Neither `pytest-cov` nor a numeric coverage threshold is configured in `pyproject.toml` or CI.
- **Current reported coverage:** `[TODO]` Not measured.
- **Known gaps/flaky areas:**
  - **Runtime bottleneck:** `test_single_clip_overfit_utilization_and_monotonic_residual_norm` runs 120 steps of full 2 s waveform forward/backward on CPU inside `tests/unit/`, accounting for most of the `52.99s` suite duration (vs. `~3.5s` for the other 49 tests).
  - **Untested paths:** `scripts/train.py::main()`, `StageATrainer` with `wandb_enabled=True`, `StageATrainer.fit()` multi-epoch progression / `val_every` / `checkpoint_every` branches with real `DataLoader` (`set_epoch`), `load_checkpoint(..., optimizer=...)` restoration verification, and non-uniform `loss_mask` branch in `losses/reconstruction.py`.
  - **Mixed test styles:** `tests/unit/test_codec.py` uses `unittest.TestCase` while the other 6 files use idiomatic `pytest`.
  - **Mypy gap:** `make lint` runs `mypy src runtime scripts` and excludes `tests/`.

### 6) Evidence

- `pyproject.toml`
- `Makefile`
- `.github/workflows/ci.yaml`
- `tests/unit/test_causal_streaming.py`
- `tests/unit/test_codec.py`
- `tests/unit/test_data_pipeline.py`
- `tests/unit/test_quantizer.py`
- `tests/unit/test_runtime_isolation.py`
- `tests/unit/test_stage_a_training.py`
- `tests/unit/test_utils.py`
- Live terminal run: `make lint && make test` (`50 passed, 1 warning in 52.99s`)
