# External Integrations

## Core Sections (Required)

### 1) Integration Inventory

| System | Type (API/DB/Queue/etc) | Purpose | Auth model | Criticality | Evidence |
|--------|---------------------------|---------|------------|-------------|----------|
| Weights & Biases (`wandb`) | SaaS telemetry API | Optional training/validation metric tracking (disabled by default via `wandb_enabled: false`) | External SDK auth (`WANDB_API_KEY` or `~/.netrc`; not read directly by repo code) | Low (optional) | `src/rvq_codec/training/trainer.py`, `configs/training/stage_a_reconstruction.yaml` |
| GitHub Actions | CI/CD platform | Runs `lint-and-test` (`ruff`, `mypy`, `pytest`) and PyTorch-free `runtime-isolation` on pushes/PRs to `main` | GitHub Actions default runner token | Medium | `.github/workflows/ci.yaml` |
| LibriSpeech local filesystem corpus | Local file storage (`.flac`/`.wav`) | Speech dataset input read via `soundfile` (`libsndfile`) | Local filesystem permissions | High (training) | `src/rvq_codec/data/manifest.py`, `src/rvq_codec/data/transforms.py`, `configs/data/librispeech_100.yaml` |
| UDP sockets / PortAudio (`sounddevice`) / ONNX Runtime / Hugging Face Hub | Planned runtime & demo integrations | Real-time streaming (P7–P10) and Gradio HF Space demo (P12) — **not yet implemented** | Planned `HF_TOKEN` secret for P12 deploy workflow | Planned | `PLAN.md`, `docs/decisions.md` (D11–D13), `pyproject.toml` |

No SQL/NoSQL databases, message queues, API gateways, or service meshes are used.

### 2) Data Stores

| Store | Role | Access layer | Key risk | Evidence |
|-------|------|--------------|----------|----------|
| LibriSpeech audio files (`/data/`, gitignored) | Raw 16 kHz mono `.flac`/`.wav` speech utterances | `src/rvq_codec/data/manifest.py`, `transforms.py` (`soundfile`) | Full-file reads per `__getitem__` call; manifests store absolute paths (`audio_path.resolve()`), making manifests machine-specific | `src/rvq_codec/data/manifest.py`, `dataset.py`, `.gitignore` |
| JSON split manifests (`train.json`, `val.json`, `test.json`) | Speaker-disjoint utterance index (`path`, `speaker_id`, `sample_rate`, `num_samples`, `duration_sec`) | `src/rvq_codec/data/manifest.py` | No CLI wrapper yet to generate manifests; stale absolute paths if corpus moves | `src/rvq_codec/data/manifest.py` |
| PyTorch checkpoints (`/checkpoints/`, gitignored) | Model weights, optimizer state, step/epoch, serialized config, metrics | `src/rvq_codec/training/checkpoint.py` (`torch.save` / `torch.load(weights_only=True)`) | Atomic writes mitigate corruption, but `load_checkpoint` is not yet wired into `StageATrainer` for resume | `src/rvq_codec/training/checkpoint.py`, `training/trainer.py`, `.gitignore` |
| Structured JSONL metric logs (`checkpoints/stage_a/metrics.jsonl`) | Local append-only training & validation telemetry | `src/rvq_codec/training/trainer.py` (`_emit_metrics`) | Unbounded append on repeated runs to the same `log_file` path | `src/rvq_codec/training/trainer.py`, `configs/training/stage_a_reconstruction.yaml` |

### 3) Secrets and Credentials Handling

- **Credential sources:** Zero credentials or environment variables are read directly in source code (`grep` across `src/`, `runtime/`, `scripts/`, `tests/`, `configs/` returned zero `os.environ`/`os.getenv` references; no `.env` or `.env.example` exists). Optional `wandb` tracking relies on external `wandb` CLI/environment login. Planned P12 deployment (`.github/workflows/deploy_space.yaml`) will require a GitHub Actions `HF_TOKEN` secret (`PLAN.md` P12).
- **Hardcoding checks:** Verified clean — zero API keys, tokens, passwords, or URLs hardcoded in source or config files.
- **Rotation or lifecycle notes:** `[TODO]` Define token rotation and secret management policy before enabling `wandb` in shared training environments or deploying the P12 HF Space.

### 4) Reliability and Failure Behavior

- **Retry/backoff behavior:** None implemented around external calls (`wandb.init`, `wandb.log`, or filesystem I/O).
- **Timeout policy:** None configured (`wandb` uses SDK defaults; local file reads are blocking).
- **Circuit-breaker or fallback behavior:**
  - `wandb` is opt-in (`wandb_enabled: false` by default) and lazily imported so offline runs never depend on it (`src/rvq_codec/training/trainer.py`).
  - Checkpoint writes use atomic temp-file + `os.replace` with temp-file cleanup on exception (`src/rvq_codec/training/checkpoint.py`).
  - `StageATrainer` does not call `self._wandb_run.finish()` at the end of `fit()`, which may leave background sync unfinished if a script exits abnormally.

### 5) Observability for Integrations

- **Logging around external calls:** Minimal — `StageATrainer` logs summary training progress to stderr (`step`, `loss_total`, `loss_recon`, `stages`) every `log_every` steps and appends full records to JSONL (`src/rvq_codec/training/trainer.py`). `wandb` init/log calls have no explicit error handling or wrapper logging.
- **Metrics/tracing coverage:** Local JSONL and optional `wandb` capture loss components, `num_active_stages`, `stage_utilization`, and `stage_residual_norm`. No APM, Prometheus, or distributed tracing exists.
- **Missing visibility gaps:** No timing/throughput metrics (samples/sec, data-loader wait time, GPU/MPS memory) in `StageATrainer`; no `wandb` lifecycle logging or explicit run teardown.

### 6) Evidence

- `src/rvq_codec/training/trainer.py`
- `src/rvq_codec/training/checkpoint.py`
- `src/rvq_codec/data/manifest.py`
- `src/rvq_codec/data/transforms.py`
- `configs/training/stage_a_reconstruction.yaml`
- `configs/data/librispeech_100.yaml`
- `.github/workflows/ci.yaml`
- `.gitignore`
- `PLAN.md`
