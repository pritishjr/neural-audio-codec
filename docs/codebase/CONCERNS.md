# Codebase Concerns

## Core Sections (Required)

### 1) Top Risks (Prioritized)

| Severity | Concern | Evidence | Impact | Suggested action |
|----------|---------|----------|--------|------------------|
| High | **Full-scale Stage A training & real-speech quality not yet run** | `docs/phase_register.md` (P4 note: "Full multi-epoch LibriSpeech Stage A training + real-speech listening check pending dataset download on MPS/GPU"); `tests/unit/test_stage_a_training.py` uses a reduced 4-stage/32-code model on a synthetic harmonic clip | Real-speech convergence, codebook collapse behavior at `8 × 1024`, and Stage A baseline metrics for P5 are unverified on actual LibriSpeech speech | Run Stage A on LibriSpeech `train-clean-100` (MPS/GPU) and verify utilization `>= 50%` and audio quality before Stage B |
| High | **First-batch codebook data-init samples with replacement under default Stage A config** | `configs/training/stage_a_reconstruction.yaml` (`batch_size: 8`, `num_embeddings: 1024`), `configs/data/librispeech_100.yaml` (`context_samples: 2880` + `32000` → `109` frames/clip → `872` frames/batch < `1024`), `src/rvq_codec/models/quantizer/codebook_ema.py` (`_sample_inputs`) | Batch 1 initializes duplicate codebook vectors via `torch.randint`, reducing initial codebook diversity and relying on dead-code revival to recover | Increase `batch_size` to `>= 10` (e.g., `12–16`) or accumulate latent frames across batches before `init_from_data` (`[ASK USER]`) |
| Medium | **No checkpoint resume or LR scheduler in `StageATrainer` / `scripts/train.py`** | `src/rvq_codec/training/trainer.py`, `scripts/train.py`, `src/rvq_codec/training/checkpoint.py` (`load_checkpoint` is unused outside tests) | A 50,000-step Stage A run cannot resume cleanly after preemption/crash and uses a fixed LR (`3e-4`) throughout | Wire `--resume` (`load_checkpoint` restoring model, optimizer, step, epoch) and evaluate adding cosine/step LR decay (`[ASK USER]`) |
| Medium | **Silent falsy-zero bug in `StageATrainer.validate`** | `src/rvq_codec/training/trainer.py` line 207: `active = num_active_stages or self.model.rvq.num_stages` | Passing `num_active_stages=0` silently falls back to `num_stages` instead of raising `ValueError` as required by the RVQ contract | Change to `active = self.model.rvq.num_stages if num_active_stages is None else num_active_stages` |
| Medium | **`wandb` run never explicitly closed; no manifest CLI** | `src/rvq_codec/training/trainer.py` (calls `wandb.init` without `finish()`), `src/rvq_codec/data/manifest.py` (library only, no CLI script) | Potential dropped final W&B logs on exit; users must invoke Python manually to build LibriSpeech manifests before running `scripts/train.py` | Add `wandb.finish()` in `try/finally` inside `fit()` and add a thin manifest builder CLI (or flag) |
| Low | **Legacy prototype `NonCausalDiscriminator`, empty `README.md`, & missing `scripts/export.py`** | `src/rvq_codec/models/discriminator.py` (single-scale global-pooled prototype), `README.md` (0 bytes), `Makefile` (`export` target points to missing `scripts/export.py`) | `make export` fails until P7; no landing README until P11/P12 | Replace `discriminator.py` in P5; populate `README.md` in P11/P12 |

### 2) Technical Debt

Zero `TODO`, `FIXME`, `HACK`, or `shortcut:` markers exist in production or test code (verified via `scan.py` and `grep`). Concrete structural debt items:

| Debt item | Why it exists | Where | Risk if ignored | Suggested fix |
|-----------|---------------|-------|-----------------|---------------|
| Single-scale `NonCausalDiscriminator` with redundant `nn.Sequential` wrapper | Carried over from P0 migration pending P5 | `src/rvq_codec/models/discriminator.py` | Cannot meet Stage B perceptual targets (`WB-PESQ >= 3.0`, `STOI >= 0.90`) | Replace with Patch MSD + MS-STFT-D in P5 (D10) |
| Absolute paths serialized into JSON manifests | `audio_path.resolve()` used in `build_manifest` | `src/rvq_codec/data/manifest.py` line 58 | Manifests break if dataset directory moves or is mounted at a different path in Docker/cloud GPU | Support root-relative paths or a `--data-root` prefix option |
| `from_dict` lacks scalar/Literal type checking | Minimal typed dataclass loader built in P0 | `src/rvq_codec/utils/config.py` | Mis-typed YAML scalars (e.g., string `"3e-4"` parsed as `str` in YAML 1.1 or wrong int/float) fail late during training instead of config load | Validate primitive types and `Literal` values in `from_dict` |
| `CausalConv.step` does not validate chunk stride alignment or state shape | Validation currently lives only on `Codec.encode_step` | `src/rvq_codec/models/conv.py` | Direct layer callers passing unaligned chunks or mismatched state shapes get silent truncation or raw PyTorch shape errors | Add shape/alignment checks or enforce strictly in P6 `StreamingWrapper` |
| Legacy `STFTLOSS` all-caps class name & `unittest.TestCase` test style | Carried over from pre-P0 prototype | `src/rvq_codec/losses/reconstruction.py`, `tests/unit/test_codec.py` | Minor convention inconsistency | Rename/migrate opportunistically when touching those files |
| `ruff format --check` omitted from `Makefile`/`ci.yaml`, `mypy` excludes `tests/` | Only `.pre-commit-config.yaml` runs `ruff-format` | `Makefile`, `.github/workflows/ci.yaml` | Formatting drift and untyped test helpers if pre-commit is bypassed | Add `uv run ruff format --check` to `make lint` |

### 3) Security Concerns

| Risk | OWASP category (if applicable) | Evidence | Current mitigation | Gap |
|------|--------------------------------|----------|--------------------|-----|
| Untrusted checkpoint deserialization (pickle RCE) | A08 (Software and Data Integrity Failures) | `src/rvq_codec/training/checkpoint.py` line 69 | Uses `torch.load(..., weights_only=True)` | Safe today; must preserve `weights_only=True` and keep checkpoint `config`/`extra` restricted to safe primitives |
| Untrusted YAML deserialization | A08 | `src/rvq_codec/utils/config.py` line 60 | Uses `yaml.safe_load` + strict schema key rejection | Safe today |
| Future UDP packet parsing / untrusted audio uploads (P8, P12) | A03 / A04 (Injection / Insecure Design) | `PLAN.md` §2.5, P8, P12 (`runtime/` not yet implemented) | Spec mandates strict packet bounds/version checks, `parse_errors` counter, 10 s clip cap | Not yet implemented; must enforce fuzz-tested bounds checking in P8 and audio validation in P12 |

### 4) Performance and Scaling Concerns

| Concern | Evidence | Current symptom | Scaling risk | Suggested improvement |
|---------|----------|-----------------|-------------|-----------------------|
| Single-process `DataLoader` (`num_workers=0`) + full-file `.flac` reads per sample | `scripts/train.py` lines 54–72 (`create_dataloader` uses default `num_workers=0`); `src/rvq_codec/data/transforms.py` (`sf.read` reads entire utterance before cropping 2 s) | Fast on tiny unit tests, unmeasured on 100-hour LibriSpeech | GPU/MPS starvation during Stage A/B training when decoding long FLAC files on main process | Expose `--num-workers` (and `pin_memory`/`persistent_workers`) in `scripts/train.py` and consider partial-frame reading via `sf.SoundFile.seek` |
| Slow CPU overfit test inside `tests/unit/` | `tests/unit/test_stage_a_training.py` (`test_single_clip_overfit_utilization_and_monotonic_residual_norm`, 120 steps on 2 s audio); live run took `52.99s` total for 50 tests | Slows local TDD feedback loop on CPU | Suite duration will grow further once Stage B, streaming equivalence (20 utterances), and ONNX tests are added | Mark slow convergence/gate tests with `@pytest.mark.slow` so fast unit checks run in `< 4s` while CI runs full gates |
| `STFTLOSS` recalculates `Spectrogram` on full masked tensor for non-uniform masks | `src/rvq_codec/losses/reconstruction.py` lines 109–118, 149–152 | Not triggered for uniform 2,880-sample context mask (fast contiguous slice path applies) | Non-uniform per-sample masks would zero-pad masked regions and bias spectral convergence / log-mag L1 norms | Document contiguous-mask requirement or handle per-sample slicing if variable-length masks are ever introduced |

### 5) Fragile/High-Churn Areas

From `docs/codebase/.codebase-scan.txt` (last 90 days commit counts):

| Area | Why fragile | Churn signal | Safe change strategy |
|------|-------------|-------------|----------------------|
| `src/rvq_codec/models/codec.py` | Central composition contract shared by training, streaming, and future ONNX export; signature evolved across P0→P1→P2→P4 | 4 commits (tied #1 highest churn) | Keep `tests/unit/test_causal_streaming.py` and `test_codec.py` green on every change; preserve 4-tuple and `encode_step`/`decode_step` contracts |
| `scripts/train.py` | CLI wrapper rewritten as training matured from P0 prototype to P4 Stage A; will change again for Stage B (P5) | 4 commits (tied #1 highest churn) | Keep thin; move reusable logic into `src/rvq_codec/training/` and add CLI smoke tests |
| `src/rvq_codec/models/conv.py` | Subtle causal padding (`P = K - s`) and `CausalConvTranspose` `prev_frame` slicing math; `weight_norm` interacts with P7 export | 2 commits, 256 LOC (2nd largest source file) | Never edit without running block-causality, no-waste gradient probe, RF `== 2,662`, and per-layer streaming equivalence tests |
| `src/rvq_codec/models/quantizer/{vq_layer,residual_vq}.py` | Subtle stop-gradient / `1×` STE Jacobian / post-EMA gather invariants | 2 commits each | Always run all 16 tests in `tests/unit/test_quantizer.py` after any change |
| `src/rvq_codec/training/trainer.py` | Largest source file (320 LOC); combines configs, device resolution, optimizer, logging, validation, and checkpointing | Added in P4; will extend/pair with Stage B in P5 | Extract shared training utilities before duplicating logic into Stage B |

### 6) `[ASK USER]` Questions

1. `[ASK USER]` **Stage A real-data training timing:** Should we run full multi-epoch Stage A training on LibriSpeech `train-clean-100` (on GPU/MPS) and verify real-speech quality before starting P5, or proceed directly with implementing P5 (Stage B code & CPU gate tests) first?
2. `[ASK USER]` **First-batch codebook data-init vs. `batch_size: 8`:** With `configs/training/stage_a_reconstruction.yaml` (`batch_size: 8`) and `configs/data/librispeech_100.yaml` (`109` frames/clip = `872` frames/batch < `1024` codebook entries), `CodebookEMA.init_from_data` initializes duplicate entries on batch 1. Would you prefer increasing `batch_size` (e.g., to `12` or `16`), accumulating multiple batches before data-init, or leaving `batch_size: 8` as-is?
3. `[ASK USER]` **Checkpoint resume & LR schedule:** Should we add `--resume` checkpoint loading, `--num-workers`, and an LR scheduler to `StageATrainer` / `scripts/train.py` before launching long GPU/MPS training runs (and reuse them in Stage B)?
4. `[ASK USER]` **Track ordering (P5 vs. Track B P8–P9):** `PLAN.md` notes Track B (`runtime/` P8–P9) can run in parallel with Track A using a stub codec. Do you want to proceed strictly sequentially (`P5 → P6 → P7 → P8...`) or build Track B (`runtime/`) in parallel?

### 7) Evidence

- `docs/codebase/.codebase-scan.txt` (TODO scan, High-Churn Files, Code Metrics)
- `docs/phase_register.md`
- `configs/training/stage_a_reconstruction.yaml`
- `configs/data/librispeech_100.yaml`
- `src/rvq_codec/models/quantizer/codebook_ema.py`
- `src/rvq_codec/training/trainer.py`
- `src/rvq_codec/training/checkpoint.py`
- `src/rvq_codec/data/manifest.py`
- `src/rvq_codec/data/transforms.py`
- `src/rvq_codec/models/discriminator.py`
- `src/rvq_codec/models/conv.py`
- `src/rvq_codec/losses/reconstruction.py`
- `src/rvq_codec/utils/config.py`
- `scripts/train.py`
- `Makefile`
- `.github/workflows/ci.yaml`
