# Stream-VQ End-to-End Retraining & Release Guide

Step-by-step runbook to retrain **Stage A** (reconstruction) and **Stage B** (adversarial), evaluate quality, export FP32 + INT8 ONNX artifacts, and update the live Hugging Face Space.

---

## 1. Environment Setup (Remote NVIDIA Linux GPU Host)

```bash
git pull --rebase
uv sync --frozen --extra train --extra dev
```

*(Optional W&B logging: `export WANDB_API_KEY=...`, or pass `--no-wandb` to `scripts/train.py`.)*

---

## 2. Prepare LibriSpeech `16 kHz` Manifests (Skip if `data/manifests/*.json` already exist)

Expected folder layout under `data/LibriSpeech/`: `train-clean-100/`, `dev-clean/`, `test-clean/`.

```bash
uv run python -c "
from rvq_codec.data.manifest import build_librispeech_manifests
build_librispeech_manifests('data/LibriSpeech', 'data/manifests')
"
```

This verifies `16 kHz` mono audio and asserts zero speaker overlap across `train.json`, `val.json`, and `test.json`.

---

## 3. Stage A — Reconstruction Training

Config: `configs/training/stage_a_reconstruction.yaml` (`20,000` steps, `bs=128`, `lr=6e-4`, `bf16`, quantizer dropout across `1..8` stages).

```bash
uv run python scripts/train.py \
  --stage a \
  --config configs/training/stage_a_reconstruction.yaml \
  --data-config configs/data/librispeech_100.yaml \
  --train-manifest data/manifests/train.json \
  --val-manifest data/manifests/val.json
```

To resume an interrupted run: add `--resume checkpoints/stage_a/latest.pt`.

**Stage A check:**
- Confirm rolling codebook utilization `≥ 50%` on all 8 stages and monotonically decreasing residual norms in `checkpoints/stage_a/metrics.jsonl`.
- Spot-check `test-clean`:

```bash
uv run python scripts/evaluate.py \
  --checkpoint checkpoints/stage_a/best.pt \
  --manifest data/manifests/test.json \
  --stages 1 2 4 8 \
  --max-utterances 50 \
  --output-json checkpoints/stage_a/eval_test.json
```

---

## 4. Stage B — Adversarial Fine-Tuning

Config: `configs/training/stage_b_adversarial.yaml` (`init_from_stage_a: checkpoints/stage_a/latest.pt`, rebalanced `stft_weight=15.0`, `l1_weight=2.0`, `fm_weight=10.0`, `adv_weight=1.0`, `best.pt` tracks phase-invariant `val/loss_stft`).

*(If you want Stage B to initialize from `checkpoints/stage_a/best.pt` instead of `latest.pt`, update `init_from_stage_a` in `configs/training/stage_b_adversarial.yaml` first.)*

```bash
uv run python scripts/train.py \
  --stage b \
  --config configs/training/stage_b_adversarial.yaml \
  --data-config configs/data/librispeech_100.yaml \
  --train-manifest data/manifests/train.json \
  --val-manifest data/manifests/val.json
```

To resume an interrupted run: add `--resume checkpoints/stage_b/latest.pt`.

---

## 5. Evaluate Stage B & Verify Gates

### Full `1..8` Stage Sweep (`test-clean`) + Listening Samples

```bash
uv run python scripts/evaluate.py \
  --checkpoint checkpoints/stage_b/best.pt \
  --manifest data/manifests/test.json \
  --stages 1 2 3 4 5 6 7 8 \
  --save-audio-dir checkpoints/stage_b/listening_samples \
  --output-json checkpoints/stage_b/eval_test.json
```

Targets at `8` stages (`4.0 kbps`): **`WB-PESQ ≥ 3.0`**, **`STOI ≥ 0.90`**, monotonic improvement from stage `1` → `8`, and clean manual listening check on `checkpoints/stage_b/listening_samples/`.

### Streaming Equivalence Gate (Trained Checkpoint)

```bash
CUDA_VISIBLE_DEVICES="" uv run pytest tests/unit/test_streaming_equivalence.py -v
```

---

## 6. Export FP32 + INT8 ONNX Artifacts

```bash
uv run python scripts/export.py \
  --checkpoint checkpoints/stage_b/best.pt \
  --output-dir checkpoints/onnx_stage_b \
  --config configs/export/onnx_int8.yaml
```

This strips `weight_norm`, verifies `< 1e-4` FP32 ONNX vs. PyTorch streaming parity, produces `encoder_step{,_int8}.onnx`, `decoder_step{,_int8}.onnx`, `codebooks.npy`, and `manifest.json`, and prints single-threaded CPU RTF.

### Real-Speech Packet-Loss Sweep (`0%` / `5%` / `15%`)

```bash
uv run python scripts/run_realtime_demo.py \
  --mode impairment-sweep \
  --artifact-dir checkpoints/onnx_stage_b \
  --input-wav checkpoints/stage_b/listening_samples/sample_00_orig.wav \
  --precision int8 --plc v2 --eval-metrics
```

---

## 7. Publish Updated Weights to Hugging Face (Live-Updates the Space Automatically)

Add 2–3 short `16 kHz` mono `test-clean` clips under `checkpoints/onnx_stage_b/examples/` (or keep the existing `examples/` already on Hugging Face), then upload:

```bash
uv run --with huggingface_hub hf auth login
uv run --with huggingface_hub hf upload pritishjr/stream-vq checkpoints/onnx_stage_b .
```

Because the Static HF Space (`index.html`) fetches artifacts at runtime from `https://huggingface.co/pritishjr/stream-vq/resolve/main/`, **uploading new weights immediately updates the live demo with zero Space redeploy needed.**
