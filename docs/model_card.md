# Stream-VQ Model Card

## Model Overview

- **Name:** Stream-VQ (`rvq-codec`)
- **Task:** Real-time, causal neural speech compression (`16 kHz` mono)
- **Architecture:** Causal Conv1D/ConvTranspose1D encoder-decoder (`C = 32 → 512`, `D = 128`, `hop = 320` / `20 ms`, `RF = 2,662` samples) + `8`-stage Residual Vector Quantizer (`K = 1,024` codes/stage, `10` bits/code)
- **Bitrates:** Variable `0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 kbps` (`1..8` active RVQ stages)
- **Artifact footprint (INT8 ONNX + FP32 codebooks):** `3.65 MB` encoder + `11.04 MB` decoder + `4.00 MB` codebooks = **`18.69 MB`** total

## Training Data

Trained on **LibriSpeech ASR Corpus** (`16 kHz` mono clean speech, CC BY 4.0) with verified zero speaker overlap across splits:

| Split | Source | Utterances | Speakers | Duration |
|---|---|---:|---:|---:|
| Train | `train-clean-100` | `28,539` | `251` | `100.59 h` |
| Validation | `dev-clean` | `2,703` | `40` | `5.39 h` |
| Test | `test-clean` | `2,620` | `40` | `5.40 h` |

Preprocessing: verified `16 kHz` mono, silence trimming, loudness normalization, `2.0 s` scored crops (hop-multiple) with `2,880`-sample leading context, and seeded gain/noise augmentation.

## Evaluation Results

### Stage A Reconstruction Baseline (`test-clean`, `50` utterances, `step = 20,000`)

Rolling codebook utilization: `98.8%–99.9%` across all 8 stages; residual norms strictly decreasing (`3.557 → 0.168`).

| Active Stages | Bitrate | WB-PESQ | STOI |
|---:|---:|---:|---:|
| 1 | `0.5 kbps` | `1.50` | `0.827` |
| 2 | `1.0 kbps` | `2.04` | `0.894` |
| 4 | `2.0 kbps` | `2.28` | `0.920` |
| 8 | `4.0 kbps` | `2.32` | `0.923` |

### Stage B Adversarial Fine-Tuning (`test-clean`)

> **Status:** Final Stage B hyperparameter re-run is in progress on GPU. Target gate at `4.0 kbps` (`8` stages): **`WB-PESQ ≥ 3.0`**, **`STOI ≥ 0.90`**, monotonic stage sweep (`1..8`), and trained-weight `0% / 5% / 15%` packet-loss PESQ/STOI table.

### CPU Real-Time Factor & Quantization Delta (`20 ms` frame, single-threaded ONNX Runtime)

| Platform & Precision | Encode | RVQ | Decode | Total RTF | FP32 vs PyTorch max diff |
|---|---:|---:|---:|---:|---:|
| Apple M1 — FP32 | `2.31 ms` (`0.116`) | `0.21 ms` | `2.36 ms` (`0.118`) | `0.244` | `1.42e-7` |
| Apple M1 — INT8 | `1.08 ms` (`0.054`) | `0.21 ms` | `1.78 ms` (`0.089`) | `0.153` | — |
| Linux CPU — FP32 (Stage A) | `1.87 ms` (`0.094`) | `0.33 ms` | `2.38 ms` (`0.119`) | `0.229` | `5.36e-7` |
| Linux CPU — INT8 (Stage A) | `1.94 ms` (`0.097`) | `0.33 ms` | `2.15 ms` (`0.108`) | `0.215` | — |

Stage A INT8 vs FP32 delta (`20` `test-clean` utts): `WB-PESQ 2.189 vs 2.313` (`Δ = -0.124`), `STOI 0.9251 vs 0.9252` (`Δ = -0.0001`). Re-measured upon final Stage B export.

### Real-Time Transport & Stability (P10, INT8 ONNX on Apple M1)

- **Two-process localhost UDP loopback (`jitter_depth = 3`, `plc = v2`):** `p50 = 72.6 ms`, **`p95 = 75.3 ms`**, `max = 77.2 ms` (`≤ 100 ms` gate met), `0` underruns.
- **10-minute continuous run (`30,000` frames @ `5%` loss + jitter/reorder/dup):** `0` crashes, `0` underruns, `0` parse errors.

## Reproducibility

Every run is reproducible from a committed YAML config, git SHA (`manifest.json["checkpoint_commit"]`), and fixed seed (`seed: 42`).

### Bare-Metal Linux NVIDIA GPU (`uv`, primary workflow)

```bash
uv sync --frozen --extra train --extra dev

# Stage A
uv run python scripts/train.py --stage a --config configs/training/stage_a_reconstruction.yaml \
  --data-config configs/data/librispeech_100.yaml \
  --train-manifest data/manifests/train.json --val-manifest data/manifests/val.json

# Stage B
uv run python scripts/train.py --stage b --config configs/training/stage_b_adversarial.yaml \
  --data-config configs/data/librispeech_100.yaml \
  --train-manifest data/manifests/train.json --val-manifest data/manifests/val.json

# Export FP32 + INT8 ONNX (best.pt tracks lowest val loss_stft; confirm via scripts/evaluate.py)
uv run python scripts/export.py --checkpoint checkpoints/stage_b/best.pt \
  --output-dir checkpoints/onnx_stage_b --config configs/export/onnx_int8.yaml
```

### Portable Cloud GPU Container (`docker/Dockerfile.train`, Linux `x86_64` + NVIDIA Container Toolkit)

```bash
docker build -f docker/Dockerfile.train \
  --build-arg GIT_SHA="$(git rev-parse --short HEAD)" \
  -t stream-vq-train .

# --ipc=host avoids PyTorch DataLoader OOM on Docker's default 64 MB /dev/shm.
docker run --rm --gpus all --ipc=host \
  -v "$PWD/data:/app/data" -v "$PWD/checkpoints:/app/checkpoints" \
  -e WANDB_API_KEY \
  stream-vq-train python scripts/train.py --stage a \
  --train-manifest data/manifests/train.json --val-manifest data/manifests/val.json
```

## Known Limitations

- **Clean English read speech only:** Trained on LibriSpeech `train-clean-100`; background noise, reverberation, music, singing, and non-English phonetics are out of domain.
- **Fixed `16 kHz` mono:** Higher sample rates must be resampled and downmixed before encoding.
- **Fixed jitter buffer & unencrypted UDP:** Jitter buffer depth is fixed (`3` frames / `60 ms`), and UDP transport has no SRTP encryption, FEC, or congestion control (all tracked in Post-MVP Backlog).
- **Dynamic INT8 quantization delta:** Conv-weight dynamic quantization incurs a small PESQ drop (`~0.12` on Stage A); keep `precision="fp32"` when CPU headroom allows.
