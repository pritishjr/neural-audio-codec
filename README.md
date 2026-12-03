---
title: Stream-VQ
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.23.0"
app_file: app.py
python_version: "3.13"
pinned: false
---

# Stream-VQ — Real-Time Causal Neural Speech Codec

Strictly causal `16 kHz` mono neural speech codec (`0.5–4.0 kbps`, `20 ms` / `320`-sample frames) with an `8`-stage Residual Vector Quantizer (RVQ), PyTorch-free ONNX Runtime CPU inference (`FP32` and `INT8`), bit-packed UDP streaming, jitter buffer, and packet-loss concealment (`v1` audio repeat / `v2` latent repeat).

## Highlights

- **Block-causal with zero lookahead:** `P = K - s` causal convs + `CausalConvTranspose` `prev_frame` caching (`RF = 2,662` samples); offline and chunked streaming match within `< 1e-5`.
- **Single-threaded CPU speed (Apple M1, INT8 ONNX):** encode `1.08 ms` (`RTF 0.054`), RVQ `0.21 ms`, decode `1.78 ms` (`RTF 0.089`), total `RTF 0.153` (`18.69 MB` footprint).
- **End-to-end latency (`jitter_depth = 3`, `plc = v2`):** `p95 = 75.3 ms` two-process localhost UDP (`77.1 ms` inside PyTorch-free Docker runtime), well under the `100 ms` target.
- **Strictly PyTorch-free runtime:** `runtime/` and the Gradio Space (`app.py`, `requirements.txt`) have zero `torch` imports and run headless without PortAudio.

## Quickstart

### 1. PyTorch-Free Runtime Container

```bash
docker build -f docker/Dockerfile.runtime -t stream-vq-runtime .
docker run --rm stream-vq-runtime pytest tests/unit/test_runtime_isolation.py tests/unit/test_packetizer.py tests/network/
```

### 2. Local Real-Time WAV Loopback / Impairment Sweep

```bash
uv sync --frozen --no-dev
uv run python scripts/run_realtime_demo.py --mode loopback-wav \
  --artifact-dir checkpoints/onnx_stage_b --input-wav sample.wav --output-wav out.wav
```

### 3. Local Gradio Demo (CPU)

```bash
pip install -r requirements.txt
STREAM_VQ_ARTIFACT_DIR=checkpoints/onnx_stage_b python app.py
```

### 4. Publish ONNX Artifacts to Hugging Face (`pritishjr/stream-vq-onnx`)

```bash
huggingface-cli upload pritishjr/stream-vq-onnx checkpoints/onnx_stage_b .
huggingface-cli upload pritishjr/stream-vq-onnx path/to/examples examples
```

## Documentation

- [Architecture](docs/architecture.md)
- [Real-Time Design & Wire Protocol](docs/real_time_design.md)
- [Model Card & Training Reproducibility](docs/model_card.md)
- [Design Decisions](docs/decisions.md)
- [Phase Register](docs/phase_register.md)
