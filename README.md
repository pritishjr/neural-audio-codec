<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Honk&size=40&pause=1000&color=F7F514&width=435&lines=Stream-VQ" alt="Typing SVG" /></a>


**A strictly causal `16 kHz` neural speech codec (`0.5–4.0 kbps`, `20 ms` frames) with a PyTorch-free ONNX Runtime stack, bit-packed UDP transport, jitter buffer, packet-loss concealment, and an in-browser WebAssembly demo.**

[**Live Browser Demo (WASM)**](https://huggingface.co/spaces/pritishjr/stream-vq) · [**ONNX Weights (Hugging Face)**](https://huggingface.co/pritishjr/stream-vq) · [**Training & Release Runbook**](TRAINING.md)

---

## What It Builds

Stream-VQ separates offline training (`src/rvq_codec/`, PyTorch) from real-time inference and transport (`runtime/`, NumPy + ONNX Runtime only). The same causal architecture runs offline in PyTorch, frame-by-frame in native CPU ONNX Runtime, inside a PyTorch-free Linux Docker container, and directly in a web browser via `onnxruntime-web` WASM.

```text
16 kHz mono PCM (320 samples / 20 ms)
  │
  ▼  CausalEncoder (3.75M params, strides 2·4·5·8 → hop 320, 18 explicit states)
z ∈ R^{128}  @ 50 Hz
  │
  ▼  ResidualVQ (1.05M params, 8 stages × 1024 codes × 128 dims, quantizer dropout)
codes ∈ [0, 1023]^{N_active}  (N_active ∈ 1..8 → 0.5–4.0 kbps)
  │
  ▼  Bit-Packed UDP Packetizer (8 B header + ceil(10·N / 8) B payload = 18 B @ 4 kbps)
  │   └─► Non-blocking UDP / NetworkSimulator → JitterBuffer (60 ms) → PLC (off / v1 / v2)
  ▼  CausalDecoder (4.01M params, strides 8·5·4·2 → hop 320, 18 explicit states)
16 kHz mono PCM (320 samples / 20 ms)
```

---

## Key Specifications

| Property | Value |
|---|---|
| Sample rate / frame hop | `16,000 Hz` mono / `320` samples (`20 ms`, `50 Hz`) |
| Total parameters | `8,806,690` (`3.75M` enc · `1.05M` RVQ · `4.01M` dec) |
| Bitrates (variable, single model) | `0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 kbps` (`1..8` stages) |
| Causality & receptive field | Block-causal (`P = K - s`, zero future lookahead), `RF = 2,662` samples (`166.4 ms`) |
| Offline ↔ streaming parity | `< 1e-5` (`float32`, chunks `{320, 640, 960}`); FP32 ONNX vs PyTorch `1.42e-7` |
| Quantized artifact footprint | `18.69 MB` (`3.65 MB` enc INT8 · `11.04 MB` dec INT8 · `4.00 MB` FP32 codebooks) |
| Runtime dependencies | `numpy`, `onnxruntime` (zero `torch`; `sounddevice` lazy-loaded for live mic only) |

---

## Measured Performance

### Single-Threaded CPU Real-Time Factor (`20 ms` frame)

| Platform & Precision | Encode | NumPy RVQ | Decode | Total RTF |
|---|---:|---:|---:|---:|
| Apple M1 — FP32 | `2.31 ms` (`0.116`) | `0.21 ms` | `2.36 ms` (`0.118`) | `0.244` |
| Apple M1 — INT8 | `1.08 ms` (`0.054`) | `0.21 ms` | `1.78 ms` (`0.089`) | `0.153` |
| Linux CPU — FP32 | `1.87 ms` (`0.094`) | `0.33 ms` | `2.38 ms` (`0.119`) | `0.229` |
| Linux CPU — INT8 | `1.94 ms` (`0.097`) | `0.33 ms` | `2.15 ms` (`0.108`) | `0.215` |

### End-to-End Codec-Side Delay & Stability (`jitter_depth = 3`, `plc = v2`, INT8)

| Scenario | p50 Delay | p95 Delay | Underruns | Target |
|---|---:|---:|---:|---|
| In-process localhost UDP (`50 Hz`, M1) | `69.8 ms` | **`72.2 ms`** | `0` | `≤ 100 ms` |
| Two-process CLI `loopback-wav` (`50 Hz`, M1) | `72.6 ms` | **`75.3 ms`** | `0` | `≤ 100 ms` |
| PyTorch-free Docker `stream-vq-runtime` (two-process UDP) | `71.6 ms` | **`77.1 ms`** | `0` | `≤ 100 ms` |
| 10-minute continuous run (`30,000` frames @ `5%` loss + jitter/reorder/dup) | — | — | `0` | `0` crashes / underruns |

### Speech Quality (Stage A Reconstruction Baseline, LibriSpeech `test-clean`)

| Active Stages | Bitrate | WB-PESQ (`50` utts) | STOI (`50` utts) |
|---:|---:|---:|---:|
| 1 | `0.5 kbps` | `1.50` | `0.827` |
| 2 | `1.0 kbps` | `2.04` | `0.894` |
| 4 | `2.0 kbps` | `2.28` | `0.920` |
| 8 | `4.0 kbps` | `2.32` | `0.923` |

Packet-loss resilience on `example_1.wav` (Stage A INT8, `4.0 kbps`, `plc = v2`): `0%` loss `STOI 0.920` (`0` PLC) → `5%` loss `STOI 0.918` (`6` PLC) → `15%` loss `STOI 0.897` (`27` PLC). Stage B adversarial fine-tuning (`WB-PESQ ≥ 3.0` target) uses the rebalanced config in `configs/training/stage_b_adversarial.yaml`; see [TRAINING.md](TRAINING.md).

---

## Wire Protocol & Real-Time Pipeline

Packets use big-endian network byte order (`!BHIB`, `runtime/bitstream/packetizer.py`) with a `< 1200 B` MTU guard:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  version (8)  |               seq_num (uint16)                |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   timestamp (uint32 frame_idx)                |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| stages_pres(8)|    MSB-first packed RVQ codes (1..10 bytes)   |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- **Receive-thread invariant:** `PacketReceiver` validates headers, unpacks codes, and inserts into `JitterBuffer` only—never runs neural decoding on the socket thread; malformed datagrams increment `parse_errors` without crashing.
- **Jitter buffer (`runtime/jitter_buffer/buffer.py`):** Thread-safe `64`-slot ring buffer keyed by modular `uint16` `seq_num` (`target_depth = 3` frames / `60 ms`), rejecting late, duplicate, and overflow frames without overwriting played slots.
- **Packet-loss concealment (`runtime/jitter_buffer/plc.py`):** `off` (zero-fill), `v1` (last decoded frame with `32`-sample recovery crossfade), and `v2` (default: damps last `z_q` by `0.75^k` through `decoder_step` to preserve causal conv state), all fading smoothly to exact silence past `3` consecutive lost frames.

---

## Quickstart

### 1. Try Immediately in Your Browser (Zero Install)

Open the live Static Space at **[huggingface.co/spaces/pritishjr/stream-vq](https://huggingface.co/spaces/pritishjr/stream-vq)**, or open `index.html` from any static host (`python -m http.server`). It fetches the ONNX graphs, `codebooks.npy`, and `test-clean` examples directly from Hugging Face and runs inference in WebAssembly.

### 2. PyTorch-Free Runtime Docker Container

```bash
docker build -f docker/Dockerfile.runtime -t stream-vq-runtime .

# Confirm PyTorch is absent and run packetizer / UDP / jitter-buffer / PLC tests
docker run --rm stream-vq-runtime python -c "import importlib.util; assert importlib.util.find_spec('torch') is None"
docker run --rm stream-vq-runtime pytest tests/unit/test_runtime_isolation.py tests/unit/test_packetizer.py tests/network/
```

### 3. Local Real-Time UDP Loopback & Impairment Sweep

```bash
uv sync --frozen --no-dev

# Two-process localhost UDP WAV loopback (reports p50/p95 codec-side latency)
uv run python scripts/run_realtime_demo.py --mode loopback-wav \
  --artifact-dir checkpoints/onnx_stage_a \
  --input-wav checkpoints/onnx_stage_a/examples/example_1.wav \
  --output-wav out.wav --precision int8 --plc v2

# Deterministic 0% / 5% / 15% packet-loss sweep
uv run python scripts/run_realtime_demo.py --mode impairment-sweep \
  --artifact-dir checkpoints/onnx_stage_a \
  --input-wav checkpoints/onnx_stage_a/examples/example_1.wav
```

### 4. Local Python Gradio UI (Optional)

```bash
pip install -r requirements.txt
python app.py
```

### 5. Training, Evaluation & ONNX Export

See **[TRAINING.md](TRAINING.md)** for the full Stage A → Stage B → evaluation → ONNX/INT8 export → Hugging Face publish runbook.

### 6. Development Checks

```bash
uv sync --frozen --extra train --extra dev
make lint          # ruff + mypy across src, runtime, scripts, tests, app.py
make test          # full unit, causality, streaming equivalence, network, and integration suite
make test-runtime  # PyTorch-free runtime isolation, packetizer, and network tests
```

---

## Repository Layout

```text
.
├── index.html                  # Self-contained Static HF Space app (onnxruntime-web WASM)
├── app.py                      # Local CPU-only Gradio demo (PyTorch-free)
├── requirements.txt            # PyTorch-free / PortAudio-free Gradio requirements
├── TRAINING.md                 # End-to-end Stage A/B training, export, and HF publish guide
├── runtime/                    # Strictly PyTorch-free streaming inference & transport stack
│   ├── inference.py            # ONNX Runtime CPU sessions + NumPy RVQ + with_fresh_state()
│   ├── pipeline.py             # StreamSender/StreamReceiver, UDP/simulated/live loopback
│   ├── bitstream/packetizer.py # v1 wire header (!BHIB) & MSB-first code bit-packing
│   ├── transport/              # Non-blocking UDP socket, frame pacing, NetworkSimulator
│   └── jitter_buffer/          # Modular uint16 ring buffer, PlayoutClock, PLC (off/v1/v2)
├── src/rvq_codec/              # PyTorch training, causality, evaluation, and ONNX export
│   ├── models/                 # CausalConv/ConvTranspose, Encoder, Decoder, RVQ, Discriminators
│   ├── streaming/              # Receptive field math (2,662 samples) & StreamingCodecWrapper
│   ├── data/                   # Speaker-disjoint LibriSpeech manifests & 2,880-sample context crops
│   ├── losses/                 # 5-scale masked STFT, L1, commitment, hinge GAN, feature matching
│   ├── training/               # Stage A/B trainers, shared loop, quantizer dropout, checkpoints
│   ├── evaluation/             # WB-PESQ, STOI, log-mel distance, 1..8 stage sweep
│   └── export/                 # weight_norm stripping, ONNX export, dynamic QUInt8 quantization
├── scripts/                    # train.py, evaluate.py, export.py, run_realtime_demo.py
├── configs/                    # YAML configs for LibriSpeech data, Stage A, Stage B, ONNX export
├── docker/                     # Dockerfile.runtime (PyTorch-free + tc netem) & Dockerfile.train
└── tests/                      # Unit, causality, streaming equivalence, network, integration suites
```

---

## Verification & CI

GitHub Actions (`.github/workflows/ci.yaml`) enforces three independent jobs on every push and pull request:

1. **`lint-and-test`:** `ruff`, `mypy`, and the full pytest suite (block-causality, no-waste gradient alignment, receptive field, `< 1e-5` streaming equivalence, ONNX parity, two-process UDP latency, and Space tests) using CPU PyTorch wheels.
2. **`runtime-isolation`:** Installs without `[train]`, verifies `torch` is absent, verifies `requirements.txt` excludes `torch` and `sounddevice`, and runs the PyTorch-free runtime/network tests.
3. **`docker-runtime`:** Builds `docker/Dockerfile.runtime` and verifies `import torch` fails and all `23` runtime/network tests pass inside the container.
