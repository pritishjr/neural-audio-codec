# Stream-VQ Real-Time Design

The real-time stack under [`runtime/`](../runtime/) executes end-to-end streaming inference and UDP transport using only `numpy` and `onnxruntime` (plus lazy-imported `sounddevice` for live mic/speaker I/O only).

## Runtime Isolation & Concurrency

- **Zero training imports:** AST checks (`tests/unit/test_runtime_isolation.py`) and `docker/Dockerfile.runtime` fail the build if `torch`, `torchaudio`, or `rvq_codec` enter `runtime/`.
- **Headless compatibility:** `sounddevice` is imported lazily inside `run_live_loopback()` only so headless Linux containers and CPU-only web demos run without PortAudio.
- **Thread-isolated state views:** [`ONNXCodecRuntime.with_fresh_state()`](../runtime/inference.py) shares read-only ONNX sessions and `codebooks.npy` while giving each concurrent stream its own `enc_states` and `dec_states` lists.

## Latency Budget (`16 kHz`, `hop = 320`, `jitter_depth = 3`)

Target: **codec-side delay `≤ 100 ms` (p95)**, **CPU RTF `< 0.5`** for encode and decode.

| Stage | Budget | Measured (Apple M1, single-thread INT8) |
|---|---|---|
| Frame accumulation (`320 / 16000`) | `20.0 ms` | `20.0 ms` |
| Encoder + NumPy RVQ | `< 10.0 ms` (`RTF < 0.5`) | `1.08 + 0.21 = 1.29 ms` (`RTF 0.065`) |
| Packetize + localhost UDP | `< 2.0 ms` | `< 1.0 ms` |
| Jitter buffer priming (`3` frames) | `60.0 ms` (40–60 ms effective) | `~45–50 ms` |
| Decoder (`decoder_step_int8.onnx`) | `< 10.0 ms` (`RTF < 0.5`) | `1.78 ms` (`RTF 0.089`) |
| **Total codec-side delay (p95)** | **`≤ 100.0 ms`** | **`72.2 ms` in-proc / `75.3 ms` two-proc CLI** |

Sender and receiver exchange `time.monotonic_ns()` timestamps keyed by `uint32` `frame_index`, paced before encoding so idle sender wait never inflates latency.

## Bitstream Wire Protocol (`v1`)

Implemented in [`runtime/bitstream/packetizer.py`](../runtime/bitstream/packetizer.py), big-endian network byte order (`!BHIB`):

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  version (8)  |          seq_num (uint16)                     |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                     timestamp (uint32, frame_index)           |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| stages_pres(8)|   MSB-first packed RVQ codes (ceil(S*b/8) B)  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- At `8` stages × `10` bits: `8 B` header + `10 B` payload = **`18 B`/packet** (`4.0 kbps` audio payload; `~18.4 kbps` on wire including IPv4+UDP headers at `50 Hz`).
- MTU guard enforces `0 < len(packet) < 1200` bytes.
- Receiver invariants: the UDP receive thread (`PacketReceiver`) only validates headers, unpacks codes, and inserts into `JitterBuffer`; malformed packets increment `parse_errors` without crashing; decoding happens strictly on the playout thread.

## Jitter Buffer, Playout Clock & PLC

- **Jitter buffer ([`buffer.py`](../runtime/jitter_buffer/buffer.py)):** Thread-safe `seq_num`-keyed ring buffer (`capacity = 64`, `target_depth = 3` frames / `60 ms`) using modular `uint16` arithmetic (`seq_diff`). Late, duplicate, and overflow packets are discarded and counted without overwriting played slots.
- **Playout clock ([`playout_clock.py`](../runtime/jitter_buffer/playout_clock.py)):** Monotonic `20 ms` ticker (`wait_next_tick`) resyncing after `> 2×` OS pauses to prevent catch-up bursts, and counting missed frame deadlines as `overruns` (`underruns`). In `run_live_loopback`, decoding is driven 1:1 from speaker callback demand via a semaphore after priming to avoid dual-clock drift.
- **PLC ([`plc.py`](../runtime/jitter_buffer/plc.py)):**
  - `off` (`NullPLC`): zero-fill missing frames.
  - `v1` (`AudioRepeatPLC`): repeats last decoded audio frame with 32-sample crossfade on recovery and piecewise-linear fade to silence over `max_repeats = 3` consecutive losses.
  - `v2` (`LatentRepeatPLC`, default): damps last quantized latent `z_q` by `0.75^k` and runs `decoder_step` to preserve causal conv state, fading to exact silence after `3` consecutive losses (and feeding zero latents thereafter to settle decoder state).

## Running & Impairment Testing

```bash
# Two-process localhost WAV loopback
python scripts/run_realtime_demo.py --mode loopback-wav \
  --artifact-dir checkpoints/onnx_stage_b --input-wav sample.wav --output-wav out.wav

# Deterministic 0% / 5% / 15% packet-loss sweep via NetworkSimulator
python scripts/run_realtime_demo.py --mode impairment-sweep \
  --artifact-dir checkpoints/onnx_stage_b --input-wav sample.wav --eval-metrics

# PyTorch-free runtime container (includes iproute2 for Linux `tc netem`)
docker build -f docker/Dockerfile.runtime -t stream-vq-runtime .
docker run --rm stream-vq-runtime pytest tests/unit/test_runtime_isolation.py tests/unit/test_packetizer.py tests/network/
```
