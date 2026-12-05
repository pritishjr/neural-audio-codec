import ast
import concurrent.futures
import json
import math
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from runtime.inference import ONNXCodecRuntime
from runtime.pipeline import (
    PipelineConfig,
    StreamReceiver,
    read_wav_mono_16k,
    run_live_loopback,
    run_simulated_loopback,
    run_udp_loopback,
    write_wav_mono_16k,
)
from runtime.transport.network_sim import NetworkSimConfig
from rvq_codec.evaluation.metrics import compute_stoi, compute_wb_pesq
from rvq_codec.export.onnx_export import export_codec_to_onnx
from rvq_codec.export.quantize_weights import quantize_exported_dir
from rvq_codec.models.codec import Codec


class _FastStubCodec:
    """Zero-overhead deterministic codec stub for 10-minute (30,000-frame) stability tests."""

    sample_rate = 16000
    hop_size = 320
    num_stages = 8
    latent_dim = 16
    bits_per_code = 10

    def reset(self) -> None:
        return None

    def encode_frame(self, audio_chunk: np.ndarray) -> np.ndarray:
        val = float(np.mean(audio_chunk))
        return np.full((1, self.latent_dim, 1), val, dtype=np.float32)

    def quantize(
        self,
        z: np.ndarray,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        active = self.num_stages if num_active_stages is None else num_active_stages
        code = int(np.clip(round((float(z[0, 0, 0]) + 1.0) * 511.0), 0, 1023))
        codes = np.full((1, active), code, dtype=np.int64)
        return z, codes

    def dequantize(self, codes: Any) -> np.ndarray:
        c0 = int(codes[0]) if len(codes) else 511
        val = (c0 / 511.0) - 1.0
        return np.full((1, self.latent_dim, 1), val, dtype=np.float32)

    def decode_frame(self, z_q: np.ndarray) -> np.ndarray:
        return np.full((1, 1, self.hop_size), float(z_q[0, 0, 0]), dtype=np.float32)

    def decode_latent_1d(self, latent: np.ndarray) -> np.ndarray:
        return np.full((self.hop_size,), float(latent[0]), dtype=np.float32)


@pytest.fixture(scope="module")
def exported_onnx_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("p10_onnx")
    torch.manual_seed(0)
    codec = Codec(
        channels=8,
        latent_dim=16,
        strides=(2, 4, 5, 8),
        dilations=(1, 3),
        num_stages=8,
        num_embeddings=32,
    )
    codec.eval()
    export_codec_to_onnx(codec, out_dir)
    quantize_exported_dir(out_dir)
    return out_dir


def _make_tone(seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / float(sr)
    wave = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) + 0.1 * np.sin(2.0 * math.pi * 440.0 * t)
    return wave.astype(np.float32)


def test_pipeline_has_lazy_sounddevice_import_only() -> None:
    path = Path(__file__).resolve().parents[2] / "runtime" / "pipeline.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "sounddevice"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "sounddevice"


def test_realtime_udp_loopback_latency_under_100ms(exported_onnx_dir: Path) -> None:
    wav = _make_tone(seconds=0.8)  # 40 frames @ 20 ms
    cfg = PipelineConfig(num_active_stages=8, jitter_depth=3, plc_mode="v2", precision="int8")

    out, stats = run_udp_loopback(wav, exported_onnx_dir, config=cfg, realtime=True)
    assert out.shape == wav.shape
    assert np.isfinite(out).all()
    assert stats.frames_sent == 40
    assert stats.frames_played == 40
    assert stats.frames_decoded == 40
    assert stats.plc_invocations == 0
    assert stats.parse_errors == 0
    assert stats.underruns == 0
    assert stats.latency.count == 40
    assert stats.latency.p95_ms <= 100.0, f"p95 latency {stats.latency.p95_ms:.2f} ms > 100 ms"


def test_two_process_cli_wav_loopback_under_100ms(
    exported_onnx_dir: Path,
    tmp_path: Path,
) -> None:
    in_wav = write_wav_mono_16k(tmp_path / "in.wav", _make_tone(seconds=0.6))
    out_wav = tmp_path / "out.wav"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_realtime_demo.py",
            "--mode",
            "loopback-wav",
            "--artifact-dir",
            str(exported_onnx_dir),
            "--input-wav",
            str(in_wav),
            "--output-wav",
            str(out_wav),
            "--precision",
            "int8",
            "--plc",
            "v2",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(proc.stdout)
    assert out_wav.is_file()
    out_samples = read_wav_mono_16k(out_wav)
    assert out_samples.size == 9600
    assert summary["frames_sent"] == 30
    assert summary["frames_played"] == 30
    assert summary["frames_decoded"] == 30
    assert summary["parse_errors"] == 0
    assert summary["underruns"] == 0
    assert summary["latency"]["count"] == 30
    assert summary["latency"]["p95_ms"] <= 100.0, summary["latency"]


def test_ten_minute_continuous_5pct_loss_stability() -> None:
    # 10 minutes at 16 kHz / hop 320 = 30,000 frames (9,600,000 samples).
    num_frames = 30_000
    wav = np.zeros(num_frames * 320, dtype=np.float32)
    wav[::320] = 0.2
    stub = _FastStubCodec()
    cfg = PipelineConfig(num_active_stages=8, jitter_depth=3, plc_mode="v2")
    sim_cfg = NetworkSimConfig(
        loss_rate=0.05,
        jitter_ms=15.0,
        reorder_prob=0.02,
        duplicate_prob=0.02,
        seed=42,
    )

    out, stats = run_simulated_loopback(wav, stub, config=cfg, sim_config=sim_cfg)
    assert out.size == wav.size
    assert np.isfinite(out).all()
    assert stats.frames_sent == num_frames
    assert stats.frames_played == num_frames
    assert stats.underruns == 0
    assert stats.parse_errors == 0
    assert stats.plc_invocations > 0
    assert stats.frames_decoded + stats.plc_invocations == num_frames


def test_impairment_suite_0_5_15_loss_reports_metrics(exported_onnx_dir: Path) -> None:
    wav = _make_tone(seconds=1.5)
    rt = ONNXCodecRuntime(exported_onnx_dir, precision="int8", num_threads=1)
    cfg = PipelineConfig(num_active_stages=8, jitter_depth=3, plc_mode="v2", precision="int8")

    plcs: list[int] = []
    for loss_rate in (0.0, 0.05, 0.15):
        out, stats = run_simulated_loopback(
            wav,
            rt,
            config=cfg,
            sim_config=NetworkSimConfig(loss_rate=loss_rate, jitter_ms=10.0, seed=7),
        )
        assert out.shape == wav.shape
        assert np.isfinite(out).all()
        assert stats.latency.p95_ms <= 100.0
        plcs.append(stats.plc_invocations)

        pesq = compute_wb_pesq(wav, out, sample_rate=16000)
        stoi = compute_stoi(wav, out, sample_rate=16000)
        assert math.isfinite(pesq)
        assert math.isfinite(stoi)

    assert plcs[0] == 0
    assert plcs[0] < plcs[1] < plcs[2]


def test_simulated_loopback_base_delay_and_concurrent_runtime(exported_onnx_dir: Path) -> None:
    wav = _make_tone(seconds=0.6)
    rt = ONNXCodecRuntime(exported_onnx_dir, precision="int8", num_threads=1)
    cfg = PipelineConfig(num_active_stages=8, jitter_depth=3, plc_mode="v2", precision="int8")
    sim_cfg = NetworkSimConfig(base_delay_ms=50.0, jitter_ms=15.0, seed=12)

    ref_out, ref_stats = run_simulated_loopback(wav, rt, config=cfg, sim_config=sim_cfg)
    assert ref_stats.frames_decoded == 30
    assert ref_stats.dropped_late == 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run_simulated_loopback, wav, rt, config=cfg, sim_config=sim_cfg)
        f2 = pool.submit(run_simulated_loopback, wav * 0.5, rt, config=cfg, sim_config=sim_cfg)
        out1, _ = f1.result()
        out2, _ = f2.result()

    ref_half, _ = run_simulated_loopback(wav * 0.5, rt, config=cfg, sim_config=sim_cfg)
    assert np.array_equal(out1, ref_out)
    assert np.array_equal(out2, ref_half)


def test_receiver_prime_timeout_counts_underrun() -> None:
    stub = _FastStubCodec()
    receiver = StreamReceiver(stub, bind_addr=("127.0.0.1", 0))
    try:
        audio, ts = receiver.receive_frames(3, realtime=False, prime_timeout_s=0.01)
    finally:
        receiver.close()
    assert audio.size == 960
    assert ts == {}
    assert receiver.underruns >= 1


def test_run_live_loopback_with_mocked_sounddevice(
    exported_onnx_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    played_frames: list[np.ndarray] = []

    class _FakeStream:
        def __init__(
            self,
            *,
            samplerate: int,
            channels: int,
            dtype: str,
            blocksize: int,
            callback: Any,
            is_input: bool,
        ) -> None:
            self._blocksize = blocksize
            self._channels = channels
            self._callback = callback
            self._is_input = is_input
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._loop, daemon=True)

        def _loop(self) -> None:
            idx = 0
            while not self._stop.is_set():
                buf = np.zeros((self._blocksize, self._channels), dtype=np.float32)
                if self._is_input:
                    buf[:, 0] = 0.1 * math.sin(idx)
                    self._callback(buf, self._blocksize, None, None)
                else:
                    self._callback(buf, self._blocksize, None, None)
                    played_frames.append(buf[:, 0].copy())
                idx += 1
                time.sleep(0.005)

        def __enter__(self) -> "_FakeStream":
            self._thread.start()
            return self

        def __exit__(self, *_exc: Any) -> None:
            self._stop.set()
            self._thread.join(timeout=1.0)

    fake_sd = types.ModuleType("sounddevice")
    fake_sd.InputStream = lambda **kw: _FakeStream(is_input=True, **kw)  # type: ignore[attr-defined]
    fake_sd.OutputStream = lambda **kw: _FakeStream(is_input=False, **kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    stats = run_live_loopback(
        exported_onnx_dir,
        duration_s=0.2,  # 10 frames @ 20 ms
        config=PipelineConfig(jitter_depth=2, plc_mode="v2", precision="int8"),
    )
    assert stats.frames_played == 10
    assert stats.frames_sent >= 10
    assert stats.frames_decoded > 0
    assert stats.parse_errors == 0
    assert len(played_frames) >= 10
    assert all(np.isfinite(frame).all() for frame in played_frames)

    # Stalled speaker callback must count underruns instead of raising queue.Full.
    class _StalledOutputStream(_FakeStream):
        def _loop(self) -> None:
            self._stop.wait()

    fake_sd.OutputStream = lambda **kw: _StalledOutputStream(is_input=False, **kw)  # type: ignore[attr-defined]
    stalled = run_live_loopback(
        exported_onnx_dir,
        duration_s=0.10,  # 5 frames -> 4 loop iterations > play_queue maxsize=4
        config=PipelineConfig(jitter_depth=2, plc_mode="v2", precision="int8"),
    )
    assert stalled.underruns >= 4
