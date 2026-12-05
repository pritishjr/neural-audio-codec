import queue
import threading
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from runtime.bitstream.packetizer import AudioPacket, pack_packet, unpack_packet
from runtime.inference import ONNXCodecRuntime, Precision
from runtime.jitter_buffer.buffer import JitterBuffer
from runtime.jitter_buffer.playout_clock import PlayoutClock
from runtime.jitter_buffer.plc import PLCMode, create_plc
from runtime.transport.network_sim import NetworkSimConfig, NetworkSimulator
from runtime.transport.udp_socket import FramePacedSender, PacketReceiver, UDPSocket


class StreamingCodecProtocol(Protocol):
    """Minimal codec interface satisfied by ONNXCodecRuntime and test stubs."""

    sample_rate: int
    hop_size: int
    num_stages: int
    latent_dim: int
    bits_per_code: int

    def reset(self) -> None: ...
    def encode_frame(self, audio_chunk: np.ndarray) -> np.ndarray: ...
    def quantize(
        self,
        z: np.ndarray,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...
    def dequantize(self, codes: Any) -> np.ndarray: ...
    def decode_frame(self, z_q: np.ndarray) -> np.ndarray: ...
    def decode_latent_1d(self, latent: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class PipelineConfig:
    num_active_stages: int = 8
    jitter_depth: int = 3
    jitter_capacity: int = 64
    plc_mode: PLCMode = "v2"
    plc_max_repeats: int = 3
    precision: Precision = "int8"
    num_threads: int = 1


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


@dataclass(frozen=True)
class PipelineStats:
    frames_sent: int
    frames_played: int
    frames_decoded: int
    plc_invocations: int
    parse_errors: int
    dropped_late: int
    dropped_duplicate: int
    dropped_overflow: int
    underruns: int
    encode_rtf: float
    decode_rtf: float
    bitrate_kbps: float
    latency: LatencyStats

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_latency_stats(
    send_ns: dict[int, int],
    playout_ns: dict[int, int],
    *,
    frame_accumulation_ms: float = 20.0,
) -> LatencyStats:
    """Compute codec-side delay stats (ms) from monotonic sender/receiver timestamps."""
    delays_ms = [
        frame_accumulation_ms + (playout_ns[idx] - send_ns[idx]) / 1e6
        for idx in sorted(send_ns)
        if idx in playout_ns
    ]
    if not delays_ms:
        return LatencyStats(count=0, mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, max_ms=0.0)
    arr = np.asarray(delays_ms, dtype=np.float64)
    return LatencyStats(
        count=int(arr.size),
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        max_ms=float(np.max(arr)),
    )


def read_wav_mono_16k(path: str | Path, expected_sample_rate: int = 16000) -> np.ndarray:
    """Read a 16-bit PCM mono WAV file as 1D float32 samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sr != expected_sample_rate:
            raise ValueError(f"{path}: expected {expected_sample_rate} Hz, got {sr} Hz")
        if channels != 1:
            raise ValueError(f"{path}: expected mono WAV, got {channels} channels")
        if sampwidth != 2:
            raise ValueError(f"{path}: expected 16-bit PCM WAV, got {sampwidth * 8}-bit")
        raw = wf.readframes(wf.getnframes())
    return (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0).copy()


def write_wav_mono_16k(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 16000,
) -> Path:
    """Write a 1D float32 waveform to a 16-bit PCM mono WAV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return target


def _pad_to_hop(waveform: np.ndarray, hop_size: int) -> tuple[np.ndarray, int]:
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    orig_len = int(wav.size)
    if orig_len == 0:
        raise ValueError("Input waveform must be non-empty")
    rem = orig_len % hop_size
    if rem:
        wav = np.pad(wav, (0, hop_size - rem), mode="constant")
    return wav, orig_len


class StreamSender:
    """Encodes 320-sample frames via ONNX + NumPy RVQ and sends frame-paced UDP packets."""

    def __init__(
        self,
        codec: StreamingCodecProtocol,
        dest_addr: tuple[str, int],
        *,
        config: PipelineConfig | None = None,
        realtime: bool = True,
        sock: UDPSocket | None = None,
    ) -> None:
        self.codec = codec
        self.config = config or PipelineConfig()
        self._owns_sock = sock is None
        self.sock = sock if sock is not None else UDPSocket()
        self.clock = (
            PlayoutClock(frame_interval_s=codec.hop_size / float(codec.sample_rate))
            if realtime
            else None
        )
        # Pacing happens before encoding so send_timestamps_ns excludes idle wait time.
        self.sender = FramePacedSender(
            self.sock,
            dest_addr,
            frame_interval_s=0.0,
            bits_per_code=codec.bits_per_code,
            max_stages=codec.num_stages,
        )
        self.send_timestamps_ns: dict[int, int] = {}
        self.encode_time_s = 0.0
        self.frames_sent = 0

    def send_chunk(self, chunk: np.ndarray) -> bytes:
        if self.clock is not None:
            self.clock.wait_next_tick()
        frame_idx = self.sender.timestamp
        t_frame_ns = time.monotonic_ns()
        t0 = time.perf_counter()
        z = self.codec.encode_frame(chunk)
        _, codes = self.codec.quantize(z, num_active_stages=self.config.num_active_stages)
        self.encode_time_s += time.perf_counter() - t0
        self.send_timestamps_ns[frame_idx] = t_frame_ns
        pkt = self.sender.send_frame(codes[0])
        self.frames_sent += 1
        return pkt

    def send_waveform(self, waveform: np.ndarray) -> dict[int, int]:
        wav, _ = _pad_to_hop(waveform, self.codec.hop_size)
        self.codec.reset()
        if self.clock is not None:
            self.clock.reset()
        hop = self.codec.hop_size
        for start in range(0, wav.size, hop):
            self.send_chunk(wav[start : start + hop])
        return dict(self.send_timestamps_ns)

    @property
    def encode_rtf(self) -> float:
        if self.frames_sent == 0:
            return 0.0
        frame_s = self.codec.hop_size / float(self.codec.sample_rate)
        return (self.encode_time_s / self.frames_sent) / frame_s

    def close(self) -> None:
        if self._owns_sock:
            self.sock.close()


class StreamReceiver:
    """Receives UDP packets into a JitterBuffer and decodes on a monotonic 20 ms playout clock."""

    def __init__(
        self,
        codec: StreamingCodecProtocol,
        bind_addr: tuple[str, int] = ("127.0.0.1", 0),
        *,
        config: PipelineConfig | None = None,
        sock: UDPSocket | None = None,
    ) -> None:
        self.codec = codec
        self.config = config or PipelineConfig()
        self._owns_sock = sock is None
        self.sock = sock if sock is not None else UDPSocket(bind_addr=bind_addr)
        self.jitter_buffer = JitterBuffer(
            target_depth=self.config.jitter_depth,
            capacity=self.config.jitter_capacity,
        )
        self.plc = create_plc(
            self.config.plc_mode,
            frame_size=codec.hop_size,
            max_repeats=self.config.plc_max_repeats,
            latent_dim=codec.latent_dim,
        )
        self.receiver = PacketReceiver(
            self.sock,
            self._on_packet,
            bits_per_code=codec.bits_per_code,
            max_stages=codec.num_stages,
        )
        self.clock = PlayoutClock(frame_interval_s=codec.hop_size / float(codec.sample_rate))
        self.playout_timestamps_ns: dict[int, int] = {}
        self.decode_time_s = 0.0
        self.frames_played = 0
        self.frames_decoded = 0
        self.underruns = 0

    def _on_packet(self, packet: AudioPacket) -> None:
        self.jitter_buffer.insert(packet)

    @property
    def local_addr(self) -> tuple[str, int]:
        return self.sock.local_addr

    def decode_next_slot(self) -> np.ndarray:
        """Pop one jitter-buffer slot and decode or conceal (playout thread only)."""
        _, pkt = self.jitter_buffer.pop_next()
        t0 = time.perf_counter()
        if pkt is None:
            frame = self.plc.conceal(decode_fn=self.codec.decode_latent_1d)
        else:
            z_q = self.codec.dequantize(pkt.codes)
            audio = self.codec.decode_frame(z_q).reshape(self.codec.hop_size)
            frame = self.plc.on_good_frame(audio, latent=z_q.reshape(-1))
            self.playout_timestamps_ns[pkt.timestamp] = time.monotonic_ns()
            self.frames_decoded += 1
        self.decode_time_s += time.perf_counter() - t0
        self.frames_played += 1
        return frame

    def receive_frames(
        self,
        num_frames: int,
        *,
        realtime: bool = True,
        prime_timeout_s: float = 5.0,
    ) -> tuple[np.ndarray, dict[int, int]]:
        """Prime jitter buffer, drive playout for num_frames ticks, and return 1D float32 audio."""
        self.codec.reset()
        self.jitter_buffer.reset()
        self.plc.reset()
        self.clock.reset()
        self.playout_timestamps_ns.clear()
        self.decode_time_s = 0.0
        self.frames_played = 0
        self.frames_decoded = 0
        self.underruns = 0

        self.receiver.start()
        try:
            deadline = time.monotonic() + prime_timeout_s
            while not self.jitter_buffer.is_ready and time.monotonic() < deadline:
                time.sleep(0.002)
            if not self.jitter_buffer.is_ready:
                self.underruns += 1

            frames: list[np.ndarray] = []

            def _on_tick(_tick: int) -> None:
                frames.append(self.decode_next_slot())

            self.clock.run_ticks(num_frames, _on_tick, realtime=realtime)
            self.underruns += self.clock.overruns
        finally:
            self.receiver.stop()

        audio = (
            np.concatenate(frames, axis=0)
            if frames
            else np.zeros(0, dtype=np.float32)
        )
        return audio, dict(self.playout_timestamps_ns)

    @property
    def decode_rtf(self) -> float:
        if self.frames_played == 0:
            return 0.0
        frame_s = self.codec.hop_size / float(self.codec.sample_rate)
        return (self.decode_time_s / self.frames_played) / frame_s

    def close(self) -> None:
        self.receiver.stop()
        if self._owns_sock:
            self.sock.close()


def _build_loopback_stats(
    sender: StreamSender,
    receiver: StreamReceiver,
    cfg: PipelineConfig,
    send_ts: dict[int, int],
    playout_ts: dict[int, int],
) -> PipelineStats:
    codec = sender.codec
    frame_ms = (codec.hop_size / float(codec.sample_rate)) * 1000.0
    latency = compute_latency_stats(send_ts, playout_ts, frame_accumulation_ms=frame_ms)
    bitrate_kbps = (
        cfg.num_active_stages * codec.bits_per_code * (codec.sample_rate / codec.hop_size)
    ) / 1000.0
    jb_stats = receiver.jitter_buffer.stats
    return PipelineStats(
        frames_sent=sender.frames_sent,
        frames_played=receiver.frames_played,
        frames_decoded=receiver.frames_decoded,
        plc_invocations=receiver.plc.plc_invocations,
        parse_errors=receiver.receiver.counters.parse_errors,
        dropped_late=jb_stats.dropped_late,
        dropped_duplicate=jb_stats.dropped_duplicate,
        dropped_overflow=jb_stats.dropped_overflow,
        underruns=receiver.underruns,
        encode_rtf=sender.encode_rtf,
        decode_rtf=receiver.decode_rtf,
        bitrate_kbps=bitrate_kbps,
        latency=latency,
    )


def run_udp_loopback(
    waveform: np.ndarray,
    artifact_dir: str | Path,
    *,
    config: PipelineConfig | None = None,
    realtime: bool = True,
) -> tuple[np.ndarray, PipelineStats]:
    """End-to-end localhost UDP loopback using two independent ONNXCodecRuntime instances."""
    cfg = config or PipelineConfig()
    enc_rt = ONNXCodecRuntime(artifact_dir, precision=cfg.precision, num_threads=cfg.num_threads)
    dec_rt = enc_rt.with_fresh_state()
    wav, orig_len = _pad_to_hop(waveform, enc_rt.hop_size)
    num_frames = wav.size // enc_rt.hop_size

    receiver = StreamReceiver(dec_rt, bind_addr=("127.0.0.1", 0), config=cfg)
    sender = StreamSender(enc_rt, receiver.local_addr, config=cfg, realtime=realtime)

    send_ts: dict[int, int] = {}
    send_error: list[BaseException] = []

    def _sender_worker() -> None:
        try:
            send_ts.update(sender.send_waveform(wav))
        except BaseException as exc:
            send_error.append(exc)

    thread = threading.Thread(target=_sender_worker, name="stream-vq-udp-send", daemon=True)
    try:
        thread.start()
        out_audio, playout_ts = receiver.receive_frames(num_frames, realtime=realtime)
        thread.join(timeout=max(5.0, num_frames * 0.03 + 2.0))
        if send_error:
            raise send_error[0]
    finally:
        sender.close()
        receiver.close()

    stats = _build_loopback_stats(sender, receiver, cfg, send_ts, playout_ts)
    return out_audio[:orig_len], stats


def run_simulated_loopback(
    waveform: np.ndarray,
    codec: StreamingCodecProtocol,
    *,
    config: PipelineConfig | None = None,
    sim_config: NetworkSimConfig | None = None,
) -> tuple[np.ndarray, PipelineStats]:
    """Deterministic full-stack simulation: encode -> pack -> network_sim -> JB/PLC -> decode."""
    cfg = config or PipelineConfig()
    sim = NetworkSimulator(sim_config or NetworkSimConfig())
    active_codec: StreamingCodecProtocol = (
        codec.with_fresh_state() if isinstance(codec, ONNXCodecRuntime) else codec
    )
    wav, orig_len = _pad_to_hop(waveform, active_codec.hop_size)
    hop = active_codec.hop_size
    num_frames = wav.size // hop
    frame_ms = (hop / float(active_codec.sample_rate)) * 1000.0

    active_codec.reset()
    raw_packets: list[bytes] = []
    send_ms: dict[int, float] = {}
    encode_time_s = 0.0

    for frame_idx in range(num_frames):
        chunk = wav[frame_idx * hop : (frame_idx + 1) * hop]
        t0 = time.perf_counter()
        z = active_codec.encode_frame(chunk)
        _, codes = active_codec.quantize(z, num_active_stages=cfg.num_active_stages)
        encode_time_s += time.perf_counter() - t0
        raw_packets.append(
            pack_packet(
                codes[0],
                seq_num=frame_idx & 0xFFFF,
                timestamp=frame_idx,
                bits_per_code=active_codec.bits_per_code,
                max_stages=active_codec.num_stages,
            )
        )
        send_ms[frame_idx] = frame_idx * frame_ms

    arrivals = sim.simulate_stream(raw_packets, frame_interval_ms=frame_ms)
    jb = JitterBuffer(target_depth=cfg.jitter_depth, capacity=cfg.jitter_capacity)
    plc = create_plc(
        cfg.plc_mode,
        frame_size=hop,
        max_repeats=cfg.plc_max_repeats,
        latent_dim=active_codec.latent_dim,
    )
    clock = PlayoutClock(frame_interval_s=frame_ms / 1000.0)

    arrival_idx = 0
    playout_offset_ms = sim.config.base_delay_ms + cfg.jitter_depth * frame_ms
    emitted: list[np.ndarray] = []
    decode_time_s = 0.0
    frames_decoded = 0
    parse_errors = 0
    sim_delays_ms: list[float] = []

    def _on_tick(tick: int) -> None:
        nonlocal arrival_idx, decode_time_s, frames_decoded, parse_errors
        now_ms = playout_offset_ms + tick * frame_ms
        while arrival_idx < len(arrivals) and arrivals[arrival_idx].delivery_time_ms <= now_ms:
            try:
                pkt = unpack_packet(
                    arrivals[arrival_idx].payload,
                    bits_per_code=active_codec.bits_per_code,
                    max_stages=active_codec.num_stages,
                )
            except ValueError:
                parse_errors += 1
            else:
                jb.insert(pkt)
            arrival_idx += 1

        _, popped = jb.pop_next()
        t0 = time.perf_counter()
        if popped is None:
            frame = plc.conceal(decode_fn=active_codec.decode_latent_1d)
        else:
            z_q = active_codec.dequantize(popped.codes)
            audio = active_codec.decode_frame(z_q).reshape(hop)
            frame = plc.on_good_frame(audio, latent=z_q.reshape(-1))
            frames_decoded += 1
            dec_ms = (time.perf_counter() - t0) * 1000.0
            enc_avg_ms = (encode_time_s / num_frames) * 1000.0
            sim_delays_ms.append(
                frame_ms + (now_ms - send_ms[popped.timestamp]) + enc_avg_ms + dec_ms
            )
        decode_time_s += time.perf_counter() - t0
        emitted.append(frame)

    clock.run_ticks(num_frames, _on_tick, realtime=False)
    out_audio = np.concatenate(emitted, axis=0)[:orig_len]

    if sim_delays_ms:
        d_arr = np.asarray(sim_delays_ms, dtype=np.float64)
        latency = LatencyStats(
            count=int(d_arr.size),
            mean_ms=float(np.mean(d_arr)),
            p50_ms=float(np.percentile(d_arr, 50)),
            p95_ms=float(np.percentile(d_arr, 95)),
            max_ms=float(np.max(d_arr)),
        )
    else:
        latency = LatencyStats(count=0, mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, max_ms=0.0)

    frame_s = frame_ms / 1000.0
    bitrate_kbps = (cfg.num_active_stages * active_codec.bits_per_code * (1.0 / frame_s)) / 1000.0
    stats = PipelineStats(
        frames_sent=num_frames,
        frames_played=len(emitted),
        frames_decoded=frames_decoded,
        plc_invocations=plc.plc_invocations,
        parse_errors=parse_errors,
        dropped_late=jb.stats.dropped_late,
        dropped_duplicate=jb.stats.dropped_duplicate,
        dropped_overflow=jb.stats.dropped_overflow,
        underruns=0,
        encode_rtf=(encode_time_s / num_frames) / frame_s,
        decode_rtf=(decode_time_s / len(emitted)) / frame_s if emitted else 0.0,
        bitrate_kbps=bitrate_kbps,
        latency=latency,
    )
    return out_audio, stats


def run_live_loopback(
    artifact_dir: str | Path,
    *,
    duration_s: float = 10.0,
    config: PipelineConfig | None = None,
) -> PipelineStats:
    """Live microphone -> UDP -> jitter buffer/PLC -> speaker loopback (lazy sounddevice import)."""
    import sounddevice as sd  # Lazy import keeps headless servers PortAudio-free (D13).

    cfg = config or PipelineConfig()
    enc_rt = ONNXCodecRuntime(artifact_dir, precision=cfg.precision, num_threads=cfg.num_threads)
    dec_rt = enc_rt.with_fresh_state()
    hop = enc_rt.hop_size
    sr = enc_rt.sample_rate
    total_frames = max(1, int(round(duration_s * sr / hop)))

    receiver = StreamReceiver(dec_rt, bind_addr=("127.0.0.1", 0), config=cfg)
    sender = StreamSender(enc_rt, receiver.local_addr, config=cfg, realtime=False)
    mic_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
    play_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=4)
    demand = threading.Semaphore(0)
    stop_event = threading.Event()

    def _mic_cb(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
        if frames == hop and not stop_event.is_set():
            try:
                mic_queue.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

    def _spk_cb(outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
        if frames != hop:
            outdata.fill(0.0)
            return
        try:
            outdata[:, 0] = play_queue.get_nowait()
        except queue.Empty:
            receiver.underruns += 1
            outdata.fill(0.0)
        demand.release()

    def _send_loop() -> None:
        while not stop_event.is_set() and sender.frames_sent < total_frames:
            try:
                chunk = mic_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            sender.send_chunk(chunk)

    receiver.receiver.start()
    send_thread = threading.Thread(target=_send_loop, name="stream-vq-live-send", daemon=True)
    send_thread.start()
    try:
        with sd.InputStream(
            samplerate=sr, channels=1, dtype="float32", blocksize=hop, callback=_mic_cb
        ):
            deadline = time.monotonic() + 2.0
            while not receiver.jitter_buffer.is_ready and time.monotonic() < deadline:
                time.sleep(0.002)
            if not receiver.jitter_buffer.is_ready:
                receiver.underruns += 1

            # Pre-decode one frame so the hardware DAC callback drives playout 1:1 without drift.
            play_queue.put_nowait(receiver.decode_next_slot())
            with sd.OutputStream(
                samplerate=sr, channels=1, dtype="float32", blocksize=hop, callback=_spk_cb
            ):
                for _ in range(total_frames - 1):
                    if not demand.acquire(timeout=0.5):
                        receiver.underruns += 1
                        continue
                    play_queue.put(receiver.decode_next_slot(), timeout=0.5)
                demand.acquire(timeout=0.5)
    finally:
        stop_event.set()
        send_thread.join(timeout=1.0)
        sender.close()
        receiver.close()

    return _build_loopback_stats(
        sender,
        receiver,
        cfg,
        sender.send_timestamps_ns,
        receiver.playout_timestamps_ns,
    )
