import math

import numpy as np
import pytest

from runtime.bitstream.packetizer import pack_packet, unpack_packet
from runtime.jitter_buffer.buffer import JitterBuffer
from runtime.jitter_buffer.playout_clock import PlayoutClock
from runtime.jitter_buffer.plc import PLCMode, create_plc
from runtime.transport.network_sim import NetworkSimConfig, NetworkSimulator


class _DeterministicStubCodec:
    """PyTorch-free deterministic stub codec mapping 8 codes <-> (16,) latent <-> 320 samples."""

    def __init__(self, frame_size: int = 320, latent_dim: int = 16) -> None:
        self.frame_size = frame_size
        self.latent_dim = latent_dim
        self._phase_grid = np.arange(frame_size, dtype=np.float32) / 16000.0

    def dequantize(self, codes: tuple[int, ...]) -> np.ndarray:
        z = np.zeros(self.latent_dim, dtype=np.float32)
        for i, c in enumerate(codes):
            z[i % self.latent_dim] += ((c % 64) + 1) / 64.0
        return z

    def decode_step(self, latent: np.ndarray) -> np.ndarray:
        amp = float(np.clip(np.mean(np.abs(latent)), 0.0, 0.8))
        freq = 220.0 + 40.0 * float(latent[0])
        return (amp * np.sin(2.0 * math.pi * freq * self._phase_grid)).astype(np.float32)


def _run_playout_sim(
    sim_cfg: NetworkSimConfig,
    plc_mode: PLCMode,
    *,
    num_frames: int = 120,
    initial_seq: int = 0,
    target_depth: int = 3,
    force_burst_at: int | None = None,
    force_burst_len: int = 5,
) -> tuple[list[np.ndarray], JitterBuffer, int]:
    stub = _DeterministicStubCodec()
    jb = JitterBuffer(target_depth=target_depth, capacity=64)
    plc = create_plc(plc_mode, frame_size=320, max_repeats=3, latent_dim=stub.latent_dim)
    clock = PlayoutClock(frame_interval_s=0.020)
    sim = NetworkSimulator(sim_cfg)

    raw_packets = [
        pack_packet(
            [(i * 7 + s) % 1024 for s in range(8)],
            seq_num=(initial_seq + i) & 0xFFFF,
            timestamp=i,
        )
        for i in range(num_frames)
    ]

    if force_burst_at is not None:
        arrivals = [
            (i * 20.0, raw_packets[i])
            for i in range(num_frames)
            if not (force_burst_at <= i < force_burst_at + force_burst_len)
        ]
    else:
        scheduled = sim.simulate_stream(raw_packets, frame_interval_ms=20.0)
        arrivals = [(item.delivery_time_ms, item.payload) for item in scheduled]

    arrival_idx = 0
    emitted: list[np.ndarray] = []
    # Start playout after target_depth * 20 ms jitter-buffer priming delay.
    playout_offset_ms = target_depth * 20.0

    def _on_tick(tick: int) -> None:
        nonlocal arrival_idx
        now_ms = playout_offset_ms + tick * 20.0
        while arrival_idx < len(arrivals) and arrivals[arrival_idx][0] <= now_ms:
            pkt = unpack_packet(arrivals[arrival_idx][1])
            jb.insert(pkt)
            arrival_idx += 1

        _, popped = jb.pop_next()
        if popped is None:
            frame = plc.conceal(decode_fn=stub.decode_step)
        else:
            z_q = stub.dequantize(popped.codes)
            audio = stub.decode_step(z_q)
            frame = plc.on_good_frame(audio, latent=z_q)
        emitted.append(frame)

    clock.run_ticks(num_frames, _on_tick, realtime=False)
    return emitted, jb, plc.plc_invocations


@pytest.mark.parametrize("plc_mode", ["v1", "v2"])
@pytest.mark.parametrize(
    "scenario",
    [
        ("loss_5pct", NetworkSimConfig(loss_rate=0.05, jitter_ms=15.0, seed=11), None),
        (
            "loss_15pct",
            NetworkSimConfig(loss_rate=0.15, jitter_ms=20.0, reorder_prob=0.1, seed=22),
            None,
        ),
        ("burst_5frames", NetworkSimConfig(seed=33), 20),
    ],
)
def test_p9_gate_impairment_scenarios_v1_and_v2(
    plc_mode: PLCMode,
    scenario: tuple[str, NetworkSimConfig, int | None],
) -> None:
    name, sim_cfg, burst_at = scenario
    emitted, jb, plc_calls = _run_playout_sim(
        sim_cfg,
        plc_mode,
        num_frames=120,
        force_burst_at=burst_at,
        force_burst_len=5,
    )

    assert len(emitted) == 120
    for frame in emitted:
        assert frame.shape == (320,)
        assert frame.dtype == np.float32
        assert np.isfinite(frame).all()

    assert plc_calls == jb.stats.missing
    assert jb.stats.missing > 0

    if name == "burst_5frames":
        assert burst_at is not None
        rms = [float(np.sqrt(np.mean(emitted[burst_at + k] ** 2))) for k in range(5)]
        # Losses 1..3 smoothly decay; losses 4..5 (> 3 consecutive) fade to exact silence.
        assert rms[0] > rms[1] > rms[2] > 0.0, rms
        assert np.max(np.abs(emitted[burst_at + 3])) == 0.0
        assert np.max(np.abs(emitted[burst_at + 4])) == 0.0


def test_late_packets_never_overwrite_and_uint16_wraparound() -> None:
    jb = JitterBuffer(target_depth=3, capacity=16)

    def _pkt(seq: int, code0: int) -> bytes:
        return pack_packet([code0, 1, 2, 3], seq_num=seq, timestamp=seq)

    # Prime across uint16 wraparound: 65534, 65535, 0 (arrive slightly reordered).
    assert jb.insert(unpack_packet(_pkt(65535, 11))) == "inserted"
    assert jb.insert(unpack_packet(_pkt(65534, 10))) == "inserted"
    assert jb.insert(unpack_packet(_pkt(0, 12))) == "inserted"
    assert jb.is_ready is True

    # Duplicate packet is rejected without overwriting or double-counting.
    assert jb.insert(unpack_packet(_pkt(65535, 999))) == "duplicate"
    assert jb.stats.dropped_duplicate == 1

    seq0, p0 = jb.pop_next()
    assert seq0 == 65534 and p0 is not None and p0.codes[0] == 10

    seq1, p1 = jb.pop_next()
    assert seq1 == 65535 and p1 is not None and p1.codes[0] == 11

    # Late packet for already-played seq 65534 must be rejected and increment dropped_late.
    assert jb.insert(unpack_packet(_pkt(65534, 777))) == "late"
    assert jb.stats.dropped_late == 1

    # Slot 0 pops cleanly, followed by missing slot 1.
    seq2, p2 = jb.pop_next()
    assert seq2 == 0 and p2 is not None and p2.codes[0] == 12
    seq3, p3 = jb.pop_next()
    assert seq3 == 1 and p3 is None
    assert jb.stats.missing == 1

    # Late arrival for already-played missing slot 1 must not overwrite or insert.
    assert jb.insert(unpack_packet(_pkt(1, 555))) == "late"
    assert jb.stats.dropped_late == 2


def test_playout_clock_realtime_ticks() -> None:
    clock = PlayoutClock(frame_interval_s=0.005)
    seen: list[int] = []
    clock.run_ticks(3, seen.append, realtime=True)
    assert seen == [0, 1, 2]
    assert clock.ticks == 3
