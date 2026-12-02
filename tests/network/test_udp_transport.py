import random
import socket
import time

import pytest

from runtime.bitstream.packetizer import MAX_MTU_BYTES, AudioPacket, pack_packet, unpack_packet
from runtime.transport.network_sim import NetworkSimConfig, NetworkSimulator
from runtime.transport.udp_socket import FramePacedSender, PacketReceiver, UDPSocket


def test_localhost_udp_loopback_delivers_100_percent_in_order() -> None:
    received: list[AudioPacket] = []

    with (
        UDPSocket(("127.0.0.1", 0)) as rx_sock,
        UDPSocket(("127.0.0.1", 0)) as tx_sock,
    ):
        receiver = PacketReceiver(rx_sock, on_packet=received.append, poll_timeout_s=0.002)
        receiver.start()
        try:
            sender = FramePacedSender(
                tx_sock,
                rx_sock.local_addr,
                frame_interval_s=0.0,
                initial_seq=65530,  # Cross uint16 wraparound mid-stream.
            )
            num_frames = 25
            expected_codes = [
                tuple((i * 13 + s) % 1024 for s in range(8)) for i in range(num_frames)
            ]
            for codes in expected_codes:
                sender.send_frame(codes)

            deadline = time.monotonic() + 2.0
            while len(received) < num_frames and time.monotonic() < deadline:
                time.sleep(0.005)
        finally:
            receiver.stop()

        assert len(received) == num_frames
        assert tx_sock.counters.packets_sent == num_frames
        assert rx_sock.counters.packets_received == num_frames
        assert rx_sock.counters.parse_errors == 0
        for idx, pkt in enumerate(received):
            assert pkt.seq_num == (65530 + idx) & 0xFFFF
            assert pkt.timestamp == idx
            assert pkt.codes == expected_codes[idx]


def test_udp_mtu_guard_and_fuzz_receiver_never_crashes() -> None:
    received: list[AudioPacket] = []
    rng = random.Random(12345)

    with (
        UDPSocket(("127.0.0.1", 0)) as rx_sock,
        UDPSocket(("127.0.0.1", 0)) as tx_sock,
    ):
        with pytest.raises(ValueError, match="MTU|payload length"):
            tx_sock.send(b"x" * MAX_MTU_BYTES, rx_sock.local_addr)
        with pytest.raises(ValueError, match="MTU|payload length"):
            tx_sock.send(b"", rx_sock.local_addr)

        receiver = PacketReceiver(rx_sock, on_packet=received.append, poll_timeout_s=0.002)
        receiver.start()
        try:
            # Send random, truncated, bad-version, and oversized raw UDP datagrams.
            raw_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                fuzz_payloads: list[bytes] = [
                    b"\x01",
                    b"\x01\x00\x00\x00\x00\x00\x00",
                    b"\x02\x00\x01\x00\x00\x00\x01\x01\x00\x00",
                    b"\x01" * (MAX_MTU_BYTES + 10),
                ]
                for _ in range(100):
                    length = rng.randint(1, 64)
                    # Start with version=99 so random bytes can never accidentally be valid v1.
                    fuzz_payloads.append(bytes([99]) + rng.randbytes(length - 1))

                for blob in fuzz_payloads:
                    raw_sock.sendto(blob, rx_sock.local_addr)

                # Follow with one valid packet to prove receiver stays alive after fuzzing.
                valid = pack_packet([1, 2, 3, 4], seq_num=7, timestamp=7)
                raw_sock.sendto(valid, rx_sock.local_addr)
            finally:
                raw_sock.close()

            deadline = time.monotonic() + 2.0
            while (
                rx_sock.counters.parse_errors < len(fuzz_payloads)
                or rx_sock.counters.packets_received < 1
            ) and time.monotonic() < deadline:
                time.sleep(0.005)
        finally:
            receiver.stop()

        assert rx_sock.counters.parse_errors == len(fuzz_payloads)
        assert rx_sock.counters.packets_received == 1
        assert len(received) == 1
        assert received[0].codes == (1, 2, 3, 4)


def test_network_simulator_deterministic_and_exercises_all_impairments() -> None:
    packets = [pack_packet([i % 1024] * 8, seq_num=i, timestamp=i) for i in range(200)]
    cfg = NetworkSimConfig(
        loss_rate=0.10,
        burst_prob=0.03,
        burst_length=4,
        jitter_ms=10.0,
        base_delay_ms=15.0,
        reorder_prob=0.10,
        duplicate_prob=0.10,
        seed=77,
    )

    sim1 = NetworkSimulator(cfg)
    sim2 = NetworkSimulator(cfg)
    out1 = sim1.simulate_stream(packets)
    out2 = sim2.simulate_stream(packets)
    assert out1 == out2

    # Verify loss, reordering, and duplicates all occurred.
    seqs = [unpack_packet(item.payload).seq_num for item in out1]
    unique_seqs = set(seqs)
    assert len(unique_seqs) < len(packets)  # loss happened
    assert len(seqs) > len(unique_seqs)  # duplicates happened
    assert any(seqs[i] > seqs[i + 1] for i in range(len(seqs) - 1))  # reordering happened

    # Zero-impairment config preserves 100% of packets in exact order.
    clean = NetworkSimulator(NetworkSimConfig(seed=0)).simulate_stream(packets)
    assert [unpack_packet(item.payload).seq_num for item in clean] == list(range(len(packets)))
