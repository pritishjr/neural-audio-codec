import select
import socket
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import TracebackType

import numpy as np

from runtime.bitstream.packetizer import (
    MAX_MTU_BYTES,
    AudioPacket,
    PacketError,
    pack_packet,
    unpack_packet,
)


@dataclass
class TransportCounters:
    packets_sent: int = 0
    packets_received: int = 0
    parse_errors: int = 0
    dropped_late: int = 0
    dropped_duplicate: int = 0


class UDPSocket:
    """Non-blocking IPv4 UDP socket with < 1200 B MTU enforcement and clean teardown."""

    def __init__(self, bind_addr: tuple[str, int] | None = None) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        if bind_addr is not None:
            self._sock.bind(bind_addr)
        self.counters = TransportCounters()
        self._closed = False

    @property
    def local_addr(self) -> tuple[str, int]:
        host, port = self._sock.getsockname()
        return str(host), int(port)

    def fileno(self) -> int:
        return self._sock.fileno()

    def send(self, payload: bytes, addr: tuple[str, int]) -> int:
        if len(payload) == 0 or len(payload) >= MAX_MTU_BYTES:
            raise ValueError(
                f"UDP payload length must be in (0, {MAX_MTU_BYTES}), got {len(payload)}"
            )
        sent = self._sock.sendto(payload, addr)
        self.counters.packets_sent += 1
        return sent

    def recv(self, max_bytes: int = MAX_MTU_BYTES + 64) -> tuple[bytes, tuple[str, int]] | None:
        try:
            data, peer = self._sock.recvfrom(max_bytes)
        except BlockingIOError:
            return None
        return data, (str(peer[0]), int(peer[1]))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._sock.close()

    def __enter__(self) -> "UDPSocket":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class FramePacedSender:
    """Sends one packed Stream-VQ frame per monotonic frame_interval_s (default 20 ms)."""

    def __init__(
        self,
        sock: UDPSocket,
        dest_addr: tuple[str, int],
        *,
        frame_interval_s: float = 0.020,
        bits_per_code: int = 10,
        max_stages: int = 8,
        initial_seq: int = 0,
        initial_timestamp: int = 0,
    ) -> None:
        if frame_interval_s < 0.0:
            raise ValueError(f"frame_interval_s must be >= 0, got {frame_interval_s}")
        self.sock = sock
        self.dest_addr = dest_addr
        self.frame_interval_s = frame_interval_s
        self.bits_per_code = bits_per_code
        self.max_stages = max_stages
        self.seq_num = initial_seq & 0xFFFF
        self.timestamp = initial_timestamp & 0xFFFFFFFF
        self._next_send_time: float | None = None

    def send_frame(self, codes: Sequence[int] | np.ndarray) -> bytes:
        """Pace to the monotonic frame clock (no bursts), pack codes, and send one UDP packet."""
        if self.frame_interval_s > 0.0:
            now = time.monotonic()
            if self._next_send_time is None:
                self._next_send_time = now
            else:
                wait = self._next_send_time - now
                if wait > 0.0:
                    time.sleep(wait)
                elif now - self._next_send_time > self.frame_interval_s:
                    # Resync if caller stalled so we never emit a catch-up burst.
                    self._next_send_time = now
            self._next_send_time += self.frame_interval_s

        packet = pack_packet(
            codes,
            seq_num=self.seq_num,
            timestamp=self.timestamp,
            bits_per_code=self.bits_per_code,
            max_stages=self.max_stages,
        )
        self.sock.send(packet, self.dest_addr)
        self.seq_num = (self.seq_num + 1) & 0xFFFF
        self.timestamp = (self.timestamp + 1) & 0xFFFFFFFF
        return packet


class PacketReceiver:
    """Receive loop obeying §2.5 invariants: unpacks UDP packets only (never decodes audio)."""

    def __init__(
        self,
        sock: UDPSocket,
        on_packet: Callable[[AudioPacket], None],
        *,
        bits_per_code: int = 10,
        max_stages: int = 8,
        poll_timeout_s: float = 0.005,
    ) -> None:
        self.sock = sock
        self.on_packet = on_packet
        self.bits_per_code = bits_per_code
        self.max_stages = max_stages
        self.poll_timeout_s = poll_timeout_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def counters(self) -> TransportCounters:
        return self.sock.counters

    def handle_raw_bytes(self, data: bytes) -> AudioPacket | None:
        """Unpack raw bytes safely; increment parse_errors on malformed input without raising."""
        try:
            packet = unpack_packet(
                data,
                bits_per_code=self.bits_per_code,
                max_stages=self.max_stages,
            )
        except PacketError:
            self.sock.counters.parse_errors += 1
            return None

        self.sock.counters.packets_received += 1
        self.on_packet(packet)
        return packet

    def poll_once(self) -> int:
        """Drain all currently queued UDP datagrams non-blockingly; return datagrams read."""
        count = 0
        while True:
            item = self.sock.recv()
            if item is None:
                break
            data, _ = item
            self.handle_raw_bytes(data)
            count += 1
        return count

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                readable, _, _ = select.select([self.sock.fileno()], [], [], self.poll_timeout_s)
            except (OSError, ValueError):
                break
            if readable:
                self.poll_once()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="stream-vq-udp-recv", daemon=True
        )
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
