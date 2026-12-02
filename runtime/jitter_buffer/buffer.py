import threading
from dataclasses import dataclass
from typing import Literal

from runtime.bitstream.packetizer import AudioPacket

InsertResult = Literal["inserted", "late", "duplicate", "overflow"]


def seq_diff(a: int, b: int) -> int:
    """Signed modular uint16 distance (a - b) in [-32768, 32767]."""
    d = (a - b) & 0xFFFF
    return d - 0x10000 if d >= 0x8000 else d


def seq_lt(a: int, b: int) -> bool:
    return seq_diff(a, b) < 0


@dataclass
class JitterBufferStats:
    inserted: int = 0
    popped: int = 0
    missing: int = 0
    dropped_late: int = 0
    dropped_duplicate: int = 0
    dropped_overflow: int = 0


class JitterBuffer:
    """Thread-safe seq_num-keyed ring buffer using modular uint16 arithmetic."""

    def __init__(self, target_depth: int = 3, capacity: int = 64) -> None:
        if target_depth < 1:
            raise ValueError(f"target_depth must be >= 1, got {target_depth}")
        if capacity < target_depth:
            raise ValueError(f"capacity={capacity} must be >= target_depth={target_depth}")

        self.target_depth = target_depth
        self.capacity = capacity
        self._slots: list[AudioPacket | None] = [None] * capacity
        self._next_seq: int | None = None
        self._started = False
        self._buffered = 0
        self._lock = threading.Lock()
        self.stats = JitterBufferStats()

    @property
    def next_seq(self) -> int | None:
        with self._lock:
            return self._next_seq

    @property
    def buffered_count(self) -> int:
        with self._lock:
            return self._buffered

    @property
    def is_ready(self) -> bool:
        """True once playout has started or at least target_depth frames are buffered."""
        with self._lock:
            return self._started or self._buffered >= self.target_depth

    def reset(self) -> None:
        with self._lock:
            self._slots = [None] * self.capacity
            self._next_seq = None
            self._started = False
            self._buffered = 0
            self.stats = JitterBufferStats()

    def insert(self, packet: AudioPacket) -> InsertResult:
        """Insert a packet by uint16 seq_num; discard late, duplicate, or overflow packets."""
        seq = packet.seq_num & 0xFFFF
        with self._lock:
            if self._next_seq is None:
                self._next_seq = seq
            elif not self._started and seq_lt(seq, self._next_seq):
                # Before playout starts, adopt an earlier reordered packet if within capacity.
                if seq_diff(self._next_seq, seq) < self.capacity:
                    self._next_seq = seq

            delta = seq_diff(seq, self._next_seq)
            if delta < 0:
                self.stats.dropped_late += 1
                return "late"
            if delta >= self.capacity:
                self.stats.dropped_overflow += 1
                return "overflow"

            idx = seq % self.capacity
            existing = self._slots[idx]
            if existing is not None and existing.seq_num == seq:
                self.stats.dropped_duplicate += 1
                return "duplicate"

            self._slots[idx] = packet
            self._buffered += 1
            self.stats.inserted += 1
            return "inserted"

    def pop_next(self) -> tuple[int, AudioPacket | None]:
        """Pop the next expected seq_num slot (or None if missing) and advance the playout head."""
        with self._lock:
            if self._next_seq is None:
                self.stats.missing += 1
                return -1, None

            self._started = True
            seq = self._next_seq
            idx = seq % self.capacity
            pkt = self._slots[idx]
            self._next_seq = (seq + 1) & 0xFFFF

            if pkt is not None and pkt.seq_num == seq:
                self._slots[idx] = None
                self._buffered = max(0, self._buffered - 1)
                self.stats.popped += 1
                return seq, pkt

            self.stats.missing += 1
            return seq, None
