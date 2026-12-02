import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkSimConfig:
    loss_rate: float = 0.0
    burst_prob: float = 0.0
    burst_length: int = 0
    jitter_ms: float = 0.0
    base_delay_ms: float = 0.0
    reorder_prob: float = 0.0
    duplicate_prob: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("loss_rate", "burst_prob", "reorder_prob", "duplicate_prob"):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {val}")
        if self.burst_length < 0:
            raise ValueError(f"burst_length must be >= 0, got {self.burst_length}")
        if self.jitter_ms < 0.0 or self.base_delay_ms < 0.0:
            raise ValueError("jitter_ms and base_delay_ms must be >= 0")


@dataclass(frozen=True)
class ScheduledPacket:
    delivery_time_ms: float
    payload: bytes


class NetworkSimulator:
    """Deterministic seeded network impairment simulator (loss, burst, jitter, reorder, dup)."""

    def __init__(self, config: NetworkSimConfig) -> None:
        self.config = config
        self._rng = random.Random(config.seed)
        self._burst_remaining = 0

    def reset(self) -> None:
        self._rng = random.Random(self.config.seed)
        self._burst_remaining = 0

    def process(self, payload: bytes, send_time_ms: float) -> list[ScheduledPacket]:
        """Return 0 (dropped), 1 (normal/delayed), or 2 (duplicated) scheduled deliveries."""
        if self._burst_remaining > 0:
            self._burst_remaining -= 1
            return []

        if self.config.burst_length > 0 and self.config.burst_prob > 0.0:
            if self._rng.random() < self.config.burst_prob:
                self._burst_remaining = self.config.burst_length - 1
                return []

        if self.config.loss_rate > 0.0 and self._rng.random() < self.config.loss_rate:
            return []

        jitter = (
            self._rng.uniform(0.0, self.config.jitter_ms) if self.config.jitter_ms > 0.0 else 0.0
        )
        extra_reorder = 0.0
        if self.config.reorder_prob > 0.0 and self._rng.random() < self.config.reorder_prob:
            # Delay past >= 1 subsequent frame interval (20 ms) to induce real packet reordering.
            extra_reorder = self._rng.uniform(25.0, 45.0)

        delivery_ms = send_time_ms + self.config.base_delay_ms + jitter + extra_reorder
        delivered = [ScheduledPacket(delivery_time_ms=delivery_ms, payload=payload)]

        if self.config.duplicate_prob > 0.0 and self._rng.random() < self.config.duplicate_prob:
            dup_offset = self._rng.uniform(0.5, 5.0)
            delivered.append(
                ScheduledPacket(delivery_time_ms=delivery_ms + dup_offset, payload=payload)
            )
        return delivered

    def simulate_stream(
        self,
        packets: Sequence[bytes],
        *,
        frame_interval_ms: float = 20.0,
    ) -> list[ScheduledPacket]:
        """Simulate frame-paced packets and return arrivals sorted by delivery time."""
        arrivals: list[ScheduledPacket] = []
        for idx, payload in enumerate(packets):
            arrivals.extend(self.process(payload, send_time_ms=idx * frame_interval_ms))
        arrivals.sort(key=lambda item: item.delivery_time_ms)
        return arrivals
