import threading
import time
from collections.abc import Callable


class PlayoutClock:
    """Monotonic 20 ms frame clock pulling one playout slot per tick."""

    def __init__(self, frame_interval_s: float = 0.020) -> None:
        if frame_interval_s <= 0.0:
            raise ValueError(f"frame_interval_s must be > 0, got {frame_interval_s}")
        self.frame_interval_s = frame_interval_s
        self._tick = 0
        self._next_deadline: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def ticks(self) -> int:
        return self._tick

    def reset(self) -> None:
        self._tick = 0
        self._next_deadline = None

    def wait_next_tick(self) -> int:
        """Sleep until the next monotonic tick deadline and return the tick index."""
        now = time.monotonic()
        if self._next_deadline is None:
            self._next_deadline = now + self.frame_interval_s
        else:
            wait = self._next_deadline - now
            if wait > 0.0:
                time.sleep(wait)
            elif now - self._next_deadline > 2.0 * self.frame_interval_s:
                # Resync after OS pause to avoid catch-up bursts.
                self._next_deadline = now
            self._next_deadline += self.frame_interval_s

        current = self._tick
        self._tick += 1
        return current

    def run_ticks(
        self,
        num_ticks: int,
        on_tick: Callable[[int], None],
        *,
        realtime: bool = False,
    ) -> None:
        """Drive num_ticks callbacks sequentially (paced in real time or immediately for tests)."""
        for _ in range(num_ticks):
            tick = self.wait_next_tick() if realtime else self._advance_immediate()
            on_tick(tick)

    def _advance_immediate(self) -> int:
        current = self._tick
        self._tick += 1
        return current

    def start(self, on_tick: Callable[[int], None]) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                tick = self.wait_next_tick()
                if self._stop_event.is_set():
                    break
                on_tick(tick)

        self._thread = threading.Thread(target=_loop, name="stream-vq-playout", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
