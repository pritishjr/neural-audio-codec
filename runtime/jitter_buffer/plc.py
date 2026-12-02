from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Literal

import numpy as np

PLCMode = Literal["off", "v1", "v2"]


class BasePLC(ABC):
    """Shared packet-loss concealment interface fading smoothly to silence after max_repeats."""

    def __init__(self, frame_size: int = 320, max_repeats: int = 3) -> None:
        if frame_size < 1:
            raise ValueError(f"frame_size must be >= 1, got {frame_size}")
        if max_repeats < 1:
            raise ValueError(f"max_repeats must be >= 1, got {max_repeats}")
        self.frame_size = frame_size
        self.max_repeats = max_repeats
        self.plc_invocations = 0
        self.consecutive_losses = 0

    def _fade_envelope(self, loss_index: int) -> np.ndarray:
        """Continuous piecewise-linear ramp: 1->0 across loss_index 1..max_repeats, 0 beyond."""
        if loss_index > self.max_repeats:
            return np.zeros(self.frame_size, dtype=np.float32)
        g_start = (self.max_repeats - (loss_index - 1)) / float(self.max_repeats)
        g_end = (self.max_repeats - loss_index) / float(self.max_repeats)
        return np.linspace(g_start, g_end, self.frame_size, dtype=np.float32)

    def reset(self) -> None:
        self.plc_invocations = 0
        self.consecutive_losses = 0

    @abstractmethod
    def on_good_frame(
        self,
        audio: np.ndarray,
        latent: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update PLC state on a received frame and return output audio (frame_size,)."""

    @abstractmethod
    def conceal(
        self,
        decode_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Synthesize one concealed frame (frame_size,) float32 for a missing playout slot."""


class NullPLC(BasePLC):
    """No concealment: emits exact silence on missing frames."""

    def on_good_frame(
        self,
        audio: np.ndarray,
        latent: np.ndarray | None = None,
    ) -> np.ndarray:
        self.consecutive_losses = 0
        return np.asarray(audio, dtype=np.float32).reshape(self.frame_size)

    def conceal(
        self,
        decode_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        self.plc_invocations += 1
        self.consecutive_losses += 1
        return np.zeros(self.frame_size, dtype=np.float32)


class AudioRepeatPLC(BasePLC):
    """PLC v1: repeats last decoded audio frame with smooth crossfade and fade-to-silence."""

    def __init__(
        self,
        frame_size: int = 320,
        max_repeats: int = 3,
        crossfade_samples: int = 32,
    ) -> None:
        super().__init__(frame_size=frame_size, max_repeats=max_repeats)
        self.crossfade_samples = min(crossfade_samples, frame_size)
        self._last_good_audio = np.zeros(frame_size, dtype=np.float32)
        self._last_output = np.zeros(frame_size, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._last_good_audio = np.zeros(self.frame_size, dtype=np.float32)
        self._last_output = np.zeros(self.frame_size, dtype=np.float32)

    def on_good_frame(
        self,
        audio: np.ndarray,
        latent: np.ndarray | None = None,
    ) -> np.ndarray:
        frame = np.asarray(audio, dtype=np.float32).reshape(self.frame_size).copy()
        out = frame
        if self.consecutive_losses > 0 and self.crossfade_samples > 0:
            n = self.crossfade_samples
            w = np.linspace(0.0, 1.0, n, dtype=np.float32)
            out = frame.copy()
            out[:n] = (1.0 - w) * self._last_output[-n:] + w * frame[:n]

        self.consecutive_losses = 0
        self._last_good_audio = frame
        self._last_output = out
        return out

    def conceal(
        self,
        decode_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        self.plc_invocations += 1
        self.consecutive_losses += 1
        if self.consecutive_losses > self.max_repeats:
            out = np.zeros(self.frame_size, dtype=np.float32)
        else:
            env = self._fade_envelope(self.consecutive_losses)
            out = (self._last_good_audio * env).astype(np.float32, copy=False)
        self._last_output = out
        return out


class LatentRepeatPLC(BasePLC):
    """PLC v2: damps last quantized latent z_q and feeds decoder_step, fading to silence > 3."""

    def __init__(
        self,
        latent_dim: int = 128,
        frame_size: int = 320,
        max_repeats: int = 3,
        latent_damp: float = 0.75,
    ) -> None:
        super().__init__(frame_size=frame_size, max_repeats=max_repeats)
        if not 0.0 < latent_damp <= 1.0:
            raise ValueError(f"latent_damp must lie in (0, 1], got {latent_damp}")
        self.latent_dim = latent_dim
        self.latent_damp = latent_damp
        self._last_latent = np.zeros(latent_dim, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._last_latent = np.zeros(self.latent_dim, dtype=np.float32)

    def on_good_frame(
        self,
        audio: np.ndarray,
        latent: np.ndarray | None = None,
    ) -> np.ndarray:
        self.consecutive_losses = 0
        if latent is not None:
            self._last_latent = np.asarray(latent, dtype=np.float32).reshape(-1).copy()
        return np.asarray(audio, dtype=np.float32).reshape(self.frame_size)

    def conceal(
        self,
        decode_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        if decode_fn is None:
            raise ValueError("LatentRepeatPLC.conceal requires decode_fn(z_q) -> audio")
        self.plc_invocations += 1
        self.consecutive_losses += 1

        if self.consecutive_losses > self.max_repeats:
            # Feed zero latent to keep decoder streaming state settled, then mute output cleanly.
            decode_fn(np.zeros_like(self._last_latent))
            return np.zeros(self.frame_size, dtype=np.float32)

        damped = self._last_latent * (self.latent_damp**self.consecutive_losses)
        decoded = np.asarray(decode_fn(damped), dtype=np.float32).reshape(self.frame_size)
        env = self._fade_envelope(self.consecutive_losses)
        return (decoded * env).astype(np.float32, copy=False)


def create_plc(
    mode: PLCMode,
    *,
    frame_size: int = 320,
    max_repeats: int = 3,
    latent_dim: int = 128,
) -> BasePLC:
    if mode == "off":
        return NullPLC(frame_size=frame_size, max_repeats=max_repeats)
    if mode == "v1":
        return AudioRepeatPLC(frame_size=frame_size, max_repeats=max_repeats)
    if mode == "v2":
        return LatentRepeatPLC(
            latent_dim=latent_dim, frame_size=frame_size, max_repeats=max_repeats
        )
    raise ValueError(f"Unsupported PLC mode: {mode!r}")
