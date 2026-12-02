import math
from typing import Any

import torch
import torch.nn.functional as F

from rvq_codec.models.codec import Codec


class StreamingCodecWrapper:
    """Hop-aligned streaming wrapper over Codec with flat state management and manifest metadata."""

    def __init__(self, codec: Codec) -> None:
        self.codec = codec
        self.codec.eval()
        self._enc_states: list[torch.Tensor] = []
        self._dec_states: list[torch.Tensor] = []
        self._audio_buf: torch.Tensor | None = None
        self._batch_size: int | None = None

    @property
    def hop_size(self) -> int:
        return self.codec.hop_size

    @property
    def encoder_states(self) -> list[torch.Tensor]:
        return self._enc_states

    @property
    def decoder_states(self) -> list[torch.Tensor]:
        return self._dec_states

    def reset(
        self,
        batch_size: int = 1,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Allocate fresh zero states for encoder/decoder and clear the input audio buffer."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        param = next(self.codec.parameters())
        dev = param.device if device is None else device
        dt = param.dtype if dtype is None else dtype
        self._enc_states = self.codec.init_encoder_states(batch_size, device=dev, dtype=dt)
        self._dec_states = self.codec.init_decoder_states(batch_size, device=dev, dtype=dt)
        self._audio_buf = None
        self._batch_size = batch_size

    def state_metadata(
        self,
        batch_size: int = 1,
        *,
        sample_rate: int = 16000,
        protocol_version: int = 1,
        checkpoint_commit: str = "",
    ) -> dict[str, Any]:
        """Return flat state-shape and codec metadata matching P7's manifest.json schema."""
        num_embeddings = self.codec.rvq.num_embeddings
        return {
            "protocol_version": int(protocol_version),
            "sample_rate": int(sample_rate),
            "hop": int(self.hop_size),
            "N": int(self.codec.rvq.num_stages),
            "K": int(num_embeddings),
            "D": int(self.codec.rvq.embeddings_dim),
            "bits_per_code": int(math.ceil(math.log2(num_embeddings))),
            "encoder_state_shapes": [
                list(s) for s in self.codec.encoder_state_shapes(batch_size)
            ],
            "decoder_state_shapes": [
                list(s) for s in self.codec.decoder_state_shapes(batch_size)
            ],
            "checkpoint_commit": checkpoint_commit,
        }

    def _ensure_initialized(self, x: torch.Tensor) -> None:
        if self._batch_size is None:
            self.reset(x.size(0), device=x.device, dtype=x.dtype)
        elif x.size(0) != self._batch_size:
            raise ValueError(
                f"Chunk batch_size={x.size(0)} does not match initialized "
                f"batch_size={self._batch_size}; call reset() first"
            )

    @torch.no_grad()
    def encode_chunk(
        self,
        x: torch.Tensor,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Buffer incoming audio (B, 1, L) and encode/quantize all complete hop multiples."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D waveform (B, C, L), got {tuple(x.shape)}")
        if x.size(-1) == 0:
            return None

        self._ensure_initialized(x)
        buf = x if self._audio_buf is None else torch.cat([self._audio_buf, x], dim=-1)
        usable = (buf.size(-1) // self.hop_size) * self.hop_size
        if usable == 0:
            self._audio_buf = buf
            return None

        aligned = buf[..., :usable]
        self._audio_buf = buf[..., usable:] if usable < buf.size(-1) else None

        z, self._enc_states = self.codec.encode_step(aligned, self._enc_states)
        z_q, codes, _, _ = self.codec.rvq(z.transpose(1, 2), num_active_stages=num_active_stages)
        return z_q.transpose(1, 2), codes

    @torch.no_grad()
    def decode_chunk(self, z_q: torch.Tensor) -> torch.Tensor:
        """Decode quantized latent chunk (B, D, T') using current flat decoder states."""
        if self._batch_size is None:
            self.reset(z_q.size(0), device=z_q.device, dtype=z_q.dtype)
        y, self._dec_states = self.codec.decode_step(z_q, self._dec_states)
        return y

    @torch.no_grad()
    def process_chunk(
        self,
        x: torch.Tensor,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run encode_step -> RVQ -> decode_step on buffered complete hop multiples."""
        encoded = self.encode_chunk(x, num_active_stages=num_active_stages)
        if encoded is None:
            return None
        z_q, codes = encoded
        y = self.decode_chunk(z_q)
        return y, codes

    @torch.no_grad()
    def flush(
        self,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Zero-pad any remaining partial hop (< hop_size) in the buffer and decode it."""
        if self._audio_buf is None or self._audio_buf.size(-1) == 0:
            return None
        rem = self._audio_buf.size(-1)
        pad = self.hop_size - rem
        padded = F.pad(self._audio_buf, (0, pad))
        self._audio_buf = None
        encoded = self.encode_chunk(padded, num_active_stages=num_active_stages)
        assert encoded is not None
        z_q, codes = encoded
        y = self.decode_chunk(z_q)
        return y[..., :rem], codes

    @torch.no_grad()
    def stream_utterance(
        self,
        x: torch.Tensor,
        chunk_size: int,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stream a full waveform (B, C, T) in fixed chunks and return concatenated (y, codes)."""
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.reset(x.size(0), device=x.device, dtype=x.dtype)
        out_audio: list[torch.Tensor] = []
        out_codes: list[torch.Tensor] = []

        for start in range(0, x.size(-1), chunk_size):
            res = self.process_chunk(
                x[..., start : start + chunk_size],
                num_active_stages=num_active_stages,
            )
            if res is not None:
                y_chunk, c_chunk = res
                out_audio.append(y_chunk)
                out_codes.append(c_chunk)

        flushed = self.flush(num_active_stages=num_active_stages)
        if flushed is not None:
            y_tail, c_tail = flushed
            out_audio.append(y_tail)
            out_codes.append(c_tail)

        return torch.cat(out_audio, dim=-1), torch.cat(out_codes, dim=1)
