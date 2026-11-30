from collections.abc import Sequence

import torch
import torch.nn as nn

from rvq_codec.models.decoder import Decoder
from rvq_codec.models.encoder import Encoder
from rvq_codec.models.quantizer.residual_vq import ResidualVQ
from rvq_codec.models.quantizer.vq_layer import UpdateMode


class Codec(nn.Module):
    """Authoritative Stream-VQ composition of Encoder, ResidualVQ, and Decoder."""

    def __init__(
        self,
        input_channels: int = 1,
        channels: int = 32,
        latent_dim: int = 128,
        strides: Sequence[int] = (2, 4, 5, 8),
        dilations: Sequence[int] = (1, 3, 9),
        num_stages: int = 8,
        num_embeddings: int = 1024,
        commitment_cost: float = 0.25,
        update_mode: UpdateMode = "ema",
        ema_decay: float = 0.99,
        dead_code_patience: int = 50,
    ) -> None:
        super().__init__()

        self.encoder = Encoder(
            conv_strides=strides,
            input_dim=input_channels,
            channels=channels,
            latent_dim=latent_dim,
            dilations=dilations,
        )
        self.rvq = ResidualVQ(
            num_stages=num_stages,
            num_embeddings=num_embeddings,
            embeddings_dim=latent_dim,
            commitment_cost=commitment_cost,
            update_mode=update_mode,
            ema_decay=ema_decay,
            dead_code_patience=dead_code_patience,
        )
        self.decoder = Decoder(
            out_channels=input_channels,
            channels=channels,
            latent_dim=latent_dim,
            strides=list(reversed(strides)),
            dilations=list(reversed(dilations)),
        )

    @property
    def hop_size(self) -> int:
        return self.encoder.hop_size

    def encoder_state_shapes(self, batch_size: int) -> list[tuple[int, int, int]]:
        return self.encoder.state_shapes(batch_size)

    def decoder_state_shapes(self, batch_size: int) -> list[tuple[int, int, int]]:
        return self.decoder.state_shapes(batch_size)

    def init_encoder_states(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[torch.Tensor]:
        return self.encoder.init_states(batch_size, device=device, dtype=dtype)

    def init_decoder_states(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[torch.Tensor]:
        return self.decoder.init_states(batch_size, device=device, dtype=dtype)

    def encode_step(
        self,
        x: torch.Tensor,
        states: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if x.size(-1) <= 0 or x.size(-1) % self.hop_size != 0:
            raise ValueError(
                f"Input length must be a positive multiple of hop_size={self.hop_size}, "
                f"got {x.size(-1)}"
            )
        return self.encoder.step(x, states)

    def decode_step(
        self,
        z_q: torch.Tensor,
        states: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.decoder.step(z_q, states)

    def forward(
        self,
        x: torch.Tensor,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, list[float]]]:
        if x.size(-1) <= 0 or x.size(-1) % self.hop_size != 0:
            raise ValueError(
                f"Input length must be a positive multiple of hop_size={self.hop_size}, "
                f"got {x.size(-1)}"
            )
        z_out = self.encoder(x).transpose(1, 2)
        z_quantised, codebook_indices, total_loss, rvq_stats = self.rvq(
            z_out, num_active_stages=num_active_stages
        )
        z_decoded = self.decoder(z_quantised.transpose(1, 2))
        return z_decoded, codebook_indices, total_loss, rvq_stats
