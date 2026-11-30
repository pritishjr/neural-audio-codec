from collections.abc import Sequence

import torch
import torch.nn as nn

from rvq_codec.models.decoder import Decoder
from rvq_codec.models.encoder import Encoder
from rvq_codec.models.quantizer.residual_vq import ResidualVQ
from rvq_codec.models.quantizer.vq_layer import UpdateMode


class Codec(nn.Module):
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
        )
        self.decoder = Decoder(
            out_channels=input_channels,
            channels=channels,
            latent_dim=latent_dim,
            strides=list(reversed(strides)),
            dilations=list(reversed(dilations)),
        )

    def forward(
        self,
        z: torch.Tensor,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_out = self.encoder(z).transpose(1, 2)
        z_quantised, codebook_indices, total_loss, _ = self.rvq(
            z_out, num_active_stages=num_active_stages
        )
        z_decoded = self.decoder(z_quantised.transpose(1, 2))
        return z_decoded, codebook_indices, total_loss
