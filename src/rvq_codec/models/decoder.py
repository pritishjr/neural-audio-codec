from collections.abc import Sequence

import torch
import torch.nn as nn

from rvq_codec.models.conv import CausalConv, CausalConvTranspose, CausalResBlock


class Decoder(nn.Module):
    """Upsamples (B, latent_dim, T') latents back to (B, out_channels, T)."""

    def __init__(
        self,
        out_channels: int = 1,
        channels: int = 32,
        latent_dim: int = 128,
        strides: Sequence[int] = (8, 5, 4, 2),
        dilations: Sequence[int] = (9, 3, 1),
    ) -> None:
        super().__init__()

        bottleneck_channels = channels * (2 ** len(strides))
        curr_channels = bottleneck_channels

        layers: list[nn.Module] = [
            CausalConv(
                latent_dim,
                bottleneck_channels,
                kernel_size=7,
            )
        ]

        for s in strides:
            k = 2 * s
            out_ch = curr_channels // 2

            layers.append(nn.ELU())
            layers.append(
                CausalConvTranspose(
                    input_dim=curr_channels,
                    output_dim=out_ch,
                    kernel_size=k,
                    stride=s,
                )
            )

            for d in dilations:
                layers.append(
                    CausalResBlock(
                        in_dim=out_ch,
                        out_dim=out_ch,
                        dilation=d,
                    )
                )

            curr_channels = out_ch

        layers.append(nn.ELU())
        layers.append(
            CausalConv(
                in_dim=curr_channels,
                out_dim=out_channels,
                kernel_size=7,
            )
        )

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
