from collections.abc import Sequence

import torch
import torch.nn as nn

from rvq_codec.models.conv import (
    CausalConv,
    CausalConvTranspose,
    CausalResBlock,
    init_states_for,
    state_shapes_for,
    step_sequential,
)


class Decoder(nn.Module):
    """Block-causal waveform decoder: (B, latent_dim, T') -> (B, out_channels, T)."""

    def __init__(
        self,
        out_channels: int = 1,
        channels: int = 32,
        latent_dim: int = 128,
        strides: Sequence[int] = (8, 5, 4, 2),
        dilations: Sequence[int] = (9, 3, 1),
    ) -> None:
        super().__init__()

        self.strides = list(strides)
        self.dilations = list(dilations)
        bottleneck_channels = channels * (2 ** len(self.strides))
        curr_channels = bottleneck_channels

        layers: list[nn.Module] = [
            CausalConv(
                latent_dim,
                bottleneck_channels,
                kernel_size=7,
            )
        ]

        for s in self.strides:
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

            for d in self.dilations:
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

    def state_shapes(self, batch_size: int) -> list[tuple[int, int, int]]:
        return state_shapes_for(self.model, batch_size)

    def init_states(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[torch.Tensor]:
        return init_states_for(self.model, batch_size, device=device, dtype=dtype)

    def step(
        self,
        x: torch.Tensor,
        states: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return step_sequential(self.model, x, states)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.model(x)
        return out
