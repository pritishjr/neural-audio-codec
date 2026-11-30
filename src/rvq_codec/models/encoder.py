from collections.abc import Sequence

import torch
import torch.nn as nn

from rvq_codec.models.conv import (
    CausalConv,
    CausalResBlock,
    init_states_for,
    state_shapes_for,
    step_sequential,
)


class Encoder(nn.Module):
    """Block-causal waveform encoder: (B, input_dim, T) -> (B, latent_dim, T // hop_size)."""

    def __init__(
        self,
        conv_strides: Sequence[int] = (2, 4, 5, 8),
        input_dim: int = 1,
        channels: int = 32,
        latent_dim: int = 128,
        dilations: Sequence[int] = (1, 3, 9),
    ) -> None:
        super().__init__()

        self.conv_strides = list(conv_strides)
        self.dilations = list(dilations)
        self.hop_size = 1
        for s in self.conv_strides:
            self.hop_size *= s

        layers: list[nn.Module] = [
            CausalConv(
                in_dim=input_dim,
                out_dim=channels,
                kernel_size=7,
            )
        ]

        curr_channels = channels
        for s in self.conv_strides:
            k = 2 * s
            out_channels = curr_channels * 2

            for d in self.dilations:
                layers.append(
                    CausalResBlock(
                        in_dim=curr_channels,
                        out_dim=curr_channels,
                        dilation=d,
                    )
                )

            layers.append(nn.ELU())
            layers.append(
                CausalConv(
                    in_dim=curr_channels,
                    out_dim=out_channels,
                    stride=s,
                    kernel_size=k,
                )
            )
            curr_channels = out_channels

        layers.append(nn.ELU())
        layers.append(
            CausalConv(
                in_dim=curr_channels,
                out_dim=latent_dim,
                kernel_size=3,
                dilation=1,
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
