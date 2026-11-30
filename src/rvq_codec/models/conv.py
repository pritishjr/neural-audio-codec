from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class CausalConv(nn.Module):
    """1D causal convolution with P = K - s left-only padding and explicit streaming state."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int = 1,
        kernel_size: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        effective_kernel = (kernel_size - 1) * dilation + 1
        if effective_kernel < stride:
            raise ValueError(
                f"Effective kernel span K={effective_kernel} must be >= stride={stride}"
            )

        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.causal_padding = effective_kernel - stride

        self.conv = weight_norm(
            nn.Conv1d(
                in_dim,
                out_dim,
                kernel_size,
                stride,
                padding=0,
                dilation=dilation,
                groups=groups,
            )
        )

    @property
    def has_state(self) -> bool:
        return self.causal_padding > 0

    def state_shape(self, batch_size: int) -> tuple[int, int, int]:
        return (batch_size, self.in_dim, self.causal_padding)

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return torch.zeros(self.state_shape(batch_size), device=device, dtype=dtype)

    def step(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.causal_padding == 0:
            y: torch.Tensor = self.conv(x)
            return y, state

        x_cat = torch.cat([state, x], dim=-1)
        y = self.conv(x_cat)
        next_state = x_cat[..., -self.causal_padding :]
        return y, next_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal_padding == 0:
            y: torch.Tensor = self.conv(x)
            return y
        y, _ = self.step(x, self.init_state(x.size(0), device=x.device, dtype=x.dtype))
        return y


class CausalConvTranspose(nn.Module):
    """Causal 1D transposed convolution (k = 2s) caching previous input frame for streaming."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        if kernel_size < stride:
            raise ValueError(f"kernel_size={kernel_size} must be >= stride={stride}")

        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.right_pad = kernel_size - stride
        self.cache_frames = (kernel_size - 1) // stride

        self.conv_transpose = weight_norm(
            nn.ConvTranspose1d(
                in_channels=input_dim,
                out_channels=output_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=0,
                bias=True,
            )
        )

    @property
    def has_state(self) -> bool:
        return self.cache_frames > 0

    def state_shape(self, batch_size: int) -> tuple[int, int, int]:
        return (batch_size, self.input_dim, self.cache_frames)

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return torch.zeros(self.state_shape(batch_size), device=device, dtype=dtype)

    def step(
        self,
        x: torch.Tensor,
        prev_frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cache_frames == 0:
            y: torch.Tensor = self.conv_transpose(x)
            return y, prev_frame

        x_cat = torch.cat([prev_frame, x], dim=-1)
        y_full: torch.Tensor = self.conv_transpose(x_cat)
        trim_left = self.cache_frames * self.stride
        out_len = x.size(-1) * self.stride
        # Slice middle L*s samples so bias is applied once per output (no overlap-add bug).
        y = y_full[..., trim_left : trim_left + out_len]
        next_state = x_cat[..., -self.cache_frames :]
        return y, next_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = self.conv_transpose(x)
        if self.right_pad > 0:
            y = y[..., : -self.right_pad]
        return y


class CausalResBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.act = nn.ELU()
        self.conv1 = CausalConv(
            in_dim,
            out_dim,
            stride=1,
            kernel_size=3,
            dilation=dilation,
        )
        self.conv2 = CausalConv(
            out_dim,
            out_dim,
            kernel_size=1,
        )
        self.skip: nn.Module = (
            CausalConv(in_dim, out_dim, kernel_size=1) if in_dim != out_dim else nn.Identity()
        )

    def state_shape(self, batch_size: int) -> tuple[int, int, int]:
        return self.conv1.state_shape(batch_size)

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self.conv1.init_state(batch_size, device=device, dtype=dtype)

    def step(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act(x)
        h, next_state = self.conv1.step(h, state)
        h = self.conv2(self.act(h))
        return self.skip(x) + h, next_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.step(x, self.init_state(x.size(0), device=x.device, dtype=x.dtype))
        return y


def state_shapes_for(
    layers: nn.Sequential,
    batch_size: int,
) -> list[tuple[int, int, int]]:
    shapes: list[tuple[int, int, int]] = []
    for layer in layers:
        if isinstance(layer, CausalConv | CausalConvTranspose) and layer.has_state:
            shapes.append(layer.state_shape(batch_size))
        elif isinstance(layer, CausalResBlock):
            shapes.append(layer.state_shape(batch_size))
    return shapes


def init_states_for(
    layers: nn.Sequential,
    batch_size: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> list[torch.Tensor]:
    return [
        torch.zeros(shape, device=device, dtype=dtype)
        for shape in state_shapes_for(layers, batch_size)
    ]


def step_sequential(
    layers: nn.Sequential,
    x: torch.Tensor,
    states: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    next_states: list[torch.Tensor] = []
    idx = 0
    for layer in layers:
        if (isinstance(layer, CausalConv | CausalConvTranspose) and layer.has_state) or isinstance(
            layer, CausalResBlock
        ):
            if idx >= len(states):
                raise ValueError(f"Expected more state tensors (stopped at index {idx})")
            x, next_state = layer.step(x, states[idx])
            next_states.append(next_state)
            idx += 1
        else:
            x = layer(x)

    if idx != len(states):
        raise ValueError(f"Expected {idx} state tensors, got {len(states)}")
    return x, next_states
