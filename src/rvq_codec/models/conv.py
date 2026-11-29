import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class CausalConv(nn.Module):
    """1D convolution with left-only causal padding."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int = 1,
        kernel_size: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.causal_padding = (kernel_size - 1) * dilation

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.causal_padding, 0))
        return self.conv(x)


class CausalConvTranspose(nn.Module):
    """Causal 1D transposed convolution for decoder upsampling (k = 2 * stride)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride
        self.right_pad = kernel_size - stride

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_transpose(x)
        if self.right_pad > 0:
            x = x[:, :, : -self.right_pad]
        return x


class CausalResBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dilation: int,
    ) -> None:
        super().__init__()

        self.res_block = nn.Sequential(
            nn.ELU(),
            CausalConv(
                in_dim,
                out_dim,
                stride=1,
                kernel_size=3,
                dilation=dilation,
            ),
            nn.ELU(),
            CausalConv(
                out_dim,
                out_dim,
                kernel_size=1,
            ),
        )
        self.skip: nn.Module = (
            CausalConv(in_dim, out_dim, kernel_size=1) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.res_block(x)
