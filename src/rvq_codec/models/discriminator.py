from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class ScaleDiscriminator(nn.Module):
    """Patch-level 1D waveform discriminator operating at a single temporal scale."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 16,
        leaky_relu_slope: float = 0.1,
    ) -> None:
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope
        c = base_channels
        specs = [
            (in_channels, c, 15, 1, 1),
            (c, c * 4, 41, 2, 4),
            (c * 4, c * 16, 41, 2, 16),
            (c * 16, c * 32, 41, 4, 16),
            (c * 32, c * 32, 41, 4, 16),
            (c * 32, c * 32, 5, 1, 1),
        ]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(ci, co, k, stride=s, padding=k // 2, groups=g))
                for ci, co, k, s, g in specs
            ]
        )
        self.conv_post = weight_norm(nn.Conv1d(c * 32, 1, kernel_size=3, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmaps: list[torch.Tensor] = []
        h = x
        for conv in self.convs:
            h = F.leaky_relu(conv(h), self.leaky_relu_slope)
            fmaps.append(h)
        logits: torch.Tensor = self.conv_post(h)
        fmaps.append(logits)
        return logits, fmaps


class MultiScaleDiscriminator(nn.Module):
    """3-scale patch-level waveform discriminator (raw, 2x pooled, 4x pooled)."""

    def __init__(
        self,
        num_scales: int = 3,
        in_channels: int = 1,
        base_channels: int = 16,
    ) -> None:
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}")
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(in_channels=in_channels, base_channels=base_channels)
                for _ in range(num_scales)
            ]
        )
        self.pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=2)

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits_all: list[torch.Tensor] = []
        fmaps_all: list[list[torch.Tensor]] = []
        cur = x
        for idx, disc in enumerate(self.discriminators):
            if idx > 0:
                cur = self.pool(cur)
            logits, fmaps = disc(cur)
            logits_all.append(logits)
            fmaps_all.append(fmaps)
        return logits_all, fmaps_all


class STFTDiscriminator(nn.Module):
    """2D complex-STFT patch discriminator at a single FFT resolution."""

    window: torch.Tensor

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int,
        channels: int = 32,
        dilations: Sequence[int] = (1, 2, 4),
        leaky_relu_slope: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.leaky_relu_slope = leaky_relu_slope
        self.register_buffer("window", torch.hann_window(win_length))

        layers: list[nn.Module] = [
            weight_norm(nn.Conv2d(2, channels, kernel_size=(3, 9), padding=(1, 4)))
        ]
        for d in dilations:
            layers.append(
                weight_norm(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=(3, 9),
                        stride=(2, 1),
                        dilation=(1, d),
                        padding=(1, 4 * d),
                    )
                )
            )
        layers.append(
            weight_norm(nn.Conv2d(channels, channels, kernel_size=(3, 3), padding=(1, 1)))
        )
        self.convs = nn.ModuleList(layers)
        self.conv_post = weight_norm(nn.Conv2d(channels, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # torch.stft requires fp32; cast input to fp32 for STFT, then let Conv2d follow autocast.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            wav = x.float().squeeze(1)
            spec = torch.stft(
                wav,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(device=wav.device, dtype=torch.float32),
                normalized=True,
                return_complex=True,
            )
            h = torch.stack([spec.real, spec.imag], dim=1)

        fmaps: list[torch.Tensor] = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), self.leaky_relu_slope)
            fmaps.append(h)
        logits: torch.Tensor = self.conv_post(h)
        fmaps.append(logits)
        return logits, fmaps


class MultiScaleSTFTDiscriminator(nn.Module):
    """Multi-resolution 2D complex-STFT discriminator (MS-STFT-D)."""

    def __init__(
        self,
        n_ffts: Sequence[int] = (128, 256, 512, 1024),
        hop_lengths: Sequence[int] = (32, 64, 128, 256),
        win_lengths: Sequence[int] = (128, 256, 512, 1024),
        channels: int = 32,
    ) -> None:
        if not (len(n_ffts) == len(hop_lengths) == len(win_lengths)) or not n_ffts:
            raise ValueError("n_ffts, hop_lengths, and win_lengths must be non-empty and equal len")
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                STFTDiscriminator(n_fft=n, hop_length=h, win_length=w, channels=channels)
                for n, h, w in zip(n_ffts, hop_lengths, win_lengths, strict=True)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits_all: list[torch.Tensor] = []
        fmaps_all: list[list[torch.Tensor]] = []
        for disc in self.discriminators:
            logits, fmaps = disc(x)
            logits_all.append(logits)
            fmaps_all.append(fmaps)
        return logits_all, fmaps_all


class CodecDiscriminator(nn.Module):
    """Combined Stage B discriminator: Patch MSD + Multi-Resolution STFT-D (training only)."""

    def __init__(
        self,
        msd_scales: int = 3,
        msd_base_channels: int = 16,
        stft_n_ffts: Sequence[int] = (128, 256, 512, 1024),
        stft_hop_lengths: Sequence[int] = (32, 64, 128, 256),
        stft_win_lengths: Sequence[int] = (128, 256, 512, 1024),
        stft_channels: int = 32,
    ) -> None:
        super().__init__()
        self.msd = MultiScaleDiscriminator(
            num_scales=msd_scales,
            base_channels=msd_base_channels,
        )
        self.msstftd = MultiScaleSTFTDiscriminator(
            n_ffts=stft_n_ffts,
            hop_lengths=stft_hop_lengths,
            win_lengths=stft_win_lengths,
            channels=stft_channels,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        if x.ndim != 3 or x.size(1) != 1:
            raise ValueError(f"Expected mono waveform (B, 1, T), got {tuple(x.shape)}")
        msd_logits, msd_fmaps = self.msd(x)
        stft_logits, stft_fmaps = self.msstftd(x)
        return msd_logits + stft_logits, msd_fmaps + stft_fmaps


__all__ = [
    "CodecDiscriminator",
    "MultiScaleDiscriminator",
    "MultiScaleSTFTDiscriminator",
    "STFTDiscriminator",
    "ScaleDiscriminator",
]
