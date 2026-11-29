from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class STFTLOSS(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        window_fn: Callable[..., torch.Tensor] = torch.hamming_window,
    ) -> None:
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.window_fn = window_fn

        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            window_fn=window_fn,
            normalized=False,
            center=True,
            pad_mode="reflect",
            power=1.0,
        )

    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.reshape(-1, x.shape[-1])
        x_hat = x_hat.reshape(-1, x_hat.shape[-1])

        mag_x = self.spectrogram(x).clamp(min=1e-7)
        mag_xhat = self.spectrogram(x_hat).clamp(min=1e-7)

        spectral_loss = (
            torch.linalg.matrix_norm(mag_x - mag_xhat) / (torch.linalg.matrix_norm(mag_x) + 1e-7)
        ).mean()
        log_mag_loss = F.l1_loss(torch.log(mag_x), torch.log(mag_xhat))
        return spectral_loss, log_mag_loss


class MultiScaleSTFT(nn.Module):
    def __init__(
        self,
        n_ffts: Sequence[int] = (1024, 2048, 512),
        hop_lengths: Sequence[int] = (256, 512, 128),
        win_length: Sequence[int] = (1024, 2048, 512),
    ) -> None:
        super().__init__()

        self.n_ffts = list(n_ffts)
        self.hop_lengths = list(hop_lengths)
        self.win_length = list(win_length)

        if not (len(self.n_ffts) == len(self.win_length) == len(self.hop_lengths)):
            raise ValueError("STFT params array lengths should be the same.")

        self.stftlosses = nn.ModuleList(
            [
                STFTLOSS(n_fft=a, hop_length=b, win_length=c)
                for a, b, c in zip(
                    self.n_ffts, self.hop_lengths, self.win_length, strict=True
                )
            ]
        )

    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        total_loss = x.new_zeros(())
        for stft_loss in self.stftlosses:
            spec_loss, log_mag_loss = stft_loss(x, x_hat)
            total_loss = total_loss + spec_loss + log_mag_loss
        return total_loss / len(self.stftlosses)
