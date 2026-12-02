from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def _apply_loss_mask(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    loss_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Slice contiguous scored span if mask is uniform across batch, else return broadcast mask."""
    if loss_mask is None:
        return x, x_hat, None

    mask = loss_mask.to(device=x.device, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(x.size(0), -1)
    if mask.ndim != 2 or mask.shape != (x.size(0), x.size(-1)):
        raise ValueError(
            f"loss_mask must have shape (B, T) or (T,) matching {(x.size(0), x.size(-1))}, "
            f"got {tuple(loss_mask.shape)}"
        )

    if bool((mask == mask[0:1]).all().item()):
        active = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            raise ValueError("loss_mask contains zero active samples")
        start = int(active[0].item())
        end = int(active[-1].item()) + 1
        if end - start == active.numel():
            return x[..., start:end], x_hat[..., start:end], None

    return x, x_hat, mask.unsqueeze(1)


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

        # Use power=2.0 + sqrt(spec + eps) so gradients remain finite on exact-zero silence.
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            window_fn=window_fn,
            normalized=False,
            center=True,
            pad_mode="reflect",
            power=2.0,
        )

    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.float().reshape(-1, x.shape[-1])
            x_hat = x_hat.float().reshape(-1, x_hat.shape[-1])

            mag_x = torch.sqrt(self.spectrogram(x).clamp(min=0.0) + 1e-12)
            mag_xhat = torch.sqrt(self.spectrogram(x_hat).clamp(min=0.0) + 1e-12)

            spectral_loss = (
                torch.linalg.matrix_norm(mag_x - mag_xhat)
                / (torch.linalg.matrix_norm(mag_x) + 1e-7)
            ).mean()
            log_mag_loss = F.l1_loss(torch.log(mag_x), torch.log(mag_xhat))
            return spectral_loss, log_mag_loss


class MultiScaleSTFT(nn.Module):
    def __init__(
        self,
        n_ffts: Sequence[int] = (128, 256, 512, 1024, 2048),
        hop_lengths: Sequence[int] = (32, 64, 128, 256, 512),
        win_length: Sequence[int] = (128, 256, 512, 1024, 2048),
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
                for a, b, c in zip(self.n_ffts, self.hop_lengths, self.win_length, strict=True)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_scored, x_hat_scored, elem_mask = _apply_loss_mask(x, x_hat, loss_mask)
        if elem_mask is not None:
            mask_f = elem_mask.to(x_scored.dtype)
            x_scored = x_scored * mask_f
            x_hat_scored = x_hat_scored * mask_f

        total_loss = x.new_zeros(())
        for stft_loss in self.stftlosses:
            spec_loss, log_mag_loss = stft_loss(x_scored, x_hat_scored)
            total_loss = total_loss + spec_loss + log_mag_loss
        return total_loss / len(self.stftlosses)


class ReconstructionLoss(nn.Module):
    """Multi-scale STFT + waveform L1 loss respecting the leading-context loss mask."""

    def __init__(
        self,
        n_ffts: Sequence[int] = (128, 256, 512, 1024, 2048),
        hop_lengths: Sequence[int] = (32, 64, 128, 256, 512),
        win_lengths: Sequence[int] = (128, 256, 512, 1024, 2048),
        stft_weight: float = 1.0,
        l1_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.stft_weight = stft_weight
        self.l1_weight = l1_weight
        self.msstft = MultiScaleSTFT(
            n_ffts=n_ffts,
            hop_lengths=hop_lengths,
            win_length=win_lengths,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_scored, x_hat_scored, elem_mask = _apply_loss_mask(x, x_hat, loss_mask)

        if elem_mask is not None:
            mask_f = elem_mask.to(x_scored.dtype)
            stft_loss = self.msstft(x_scored * mask_f, x_hat_scored * mask_f)
            l1_loss = (x_scored - x_hat_scored).abs().masked_select(elem_mask).mean()
        else:
            stft_loss = self.msstft(x_scored, x_hat_scored)
            l1_loss = F.l1_loss(x_hat_scored, x_scored)

        total = self.stft_weight * stft_loss + self.l1_weight * l1_loss
        return total, stft_loss, l1_loss
