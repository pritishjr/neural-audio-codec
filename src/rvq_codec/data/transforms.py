from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F


def load_mono_16k(path: str | Path, expected_sample_rate: int = 16000) -> torch.Tensor:
    """Load an audio file as (1, T) float32 tensor, enforcing expected sample rate and mono."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != expected_sample_rate:
        raise ValueError(f"{path}: expected {expected_sample_rate} Hz, got {sr} Hz")
    if data.shape[1] != 1:
        raise ValueError(f"{path}: expected mono audio, got {data.shape[1]} channels")
    return torch.from_numpy(data.T.copy()).to(torch.float32)


def trim_silence(
    waveform: torch.Tensor,
    threshold_db: float = -40.0,
    frame_size: int = 320,
) -> torch.Tensor:
    """Trim leading and trailing frames whose RMS falls below threshold_db relative to peak."""
    total = waveform.size(-1)
    if total < frame_size:
        return waveform

    peak = float(waveform.abs().max().item())
    if peak < 1e-7:
        return waveform

    threshold = peak * (10.0 ** (threshold_db / 20.0))
    n_frames = total // frame_size
    frames = waveform[:, : n_frames * frame_size].view(waveform.size(0), n_frames, frame_size)
    frame_rms = frames.pow(2).mean(dim=(0, 2)).sqrt()
    active = torch.nonzero(frame_rms >= threshold, as_tuple=False).squeeze(-1)
    if active.numel() == 0:
        return waveform

    start = int(active[0].item()) * frame_size
    end = min(total, (int(active[-1].item()) + 1) * frame_size)
    return waveform[:, start:end]


def normalize_loudness(
    waveform: torch.Tensor,
    target_rms_db: float = -20.0,
    peak_limit: float = 0.99,
) -> torch.Tensor:
    """Normalize waveform RMS to target_rms_db while capping peak amplitude."""
    rms = float(waveform.pow(2).mean().sqrt().item())
    if rms < 1e-7:
        return waveform

    target_rms = 10.0 ** (target_rms_db / 20.0)
    scaled = waveform * (target_rms / rms)
    peak = float(scaled.abs().max().item())
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return scaled


def crop_with_context(
    waveform: torch.Tensor,
    scored_samples: int,
    context_samples: int = 2880,
    hop_size: int = 320,
    generator: torch.Generator | None = None,
    deterministic_center: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop a clip of length context_samples + scored_samples with a leading-context loss mask."""
    if scored_samples <= 0 or scored_samples % hop_size != 0:
        raise ValueError(
            f"scored_samples must be a positive multiple of hop_size={hop_size}, "
            f"got {scored_samples}"
        )
    if context_samples < 0 or context_samples % hop_size != 0:
        raise ValueError(
            f"context_samples must be a non-negative multiple of hop_size={hop_size}, "
            f"got {context_samples}"
        )

    total_len = context_samples + scored_samples
    audio_len = waveform.size(-1)

    if audio_len >= total_len:
        max_start = audio_len - total_len
        if deterministic_center or max_start == 0:
            start = max_start // 2
        else:
            start = int(torch.randint(0, max_start + 1, (1,), generator=generator).item())
        clip = waveform[:, start : start + total_len]
    elif audio_len >= scored_samples:
        max_scored_start = audio_len - scored_samples
        if deterministic_center or max_scored_start == 0:
            scored_start = max_scored_start // 2
        else:
            scored_start = int(
                torch.randint(0, max_scored_start + 1, (1,), generator=generator).item()
            )
        # Keep any real audio preceding scored_start as context; zero-pad the remainder.
        ctx_start = max(0, scored_start - context_samples)
        segment = waveform[:, ctx_start : scored_start + scored_samples]
        pad_left = total_len - segment.size(-1)
        clip = F.pad(segment, (pad_left, 0))
    else:
        pad_right = scored_samples - audio_len
        clip = F.pad(waveform, (context_samples, pad_right))

    loss_mask = torch.zeros(total_len, dtype=torch.bool)
    loss_mask[context_samples:] = True
    return clip.contiguous(), loss_mask


def apply_augmentation(
    waveform: torch.Tensor,
    generator: torch.Generator,
    gain_db_range: tuple[float, float] = (-6.0, 6.0),
    noise_snr_db_range: tuple[float, float] = (25.0, 45.0),
    noise_prob: float = 0.5,
) -> torch.Tensor:
    """Apply reproducible random gain and optional low-level Gaussian noise."""
    g_lo, g_hi = gain_db_range
    gain_db = g_lo + (g_hi - g_lo) * float(torch.rand(1, generator=generator).item())
    out = waveform * (10.0 ** (gain_db / 20.0))

    if float(torch.rand(1, generator=generator).item()) < noise_prob:
        sig_rms = float(out.pow(2).mean().sqrt().item())
        if sig_rms > 1e-7:
            s_lo, s_hi = noise_snr_db_range
            snr_db = s_lo + (s_hi - s_lo) * float(torch.rand(1, generator=generator).item())
            noise_std = sig_rms / (10.0 ** (snr_db / 20.0))
            noise = torch.randn(out.shape, generator=generator, dtype=out.dtype) * noise_std
            out = out + noise

    return out.clamp(-1.0, 1.0)
