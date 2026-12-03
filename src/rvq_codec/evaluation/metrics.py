from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from pesq import pesq
from pystoi import stoi


def _to_1d_numpy(wav: np.ndarray | torch.Tensor) -> np.ndarray:
    arr = wav.detach().cpu().numpy() if isinstance(wav, torch.Tensor) else np.asarray(wav)
    arr = np.squeeze(arr).astype(np.float32, copy=False)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D mono audio, got shape {arr.shape}")
    return arr


def compute_wb_pesq(
    ref: np.ndarray | torch.Tensor,
    deg: np.ndarray | torch.Tensor,
    sample_rate: int = 16000,
) -> float:
    """Compute wideband PESQ (ITU-T P.862.2) at 16 kHz."""
    if sample_rate != 16000:
        raise ValueError(f"WB-PESQ requires 16000 Hz audio, got {sample_rate}")
    ref_np = _to_1d_numpy(ref)
    deg_np = _to_1d_numpy(deg)
    length = min(len(ref_np), len(deg_np))
    return float(pesq(sample_rate, ref_np[:length], deg_np[:length], "wb"))


def compute_stoi(
    ref: np.ndarray | torch.Tensor,
    deg: np.ndarray | torch.Tensor,
    sample_rate: int = 16000,
) -> float:
    """Compute Short-Time Objective Intelligibility (STOI)."""
    ref_np = _to_1d_numpy(ref)
    deg_np = _to_1d_numpy(deg)
    length = min(len(ref_np), len(deg_np))
    return float(stoi(ref_np[:length], deg_np[:length], sample_rate, extended=False))


@lru_cache(maxsize=16)
def _mel_transform(
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=1.0,
    )


def compute_log_mel_distance(
    ref: np.ndarray | torch.Tensor,
    deg: np.ndarray | torch.Tensor,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> float:
    """Compute L1 distance between log-mel spectrograms."""
    ref_t = torch.from_numpy(_to_1d_numpy(ref)).unsqueeze(0)
    deg_t = torch.from_numpy(_to_1d_numpy(deg)).unsqueeze(0)
    length = min(ref_t.size(-1), deg_t.size(-1))
    ref_t = ref_t[:, :length]
    deg_t = deg_t[:, :length]

    mel = _mel_transform(sample_rate, n_fft, hop_length, n_mels)
    ref_log = torch.log(mel(ref_t).clamp(min=1e-5))
    deg_log = torch.log(mel(deg_t).clamp(min=1e-5))
    return float(F.l1_loss(deg_log, ref_log).item())
