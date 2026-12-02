from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from rvq_codec.data.manifest import ManifestEntry, load_manifest
from rvq_codec.data.transforms import (
    apply_augmentation,
    crop_with_context,
    load_mono_16k,
    normalize_loudness,
    trim_silence,
)


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool = True
    gain_db_range: tuple[float, float] = (-6.0, 6.0)
    noise_snr_db_range: tuple[float, float] = (25.0, 45.0)
    noise_prob: float = 0.5


@dataclass(frozen=True)
class SplitsConfig:
    train: str = "train-clean-100"
    val: str = "dev-clean"
    test: str = "test-clean"


@dataclass(frozen=True)
class DataConfig:
    sample_rate: int = 16000
    hop_size: int = 320
    context_samples: int = 2880
    clip_seconds: float = 2.0
    min_clip_seconds: float = 1.0
    max_clip_seconds: float = 3.0
    target_rms_db: float = -20.0
    trim_silence_db: float = -40.0
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    splits: SplitsConfig = field(default_factory=SplitsConfig)


class SpeechCodecDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic 16 kHz mono speech dataset yielding (1, T_ctx + T_scored) clips + loss_mask."""

    def __init__(
        self,
        manifest_path: str | Path,
        config: DataConfig,
        *,
        is_train: bool = True,
        seed: int = 0,
    ) -> None:
        if not config.min_clip_seconds <= config.clip_seconds <= config.max_clip_seconds:
            raise ValueError(
                f"clip_seconds={config.clip_seconds} must lie in "
                f"[{config.min_clip_seconds}, {config.max_clip_seconds}]"
            )

        scored_samples = (
            round(config.clip_seconds * config.sample_rate / config.hop_size) * config.hop_size
        )
        if scored_samples <= 0 or scored_samples % config.hop_size != 0:
            raise ValueError(f"Invalid scored_samples={scored_samples}")
        if config.context_samples % config.hop_size != 0:
            raise ValueError(
                f"context_samples={config.context_samples} must be a multiple of "
                f"hop_size={config.hop_size}"
            )

        self.entries: list[ManifestEntry] = load_manifest(manifest_path)
        if not self.entries:
            raise ValueError(f"Manifest {manifest_path} is empty")

        self.config = config
        self.is_train = is_train
        self.seed = seed
        self.epoch = 0
        self.scored_samples = scored_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        entry = self.entries[index]
        waveform = load_mono_16k(entry.path, expected_sample_rate=self.config.sample_rate)
        waveform = trim_silence(
            waveform,
            threshold_db=self.config.trim_silence_db,
            frame_size=self.config.hop_size,
        )
        waveform = normalize_loudness(waveform, target_rms_db=self.config.target_rms_db)

        # Derive per-item RNG from (seed, epoch, index) so DataLoader runs stay bit-identical.
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch * 1_000_003 + index * 9_973)

        clip, loss_mask = crop_with_context(
            waveform,
            scored_samples=self.scored_samples,
            context_samples=self.config.context_samples,
            hop_size=self.config.hop_size,
            generator=gen,
            deterministic_center=not self.is_train,
        )
        if self.is_train and self.config.augment.enabled:
            clip = apply_augmentation(
                clip,
                generator=gen,
                gain_db_range=self.config.augment.gain_db_range,
                noise_snr_db_range=self.config.augment.noise_snr_db_range,
                noise_prob=self.config.augment.noise_prob,
            )

        return {"waveform": clip.to(torch.float32), "loss_mask": loss_mask}


def create_dataloader(
    dataset: SpeechCodecDataset,
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
    num_workers: int = 0,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader[dict[str, torch.Tensor]]:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        generator=gen,
    )
