from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from rvq_codec.data.dataset import DataConfig, SpeechCodecDataset, create_dataloader
from rvq_codec.data.manifest import (
    build_librispeech_manifests,
    build_manifest,
    load_manifest,
    verify_speaker_disjoint,
)
from rvq_codec.data.transforms import normalize_loudness, trim_silence
from rvq_codec.utils.config import load_config


def _write_speech_flac(path: Path, seconds: float, sr: int = 16000, freq: float = 220.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Add short leading and trailing silence around a speech-band tone.
    audio = 0.25 * np.sin(2.0 * np.pi * freq * t).astype(np.float32)
    pad = np.zeros(sr // 5, dtype=np.float32)
    sf.write(str(path), np.concatenate([pad, audio, pad]), sr, format="FLAC")


def _build_synthetic_librispeech(root: Path) -> Path:
    layout = {
        "train-clean-100": [("101", "1001", 2.5), ("102", "1002", 3.0), ("103", "1003", 1.2)],
        "dev-clean": [("201", "2001", 2.2), ("202", "2002", 2.6)],
        "test-clean": [("301", "3001", 2.4)],
    }
    for split, items in layout.items():
        for idx, (spk, chap, dur) in enumerate(items):
            p = root / split / spk / chap / f"{spk}-{chap}-{idx:04d}.flac"
            _write_speech_flac(p, seconds=dur, freq=180.0 + idx * 55.0)
    return root


def test_librispeech_config_yaml_loads_strictly() -> None:
    cfg = load_config(Path("configs/data/librispeech_100.yaml"), DataConfig)
    assert cfg.sample_rate == 16000
    assert cfg.hop_size == 320
    assert cfg.context_samples == 2880
    assert cfg.splits.train == "train-clean-100"
    assert cfg.splits.val == "dev-clean"
    assert cfg.splits.test == "test-clean"


def test_manifests_verify_zero_speaker_intersection_and_reject_leakage(tmp_path: Path) -> None:
    corpus = _build_synthetic_librispeech(tmp_path / "LibriSpeech")
    manifest_paths = build_librispeech_manifests(corpus, tmp_path / "manifests")

    loaded = {name: load_manifest(path) for name, path in manifest_paths.items()}
    train_spks = {e.speaker_id for e in loaded["train"]}
    val_spks = {e.speaker_id for e in loaded["val"]}
    test_spks = {e.speaker_id for e in loaded["test"]}
    assert train_spks.isdisjoint(val_spks)
    assert train_spks.isdisjoint(test_spks)
    assert val_spks.isdisjoint(test_spks)

    # Injecting a shared speaker between train and test must raise ValueError.
    leaked = dict(loaded)
    leaked["test"] = list(loaded["test"]) + [loaded["train"][0]]
    with pytest.raises(ValueError, match="Speaker leakage"):
        verify_speaker_disjoint(leaked)


def test_manifest_rejects_non_16k_or_stereo(tmp_path: Path) -> None:
    bad_sr = tmp_path / "bad_sr" / "10" / "1" / "10-1-0000.wav"
    bad_sr.parent.mkdir(parents=True)
    sf.write(str(bad_sr), np.zeros(8000, dtype=np.float32), 8000)
    with pytest.raises(ValueError, match="expected 16000 Hz"):
        build_manifest(tmp_path / "bad_sr", tmp_path / "out.json")

    bad_ch = tmp_path / "bad_ch" / "10" / "1" / "10-1-0000.wav"
    bad_ch.parent.mkdir(parents=True)
    sf.write(str(bad_ch), np.zeros((16000, 2), dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="expected mono"):
        build_manifest(tmp_path / "bad_ch", tmp_path / "out2.json")


def test_dataloader_shapes_context_mask_and_bit_identical_seeding(tmp_path: Path) -> None:
    corpus = _build_synthetic_librispeech(tmp_path / "LibriSpeech")
    manifest_paths = build_librispeech_manifests(corpus, tmp_path / "manifests")
    cfg = load_config(Path("configs/data/librispeech_100.yaml"), DataConfig)

    ds1 = SpeechCodecDataset(manifest_paths["train"], cfg, is_train=True, seed=123)
    ds2 = SpeechCodecDataset(manifest_paths["train"], cfg, is_train=True, seed=123)
    loader1 = create_dataloader(ds1, batch_size=2, shuffle=True, seed=99)
    loader2 = create_dataloader(ds2, batch_size=2, shuffle=True, seed=99)

    batches1 = list(loader1)
    batches2 = list(loader2)
    assert len(batches1) == len(batches2) == 2

    expected_scored = 32000
    expected_total = cfg.context_samples + expected_scored
    for b1, b2 in zip(batches1, batches2, strict=True):
        w1, m1 = b1["waveform"], b1["loss_mask"]
        w2, m2 = b2["waveform"], b2["loss_mask"]

        assert w1.dtype == torch.float32
        assert w1.ndim == 3 and w1.size(1) == 1
        assert w1.size(2) == expected_total
        assert (w1.size(2) - cfg.context_samples) % 320 == 0
        assert not m1[:, : cfg.context_samples].any()
        assert m1[:, cfg.context_samples :].all()

        # Two seeded DataLoader runs must yield bit-identical batches.
        assert torch.equal(w1, w2)
        assert torch.equal(m1, m2)


def test_trim_silence_and_loudness_normalization_handle_edge_cases() -> None:
    # Leading/trailing silence gets trimmed while preserving active speech.
    silent = torch.zeros(1, 960)
    tone = torch.full((1, 640), 0.1)
    trimmed = trim_silence(torch.cat([silent, tone, silent], dim=-1), frame_size=320)
    assert trimmed.size(-1) == 640

    # Pure silence stays finite and non-empty.
    zeros = torch.zeros(1, 640)
    assert torch.equal(trim_silence(zeros, frame_size=320), zeros)
    assert torch.equal(normalize_loudness(zeros), zeros)
