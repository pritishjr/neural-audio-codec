import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import soundfile as sf

AUDIO_EXTENSIONS = {".flac", ".wav"}


@dataclass(frozen=True)
class ManifestEntry:
    path: str
    speaker_id: str
    sample_rate: int
    num_samples: int
    duration_sec: float


def _extract_speaker_id(audio_path: Path, split_dir: Path) -> str:
    rel_parts = audio_path.relative_to(split_dir).parts
    # LibriSpeech layout: <split>/<speaker_id>/<chapter_id>/<spk>-<chap>-<utt>.flac
    if len(rel_parts) >= 3:
        return rel_parts[0]
    return audio_path.stem.split("-")[0]


def build_manifest(
    split_dir: str | Path,
    output_path: str | Path,
    expected_sample_rate: int = 16000,
) -> list[ManifestEntry]:
    """Scan a LibriSpeech split directory, verify 16 kHz mono audio, and write JSON manifest."""
    split_root = Path(split_dir)
    if not split_root.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_root}")

    audio_files = sorted(
        p for p in split_root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_files:
        raise ValueError(f"No .flac or .wav files found in {split_root}")

    entries: list[ManifestEntry] = []
    for audio_path in audio_files:
        info = sf.info(str(audio_path))
        if info.samplerate != expected_sample_rate:
            raise ValueError(
                f"{audio_path}: expected {expected_sample_rate} Hz, got {info.samplerate} Hz"
            )
        if info.channels != 1:
            raise ValueError(f"{audio_path}: expected mono (1 channel), got {info.channels}")
        if info.frames <= 0:
            raise ValueError(f"{audio_path}: empty audio file")

        entries.append(
            ManifestEntry(
                path=str(audio_path.resolve()),
                speaker_id=_extract_speaker_id(audio_path, split_root),
                sample_rate=int(info.samplerate),
                num_samples=int(info.frames),
                duration_sec=float(info.frames) / float(info.samplerate),
            )
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(e) for e in entries], indent=2) + "\n", encoding="utf-8")
    return entries


def load_manifest(path: str | Path) -> list[ManifestEntry]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Manifest {path} must contain a JSON list")
    return [ManifestEntry(**item) for item in raw]


def verify_speaker_disjoint(manifests: Mapping[str, Sequence[ManifestEntry]]) -> None:
    """Raise ValueError if any two splits share a speaker ID."""
    speaker_sets = {split: {e.speaker_id for e in entries} for split, entries in manifests.items()}
    names = sorted(speaker_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = sorted(speaker_sets[a] & speaker_sets[b])
            if overlap:
                raise ValueError(
                    f"Speaker leakage between '{a}' and '{b}': {', '.join(overlap[:10])}"
                )


def build_librispeech_manifests(
    root_dir: str | Path,
    output_dir: str | Path,
    splits: Mapping[str, str] | None = None,
    expected_sample_rate: int = 16000,
) -> dict[str, Path]:
    """Build speaker-disjoint train/val/test JSON manifests for LibriSpeech splits."""
    split_map = (
        dict(splits)
        if splits is not None
        else {"train": "train-clean-100", "val": "dev-clean", "test": "test-clean"}
    )
    root = Path(root_dir)
    out_dir = Path(output_dir)

    built: dict[str, list[ManifestEntry]] = {}
    paths: dict[str, Path] = {}
    for split_name, folder_name in split_map.items():
        manifest_path = out_dir / f"{split_name}.json"
        built[split_name] = build_manifest(
            split_dir=root / folder_name,
            output_path=manifest_path,
            expected_sample_rate=expected_sample_rate,
        )
        paths[split_name] = manifest_path

    verify_speaker_disjoint(built)
    return paths
