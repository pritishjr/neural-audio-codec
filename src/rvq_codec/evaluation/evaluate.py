import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.nn.functional as F

from rvq_codec.data.manifest import load_manifest
from rvq_codec.data.transforms import load_mono_16k
from rvq_codec.evaluation.metrics import compute_log_mel_distance, compute_stoi, compute_wb_pesq
from rvq_codec.models.codec import Codec
from rvq_codec.training.checkpoint import load_checkpoint
from rvq_codec.training.trainer import ModelConfig, build_codec, resolve_device
from rvq_codec.utils.config import from_dict


def load_codec_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device | None = None,
) -> tuple[Codec, dict[str, Any]]:
    """Build a Codec from the config embedded inside a saved checkpoint and restore its weights."""
    dev = resolve_device(device)
    ckpt = load_checkpoint(checkpoint_path, map_location=dev)
    model_cfg = from_dict(ckpt["config"]["model"], ModelConfig)
    codec = build_codec(model_cfg).to(dev)
    codec.load_state_dict(ckpt["model_state_dict"])
    codec.eval()
    return codec, ckpt


def bitrate_kbps(
    num_active_stages: int,
    num_embeddings: int,
    sample_rate: int = 16000,
    hop_size: int = 320,
) -> float:
    bits_per_code = math.ceil(math.log2(num_embeddings))
    frame_rate = sample_rate / hop_size
    return float(num_active_stages * bits_per_code * frame_rate / 1000.0)


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    *,
    stages: Sequence[int] | None = None,
    sample_rate: int = 16000,
    device: str | torch.device | None = None,
    max_utterances: int | None = None,
    save_audio_dir: str | Path | None = None,
    num_save_samples: int = 5,
) -> dict[str, Any]:
    """Evaluate a checkpoint across RVQ stage counts, reporting WB-PESQ, STOI, and log-mel L1."""
    codec, ckpt = load_codec_from_checkpoint(checkpoint_path, device=device)
    dev = next(codec.parameters()).device
    entries = load_manifest(manifest_path)
    if max_utterances is not None:
        entries = entries[:max_utterances]
    if not entries:
        raise ValueError(f"Manifest {manifest_path} yielded zero utterances")

    stage_list = list(stages) if stages is not None else list(range(1, codec.rvq.num_stages + 1))
    num_embeddings = codec.rvq.num_embeddings
    hop = codec.hop_size

    acc: dict[int, dict[str, Any]] = {
        s: {
            "pesq": 0.0,
            "stoi": 0.0,
            "log_mel": 0.0,
            "used_codes": [set() for _ in range(s)],
        }
        for s in stage_list
    }
    audio_out = Path(save_audio_dir) if save_audio_dir is not None else None
    if audio_out is not None:
        audio_out.mkdir(parents=True, exist_ok=True)

    for idx, entry in enumerate(entries):
        wav = load_mono_16k(entry.path, expected_sample_rate=sample_rate)  # (1, T)
        orig_len = wav.size(-1)
        pad_right = (-orig_len) % hop
        wav_pad = F.pad(wav, (0, pad_right)).unsqueeze(0).to(dev)

        # Encoder does not depend on stage count; run once per utterance.
        z = codec.encoder(wav_pad).transpose(1, 2)
        ref_np = wav.squeeze(0).numpy()

        if audio_out is not None and idx < num_save_samples:
            sf.write(str(audio_out / f"sample_{idx:02d}_orig.wav"), ref_np, sample_rate)

        for s in stage_list:
            z_q, codes, _, _ = codec.rvq(z, num_active_stages=s)
            recon = codec.decoder(z_q.transpose(1, 2))[0, 0, :orig_len].clamp(-1.0, 1.0)
            deg_np = recon.cpu().numpy()

            acc[s]["pesq"] += compute_wb_pesq(ref_np, deg_np, sample_rate=sample_rate)
            acc[s]["stoi"] += compute_stoi(ref_np, deg_np, sample_rate=sample_rate)
            acc[s]["log_mel"] += compute_log_mel_distance(ref_np, deg_np, sample_rate=sample_rate)
            for stage_idx in range(s):
                acc[s]["used_codes"][stage_idx].update(
                    int(c) for c in codes[..., stage_idx].unique().tolist()
                )

            if audio_out is not None and idx < num_save_samples:
                sf.write(
                    str(audio_out / f"sample_{idx:02d}_s{s}.wav"),
                    deg_np,
                    sample_rate,
                )

    n = len(entries)
    results_by_stage: dict[str, dict[str, Any]] = {}
    for s in stage_list:
        results_by_stage[str(s)] = {
            "num_active_stages": s,
            "bitrate_kbps": bitrate_kbps(s, num_embeddings, sample_rate=sample_rate, hop_size=hop),
            "wb_pesq": acc[s]["pesq"] / n,
            "stoi": acc[s]["stoi"] / n,
            "log_mel_distance": acc[s]["log_mel"] / n,
            "stage_utilization": [len(u) / num_embeddings for u in acc[s]["used_codes"]],
        }

    return {
        "checkpoint": str(checkpoint_path),
        "step": int(ckpt.get("step", 0)),
        "manifest": str(manifest_path),
        "num_utterances": n,
        "stages": results_by_stage,
    }


def save_eval_report(report: dict[str, Any], output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return target
