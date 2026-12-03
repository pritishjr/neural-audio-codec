import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

from rvq_codec.evaluation.evaluate import load_codec_from_checkpoint
from rvq_codec.models.codec import Codec
from rvq_codec.models.decoder import Decoder
from rvq_codec.models.encoder import Encoder
from rvq_codec.models.quantizer.vq_layer import VQLayer
from rvq_codec.streaming.streaming_wrapper import StreamingCodecWrapper


@dataclass(frozen=True)
class ExportConfig:
    sample_rate: int = 16000
    protocol_version: int = 1
    opset_version: int = 17
    quantize_int8: bool = True
    verify_tolerance: float = 1e-4


class _EncoderStepExport(nn.Module):
    def __init__(self, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        audio_chunk: torch.Tensor,
        *enc_states: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        z, next_states = self.encoder.step(audio_chunk, enc_states)
        return (z, *next_states)


class _DecoderStepExport(nn.Module):
    def __init__(self, decoder: Decoder) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(
        self,
        z_q: torch.Tensor,
        *dec_states: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        audio_chunk, next_states = self.decoder.step(z_q, dec_states)
        return (audio_chunk, *next_states)


def strip_weight_norm(model: nn.Module) -> nn.Module:
    """Fold all weight_norm parametrizations into plain weights in-place on CPU eval mode."""
    model.cpu().eval()
    for module in model.modules():
        if is_parametrized(module, "weight"):
            remove_parametrizations(module, "weight", leave_parametrized=True)
    return model


@torch.no_grad()
def strip_and_verify_equivalence(
    codec: Codec,
    *,
    num_hops: int = 8,
    atol: float = 1e-5,
) -> float:
    """Strip weight_norm in-place and verify offline + streaming outputs match pre-strip."""
    codec.cpu().eval()
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, num_hops * codec.hop_size, generator=gen, dtype=torch.float32)

    y_orig, c_orig, _, _ = codec(x)
    strip_weight_norm(codec)

    y_strip_off, c_strip_off, _, _ = codec(x)
    y_strip_stream, c_strip_stream = StreamingCodecWrapper(codec).stream_utterance(
        x, chunk_size=codec.hop_size
    )

    if not torch.equal(c_orig, c_strip_off) or not torch.equal(c_orig, c_strip_stream):
        raise RuntimeError("RVQ codes diverged after removing weight_norm parametrizations")

    diff_off = float((y_orig - y_strip_off).abs().max().item())
    diff_stream = float((y_orig - y_strip_stream).abs().max().item())
    max_diff = max(diff_off, diff_stream)
    if max_diff >= atol:
        raise RuntimeError(
            f"Stripped codec equivalence failed: max_diff={max_diff:.3e} >= atol={atol:.3e}"
        )
    return max_diff


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return os.environ.get("GIT_SHA", "").strip() or "unknown"


def export_codec_to_onnx(
    codec: Codec,
    output_dir: str | Path,
    *,
    sample_rate: int = 16000,
    protocol_version: int = 1,
    opset_version: int = 17,
    checkpoint_commit: str | None = None,
) -> dict[str, Path]:
    """Strip weight_norm, verify streaming equivalence, and export ONNX + codebooks + manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    strip_and_verify_equivalence(codec)
    stripped = codec

    enc_module = _EncoderStepExport(stripped.encoder).eval()
    dec_module = _DecoderStepExport(stripped.decoder).eval()

    enc_states = stripped.init_encoder_states(1)
    dec_states = stripped.init_decoder_states(1)
    dummy_audio = torch.zeros(1, 1, stripped.hop_size, dtype=torch.float32)
    dummy_zq = torch.zeros(1, stripped.rvq.embeddings_dim, 1, dtype=torch.float32)

    enc_in_names = ["audio_chunk"] + [f"enc_state_{i}" for i in range(len(enc_states))]
    enc_out_names = ["z"] + [f"next_enc_state_{i}" for i in range(len(enc_states))]
    dec_in_names = ["z_q"] + [f"dec_state_{i}" for i in range(len(dec_states))]
    dec_out_names = ["audio_chunk"] + [f"next_dec_state_{i}" for i in range(len(dec_states))]

    enc_path = out / "encoder_step.onnx"
    dec_path = out / "decoder_step.onnx"

    torch.onnx.export(
        enc_module,
        (dummy_audio, *enc_states),
        str(enc_path),
        input_names=enc_in_names,
        output_names=enc_out_names,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    torch.onnx.export(
        dec_module,
        (dummy_zq, *dec_states),
        str(dec_path),
        input_names=dec_in_names,
        output_names=dec_out_names,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(enc_path))
    onnx.checker.check_model(str(dec_path))

    # Export float32 codebooks (N, K, D) for PyTorch-free NumPy RVQ in runtime/inference.py.
    codebooks = np.stack(
        [
            q.codebook.detach().cpu().float().numpy()
            for q in stripped.rvq.quantizers
            if isinstance(q, VQLayer)
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    codebooks_path = out / "codebooks.npy"
    np.save(codebooks_path, codebooks)

    commit = _git_short_sha() if checkpoint_commit is None else checkpoint_commit
    manifest: dict[str, Any] = StreamingCodecWrapper(stripped).state_metadata(
        batch_size=1,
        sample_rate=sample_rate,
        protocol_version=protocol_version,
        checkpoint_commit=commit,
    )
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "encoder": enc_path,
        "decoder": dec_path,
        "codebooks": codebooks_path,
        "manifest": manifest_path,
    }


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    config: ExportConfig | None = None,
    checkpoint_commit: str | None = None,
) -> dict[str, Path]:
    """Load Codec from a saved checkpoint and export ONNX graphs, codebooks, and manifest."""
    cfg = ExportConfig() if config is None else config
    codec, _ = load_codec_from_checkpoint(checkpoint_path, device="cpu")
    return export_codec_to_onnx(
        codec,
        output_dir,
        sample_rate=cfg.sample_rate,
        protocol_version=cfg.protocol_version,
        opset_version=cfg.opset_version,
        checkpoint_commit=checkpoint_commit,
    )
