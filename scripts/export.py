import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from runtime.inference import ONNXCodecRuntime
from rvq_codec.evaluation.evaluate import load_codec_from_checkpoint
from rvq_codec.export.onnx_export import ExportConfig, export_codec_to_onnx
from rvq_codec.export.quantize_weights import quantize_exported_dir
from rvq_codec.streaming.streaming_wrapper import StreamingCodecWrapper
from rvq_codec.utils.config import load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Stream-VQ checkpoint to fp32/int8 ONNX + codebooks + manifest."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/onnx"),
        help="Directory to write exported ONNX graphs, codebooks.npy, and manifest.json.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/export/onnx_int8.yaml"),
        help="Path to export YAML config.",
    )
    parser.add_argument(
        "--skip-int8",
        action="store_true",
        help="Skip int8 conv-weight quantization.",
    )
    parser.add_argument(
        "--benchmark-frames",
        type=int,
        default=100,
        help="Number of frames for single-threaded CPU RTF benchmark (0 disables).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, ExportConfig)

    codec, _ = load_codec_from_checkpoint(args.checkpoint, device="cpu")
    artifacts = export_codec_to_onnx(
        codec,
        args.output_dir,
        sample_rate=cfg.sample_rate,
        protocol_version=cfg.protocol_version,
        opset_version=cfg.opset_version,
    )
    if cfg.quantize_int8 and not args.skip_int8:
        artifacts.update(quantize_exported_dir(args.output_dir))

    # Verify fp32 ONNX + NumPy RVQ parity against PyTorch streaming.
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 1, 8 * codec.hop_size, generator=gen, dtype=torch.float32) * 0.25
    y_pt, _ = StreamingCodecWrapper(codec).stream_utterance(x, chunk_size=codec.hop_size)

    rt_fp32 = ONNXCodecRuntime(args.output_dir, precision="fp32", num_threads=1)
    y_onnx, _ = rt_fp32.stream_waveform(x.squeeze().numpy())
    fp32_max_diff = float(np.max(np.abs(y_pt.squeeze().numpy() - y_onnx)))
    if fp32_max_diff >= cfg.verify_tolerance:
        raise RuntimeError(
            f"ONNX fp32 parity failed: max_diff={fp32_max_diff:.3e} >= {cfg.verify_tolerance:.3e}"
        )

    summary: dict[str, Any] = {
        "artifacts": {k: str(v) for k, v in artifacts.items()},
        "fp32_streaming_max_diff": fp32_max_diff,
    }
    if args.benchmark_frames > 0:
        summary["rtf_fp32"] = rt_fp32.benchmark_rtf(num_frames=args.benchmark_frames)
        if cfg.quantize_int8 and not args.skip_int8:
            rt_int8 = ONNXCodecRuntime(args.output_dir, precision="int8", num_threads=1)
            y_int8, _ = rt_int8.stream_waveform(x.squeeze().numpy())
            summary["int8_vs_fp32_max_diff"] = float(np.max(np.abs(y_onnx - y_int8)))
            summary["rtf_int8"] = rt_int8.benchmark_rtf(num_frames=args.benchmark_frames)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
