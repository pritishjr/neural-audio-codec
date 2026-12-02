from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize_onnx_conv_weights(
    fp32_model_path: str | Path,
    int8_model_path: str | Path,
) -> Path:
    """Apply dynamic int8 quantization to Conv weights only (codebooks stay float32)."""
    src = Path(fp32_model_path)
    dst = Path(int8_model_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv"],
    )
    onnx.checker.check_model(str(dst))
    return dst


def quantize_exported_dir(export_dir: str | Path) -> dict[str, Path]:
    """Produce encoder_step_int8.onnx and decoder_step_int8.onnx alongside fp32 graphs."""
    root = Path(export_dir)
    enc_int8 = quantize_onnx_conv_weights(
        root / "encoder_step.onnx", root / "encoder_step_int8.onnx"
    )
    dec_int8 = quantize_onnx_conv_weights(
        root / "decoder_step.onnx", root / "decoder_step_int8.onnx"
    )
    return {"encoder_int8": enc_int8, "decoder_int8": dec_int8}
