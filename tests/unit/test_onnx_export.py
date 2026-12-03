import json
from pathlib import Path

import numpy as np
import pytest
import torch

from runtime.inference import ONNXCodecRuntime
from rvq_codec.export.onnx_export import (
    ExportConfig,
    _git_short_sha,
    export_codec_to_onnx,
    strip_and_verify_equivalence,
)
from rvq_codec.export.quantize_weights import quantize_exported_dir
from rvq_codec.models.codec import Codec
from rvq_codec.streaming.streaming_wrapper import StreamingCodecWrapper
from rvq_codec.training.checkpoint import save_checkpoint
from rvq_codec.training.trainer import ModelConfig, StageAConfig, build_codec
from rvq_codec.utils.config import load_config
from scripts.export import main as export_main
from scripts.export import parse_args


def test_export_config_and_cli_parse() -> None:
    cfg = load_config(Path("configs/export/onnx_int8.yaml"), ExportConfig)
    assert cfg.sample_rate == 16000
    assert cfg.protocol_version == 1
    assert cfg.quantize_int8 is True
    assert cfg.verify_tolerance == pytest.approx(1e-4)

    args = parse_args(["--checkpoint", "ckpt.pt", "--output-dir", "out_dir"])
    assert args.checkpoint == Path("ckpt.pt")
    assert args.output_dir == Path("out_dir")


def test_onnx_export_fp32_parity_and_int8_quantization(tmp_path: Path) -> None:
    torch.manual_seed(7)
    codec = Codec(
        channels=8,
        latent_dim=16,
        strides=(2, 4, 5, 8),
        dilations=(1, 3),
        num_stages=4,
        num_embeddings=32,
    )
    codec.eval()

    # 1. Stripping weight_norm preserves offline & streaming equivalence (< 1e-5).
    assert strip_and_verify_equivalence(codec) < 1e-5

    # 2. Export fp32 ONNX graphs, float32 codebooks, and manifest.json.
    out_dir = tmp_path / "onnx_out"
    paths = export_codec_to_onnx(codec, out_dir, checkpoint_commit="deadbeef")
    for key in ("encoder", "decoder", "codebooks", "manifest"):
        assert paths[key].is_file()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["hop"] == 320
    assert manifest["N"] == 4
    assert manifest["K"] == 32
    assert manifest["D"] == 16
    assert manifest["bits_per_code"] == 5
    assert manifest["checkpoint_commit"] == "deadbeef"

    codebooks = np.load(out_dir / "codebooks.npy")
    assert codebooks.dtype == np.float32
    assert codebooks.shape == (4, 32, 16)

    # 3. ONNX fp32 + NumPy RVQ matches PyTorch streaming within < 1e-4 across VBR stages.
    rt_fp32 = ONNXCodecRuntime(out_dir, precision="fp32", num_threads=1)
    x = torch.randn(1, 1, 6 * 320, dtype=torch.float32) * 0.25
    x_np = x.squeeze().numpy()

    for active in (1, 2, 4):
        y_pt, c_pt = StreamingCodecWrapper(codec).stream_utterance(
            x, chunk_size=320, num_active_stages=active
        )
        y_onnx, c_onnx = rt_fp32.stream_waveform(x_np, num_active_stages=active)
        assert y_onnx.shape == (6 * 320,)
        assert np.array_equal(c_pt.squeeze(0).numpy(), c_onnx)
        assert float(np.max(np.abs(y_pt.squeeze().numpy() - y_onnx))) < 1e-4

        # Dequantize round-trip reproduces exact decoder inputs.
        rt_fp32.reset()
        decoded_chunks = [
            rt_fp32.decode_frame(rt_fp32.dequantize(c_onnx[t])).reshape(320)
            for t in range(c_onnx.shape[0])
        ]
        assert np.allclose(y_onnx, np.concatenate(decoded_chunks), atol=1e-6)

    # 4. Separate int8 conv-weight quantization produces working, deterministic graphs.
    q_paths = quantize_exported_dir(out_dir)
    assert q_paths["encoder_int8"].is_file()
    assert q_paths["decoder_int8"].is_file()

    rt_int8 = ONNXCodecRuntime(out_dir, precision="int8", num_threads=1)
    y_int8_a, c_int8_a = rt_int8.stream_waveform(x_np)
    y_int8_b, c_int8_b = rt_int8.stream_waveform(x_np)
    assert np.isfinite(y_int8_a).all()
    assert np.array_equal(y_int8_a, y_int8_b)
    assert np.array_equal(c_int8_a, c_int8_b)
    assert rt_int8.decode_latent_1d(np.zeros(16, dtype=np.float32)).shape == (320,)


def test_export_cli_and_git_sha_env_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_cfg = ModelConfig(
        channels=8,
        latent_dim=16,
        strides=(2, 4, 5, 8),
        dilations=(1,),
        num_stages=4,
        num_embeddings=32,
    )
    codec = build_codec(model_cfg)
    opt = torch.optim.AdamW(codec.parameters(), lr=1e-3)
    ckpt = save_checkpoint(
        tmp_path / "ckpt.pt",
        model=codec,
        optimizer=opt,
        step=1,
        epoch=1,
        config=StageAConfig(model=model_cfg),
    )

    # Simulate container without .git so GIT_SHA env fallback is exercised.
    monkeypatch.setenv("GIT_SHA", "abc1234")
    monkeypatch.setattr(
        "rvq_codec.export.onnx_export.subprocess.check_output",
        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no git")),
    )
    assert _git_short_sha() == "abc1234"

    out_dir = tmp_path / "cli_out"
    export_main(
        [
            "--checkpoint",
            str(ckpt),
            "--output-dir",
            str(out_dir),
            "--benchmark-frames",
            "0",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["fp32_streaming_max_diff"] < 1e-4
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["checkpoint_commit"] == "abc1234"
    assert (out_dir / "encoder_step_int8.onnx").is_file()
