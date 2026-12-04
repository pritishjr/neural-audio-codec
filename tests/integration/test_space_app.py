import ast
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import app as space_app
from rvq_codec.export.onnx_export import export_codec_to_onnx
from rvq_codec.export.quantize_weights import quantize_exported_dir
from rvq_codec.models.codec import Codec

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_IMPORTS = {"torch", "torchaudio", "rvq_codec", "sounddevice"}


def test_app_has_zero_torch_or_sounddevice_imports() -> None:
    tree = ast.parse((REPO_ROOT / "app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS


def test_space_requirements_exclude_torch_and_sounddevice() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    pkg_names = {re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].lower() for line in lines}
    assert "torch" not in pkg_names
    assert "torchaudio" not in pkg_names
    assert "sounddevice" not in pkg_names
    assert {"gradio", "numpy", "onnxruntime", "scipy", "matplotlib", "huggingface_hub"} <= pkg_names


def test_space_deploy_and_static_index_config() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "deploy_space.yaml").read_text(encoding="utf-8")
    )
    steps_text = "\n".join(str(s.get("run", "")) for s in workflow["jobs"]["deploy-space"]["steps"])
    assert "sdk: static" in steps_text
    assert "app_file: index.html" in steps_text

    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert "onnxruntime-web" in html
    assert "pritishjr/stream-vq" in html


def test_space_inference_handler_headless_int8_and_fp32(tmp_path: Path) -> None:
    torch.manual_seed(0)
    codec = Codec(
        channels=8,
        latent_dim=16,
        strides=(2, 4, 5, 8),
        dilations=(1, 3),
        num_stages=8,
        num_embeddings=32,
    ).eval()
    art_dir = tmp_path / "onnx_space"
    export_codec_to_onnx(codec, art_dir, checkpoint_commit="space123")
    quantize_exported_dir(art_dir)

    pool = space_app.RuntimePool(art_dir, num_threads=1)

    # 1. Verify stereo 48 kHz >10 s audio downmixes, resamples to 16 kHz, and caps at 10 s.
    t_long = np.arange(int(48000 * 10.5), dtype=np.float32) / 48000.0
    stereo_long = np.stack([0.2 * np.sin(2 * math.pi * 220 * t_long)] * 2, axis=1)
    wav_16k, clipped = space_app.preprocess_audio(48000, stereo_long)
    assert clipped is True
    assert wav_16k.shape == (160000,)
    assert wav_16k.dtype == np.float32

    # 2. Run headless inference for int8 and fp32 on a 0.6 s 48 kHz stereo int16 clip.
    t_short = np.arange(int(48000 * 0.6), dtype=np.float32) / 48000.0
    mono = (0.3 * np.sin(2 * math.pi * 260 * t_short) * 32767.0).astype(np.int16)
    stereo_i16 = np.stack([mono, mono], axis=1)

    for precision in ("int8", "fp32"):
        (sr_out, pcm_out), md, fig = space_app.run_inference(
            (48000, stereo_i16),
            stages=4,
            loss_pct=5.0,
            burst_enabled=True,
            jitter_ms=10.0,
            reorder_pct=5.0,
            plc_mode="v2",
            precision=precision,
            seed=42,
            pool=pool,
            include_plot=False,
        )
        assert sr_out == 16000
        assert pcm_out.dtype == np.int16
        assert pcm_out.shape == (9600,)
        assert fig is None
        assert "1.0 kbps" in md  # 4 stages * 5 bits (K=32) * 50 Hz = 1.0 kbps
        assert precision.upper() in md

    with pytest.raises(ValueError, match="record or upload"):
        space_app.run_inference(None, pool=pool, include_plot=False)
