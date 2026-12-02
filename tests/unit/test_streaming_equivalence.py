import json
import math
from pathlib import Path

import pytest
import torch

from rvq_codec.data.manifest import load_manifest
from rvq_codec.data.transforms import load_mono_16k
from rvq_codec.evaluation.evaluate import load_codec_from_checkpoint
from rvq_codec.models.codec import Codec
from rvq_codec.streaming.streaming_wrapper import StreamingCodecWrapper


def _make_utterances(count: int = 20, length: int = 3840) -> list[torch.Tensor]:
    """Build 20 CPU utterances: 10 random waveforms + 10 speech-like harmonic clips."""
    gen = torch.Generator().manual_seed(2026)
    utterances: list[torch.Tensor] = []
    half = count // 2
    for _ in range(half):
        utterances.append(torch.randn(1, 1, length, generator=gen, dtype=torch.float32) * 0.25)

    t = torch.arange(length, dtype=torch.float32) / 16000.0
    for i in range(count - half):
        f0 = 110.0 + 18.0 * i + 20.0 * torch.sin(2.0 * math.pi * (1.0 + 0.2 * i) * t)
        phase = 2.0 * math.pi * torch.cumsum(f0 / 16000.0, dim=0)
        sig = sum((1.0 / h) * torch.sin(h * phase + 0.1 * i * h) for h in range(1, 12))
        sig = 0.25 * sig / sig.abs().max()
        utterances.append(sig.view(1, 1, length))
    return utterances


def _load_real_speech_utterances(count: int = 10, length: int = 3840) -> list[torch.Tensor]:
    manifest = Path("data/manifests/test.json")
    if not manifest.is_file():
        return []
    entries = load_manifest(manifest)[:count]
    clips: list[torch.Tensor] = []
    for entry in entries:
        wav = load_mono_16k(entry.path)
        if wav.size(-1) >= length:
            clips.append(wav[:, :length].unsqueeze(0).contiguous())
    return clips


def test_streaming_wrapper_manifest_metadata_and_state_shapes() -> None:
    codec = Codec()
    wrapper = StreamingCodecWrapper(codec)
    meta = wrapper.state_metadata(batch_size=1, sample_rate=16000, checkpoint_commit="abc1234")

    # Must be JSON-serializable and match P7 manifest.json contract.
    roundtrip = json.loads(json.dumps(meta))
    assert roundtrip["protocol_version"] == 1
    assert roundtrip["sample_rate"] == 16000
    assert roundtrip["hop"] == 320
    assert roundtrip["N"] == 8
    assert roundtrip["K"] == 1024
    assert roundtrip["D"] == 128
    assert roundtrip["bits_per_code"] == 10
    assert roundtrip["checkpoint_commit"] == "abc1234"

    wrapper.reset(batch_size=1)
    assert [list(s.shape) for s in wrapper.encoder_states] == meta["encoder_state_shapes"]
    assert [list(s.shape) for s in wrapper.decoder_states] == meta["decoder_state_shapes"]


@pytest.mark.parametrize("chunk_size", [320, 640, 960])
def test_untrained_codec_streaming_equivalence_20_utterances(chunk_size: int) -> None:
    torch.manual_seed(0)
    codec = Codec()
    codec.eval()
    wrapper = StreamingCodecWrapper(codec)

    utterances = _make_utterances(count=20, length=3840)
    max_err = 0.0
    with torch.no_grad():
        for x in utterances:
            y_off, codes_off, _, _ = codec(x)
            y_str, codes_str = wrapper.stream_utterance(x, chunk_size=chunk_size)
            assert y_str.shape == y_off.shape
            assert torch.equal(codes_off, codes_str)
            err = float((y_off - y_str).abs().max().item())
            max_err = max(max_err, err)
            assert err < 1e-5, f"chunk_size={chunk_size} max abs diff={err}"
    assert max_err < 1e-5


def test_irregular_buffering_flush_and_vbr_equivalence() -> None:
    torch.manual_seed(1)
    codec = Codec(channels=8, latent_dim=16, strides=(2, 4, 5, 8), dilations=(1, 3), num_stages=8)
    codec.eval()
    wrapper = StreamingCodecWrapper(codec)

    # Arbitrary non-hop-aligned chunk sizes summing to 1920 (6 hops).
    x = torch.randn(1, 1, 1920)
    for active in (1, 4, 8):
        wrapper.reset(batch_size=1)
        out_y: list[torch.Tensor] = []
        out_c: list[torch.Tensor] = []
        pos = 0
        for sz in (100, 50, 410, 720, 320, 320):
            res = wrapper.process_chunk(x[..., pos : pos + sz], num_active_stages=active)
            pos += sz
            if res is not None:
                out_y.append(res[0])
                out_c.append(res[1])
        assert wrapper.flush(num_active_stages=active) is None

        y_str = torch.cat(out_y, dim=-1)
        c_str = torch.cat(out_c, dim=1)
        with torch.no_grad():
            y_off, c_off, _, _ = codec(x, num_active_stages=active)
        assert torch.equal(c_off, c_str)
        assert (y_off - y_str).abs().max().item() < 1e-5

    # Non-hop-multiple length (1000 samples) flushes tail cleanly to exact length.
    x_tail = torch.randn(1, 1, 1000)
    y_tail, c_tail = wrapper.stream_utterance(x_tail, chunk_size=300)
    assert y_tail.shape == (1, 1, 1000)
    assert c_tail.shape == (1, 4, 8)  # ceil(1000 / 320) = 4 frames


@pytest.mark.parametrize(
    "ckpt_path",
    [
        Path("checkpoints/stage_a/latest.pt"),
        Path("checkpoints/stage_b/latest.pt"),
    ],
)
def test_trained_checkpoint_streaming_equivalence_real_speech(ckpt_path: Path) -> None:
    if not ckpt_path.is_file():
        pytest.skip(f"Checkpoint not present locally: {ckpt_path}")

    codec, _ = load_codec_from_checkpoint(ckpt_path, device="cpu")
    wrapper = StreamingCodecWrapper(codec)

    real_clips = _load_real_speech_utterances(count=10, length=3840)
    utterances = real_clips + _make_utterances(count=20 - len(real_clips), length=3840)
    assert len(utterances) == 20

    with torch.no_grad():
        for chunk_size in (320, 640, 960):
            for x in utterances:
                y_off, codes_off, _, _ = codec(x)
                y_str, codes_str = wrapper.stream_utterance(x, chunk_size=chunk_size)
                assert torch.equal(codes_off, codes_str)
                assert (y_off - y_str).abs().max().item() < 1e-5
