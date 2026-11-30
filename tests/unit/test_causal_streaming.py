import pytest
import torch

from rvq_codec.models.codec import Codec
from rvq_codec.models.conv import CausalConv, CausalConvTranspose, CausalResBlock
from rvq_codec.models.decoder import Decoder
from rvq_codec.models.encoder import Encoder
from rvq_codec.streaming.receptive_field import encoder_receptive_field


@pytest.mark.parametrize("length", [320, 640, 3200])
def test_default_hop320_shapes(length: int) -> None:
    torch.manual_seed(0)
    codec = Codec()
    codec.eval()
    x = torch.randn(2, 1, length)

    with torch.no_grad():
        z = codec.encoder(x)
        assert z.shape == (2, 128, length // 320)
        x_hat, codes, _, _ = codec(x)
        assert x_hat.shape == (2, 1, length)
        assert codes.shape == (2, length // 320, 8)


def test_default_hop320_block_causality_bit_identical() -> None:
    torch.manual_seed(1)
    codec = Codec()
    codec.eval()

    x1 = torch.randn(1, 1, 3200)
    with torch.no_grad():
        y1, _, _, _ = codec(x1)
        for k in (1, 4, 7):
            t = k * 320
            x2 = x1.clone()
            x2[:, :, t:] = torch.randn(1, 1, 3200 - t)
            y2, _, _, _ = codec(x2)
            assert torch.equal(y1[:, :, :t], y2[:, :, :t])


def test_default_hop320_no_waste_alignment() -> None:
    torch.manual_seed(2)
    encoder = Encoder()
    encoder.eval()

    x = torch.randn(1, 1, 3200, requires_grad=True)
    z = encoder(x)  # (1, 128, 10)

    # Latent frame j=4 corresponds to input block [1280, 1599]: must see 1599 and never 1600.
    j = 4
    grad = torch.autograd.grad(z[0, :, j].sum(), x)[0][0, 0]
    last_in_block = (j + 1) * 320 - 1
    first_future = (j + 1) * 320

    assert grad[last_in_block].abs().item() > 0.0
    assert torch.equal(grad[first_future:], torch.zeros_like(grad[first_future:]))


def test_receptive_field_matches_measured_gradient_span() -> None:
    expected_rf = encoder_receptive_field()
    assert expected_rf == 2662

    torch.manual_seed(3)
    encoder = Encoder()
    encoder.eval()

    # Use 12 frames (3840 samples > 2662) so frame j=11 has full unclipped past context.
    x = torch.randn(1, 1, 12 * 320, requires_grad=True)
    z = encoder(x)
    j = 11
    grad = torch.autograd.grad(z[0, :, j].sum(), x)[0][0, 0]

    nonzero_idx = torch.nonzero(grad.abs() > 0, as_tuple=False).squeeze(-1)
    measured_span = int(nonzero_idx[-1].item() - nonzero_idx[0].item() + 1)
    assert int(nonzero_idx[-1].item()) == (j + 1) * 320 - 1
    assert measured_span == expected_rf


def test_per_layer_streaming_matches_offline_forward() -> None:
    torch.manual_seed(4)

    # 1. Dilated stride-1 CausalConv
    conv_dilated = CausalConv(4, 6, kernel_size=3, dilation=9, stride=1)
    x = torch.randn(2, 4, 48)
    with torch.no_grad():
        ref = conv_dilated(x)
        state = conv_dilated.init_state(2)
        chunks = []
        for split in (5, 11, 1, 19, 12):
            c, x = x[..., :split], x[..., split:]
            y, state = conv_dilated.step(c, state)
            chunks.append(y)
        assert torch.allclose(ref, torch.cat(chunks, dim=-1), atol=1e-5)

    # 2. Strided downsampling CausalConv (P = K - s)
    conv_strided = CausalConv(4, 8, kernel_size=16, stride=8, dilation=1)
    assert conv_strided.causal_padding == 8
    x_s = torch.randn(2, 4, 64)
    with torch.no_grad():
        ref_s = conv_strided(x_s)
        state_s = conv_strided.init_state(2)
        chunks_s = []
        for start in range(0, 64, 8):
            y_s, state_s = conv_strided.step(x_s[..., start : start + 8], state_s)
            chunks_s.append(y_s)
        assert torch.allclose(ref_s, torch.cat(chunks_s, dim=-1), atol=1e-5)

    # 3. 1x1 stateless CausalConv (P == 0)
    conv_1x1 = CausalConv(4, 4, kernel_size=1, stride=1)
    assert not conv_1x1.has_state
    assert conv_1x1.causal_padding == 0

    # 4. CausalConvTranspose (k = 2s, prev_frame caching)
    conv_t = CausalConvTranspose(8, 4, kernel_size=16, stride=8)
    z_t = torch.randn(2, 8, 12)
    with torch.no_grad():
        ref_t = conv_t(z_t)
        state_t = conv_t.init_state(2)
        chunks_t = []
        for split in (1, 3, 2, 1, 5):
            c_t, z_t = z_t[..., :split], z_t[..., split:]
            y_t, state_t = conv_t.step(c_t, state_t)
            chunks_t.append(y_t)
        assert torch.allclose(ref_t, torch.cat(chunks_t, dim=-1), atol=1e-5)

    # 5. CausalResBlock
    res = CausalResBlock(6, 6, dilation=9)
    x_r = torch.randn(2, 6, 40)
    with torch.no_grad():
        ref_r = res(x_r)
        state_r = res.init_state(2)
        chunks_r = []
        for split in (7, 13, 4, 16):
            c_r, x_r = x_r[..., :split], x_r[..., split:]
            y_r, state_r = res.step(c_r, state_r)
            chunks_r.append(y_r)
        assert torch.allclose(ref_r, torch.cat(chunks_r, dim=-1), atol=1e-5)


def test_encoder_decoder_and_codec_streaming_step_equivalence() -> None:
    torch.manual_seed(5)
    codec = Codec()
    codec.eval()

    x = torch.randn(1, 1, 6 * 320)
    with torch.no_grad():
        y_offline, _, _, _ = codec(x)

        enc_states = codec.init_encoder_states(1)
        dec_states = codec.init_decoder_states(1)
        out_chunks = []
        for start in range(0, x.size(-1), 320):
            chunk = x[..., start : start + 320]
            z, enc_states = codec.encode_step(chunk, enc_states)
            z_q, _, _, _ = codec.rvq(z.transpose(1, 2))
            y_chunk, dec_states = codec.decode_step(z_q.transpose(1, 2), dec_states)
            out_chunks.append(y_chunk)

        y_stream = torch.cat(out_chunks, dim=-1)
        assert (y_offline - y_stream).abs().max().item() < 1e-5


def test_causal_conv_and_codec_validation_errors() -> None:
    with pytest.raises(ValueError, match="Effective kernel span"):
        CausalConv(4, 4, kernel_size=2, stride=4)

    codec = Codec(strides=(2, 4))
    with pytest.raises(ValueError, match="positive multiple"):
        codec(torch.randn(1, 1, 10))

    enc = Encoder(conv_strides=(2, 4), dilations=(1,))
    dec = Decoder(strides=(4, 2), dilations=(1,))
    with pytest.raises(ValueError, match="state tensors"):
        enc.step(torch.randn(1, 1, 8), [])
    with pytest.raises(ValueError, match="state tensors"):
        dec.step(torch.randn(1, 128, 1), [])
