import unittest

import torch

from rvq_codec.losses.adversarial import (
    feature_mapping_loss,
    hinge_loss_discriminator,
    hinge_loss_generator,
)
from rvq_codec.losses.reconstruction import MultiScaleSTFT
from rvq_codec.models.codec import Codec
from rvq_codec.models.conv import CausalConv, CausalResBlock
from rvq_codec.models.discriminator import NonCausalDiscriminator
from rvq_codec.models.quantizer.residual_vq import ResidualVQ
from rvq_codec.models.quantizer.vq_layer import VQLayer
from scripts.train import RVQTRAINER, parse_args


class TestCodecFixes(unittest.TestCase):
    def test_causal_conv_preserves_length_and_causality(self) -> None:
        torch.manual_seed(0)
        conv = CausalConv(4, 4, kernel_size=3, dilation=9)
        x1 = torch.randn(2, 4, 64)
        x2 = x1.clone()
        x2[:, :, 32:] = torch.randn(2, 4, 32)

        y1 = conv(x1)
        y2 = conv(x2)
        self.assertEqual(y1.shape, x1.shape)
        self.assertTrue(torch.allclose(y1[:, :, :32], y2[:, :, :32], atol=1e-6))

    def test_causal_resblock_mismatched_channels(self) -> None:
        block = CausalResBlock(in_dim=8, out_dim=16, dilation=3)
        y = block(torch.randn(2, 8, 32))
        self.assertEqual(y.shape, (2, 16, 32))

    def test_vq_distance_noncontiguous_and_codebook_gradients(self) -> None:
        torch.manual_seed(0)
        vq = VQLayer(
            num_embeddings=16,
            embeddings_dim=8,
            commitment_cost=0.25,
            update_mode="gradient",
            data_init=False,
        )
        z = torch.randn(2, 8, 10, requires_grad=True)
        z_t = z.transpose(1, 2)
        self.assertFalse(z_t.is_contiguous())

        z_q, indices, aux_loss, _ = vq(z_t)
        self.assertEqual(z_q.shape, (2, 10, 8))
        self.assertEqual(indices.shape, (2, 10))
        self.assertGreater(indices.unique().numel(), 1)

        expected = torch.cdist(z_t.reshape(-1, 8), vq.codebook).argmin(dim=1).view(2, 10)
        self.assertTrue(torch.equal(indices, expected))

        (z_q.sum() + aux_loss).backward()
        self.assertIsNotNone(vq.codebook.grad)
        assert vq.codebook.grad is not None
        self.assertGreater(vq.codebook.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(z.grad)
        assert z.grad is not None
        self.assertGreater(z.grad.abs().sum().item(), 0.0)

    def test_rvq_gradients_and_validation(self) -> None:
        torch.manual_seed(0)
        rvq = ResidualVQ(
            num_stages=4,
            num_embeddings=16,
            embeddings_dim=8,
            update_mode="gradient",
            data_init=False,
        )
        z = torch.randn(2, 6, 8, requires_grad=True)
        z_q, indices, loss, stats = rvq(z, num_active_stages=3)
        self.assertEqual(z_q.shape, z.shape)
        self.assertEqual(indices.shape, (2, 6, 3))
        self.assertEqual(len(stats["stage_utilization"]), 3)

        grad_ste = torch.autograd.grad(z_q.sum(), z, retain_graph=True)[0]
        self.assertTrue(torch.allclose(grad_ste, torch.ones_like(z)))

        loss.backward()
        for i in range(3):
            q = rvq.quantizers[i]
            assert isinstance(q, VQLayer)
            assert q.codebook.grad is not None
            self.assertGreater(q.codebook.grad.abs().sum().item(), 0.0)
        q3 = rvq.quantizers[3]
        assert isinstance(q3, VQLayer)
        self.assertIsNone(q3.codebook.grad)

        with self.assertRaises(ValueError):
            rvq(z, num_active_stages=0)

    def test_codec_roundtrip_causality_and_vbr(self) -> None:
        torch.manual_seed(0)
        codec = Codec(
            channels=8,
            latent_dim=16,
            strides=(2, 4),
            dilations=(1, 3),
            num_stages=4,
            num_embeddings=16,
        )
        codec.eval()
        x1 = torch.randn(2, 1, 64)
        x2 = x1.clone()
        x2[:, :, 32:] = torch.randn(2, 1, 32)

        y1, idx1, loss1 = codec(x1, num_active_stages=2)
        y2, _, _ = codec(x2, num_active_stages=2)
        self.assertEqual(y1.shape, x1.shape)
        self.assertEqual(idx1.shape, (2, 8, 2))
        self.assertEqual(loss1.ndim, 0)
        self.assertTrue(torch.allclose(y1[:, :, :32], y2[:, :, :32], atol=1e-5))

    def test_hinge_and_feature_matching_losses(self) -> None:
        self.assertEqual(
            hinge_loss_discriminator(torch.tensor([-2.0, -1.0]), torch.tensor([1.0, 2.0])).item(),
            0.0,
        )
        self.assertGreater(
            hinge_loss_discriminator(torch.tensor([1.0]), torch.tensor([1.0])).item(),
            0.0,
        )
        fake_bad = torch.tensor([-1.0], requires_grad=True)
        loss_g = hinge_loss_generator(fake_bad)
        self.assertGreater(loss_g.item(), 0.0)
        loss_g.backward()
        assert fake_bad.grad is not None
        self.assertLess(fake_bad.grad.item(), 0.0)
        self.assertEqual(hinge_loss_generator(torch.tensor([1.5])).item(), 0.0)

        with self.assertRaises(ValueError):
            feature_mapping_loss([], [])
        with self.assertRaises(ValueError):
            feature_mapping_loss([torch.zeros(1)], [])

    def test_msstft_scalar_stereo_and_silence(self) -> None:
        msstft = MultiScaleSTFT(n_ffts=(64, 128), hop_lengths=(16, 32), win_length=(64, 128))
        x = torch.randn(2, 2, 256)
        x_hat = torch.randn(2, 2, 256, requires_grad=True)
        loss = msstft(x, x_hat)
        self.assertEqual(loss.ndim, 0)
        loss.backward()
        assert x_hat.grad is not None
        self.assertGreater(x_hat.grad.abs().sum().item(), 0.0)

        zeros = torch.zeros(1, 1, 256)
        self.assertTrue(torch.isfinite(msstft(zeros, zeros)).item())

    def test_trainer_args_and_step(self) -> None:
        args = parse_args([])
        self.assertAlmostEqual(args.lr, 3e-4)
        self.assertAlmostEqual(args.weight_decay, 1e-4)

        codec = Codec(
            channels=8,
            latent_dim=16,
            strides=(2, 4),
            dilations=(1, 3),
            num_stages=2,
            num_embeddings=16,
        )
        disc = NonCausalDiscriminator(in_channels=1, base_channels=8, num_layers=2, kernel_size=5)
        msstft = MultiScaleSTFT(n_ffts=(64, 128), hop_lengths=(16, 32), win_length=(64, 128))
        trainer = RVQTRAINER(
            generator=codec,
            discriminator=disc,
            msstft_loss=msstft,
            num_rvq_stages=2,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        metrics = trainer.training_step(torch.randn(2, 1, 256), num_active_stages=2)
        for key in ("loss_d", "loss_g", "loss_spec", "loss_rvq"):
            self.assertTrue(torch.isfinite(torch.tensor(metrics[key])).item())
