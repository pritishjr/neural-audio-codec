import pytest
import torch

from rvq_codec.models.quantizer.residual_vq import ResidualVQ
from rvq_codec.models.quantizer.vq_layer import UpdateMode, VQLayer


@pytest.mark.parametrize("update_mode", ["ema", "gradient"])
@pytest.mark.parametrize("training", [True, False])
def test_vq_quantized_vectors_equal_indexed_codebook_rows(
    update_mode: UpdateMode,
    training: bool,
) -> None:
    torch.manual_seed(0)
    vq = VQLayer(num_embeddings=32, embeddings_dim=16, update_mode=update_mode)
    vq.train(training)
    z = torch.randn(3, 12, 16)

    z_q, codes, aux_loss, util = vq(z)
    assert codes.dtype == torch.int64
    assert codes.shape == (3, 12)
    assert int(codes.min().item()) >= 0
    assert int(codes.max().item()) < 32
    assert aux_loss.ndim == 0
    assert 0.0 < util <= 1.0
    assert torch.equal(z_q, vq.codebook[codes])


@pytest.mark.parametrize("num_active_stages", [1, 4, 8])
@pytest.mark.parametrize("update_mode", ["ema", "gradient"])
def test_rvq_exact_codebook_sum_and_ste_jacobian(
    num_active_stages: int,
    update_mode: UpdateMode,
) -> None:
    torch.manual_seed(1)
    rvq = ResidualVQ(
        num_stages=8,
        num_embeddings=32,
        embeddings_dim=16,
        update_mode=update_mode,
    )
    z = torch.randn(2, 10, 16, requires_grad=True)

    z_q, codes, aux_loss, stats = rvq(z, num_active_stages=num_active_stages)
    assert z_q.shape == z.shape
    assert codes.shape == (2, 10, num_active_stages)
    assert codes.dtype == torch.int64
    assert aux_loss.ndim == 0
    assert len(stats["stage_utilization"]) == num_active_stages
    assert len(stats["stage_residual_norm"]) == num_active_stages

    expected = torch.zeros_like(z)
    for i in range(num_active_stages):
        q = rvq.quantizers[i]
        assert isinstance(q, VQLayer)
        expected = expected + q.codebook[codes[..., i]]
    assert torch.equal(z_q, expected)

    # Exact 1x STE Jacobian across 1, 4, and 8 active stages.
    ste_grad = torch.autograd.grad(z_q.sum(), z, retain_graph=True)[0]
    assert torch.allclose(ste_grad, torch.ones_like(z))

    # Encoder input receives finite, non-zero gradients from reconstruction + commitment losses.
    (z_q.pow(2).mean() + aux_loss).backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum().item() > 0.0


def test_gradient_mode_codebook_receives_gradients_exclusively_from_codebook_loss() -> None:
    torch.manual_seed(2)
    rvq = ResidualVQ(
        num_stages=4,
        num_embeddings=16,
        embeddings_dim=8,
        update_mode="gradient",
        data_init=False,
    )
    z = torch.randn(2, 8, 8, requires_grad=True)

    # Decoder reconstruction loss alone must produce zero gradient on codebooks.
    z_q, _, aux_loss, _ = rvq(z, num_active_stages=3)
    decoder_loss = (z_q * 2.0 - 1.0).pow(2).mean()
    decoder_loss.backward(retain_graph=True)
    for q in rvq.quantizers:
        assert isinstance(q, VQLayer)
        assert q.codebook.grad is None

    # Codebook loss in aux_loss produces non-zero gradients only on active stages.
    aux_loss.backward()
    for i in range(3):
        q = rvq.quantizers[i]
        assert isinstance(q, VQLayer)
        assert q.codebook.grad is not None
        assert q.codebook.grad.abs().sum().item() > 0.0
    q_inactive = rvq.quantizers[3]
    assert isinstance(q_inactive, VQLayer)
    assert q_inactive.codebook.grad is None


def test_ema_mode_updates_codebook_without_gradients() -> None:
    torch.manual_seed(3)
    rvq = ResidualVQ(
        num_stages=4,
        num_embeddings=32,
        embeddings_dim=16,
        update_mode="ema",
        ema_decay=0.5,
    )

    # Step 1 triggers first-batch data init; step 2 applies EMA updates.
    z1 = torch.randn(4, 16, 16, requires_grad=True)
    z_q1, _, aux1, _ = rvq(z1)
    (z_q1.pow(2).mean() + aux1).backward()

    before = []
    for q in rvq.quantizers:
        assert isinstance(q, VQLayer)
        assert q.codebook.grad is None
        before.append(q.codebook.detach().clone())

    z2 = torch.randn(4, 16, 16, requires_grad=True) + 2.0
    z_q2, _, aux2, _ = rvq(z2)
    (z_q2.pow(2).mean() + aux2).backward()

    for idx, q in enumerate(rvq.quantizers):
        assert isinstance(q, VQLayer)
        assert q.codebook.grad is None
        assert not torch.equal(q.codebook.detach(), before[idx])

    # In eval mode, codebooks stay frozen.
    rvq.eval()
    frozen = [q.codebook.detach().clone() for q in rvq.quantizers if isinstance(q, VQLayer)]
    rvq(torch.randn(4, 16, 16) - 5.0)
    for idx, q in enumerate(rvq.quantizers):
        assert isinstance(q, VQLayer)
        assert torch.equal(q.codebook.detach(), frozen[idx])


def test_monotonic_residual_error_decrease_on_data_initialized_codebooks() -> None:
    torch.manual_seed(4)
    rvq = ResidualVQ(
        num_stages=8,
        num_embeddings=32,
        embeddings_dim=8,
        update_mode="ema",
        ema_decay=0.8,
        data_init=True,
    )
    z = torch.randn(8, 32, 8)
    # Data-init + a few EMA passes on the latent distribution.
    for _ in range(5):
        rvq(z)

    rvq.eval()
    errors: list[float] = []
    with torch.no_grad():
        for n in range(1, 9):
            z_q, _, _, stats = rvq(z, num_active_stages=n)
            errors.append(float((z - z_q).norm(dim=-1).mean().item()))
            if n == 8:
                norms = stats["stage_residual_norm"]
                assert all(norms[i] > norms[i + 1] for i in range(len(norms) - 1))

    assert all(errors[i] > errors[i + 1] for i in range(len(errors) - 1)), errors


@pytest.mark.parametrize("update_mode", ["ema", "gradient"])
def test_dead_code_revival_resets_unused_codes_to_active_inputs(update_mode: UpdateMode) -> None:
    torch.manual_seed(5)
    vq = VQLayer(
        num_embeddings=8,
        embeddings_dim=4,
        update_mode=update_mode,
        data_init=False,
        dead_code_patience=2,
    )
    with torch.no_grad():
        vq.codebook.zero_()
        # Make row 0 unreachable so it stays unused across batches.
        vq.codebook[0].fill_(1e4)

    z = torch.randn(4, 8, 4)
    vq(z)
    assert int(vq.ema.unused_steps[0].item()) == 1
    assert vq.codebook[0].norm().item() > 1e3

    # Second unused batch hits patience=2 and revives row 0 to an active encoder output.
    vq(z)
    assert int(vq.ema.unused_steps[0].item()) == 0
    z_flat = z.reshape(-1, 4)
    diffs = (z_flat - vq.codebook[0].detach().unsqueeze(0)).abs().max(dim=1).values
    assert diffs.min().item() == 0.0


def test_inactive_stages_contribute_exact_zero_and_invalid_stage_count_raises() -> None:
    torch.manual_seed(6)
    rvq = ResidualVQ(num_stages=8, num_embeddings=16, embeddings_dim=8, update_mode="ema")
    z = torch.randn(2, 10, 8)
    rvq.eval()

    z_q_before, codes_before, loss_before, _ = rvq(z, num_active_stages=3)
    with torch.no_grad():
        for i in range(3, 8):
            q = rvq.quantizers[i]
            assert isinstance(q, VQLayer)
            q.codebook.fill_(1e6)

    z_q_after, codes_after, loss_after, _ = rvq(z, num_active_stages=3)
    assert torch.equal(z_q_before, z_q_after)
    assert torch.equal(codes_before, codes_after)
    assert torch.equal(loss_before, loss_after)

    for invalid in (0, -1, 9):
        with pytest.raises(ValueError, match="num_active_stages"):
            rvq(z, num_active_stages=invalid)
