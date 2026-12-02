from collections.abc import Sequence

import torch
import torch.nn.functional as F


def hinge_loss_discriminator(disc_fake: torch.Tensor, disc_real: torch.Tensor) -> torch.Tensor:
    loss_fake = torch.mean(F.relu(1.0 + disc_fake))
    loss_real = torch.mean(F.relu(1.0 - disc_real))
    return loss_fake + loss_real


def hinge_loss_generator(disc_fake: torch.Tensor) -> torch.Tensor:
    return torch.mean(F.relu(1.0 - disc_fake))


def feature_mapping_loss(
    fmap_real: Sequence[torch.Tensor],
    fmap_fake: Sequence[torch.Tensor],
) -> torch.Tensor:
    if len(fmap_real) != len(fmap_fake) or not fmap_real:
        raise ValueError(
            "Expected non-empty matching feature map lists, "
            f"got {len(fmap_real)} and {len(fmap_fake)}"
        )

    loss = fmap_fake[0].new_zeros(())
    for fmap_r, fmap_f in zip(fmap_real, fmap_fake, strict=True):
        loss = loss + F.l1_loss(fmap_r.detach(), fmap_f)

    return loss / len(fmap_real)


def multi_disc_hinge_loss(
    real_logits: Sequence[torch.Tensor],
    fake_logits: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Average hinge discriminator loss across all sub-discriminators."""
    if len(real_logits) != len(fake_logits) or not real_logits:
        raise ValueError("Expected non-empty matching real/fake logit lists")
    total = fake_logits[0].new_zeros(())
    for r, f in zip(real_logits, fake_logits, strict=True):
        total = total + hinge_loss_discriminator(f, r)
    return total / len(real_logits)


def multi_gen_hinge_loss(fake_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    """Average hinge generator loss across all sub-discriminators."""
    if not fake_logits:
        raise ValueError("Expected non-empty fake logit list")
    total = fake_logits[0].new_zeros(())
    for f in fake_logits:
        total = total + hinge_loss_generator(f)
    return total / len(fake_logits)


def multi_feature_matching_loss(
    real_fmaps: Sequence[Sequence[torch.Tensor]],
    fake_fmaps: Sequence[Sequence[torch.Tensor]],
) -> torch.Tensor:
    """Average L1 feature-matching loss across all sub-discriminators."""
    if len(real_fmaps) != len(fake_fmaps) or not real_fmaps:
        raise ValueError("Expected non-empty matching real/fake feature-map lists")
    total = fake_fmaps[0][0].new_zeros(())
    for r_list, f_list in zip(real_fmaps, fake_fmaps, strict=True):
        total = total + feature_mapping_loss(r_list, f_list)
    return total / len(real_fmaps)
