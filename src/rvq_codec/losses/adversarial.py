import torch
import torch.nn.functional as F


def hinge_loss_discriminator(disc_fake: torch.Tensor, disc_real: torch.Tensor) -> torch.Tensor:
    loss_fake = torch.mean(F.relu(1.0 + disc_fake))
    loss_real = torch.mean(F.relu(1.0 - disc_real))
    return loss_fake + loss_real


def hinge_loss_generator(disc_fake: torch.Tensor) -> torch.Tensor:
    return torch.mean(F.relu(1.0 - disc_fake))


def feature_mapping_loss(
    fmap_real: list[torch.Tensor],
    fmap_fake: list[torch.Tensor],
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
