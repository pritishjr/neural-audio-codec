import argparse

import torch
import torch.nn as nn

from rvq_codec.losses.adversarial import (
    feature_mapping_loss,
    hinge_loss_discriminator,
    hinge_loss_generator,
)
from rvq_codec.losses.reconstruction import MultiScaleSTFT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser("Training the RVQ codec.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning Rate.")
    parser.add_argument("--batch_size", type=int, default=10, help="Batch size.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay.")
    return parser.parse_args(argv)


# shortcut: single-step prototype trainer; replaced by src/rvq_codec/training/trainer.py in P4
class RVQTRAINER:
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        msstft_loss: nn.Module | None = None,
        num_rvq_stages: int = 8,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.msstft_loss: nn.Module = (
            msstft_loss if msstft_loss is not None else MultiScaleSTFT()
        )
        self.rvq_stages = num_rvq_stages
        self.lr = lr

        self.opt_gen = torch.optim.AdamW(
            self.generator.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.8, 0.99),
        )
        self.opt_dis = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.8, 0.99),
        )

    def spectral_loss(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        loss: torch.Tensor = self.msstft_loss(x, x_hat)
        return loss

    def training_step(
        self,
        x_real: torch.Tensor,
        num_active_stages: int | None = None,
    ) -> dict[str, float]:
        x_fake, _, rvq_loss = self.generator(x_real, num_active_stages=num_active_stages)

        # Discriminator step
        self.opt_dis.zero_grad()
        disc_real, _ = self.discriminator(x_real)
        disc_fake, _ = self.discriminator(x_fake.detach())
        loss_d = hinge_loss_discriminator(disc_fake, disc_real)
        loss_d.backward()
        self.opt_dis.step()

        # Generator step
        self.opt_gen.zero_grad()
        with torch.no_grad():
            _, fmap_real = self.discriminator(x_real)
        disc_fake_g, fmap_fake = self.discriminator(x_fake)
        loss_g_adv = hinge_loss_generator(disc_fake_g)
        loss_fm = feature_mapping_loss(fmap_real, fmap_fake)
        loss_spec = self.spectral_loss(x_real, x_fake)
        loss_g = loss_spec + loss_g_adv + loss_fm + rvq_loss
        loss_g.backward()
        self.opt_gen.step()

        return {
            "loss_d": loss_d.item(),
            "loss_g": loss_g.item(),
            "loss_spec": loss_spec.item(),
            "loss_rvq": rvq_loss.item(),
        }
