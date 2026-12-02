from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from rvq_codec.models.quantizer.codebook_ema import CodebookEMA

UpdateMode = Literal["ema", "gradient"]


class VQLayer(nn.Module):
    """Single-stage vector quantizer with EMA (default) or gradient codebook updates."""

    def __init__(
        self,
        num_embeddings: int = 1024,
        embeddings_dim: int = 128,
        commitment_cost: float = 0.25,
        update_mode: UpdateMode = "ema",
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        data_init: bool = True,
        dead_code_patience: int = 100,
    ) -> None:
        if num_embeddings < 1:
            raise ValueError(f"num_embeddings must be >= 1, got {num_embeddings}")
        if embeddings_dim < 1:
            raise ValueError(f"embeddings_dim must be >= 1, got {embeddings_dim}")
        if update_mode not in ("ema", "gradient"):
            raise ValueError(f"update_mode must be 'ema' or 'gradient', got {update_mode!r}")

        super().__init__()
        self.num_embeddings = num_embeddings
        self.embeddings_dim = embeddings_dim
        self.commitment_cost = commitment_cost
        self.update_mode: UpdateMode = update_mode
        self.data_init = data_init

        init_weights = torch.empty(num_embeddings, embeddings_dim).uniform_(
            -1.0 / num_embeddings, 1.0 / num_embeddings
        )
        # Keep codebook as nn.Parameter for uniform state_dict/export; disable grad in EMA mode.
        self.codebook = nn.Parameter(init_weights, requires_grad=(update_mode == "gradient"))
        self.ema = CodebookEMA(
            num_embeddings=num_embeddings,
            embeddings_dim=embeddings_dim,
            decay=ema_decay,
            eps=ema_eps,
            dead_code_patience=dead_code_patience,
        )
        self.ema.embed_sum.copy_(init_weights)

    def forward(
        self,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Quantize z of shape (B, T, D) -> (z_q, codes, aux_loss, utilization)."""
        # Keep codebook distances, EMA updates, and MSE losses in fp32 even under bf16 autocast.
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_fp32 = z.float()
            batch_size, time_steps, dim = z_fp32.shape
            z_flat = z_fp32.reshape(-1, dim)

            if self.training and self.data_init and not bool(self.ema.initialized.item()):
                self.ema.init_from_data(z_flat, self.codebook.data)

            with torch.no_grad():
                z_sq = torch.sum(z_flat**2, dim=1, keepdim=True)
                c_sq = torch.sum(self.codebook**2, dim=1).unsqueeze(0)
                distances = z_sq - 2.0 * torch.matmul(z_flat, self.codebook.t()) + c_sq
                k_star = torch.argmin(distances, dim=1)

                if self.training:
                    self.ema.update(
                        z_flat,
                        k_star,
                        self.codebook.data,
                        apply_ema=(self.update_mode == "ema"),
                    )

            # Gather after EMA/revival so returned z_q matches codebook[codes] bit-identically.
            z_q_raw = self.codebook[k_star].view(batch_size, time_steps, dim)

            commitment_loss = F.mse_loss(z_fp32, z_q_raw.detach())
            if self.update_mode == "gradient":
                codebook_loss = F.mse_loss(z_q_raw, z_fp32.detach())
                aux_loss = codebook_loss + self.commitment_cost * commitment_loss
            else:
                aux_loss = self.commitment_cost * commitment_loss

            # z - z.detach() is exact 0.0 in forward (preserves torch.equal) and 1x STE in backward,
            # while z_q_raw.detach() blocks decoder reconstruction loss from flowing into codebook.
            z_q = z_q_raw.detach() + (z_fp32 - z_fp32.detach())
            codes = k_star.view(batch_size, time_steps)
            utilization = float(codes.unique().numel()) / self.num_embeddings
            return z_q, codes, aux_loss, utilization
