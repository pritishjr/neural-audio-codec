import torch
import torch.nn as nn

from rvq_codec.models.quantizer.vq_layer import VectorQuantizer


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        num_stages: int,
        num_embeddings: int,
        embeddings_dim: int,
        commitment_cost: float = 0.25,
    ) -> None:
        super().__init__()

        self.num_stages = num_stages
        self.quantizers = nn.ModuleList(
            [
                VectorQuantizer(
                    num_embeddings,
                    embeddings_dim,
                    commitment_cost_weight=commitment_cost,
                )
                for _ in range(num_stages)
            ]
        )

    def forward(
        self,
        z: torch.Tensor,
        n_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if n_active_stages is None:
            n_active_stages = self.num_stages
        elif n_active_stages < 1:
            raise ValueError(f"n_active_stages must be >= 1, got {n_active_stages}")
        else:
            n_active_stages = min(self.num_stages, n_active_stages)

        residual = z
        z_q_accumulated = torch.zeros_like(z)
        all_indices: list[torch.Tensor] = []
        total_aux_loss = z.new_zeros(())

        for i in range(n_active_stages):
            z_q_stage, ith_indices, ith_aux_loss = self.quantizers[i](residual)

            # Detach stage output so every stage's commitment loss flows into z and STE stays 1x.
            z_q_accumulated = z_q_accumulated + z_q_stage.detach()
            residual = residual - z_q_stage.detach()

            all_indices.append(ith_indices)
            total_aux_loss = total_aux_loss + ith_aux_loss

        z_q_accumulated = z + (z_q_accumulated - z).detach()
        stacked_indices = torch.stack(all_indices, dim=-1)
        return z_q_accumulated, stacked_indices, total_aux_loss
