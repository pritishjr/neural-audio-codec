import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embeddings_dim: int,
        commitment_cost_weight: float,
    ) -> None:
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embeddings_dim = embeddings_dim
        self.commitment_cost_weight = commitment_cost_weight

        # shortcut: gradient-descent codebook without EMA/dead-code reset; upgraded in P1
        self.codebook = nn.Parameter(
            torch.empty(num_embeddings, embeddings_dim).uniform_(
                -1.0 / num_embeddings, 1.0 / num_embeddings
            )
        )

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize z of shape (B, T, D) to nearest codebook entries."""
        B, T, D = z.shape
        z_flat = z.reshape(-1, D)

        z_sq = torch.sum(z_flat**2, dim=1, keepdim=True)
        c_sq = torch.sum(self.codebook**2, dim=1).unsqueeze(0)
        distances = z_sq - 2 * torch.matmul(z_flat, self.codebook.t()) + c_sq

        k_star = torch.argmin(distances, dim=1)
        z_q = self.codebook[k_star].view(B, T, D)

        # Compute losses before STE so codebook receives gradients.
        codebook_loss = F.mse_loss(z_q, z.detach())
        commitment_loss = F.mse_loss(z_q.detach(), z)
        aux_loss = codebook_loss + (self.commitment_cost_weight * commitment_loss)

        z_q = z + (z_q - z).detach()
        return z_q, k_star.view(B, T), aux_loss
