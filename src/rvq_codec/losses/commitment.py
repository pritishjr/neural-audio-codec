import torch
import torch.nn as nn


class CommitmentLoss(nn.Module):
    """Weighted wrapper around the scalar RVQ auxiliary loss."""

    def __init__(self, weight: float = 1.0) -> None:
        if weight < 0.0:
            raise ValueError(f"CommitmentLoss weight must be >= 0, got {weight}")
        super().__init__()
        self.weight = weight

    def forward(self, rvq_aux_loss: torch.Tensor) -> torch.Tensor:
        if rvq_aux_loss.ndim != 0:
            raise ValueError(
                f"Expected scalar rvq_aux_loss tensor, got shape {tuple(rvq_aux_loss.shape)}"
            )
        return self.weight * rvq_aux_loss
