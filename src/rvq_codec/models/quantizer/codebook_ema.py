import torch
import torch.nn as nn
import torch.nn.functional as F


class CodebookEMA(nn.Module):
    """Exponential moving average codebook updater with data init and dead-code revival."""

    cluster_size: torch.Tensor
    embed_sum: torch.Tensor
    unused_steps: torch.Tensor
    initialized: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embeddings_dim: int,
        decay: float = 0.99,
        eps: float = 1e-5,
        dead_code_patience: int = 100,
    ) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must lie in [0, 1), got {decay}")
        if dead_code_patience < 0:
            raise ValueError(f"dead_code_patience must be >= 0, got {dead_code_patience}")

        super().__init__()
        self.num_embeddings = num_embeddings
        self.embeddings_dim = embeddings_dim
        self.decay = decay
        self.eps = eps
        self.dead_code_patience = dead_code_patience

        self.register_buffer("cluster_size", torch.ones(num_embeddings))
        self.register_buffer("embed_sum", torch.zeros(num_embeddings, embeddings_dim))
        self.register_buffer("unused_steps", torch.zeros(num_embeddings, dtype=torch.long))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def _sample_inputs(z_flat: torch.Tensor, count: int) -> torch.Tensor:
        n_samples = z_flat.size(0)
        if n_samples >= count:
            idx = torch.randperm(n_samples, device=z_flat.device)[:count]
            return z_flat[idx].detach()
        idx = torch.randint(0, n_samples, (count,), device=z_flat.device)
        return z_flat[idx].detach()

    @torch.no_grad()
    def init_from_data(self, z_flat: torch.Tensor, codebook: torch.Tensor) -> None:
        if bool(self.initialized.item()) or z_flat.size(0) == 0 or not torch.isfinite(z_flat).all():
            return
        samples = self._sample_inputs(z_flat, self.num_embeddings).to(codebook.dtype)
        codebook.copy_(samples)
        self.cluster_size.fill_(1.0)
        self.embed_sum.copy_(samples)
        self.unused_steps.zero_()
        self.initialized.fill_(True)

    @torch.no_grad()
    def update(
        self,
        z_flat: torch.Tensor,
        indices: torch.Tensor,
        codebook: torch.Tensor,
        apply_ema: bool,
    ) -> None:
        """Update EMA statistics (if apply_ema) and revive codes unused past patience."""
        if not torch.isfinite(z_flat).all():
            return
        one_hot = F.one_hot(indices, num_classes=self.num_embeddings).to(z_flat.dtype)
        batch_counts = one_hot.sum(dim=0)

        used = batch_counts > 0

        if apply_ema:
            batch_embed_sum = one_hot.t() @ z_flat.detach()
            self.cluster_size.mul_(self.decay).add_(batch_counts, alpha=1.0 - self.decay)
            self.embed_sum.mul_(self.decay).add_(batch_embed_sum, alpha=1.0 - self.decay)

            total = self.cluster_size.sum()
            smoothed = (
                (self.cluster_size + self.eps)
                / (total + self.num_embeddings * self.eps)
                * total
            )
            codebook[used] = self.embed_sum[used] / smoothed[used].unsqueeze(1)

        if self.dead_code_patience == 0 or z_flat.size(0) == 0:
            return

        self.unused_steps[used] = 0
        self.unused_steps[~used] += 1

        dead = self.unused_steps >= self.dead_code_patience
        if dead.any():
            n_dead = int(dead.sum().item())
            replacements = self._sample_inputs(z_flat, n_dead).to(codebook.dtype)
            codebook[dead] = replacements
            if apply_ema:
                self.cluster_size[dead] = 1.0
                self.embed_sum[dead] = replacements
            self.unused_steps[dead] = 0
