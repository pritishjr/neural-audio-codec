import torch
import torch.nn as nn

from rvq_codec.models.quantizer.vq_layer import UpdateMode, VQLayer


class ResidualVQ(nn.Module):
    """Multi-stage Residual Vector Quantizer supporting variable bitrate (1..N stages)."""

    def __init__(
        self,
        num_stages: int = 8,
        num_embeddings: int = 1024,
        embeddings_dim: int = 128,
        commitment_cost: float = 0.25,
        update_mode: UpdateMode = "ema",
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        data_init: bool = True,
        dead_code_patience: int = 100,
    ) -> None:
        if num_stages < 1:
            raise ValueError(f"num_stages must be >= 1, got {num_stages}")

        super().__init__()
        self.num_stages = num_stages
        self.num_embeddings = num_embeddings
        self.embeddings_dim = embeddings_dim
        self.quantizers = nn.ModuleList(
            [
                VQLayer(
                    num_embeddings=num_embeddings,
                    embeddings_dim=embeddings_dim,
                    commitment_cost=commitment_cost,
                    update_mode=update_mode,
                    ema_decay=ema_decay,
                    ema_eps=ema_eps,
                    data_init=data_init,
                    dead_code_patience=dead_code_patience,
                )
                for _ in range(num_stages)
            ]
        )

    def forward(
        self,
        z: torch.Tensor,
        num_active_stages: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, list[float]]]:
        """Quantize z (B, T', D) -> (z_q, codes (B, T', N_active), aux_loss, stats)."""
        if num_active_stages is None:
            active = self.num_stages
        elif num_active_stages < 1 or num_active_stages > self.num_stages:
            raise ValueError(
                f"num_active_stages must be in [1, {self.num_stages}], got {num_active_stages}"
            )
        else:
            active = num_active_stages

        z_fp32 = z.float()
        residual = z_fp32
        z_q_acc = torch.zeros_like(z_fp32)
        all_codes: list[torch.Tensor] = []
        total_aux_loss = z_fp32.new_zeros(())
        stage_utilization: list[float] = []
        stage_residual_norm: list[float] = []

        for i in range(active):
            z_q_stage, codes_i, aux_loss_i, util_i = self.quantizers[i](residual)

            # Detach stage output so every active stage's commitment loss flows into z with 1x STE.
            z_q_acc = z_q_acc + z_q_stage.detach()
            residual = residual - z_q_stage.detach()

            all_codes.append(codes_i)
            total_aux_loss = total_aux_loss + aux_loss_i
            stage_utilization.append(util_i)
            stage_residual_norm.append(float(residual.detach().norm(dim=-1).mean().item()))

        z_q = z_q_acc + (z_fp32 - z_fp32.detach())
        codes = torch.stack(all_codes, dim=-1)
        stats = {
            "stage_utilization": stage_utilization,
            "stage_residual_norm": stage_residual_norm,
        }
        return z_q, codes, total_aux_loss, stats
