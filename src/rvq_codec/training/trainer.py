import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from rvq_codec.losses.commitment import CommitmentLoss
from rvq_codec.losses.reconstruction import ReconstructionLoss
from rvq_codec.models.codec import Codec
from rvq_codec.models.quantizer.vq_layer import UpdateMode
from rvq_codec.training.checkpoint import load_checkpoint, save_checkpoint
from rvq_codec.training.quantizer_dropout import sample_num_active_stages
from rvq_codec.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelConfig:
    input_channels: int = 1
    channels: int = 32
    latent_dim: int = 128
    strides: tuple[int, ...] = (2, 4, 5, 8)
    dilations: tuple[int, ...] = (1, 3, 9)
    num_stages: int = 8
    num_embeddings: int = 1024
    commitment_cost: float = 0.25
    update_mode: UpdateMode = "ema"
    ema_decay: float = 0.99
    dead_code_patience: int = 50


@dataclass(frozen=True)
class LossConfig:
    stft_weight: float = 1.0
    l1_weight: float = 1.0
    commitment_weight: float = 1.0
    n_ffts: tuple[int, ...] = (128, 256, 512, 1024, 2048)
    hop_lengths: tuple[int, ...] = (32, 64, 128, 256, 512)
    win_lengths: tuple[int, ...] = (128, 256, 512, 1024, 2048)


@dataclass(frozen=True)
class StageAConfig:
    seed: int = 42
    lr: float = 6e-4
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.8, 0.99)
    grad_clip_norm: float = 1.0
    batch_size: int = 128
    max_steps: int = 20000
    quantizer_dropout: bool = True
    log_every: int = 50
    val_every: int = 500
    checkpoint_every: int = 2500
    checkpoint_dir: str = "checkpoints/stage_a"
    log_file: str | None = "checkpoints/stage_a/metrics.jsonl"
    wandb_enabled: bool = False
    wandb_project: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)


def build_codec(cfg: ModelConfig) -> Codec:
    return Codec(
        input_channels=cfg.input_channels,
        channels=cfg.channels,
        latent_dim=cfg.latent_dim,
        strides=cfg.strides,
        dilations=cfg.dilations,
        num_stages=cfg.num_stages,
        num_embeddings=cfg.num_embeddings,
        commitment_cost=cfg.commitment_cost,
        update_mode=cfg.update_mode,
        ema_decay=cfg.ema_decay,
        dead_code_patience=cfg.dead_code_patience,
    )


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class StageATrainer:
    """Stage A reconstruction-only trainer with quantizer dropout, logging, and checkpointing."""

    def __init__(
        self,
        model: Codec,
        config: StageAConfig,
        *,
        device: str | torch.device | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self.device = resolve_device(device)
        self.config = config
        self.sample_rate = sample_rate
        self.model = model.to(self.device)
        self.recon_loss = ReconstructionLoss(
            n_ffts=config.loss.n_ffts,
            hop_lengths=config.loss.hop_lengths,
            win_lengths=config.loss.win_lengths,
            stft_weight=config.loss.stft_weight,
            l1_weight=config.loss.l1_weight,
        ).to(self.device)
        self.commit_loss = CommitmentLoss(weight=config.loss.commitment_weight).to(self.device)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=config.betas,
        )
        self.dropout_gen = torch.Generator()
        self.dropout_gen.manual_seed(config.seed)
        self.step = 0
        self.epoch = 0

        self._wandb_run: Any = None
        if config.wandb_enabled:
            import wandb

            self._wandb_run = wandb.init(
                project=config.wandb_project or "stream-vq",
                config=asdict(config),
            )

    def resume(self, path: str | Path) -> dict[str, Any]:
        """Restore model, optimizer, step, and epoch from a saved checkpoint."""
        ckpt = load_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            map_location=self.device,
        )
        self.step = int(ckpt["step"])
        self.epoch = int(ckpt["epoch"])
        return ckpt

    def _emit_metrics(self, split: str, metrics: dict[str, Any]) -> None:
        record = {"split": split, "step": self.step, "epoch": self.epoch, **metrics}
        if self.config.log_file is not None:
            log_path = Path(self.config.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        if self._wandb_run is not None:
            flat: dict[str, Any] = {}
            for key, val in metrics.items():
                if isinstance(val, list):
                    for idx, item in enumerate(val):
                        flat[f"{split}/{key}_stage_{idx + 1}"] = item
                else:
                    flat[f"{split}/{key}"] = val
            self._wandb_run.log(flat, step=self.step)

    def _log_val_audio(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        loss_mask: torch.Tensor | None,
        max_clips: int = 2,
    ) -> None:
        if self._wandb_run is None:
            return
        import wandb

        payload: dict[str, Any] = {}
        n_clips = min(max_clips, x.size(0))
        for i in range(n_clips):
            orig = x[i, 0, loss_mask[i]] if loss_mask is not None else x[i, 0]
            recon = x_hat[i, 0, loss_mask[i]] if loss_mask is not None else x_hat[i, 0]
            payload[f"val/audio_{i + 1}_orig"] = wandb.Audio(
                orig.detach().cpu().numpy(), sample_rate=self.sample_rate
            )
            payload[f"val/audio_{i + 1}_recon"] = wandb.Audio(
                recon.detach().cpu().clamp(-1.0, 1.0).numpy(), sample_rate=self.sample_rate
            )
        self._wandb_run.log(payload, step=self.step)

    def train_step(
        self,
        waveform: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        *,
        num_active_stages: int | None = None,
    ) -> dict[str, Any]:
        self.model.train()
        x = waveform.to(self.device)
        mask = loss_mask.to(self.device) if loss_mask is not None else None

        active = (
            num_active_stages
            if num_active_stages is not None
            else sample_num_active_stages(
                self.model.rvq.num_stages,
                enabled=self.config.quantizer_dropout,
                generator=self.dropout_gen,
            )
        )

        self.optimizer.zero_grad(set_to_none=True)
        x_hat, _, rvq_aux, rvq_stats = self.model(x, num_active_stages=active)
        loss_recon, loss_stft, loss_l1 = self.recon_loss(x, x_hat, loss_mask=mask)
        loss_commit = self.commit_loss(rvq_aux)
        loss_total = loss_recon + loss_commit

        loss_total.backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.config.grad_clip_norm,
            )
        self.optimizer.step()
        self.step += 1

        metrics: dict[str, Any] = {
            "loss_total": float(loss_total.item()),
            "loss_recon": float(loss_recon.item()),
            "loss_stft": float(loss_stft.item()),
            "loss_l1": float(loss_l1.item()),
            "loss_commit": float(loss_commit.item()),
            "num_active_stages": active,
            "stage_utilization": rvq_stats["stage_utilization"],
            "stage_residual_norm": rvq_stats["stage_residual_norm"],
        }
        return metrics

    @torch.no_grad()
    def validate(
        self,
        dataloader: Iterable[dict[str, torch.Tensor]],
        *,
        num_active_stages: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate reconstruction losses, rolling per-stage utilization, and residual norms."""
        self.model.eval()
        active = (
            self.model.rvq.num_stages if num_active_stages is None else num_active_stages
        )
        if active < 1 or active > self.model.rvq.num_stages:
            raise ValueError(
                f"num_active_stages must be in [1, {self.model.rvq.num_stages}], got {active}"
            )
        num_embeddings = self.model.rvq.num_embeddings

        used_codes: list[set[int]] = [set() for _ in range(active)]
        residual_sums = [0.0 for _ in range(active)]
        sums = {
            "loss_total": 0.0,
            "loss_recon": 0.0,
            "loss_stft": 0.0,
            "loss_l1": 0.0,
            "loss_commit": 0.0,
        }
        batches = 0

        for batch in dataloader:
            x = batch["waveform"].to(self.device)
            mask = batch.get("loss_mask")
            if mask is not None:
                mask = mask.to(self.device)

            x_hat, codes, rvq_aux, rvq_stats = self.model(x, num_active_stages=active)
            if batches == 0 and self._wandb_run is not None:
                self._log_val_audio(x, x_hat, mask)
            loss_recon, loss_stft, loss_l1 = self.recon_loss(x, x_hat, loss_mask=mask)
            loss_commit = self.commit_loss(rvq_aux)
            loss_total = loss_recon + loss_commit

            sums["loss_total"] += float(loss_total.item())
            sums["loss_recon"] += float(loss_recon.item())
            sums["loss_stft"] += float(loss_stft.item())
            sums["loss_l1"] += float(loss_l1.item())
            sums["loss_commit"] += float(loss_commit.item())

            for stage_idx in range(active):
                stage_codes = codes[..., stage_idx].unique().tolist()
                used_codes[stage_idx].update(int(c) for c in stage_codes)
                residual_sums[stage_idx] += rvq_stats["stage_residual_norm"][stage_idx]
            batches += 1

        if batches == 0:
            raise ValueError("Validation dataloader yielded zero batches")

        metrics: dict[str, Any] = {k: v / batches for k, v in sums.items()}
        metrics["stage_utilization"] = [len(s) / num_embeddings for s in used_codes]
        metrics["stage_residual_norm"] = [s / batches for s in residual_sums]
        return metrics

    def fit(
        self,
        train_loader: Iterable[dict[str, torch.Tensor]],
        val_loader: Iterable[dict[str, torch.Tensor]] | None = None,
    ) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        ckpt_dir = Path(self.config.checkpoint_dir)

        try:
            while self.step < self.config.max_steps:
                self.epoch += 1
                dataset = getattr(train_loader, "dataset", None)
                if dataset is not None and hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(self.epoch)

                progressed = False
                for batch in train_loader:
                    progressed = True
                    metrics = self.train_step(batch["waveform"], batch.get("loss_mask"))
                    history.append(metrics)

                    if self.config.log_every > 0 and self.step % self.config.log_every == 0:
                        self._emit_metrics("train", metrics)
                        logger.info(
                            "step=%d loss_total=%.4f loss_recon=%.4f stages=%d",
                            self.step,
                            metrics["loss_total"],
                            metrics["loss_recon"],
                            metrics["num_active_stages"],
                        )

                    if (
                        val_loader is not None
                        and self.config.val_every > 0
                        and self.step % self.config.val_every == 0
                    ):
                        val_metrics = self.validate(val_loader)
                        self._emit_metrics("val", val_metrics)

                    if (
                        self.config.checkpoint_every > 0
                        and self.step % self.config.checkpoint_every == 0
                    ):
                        save_checkpoint(
                            ckpt_dir / f"step_{self.step:07d}.pt",
                            model=self.model,
                            optimizer=self.optimizer,
                            step=self.step,
                            epoch=self.epoch,
                            config=self.config,
                            metrics=metrics,
                        )

                    if self.step >= self.config.max_steps:
                        break

                if not progressed:
                    raise ValueError("Training dataloader yielded zero batches")

            if history:
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    step=self.step,
                    epoch=self.epoch,
                    config=self.config,
                    metrics=history[-1],
                )
        finally:
            if self._wandb_run is not None:
                self._wandb_run.finish()
        return history
