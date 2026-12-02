import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from rvq_codec.losses.adversarial import (
    multi_disc_hinge_loss,
    multi_feature_matching_loss,
    multi_gen_hinge_loss,
)
from rvq_codec.losses.commitment import CommitmentLoss
from rvq_codec.losses.reconstruction import ReconstructionLoss, _apply_loss_mask
from rvq_codec.models.codec import Codec
from rvq_codec.models.discriminator import CodecDiscriminator
from rvq_codec.training.checkpoint import load_checkpoint, save_checkpoint
from rvq_codec.training.common import (
    AmpDtype,
    EarlyStoppingTracker,
    configure_cuda_speed,
    emit_metrics,
    log_val_audio,
    make_warmup_cosine_scheduler,
    resolve_amp_dtype,
)
from rvq_codec.training.quantizer_dropout import sample_num_active_stages
from rvq_codec.training.trainer import ModelConfig, resolve_device
from rvq_codec.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DiscriminatorConfig:
    msd_scales: int = 3
    msd_base_channels: int = 16
    stft_n_ffts: tuple[int, ...] = (128, 256, 512, 1024)
    stft_hop_lengths: tuple[int, ...] = (32, 64, 128, 256)
    stft_win_lengths: tuple[int, ...] = (128, 256, 512, 1024)
    stft_channels: int = 32


@dataclass(frozen=True)
class StageBLossConfig:
    stft_weight: float = 1.0
    l1_weight: float = 1.0
    commitment_weight: float = 1.0
    adv_weight: float = 1.0
    fm_weight: float = 2.0
    n_ffts: tuple[int, ...] = (128, 256, 512, 1024, 2048)
    hop_lengths: tuple[int, ...] = (32, 64, 128, 256, 512)
    win_lengths: tuple[int, ...] = (128, 256, 512, 1024, 2048)


@dataclass(frozen=True)
class StageBConfig:
    seed: int = 42
    init_from_stage_a: str | None = "checkpoints/stage_a/latest.pt"
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    min_lr: float | None = 2e-5
    warmup_steps: int = 0
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.5, 0.9)
    grad_clip_norm_g: float = 1.0
    grad_clip_norm_d: float = 1.0
    batch_size: int = 64
    max_steps: int = 20000
    quantizer_dropout: bool = True
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    amp_dtype: AmpDtype = "fp32"
    max_non_finite_steps: int = 10
    log_every: int = 50
    val_every: int = 500
    checkpoint_every: int = 2500
    checkpoint_dir: str = "checkpoints/stage_b"
    log_file: str | None = "checkpoints/stage_b/metrics.jsonl"
    wandb_enabled: bool = True
    wandb_project: str | None = "stream-vq"
    model: ModelConfig = field(default_factory=ModelConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    loss: StageBLossConfig = field(default_factory=StageBLossConfig)


def build_discriminator(cfg: DiscriminatorConfig) -> CodecDiscriminator:
    return CodecDiscriminator(
        msd_scales=cfg.msd_scales,
        msd_base_channels=cfg.msd_base_channels,
        stft_n_ffts=cfg.stft_n_ffts,
        stft_hop_lengths=cfg.stft_hop_lengths,
        stft_win_lengths=cfg.stft_win_lengths,
        stft_channels=cfg.stft_channels,
    )


def _extract_scored_span(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    loss_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_s, x_hat_s, elem_mask = _apply_loss_mask(x, x_hat, loss_mask)
    if elem_mask is not None:
        mask_f = elem_mask.to(x_s.dtype)
        return x_s * mask_f, x_hat_s * mask_f
    return x_s, x_hat_s


class StageBTrainer:
    """Stage B adversarial trainer with LR schedule, early stopping, bf16 AMP, and NaN guard."""

    def __init__(
        self,
        model: Codec,
        discriminator: CodecDiscriminator,
        config: StageBConfig,
        *,
        device: str | torch.device | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self.device = resolve_device(device)
        configure_cuda_speed(self.device)
        self.amp_dtype = resolve_amp_dtype(config.amp_dtype, self.device)
        self.config = config
        self.sample_rate = sample_rate
        self.model = model.to(self.device)
        self.discriminator = discriminator.to(self.device)

        self.recon_loss = ReconstructionLoss(
            n_ffts=config.loss.n_ffts,
            hop_lengths=config.loss.hop_lengths,
            win_lengths=config.loss.win_lengths,
            stft_weight=config.loss.stft_weight,
            l1_weight=config.loss.l1_weight,
        ).to(self.device)
        self.commit_loss = CommitmentLoss(weight=config.loss.commitment_weight).to(self.device)

        self._g_params = [p for p in self.model.parameters() if p.requires_grad]
        self._d_params = [p for p in self.discriminator.parameters() if p.requires_grad]
        self.opt_g = torch.optim.AdamW(
            self._g_params,
            lr=config.lr_g,
            weight_decay=config.weight_decay,
            betas=config.betas,
        )
        self.opt_d = torch.optim.AdamW(
            self._d_params,
            lr=config.lr_d,
            weight_decay=config.weight_decay,
            betas=config.betas,
        )
        self.sched_g = make_warmup_cosine_scheduler(
            self.opt_g, config.lr_g, config.min_lr, config.warmup_steps, config.max_steps
        )
        self.sched_d = make_warmup_cosine_scheduler(
            self.opt_d, config.lr_d, config.min_lr, config.warmup_steps, config.max_steps
        )
        self.early_stopping = EarlyStoppingTracker(
            patience=config.early_stopping_patience,
            min_delta=config.early_stopping_min_delta,
        )

        self.dropout_gen = torch.Generator()
        self.dropout_gen.manual_seed(config.seed)
        self.step = 0
        self.epoch = 0
        self._non_finite_streak = 0
        self.stopped_early = False

        self._wandb_run: Any = None
        if config.wandb_enabled:
            import wandb

            self._wandb_run = wandb.init(
                project=config.wandb_project or "stream-vq",
                config=asdict(config),
            )

    @property
    def best_val_loss(self) -> float:
        return self.early_stopping.best_loss

    def init_generator_from_stage_a(self, path: str | Path) -> None:
        """Load pretrained Stage A generator weights without restoring Stage A optimizer state."""
        load_checkpoint(path, model=self.model, map_location=self.device)
        logger.info("Initialized Stage B generator weights from %s", path)

    def resume(self, path: str | Path) -> dict[str, Any]:
        """Restore generator, discriminator, optimizers, schedulers, early stopping, and RNG."""
        ckpt = load_checkpoint(
            path, model=self.model, optimizer=self.opt_g, map_location=self.device
        )
        self.step = int(ckpt["step"])
        self.epoch = int(ckpt["epoch"])
        extra = ckpt.get("extra")
        if isinstance(extra, dict):
            self.early_stopping.load_state_dict(extra)
            if "disc_state_dict" in extra:
                self.discriminator.load_state_dict(extra["disc_state_dict"])
            if "opt_d_state_dict" in extra:
                self.opt_d.load_state_dict(extra["opt_d_state_dict"])
            if "sched_g_state_dict" in extra:
                self.sched_g.load_state_dict(extra["sched_g_state_dict"])
            if "sched_d_state_dict" in extra:
                self.sched_d.load_state_dict(extra["sched_d_state_dict"])
            if "dropout_rng_state" in extra:
                self.dropout_gen.set_state(extra["dropout_rng_state"].cpu())
        return ckpt

    def _checkpoint_extra(self) -> dict[str, Any]:
        return {
            **self.early_stopping.state_dict(),
            "disc_state_dict": self.discriminator.state_dict(),
            "opt_d_state_dict": self.opt_d.state_dict(),
            "sched_g_state_dict": self.sched_g.state_dict(),
            "sched_d_state_dict": self.sched_d.state_dict(),
            "dropout_rng_state": self.dropout_gen.get_state(),
        }

    def _record_non_finite(self, label: str) -> None:
        self._non_finite_streak += 1
        logger.warning(
            "step=%d non-finite %s (streak %d/%d); skipping step",
            self.step,
            label,
            self._non_finite_streak,
            self.config.max_non_finite_steps,
        )
        if (
            self.config.max_non_finite_steps > 0
            and self._non_finite_streak >= self.config.max_non_finite_steps
        ):
            raise RuntimeError(
                f"Aborting Stage B after {self._non_finite_streak} consecutive non-finite steps"
            )

    def train_step(
        self,
        waveform: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        *,
        num_active_stages: int | None = None,
    ) -> dict[str, Any]:
        self.model.train()
        self.discriminator.train()
        non_blocking = self.device.type == "cuda"
        x = waveform.to(self.device, non_blocking=non_blocking)
        mask = (
            loss_mask.to(self.device, non_blocking=non_blocking) if loss_mask is not None else None
        )

        active = (
            num_active_stages
            if num_active_stages is not None
            else sample_num_active_stages(
                self.model.rvq.num_stages,
                enabled=self.config.quantizer_dropout,
                generator=self.dropout_gen,
            )
        )

        # Forward generator once under AMP; mask out leading context before discriminators (D9).
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_dtype is not None,
        ):
            x_hat, _, rvq_aux, rvq_stats = self.model(x, num_active_stages=active)
        x_scored, x_hat_scored = _extract_scored_span(x, x_hat, mask)

        # 1. Discriminator update
        for p in self._d_params:
            p.requires_grad_(True)
        self.opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_dtype is not None,
        ):
            real_logits_d, _ = self.discriminator(x_scored)
            fake_logits_d, _ = self.discriminator(x_hat_scored.detach())
        loss_d = multi_disc_hinge_loss(
            [t.float() for t in real_logits_d],
            [t.float() for t in fake_logits_d],
        )

        step_lr_d = float(self.opt_d.param_groups[0]["lr"])
        grad_norm_d = float("nan")
        d_ok = False
        if not torch.isfinite(loss_d):
            self._record_non_finite("loss_d")
        else:
            loss_d.backward()
            max_d = (
                self.config.grad_clip_norm_d if self.config.grad_clip_norm_d > 0.0 else float("inf")
            )
            gn_d = torch.nn.utils.clip_grad_norm_(self._d_params, max_d)
            grad_norm_d = float(gn_d.item())
            if torch.isfinite(gn_d):
                self.opt_d.step()
                self.sched_d.step()
                d_ok = True
            else:
                self.opt_d.zero_grad(set_to_none=True)
                self._record_non_finite("grad_norm_d")

        # 2. Generator update (freeze D params to avoid accumulating stale D gradients)
        for p in self._d_params:
            p.requires_grad_(False)
        self.opt_g.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_dtype is not None,
        ):
            with torch.no_grad():
                _, real_fmaps = self.discriminator(x_scored)
            fake_logits_g, fake_fmaps = self.discriminator(x_hat_scored)

        loss_recon, loss_stft, loss_l1 = self.recon_loss(x.float(), x_hat.float(), loss_mask=mask)
        loss_commit = self.commit_loss(rvq_aux.float())
        loss_adv = multi_gen_hinge_loss([t.float() for t in fake_logits_g])
        loss_fm = multi_feature_matching_loss(
            [[f.float() for f in fl] for fl in real_fmaps],
            [[f.float() for f in fl] for fl in fake_fmaps],
        )
        loss_g = (
            loss_recon
            + loss_commit
            + self.config.loss.adv_weight * loss_adv
            + self.config.loss.fm_weight * loss_fm
        )

        step_lr_g = float(self.opt_g.param_groups[0]["lr"])
        grad_norm_g = float("nan")
        if not torch.isfinite(loss_g):
            self._record_non_finite("loss_g")
        else:
            loss_g.backward()
            max_g = (
                self.config.grad_clip_norm_g if self.config.grad_clip_norm_g > 0.0 else float("inf")
            )
            gn_g = torch.nn.utils.clip_grad_norm_(self._g_params, max_g)
            grad_norm_g = float(gn_g.item())
            if torch.isfinite(gn_g):
                self.opt_g.step()
                self.sched_g.step()
                if d_ok:
                    self._non_finite_streak = 0
            else:
                self.opt_g.zero_grad(set_to_none=True)
                self._record_non_finite("grad_norm_g")

        self.step += 1
        return {
            "loss_g": float(loss_g.item()),
            "loss_d": float(loss_d.item()),
            "loss_recon": float(loss_recon.item()),
            "loss_stft": float(loss_stft.item()),
            "loss_l1": float(loss_l1.item()),
            "loss_commit": float(loss_commit.item()),
            "loss_adv": float(loss_adv.item()),
            "loss_fm": float(loss_fm.item()),
            "lr_g": step_lr_g,
            "lr_d": step_lr_d,
            "grad_norm_g": grad_norm_g,
            "grad_norm_d": grad_norm_d,
            "num_active_stages": active,
            "stage_utilization": rvq_stats["stage_utilization"],
            "stage_residual_norm": rvq_stats["stage_residual_norm"],
        }

    @torch.no_grad()
    def validate(
        self,
        dataloader: Iterable[dict[str, torch.Tensor]],
        *,
        num_active_stages: int | None = None,
    ) -> dict[str, Any]:
        self.model.eval()
        self.discriminator.eval()
        active = self.model.rvq.num_stages if num_active_stages is None else num_active_stages
        if active < 1 or active > self.model.rvq.num_stages:
            raise ValueError(
                f"num_active_stages must be in [1, {self.model.rvq.num_stages}], got {active}"
            )
        num_embeddings = self.model.rvq.num_embeddings
        non_blocking = self.device.type == "cuda"

        used_codes: list[set[int]] = [set() for _ in range(active)]
        residual_sums = [0.0 for _ in range(active)]
        sums = {
            "loss_recon": 0.0,
            "loss_stft": 0.0,
            "loss_l1": 0.0,
            "loss_commit": 0.0,
            "loss_adv": 0.0,
            "loss_fm": 0.0,
        }
        batches = 0

        for batch in dataloader:
            x = batch["waveform"].to(self.device, non_blocking=non_blocking)
            mask = batch.get("loss_mask")
            if mask is not None:
                mask = mask.to(self.device, non_blocking=non_blocking)

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_dtype is not None,
            ):
                x_hat, codes, rvq_aux, rvq_stats = self.model(x, num_active_stages=active)
                x_scored, x_hat_scored = _extract_scored_span(x, x_hat, mask)
                _, real_fmaps = self.discriminator(x_scored)
                fake_logits, fake_fmaps = self.discriminator(x_hat_scored)

            if batches == 0 and self._wandb_run is not None:
                log_val_audio(
                    self._wandb_run, self.step, x, x_hat, mask, sample_rate=self.sample_rate
                )

            loss_recon, loss_stft, loss_l1 = self.recon_loss(
                x.float(), x_hat.float(), loss_mask=mask
            )
            loss_commit = self.commit_loss(rvq_aux.float())
            loss_adv = multi_gen_hinge_loss([t.float() for t in fake_logits])
            loss_fm = multi_feature_matching_loss(
                [[f.float() for f in fl] for fl in real_fmaps],
                [[f.float() for f in fl] for fl in fake_fmaps],
            )

            sums["loss_recon"] += float(loss_recon.item())
            sums["loss_stft"] += float(loss_stft.item())
            sums["loss_l1"] += float(loss_l1.item())
            sums["loss_commit"] += float(loss_commit.item())
            sums["loss_adv"] += float(loss_adv.item())
            sums["loss_fm"] += float(loss_fm.item())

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
        last_saved_step = -1
        t_window = time.perf_counter()
        steps_in_window = 0

        try:
            while self.step < self.config.max_steps and not self.stopped_early:
                self.epoch += 1
                dataset = getattr(train_loader, "dataset", None)
                if dataset is not None and hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(self.epoch)

                progressed = False
                for batch in train_loader:
                    progressed = True
                    metrics = self.train_step(batch["waveform"], batch.get("loss_mask"))
                    steps_in_window += 1
                    history.append(metrics)

                    if self.config.log_every > 0 and self.step % self.config.log_every == 0:
                        elapsed = max(1e-6, time.perf_counter() - t_window)
                        metrics["steps_per_sec"] = steps_in_window / elapsed
                        t_window = time.perf_counter()
                        steps_in_window = 0
                        emit_metrics(
                            "train",
                            self.step,
                            self.epoch,
                            metrics,
                            log_file=self.config.log_file,
                            wandb_run=self._wandb_run,
                        )
                        logger.info(
                            "step=%d loss_g=%.4f loss_d=%.4f loss_recon=%.4f lr=%.2e "
                            "speed=%.2f step/s stages=%d",
                            self.step,
                            metrics["loss_g"],
                            metrics["loss_d"],
                            metrics["loss_recon"],
                            metrics["lr_g"],
                            metrics["steps_per_sec"],
                            metrics["num_active_stages"],
                        )

                    if (
                        val_loader is not None
                        and self.config.val_every > 0
                        and self.step % self.config.val_every == 0
                    ):
                        val_metrics = self.validate(val_loader)
                        emit_metrics(
                            "val",
                            self.step,
                            self.epoch,
                            val_metrics,
                            log_file=self.config.log_file,
                            wandb_run=self._wandb_run,
                        )
                        is_best, should_stop = self.early_stopping.update(val_metrics["loss_recon"])
                        if is_best:
                            save_checkpoint(
                                ckpt_dir / "best.pt",
                                model=self.model,
                                optimizer=self.opt_g,
                                step=self.step,
                                epoch=self.epoch,
                                config=self.config,
                                metrics=val_metrics,
                                extra=self._checkpoint_extra(),
                            )
                        if should_stop:
                            self.stopped_early = True
                            logger.info(
                                "Early stopping Stage B at step=%d (best val loss_recon=%.4f, "
                                "patience=%d)",
                                self.step,
                                self.best_val_loss,
                                self.config.early_stopping_patience,
                            )
                            break

                    if (
                        self.config.checkpoint_every > 0
                        and self.step % self.config.checkpoint_every == 0
                    ):
                        save_checkpoint(
                            ckpt_dir / "latest.pt",
                            model=self.model,
                            optimizer=self.opt_g,
                            step=self.step,
                            epoch=self.epoch,
                            config=self.config,
                            metrics=metrics,
                            extra=self._checkpoint_extra(),
                        )
                        last_saved_step = self.step

                    if self.step >= self.config.max_steps:
                        break

                if not progressed:
                    raise ValueError("Training dataloader yielded zero batches")

            if history and last_saved_step != self.step:
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    model=self.model,
                    optimizer=self.opt_g,
                    step=self.step,
                    epoch=self.epoch,
                    config=self.config,
                    metrics=history[-1],
                    extra=self._checkpoint_extra(),
                )
        finally:
            if self._wandb_run is not None:
                self._wandb_run.finish()
        return history
