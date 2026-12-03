import json
import logging
import math
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import torch

from rvq_codec.training.checkpoint import save_checkpoint

AmpDtype = Literal["fp32", "bf16"]


def configure_cuda_speed(device: torch.device) -> None:
    """Enable TF32 and cuDNN autotuner on CUDA GPUs."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def resolve_amp_dtype(amp_dtype: AmpDtype, device: torch.device) -> torch.dtype | None:
    """Return torch.bfloat16 on CUDA when bf16 is requested, else None (fp32)."""
    if amp_dtype not in ("fp32", "bf16"):
        raise ValueError(f"amp_dtype must be 'fp32' or 'bf16', got {amp_dtype!r}")
    if amp_dtype == "bf16" and device.type == "cuda":
        return torch.bfloat16
    return None


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    min_lr: float | None,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup for warmup_steps followed by cosine decay down to min_lr."""
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    target_min = base_lr if min_lr is None else min_lr
    min_ratio = target_min / base_lr if base_lr > 0 else 1.0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if min_lr is None:
            return 1.0
        if warmup_steps > 0:
            decay_steps = max(1, max_steps - warmup_steps)
            progress = min(1.0, max(0.0, float(step - (warmup_steps - 1)) / float(decay_steps)))
        else:
            decay_steps = max(1, max_steps - 1)
            progress = min(1.0, max(0.0, float(step) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class EarlyStoppingTracker:
    """Tracks best validation loss and stops after `patience` non-improving checks."""

    def __init__(self, patience: int = 0, min_delta: float = 0.0) -> None:
        if patience < 0:
            raise ValueError(f"early_stopping_patience must be >= 0, got {patience}")
        if min_delta < 0.0:
            raise ValueError(f"early_stopping_min_delta must be >= 0, got {min_delta}")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.bad_count = 0

    def update(self, val_loss: float) -> tuple[bool, bool]:
        """Return (is_best, should_stop) for the latest validation loss."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.bad_count = 0
            return True, False
        self.bad_count += 1
        should_stop = self.patience > 0 and self.bad_count >= self.patience
        return False, should_stop

    def state_dict(self) -> dict[str, Any]:
        return {"best_val_loss": self.best_loss, "bad_val_count": self.bad_count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "best_val_loss" in state:
            self.best_loss = float(state["best_val_loss"])
        if "bad_val_count" in state:
            self.bad_count = int(state["bad_val_count"])


def emit_metrics(
    split: str,
    step: int,
    epoch: int,
    metrics: dict[str, Any],
    *,
    log_file: str | None,
    wandb_run: Any,
) -> None:
    record = {"split": split, "step": step, "epoch": epoch, **metrics}
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    if wandb_run is not None:
        flat: dict[str, Any] = {}
        for key, val in metrics.items():
            if isinstance(val, list):
                for idx, item in enumerate(val):
                    flat[f"{split}/{key}_stage_{idx + 1}"] = item
            else:
                flat[f"{split}/{key}"] = val
        wandb_run.log(flat, step=step)


def log_val_audio(
    wandb_run: Any,
    step: int,
    x: torch.Tensor,
    x_hat: torch.Tensor,
    loss_mask: torch.Tensor | None,
    *,
    sample_rate: int = 16000,
    max_clips: int = 2,
) -> None:
    if wandb_run is None:
        return
    import wandb

    payload: dict[str, Any] = {}
    for i in range(min(max_clips, x.size(0))):
        orig = x[i, 0, loss_mask[i]] if loss_mask is not None else x[i, 0]
        recon = x_hat[i, 0, loss_mask[i]] if loss_mask is not None else x_hat[i, 0]
        payload[f"val/audio_{i + 1}_orig"] = wandb.Audio(
            orig.detach().float().cpu().numpy(), sample_rate=sample_rate
        )
        payload[f"val/audio_{i + 1}_recon"] = wandb.Audio(
            recon.detach().float().cpu().clamp(-1.0, 1.0).numpy(), sample_rate=sample_rate
        )
    wandb_run.log(payload, step=step)


def run_training_loop(
    trainer: Any,
    train_loader: Iterable[dict[str, torch.Tensor]],
    val_loader: Iterable[dict[str, torch.Tensor]] | None,
    *,
    optimizer: torch.optim.Optimizer,
    stage_label: str,
    val_metric_key: str,
    log_step: Callable[[dict[str, Any]], None],
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    """Shared epoch/step/validation/checkpoint/W&B loop for Stage A and Stage B trainers."""
    history: list[dict[str, Any]] = []
    cfg = trainer.config
    ckpt_dir = Path(cfg.checkpoint_dir)
    last_saved_step = -1
    t_window = time.perf_counter()
    steps_in_window = 0

    try:
        while trainer.step < cfg.max_steps and not trainer.stopped_early:
            trainer.epoch += 1
            dataset = getattr(train_loader, "dataset", None)
            if dataset is not None and hasattr(dataset, "set_epoch"):
                dataset.set_epoch(trainer.epoch)

            progressed = False
            for batch in train_loader:
                progressed = True
                metrics = trainer.train_step(batch["waveform"], batch.get("loss_mask"))
                steps_in_window += 1
                history.append(metrics)

                if cfg.log_every > 0 and trainer.step % cfg.log_every == 0:
                    elapsed = max(1e-6, time.perf_counter() - t_window)
                    metrics["steps_per_sec"] = steps_in_window / elapsed
                    t_window = time.perf_counter()
                    steps_in_window = 0
                    emit_metrics(
                        "train",
                        trainer.step,
                        trainer.epoch,
                        metrics,
                        log_file=cfg.log_file,
                        wandb_run=trainer._wandb_run,
                    )
                    log_step(metrics)

                if (
                    val_loader is not None
                    and cfg.val_every > 0
                    and trainer.step % cfg.val_every == 0
                ):
                    val_metrics = trainer.validate(val_loader)
                    emit_metrics(
                        "val",
                        trainer.step,
                        trainer.epoch,
                        val_metrics,
                        log_file=cfg.log_file,
                        wandb_run=trainer._wandb_run,
                    )
                    is_best, should_stop = trainer.early_stopping.update(
                        val_metrics[val_metric_key]
                    )
                    if is_best:
                        save_checkpoint(
                            ckpt_dir / "best.pt",
                            model=trainer.model,
                            optimizer=optimizer,
                            step=trainer.step,
                            epoch=trainer.epoch,
                            config=cfg,
                            metrics=val_metrics,
                            extra=trainer._checkpoint_extra(),
                        )
                    if should_stop:
                        trainer.stopped_early = True
                        logger.info(
                            "Early stopping %s at step=%d (best val %s=%.4f, patience=%d)",
                            stage_label,
                            trainer.step,
                            val_metric_key,
                            trainer.best_val_loss,
                            cfg.early_stopping_patience,
                        )
                        break

                if cfg.checkpoint_every > 0 and trainer.step % cfg.checkpoint_every == 0:
                    save_checkpoint(
                        ckpt_dir / "latest.pt",
                        model=trainer.model,
                        optimizer=optimizer,
                        step=trainer.step,
                        epoch=trainer.epoch,
                        config=cfg,
                        metrics=metrics,
                        extra=trainer._checkpoint_extra(),
                    )
                    last_saved_step = trainer.step

                if trainer.step >= cfg.max_steps:
                    break

            if not progressed:
                raise ValueError("Training dataloader yielded zero batches")

        if history and last_saved_step != trainer.step:
            save_checkpoint(
                ckpt_dir / "latest.pt",
                model=trainer.model,
                optimizer=optimizer,
                step=trainer.step,
                epoch=trainer.epoch,
                config=cfg,
                metrics=history[-1],
                extra=trainer._checkpoint_extra(),
            )
    finally:
        if trainer._wandb_run is not None:
            trainer._wandb_run.finish()
    return history
