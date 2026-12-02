import argparse
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from rvq_codec.data.dataset import DataConfig, SpeechCodecDataset, create_dataloader
from rvq_codec.training.stage_b import StageBConfig, StageBTrainer, build_discriminator
from rvq_codec.training.trainer import StageAConfig, StageATrainer, build_codec, resolve_device
from rvq_codec.utils.config import load_config
from rvq_codec.utils.seed import seed_everything

DEFAULT_CONFIGS = {
    "a": Path("configs/training/stage_a_reconstruction.yaml"),
    "b": Path("configs/training/stage_b_adversarial.yaml"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stream-VQ Stage A or Stage B.")
    parser.add_argument(
        "--stage",
        choices=("a", "b"),
        default="a",
        help="Training stage: 'a' (reconstruction) or 'b' (adversarial).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to training YAML config (defaults by --stage).",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=Path("configs/data/librispeech_100.yaml"),
        help="Path to data YAML config.",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        required=True,
        help="Path to training manifest JSON.",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Optional path to validation manifest JSON.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (cpu, mps, cuda).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="DataLoader worker processes (default: min(16, cpu_count)).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training from.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Override early_stopping_patience (0 disables early stopping).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size.")
    parser.add_argument(
        "--lr", type=float, default=None, help="Override learning rate (lr/lr_g/lr_d)."
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("fp32", "bf16"),
        default=None,
        help="Override amp_dtype (fp32 or bf16).",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    args = parser.parse_args(argv)
    if args.config is None:
        args.config = DEFAULT_CONFIGS[args.stage]
    return args


def _apply_cli_overrides[T: (StageAConfig, StageBConfig)](cfg: T, args: argparse.Namespace) -> T:
    updates: dict[str, Any] = {}
    if args.max_steps is not None:
        updates["max_steps"] = args.max_steps
    if args.early_stopping_patience is not None:
        updates["early_stopping_patience"] = args.early_stopping_patience
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.amp_dtype is not None:
        updates["amp_dtype"] = args.amp_dtype
    if args.no_wandb:
        updates["wandb_enabled"] = False
    if args.lr is not None:
        if isinstance(cfg, StageAConfig):
            updates["lr"] = args.lr
        else:
            updates["lr_g"] = args.lr
            updates["lr_d"] = args.lr
    return replace(cfg, **updates) if updates else cfg


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_cfg = load_config(args.data_config, DataConfig)
    device = resolve_device(args.device)
    pin_memory = device.type == "cuda"

    if args.stage == "a":
        train_cfg_a = _apply_cli_overrides(load_config(args.config, StageAConfig), args)
        seed_everything(train_cfg_a.seed)
        train_ds = SpeechCodecDataset(
            args.train_manifest, data_cfg, is_train=True, seed=train_cfg_a.seed
        )
        train_loader = create_dataloader(
            train_ds,
            batch_size=train_cfg_a.batch_size,
            shuffle=True,
            seed=train_cfg_a.seed,
            num_workers=args.num_workers,
            drop_last=len(train_ds) >= train_cfg_a.batch_size,
            pin_memory=pin_memory,
        )
        val_loader = (
            create_dataloader(
                SpeechCodecDataset(
                    args.val_manifest, data_cfg, is_train=False, seed=train_cfg_a.seed
                ),
                batch_size=train_cfg_a.batch_size,
                shuffle=False,
                seed=train_cfg_a.seed,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
            )
            if args.val_manifest is not None
            else None
        )
        trainer_a = StageATrainer(
            build_codec(train_cfg_a.model),
            train_cfg_a,
            device=device,
            sample_rate=data_cfg.sample_rate,
        )
        if args.resume is not None:
            trainer_a.resume(args.resume)
        trainer_a.fit(train_loader, val_loader=val_loader)
        return

    train_cfg_b = _apply_cli_overrides(load_config(args.config, StageBConfig), args)
    seed_everything(train_cfg_b.seed)
    train_ds = SpeechCodecDataset(
        args.train_manifest, data_cfg, is_train=True, seed=train_cfg_b.seed
    )
    train_loader = create_dataloader(
        train_ds,
        batch_size=train_cfg_b.batch_size,
        shuffle=True,
        seed=train_cfg_b.seed,
        num_workers=args.num_workers,
        drop_last=len(train_ds) >= train_cfg_b.batch_size,
        pin_memory=pin_memory,
    )
    val_loader = (
        create_dataloader(
            SpeechCodecDataset(args.val_manifest, data_cfg, is_train=False, seed=train_cfg_b.seed),
            batch_size=train_cfg_b.batch_size,
            shuffle=False,
            seed=train_cfg_b.seed,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )
        if args.val_manifest is not None
        else None
    )
    trainer_b = StageBTrainer(
        build_codec(train_cfg_b.model),
        build_discriminator(train_cfg_b.discriminator),
        train_cfg_b,
        device=device,
        sample_rate=data_cfg.sample_rate,
    )
    if args.resume is not None:
        trainer_b.resume(args.resume)
    elif train_cfg_b.init_from_stage_a is not None:
        trainer_b.init_generator_from_stage_a(train_cfg_b.init_from_stage_a)
    trainer_b.fit(train_loader, val_loader=val_loader)


if __name__ == "__main__":
    main()
