import argparse
import os
from pathlib import Path

from rvq_codec.data.dataset import DataConfig, SpeechCodecDataset, create_dataloader
from rvq_codec.training.trainer import StageAConfig, StageATrainer, build_codec, resolve_device
from rvq_codec.utils.config import load_config
from rvq_codec.utils.seed import seed_everything


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stream-VQ Stage A (reconstruction).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training/stage_a_reconstruction.yaml"),
        help="Path to Stage A training YAML config.",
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
        help="Optional checkpoint path to resume Stage A training from.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_cfg = load_config(args.config, StageAConfig)
    data_cfg = load_config(args.data_config, DataConfig)

    seed_everything(train_cfg.seed)
    device = resolve_device(args.device)
    pin_memory = device.type == "cuda"

    train_ds = SpeechCodecDataset(
        args.train_manifest, data_cfg, is_train=True, seed=train_cfg.seed
    )
    train_loader = create_dataloader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        seed=train_cfg.seed,
        num_workers=args.num_workers,
        drop_last=len(train_ds) >= train_cfg.batch_size,
        pin_memory=pin_memory,
    )

    val_loader = None
    if args.val_manifest is not None:
        val_ds = SpeechCodecDataset(
            args.val_manifest, data_cfg, is_train=False, seed=train_cfg.seed
        )
        val_loader = create_dataloader(
            val_ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            seed=train_cfg.seed,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )

    codec = build_codec(train_cfg.model)
    trainer = StageATrainer(codec, train_cfg, device=device, sample_rate=data_cfg.sample_rate)
    if args.resume is not None:
        trainer.resume(args.resume)
    trainer.fit(train_loader, val_loader=val_loader)


if __name__ == "__main__":
    main()
