import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from rvq_codec.data.manifest import build_manifest
from rvq_codec.evaluation.evaluate import (
    bitrate_kbps,
    evaluate_checkpoint,
    load_codec_from_checkpoint,
)
from rvq_codec.evaluation.metrics import (
    compute_log_mel_distance,
    compute_stoi,
    compute_wb_pesq,
)
from rvq_codec.losses.adversarial import (
    multi_disc_hinge_loss,
    multi_feature_matching_loss,
    multi_gen_hinge_loss,
)
from rvq_codec.models.discriminator import CodecDiscriminator
from rvq_codec.training.checkpoint import save_checkpoint
from rvq_codec.training.stage_b import (
    DiscriminatorConfig,
    StageBConfig,
    StageBLossConfig,
    StageBTrainer,
    build_discriminator,
)
from rvq_codec.training.trainer import ModelConfig, StageAConfig, build_codec
from rvq_codec.utils.config import load_config
from scripts.evaluate import parse_args as parse_eval_args
from scripts.train import _apply_cli_overrides
from scripts.train import parse_args as parse_train_args


def _speech_like_np(seconds: float = 1.5, sr: int = 16000) -> np.ndarray:
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    f0 = 140.0 + 25.0 * np.sin(2.0 * math.pi * 1.5 * t)
    phase = 2.0 * math.pi * np.cumsum(f0 / sr)
    sig = sum((1.0 / h) * np.sin(h * phase) for h in range(1, 20))
    env = 0.6 + 0.4 * np.sin(2.0 * math.pi * 3.0 * t)
    sig = 0.3 * (sig / np.max(np.abs(sig))) * env
    return sig.astype(np.float32)


def test_stage_b_yaml_config_and_cli_parsing() -> None:
    cfg = load_config(Path("configs/training/stage_b_adversarial.yaml"), StageBConfig)
    assert cfg.batch_size == 64
    assert cfg.init_from_stage_a == "checkpoints/stage_a/latest.pt"
    assert cfg.warmup_steps == 500
    assert cfg.early_stopping_patience == 0
    assert cfg.amp_dtype == "bf16"
    assert cfg.discriminator.msd_scales == 3
    assert cfg.discriminator.stft_n_ffts == (128, 256, 512, 1024)
    assert cfg.loss.stft_weight == 15.0
    assert cfg.loss.l1_weight == 2.0
    assert cfg.loss.adv_weight == 1.0
    assert cfg.loss.fm_weight == 10.0

    t_args = parse_train_args(
        [
            "--stage",
            "b",
            "--train-manifest",
            "train.json",
            "--max-steps",
            "20000",
            "--early-stopping-patience",
            "0",
            "--batch-size",
            "32",
            "--lr",
            "1e-4",
            "--amp-dtype",
            "fp32",
            "--no-wandb",
        ]
    )
    assert t_args.stage == "b"
    assert t_args.config == Path("configs/training/stage_b_adversarial.yaml")
    overridden = _apply_cli_overrides(cfg, t_args)
    assert overridden.max_steps == 20000
    assert overridden.early_stopping_patience == 0
    assert overridden.batch_size == 32
    assert overridden.lr_g == pytest.approx(1e-4)
    assert overridden.lr_d == pytest.approx(1e-4)
    assert overridden.amp_dtype == "fp32"
    assert overridden.wandb_enabled is False

    e_args = parse_eval_args(["--checkpoint", "ckpt.pt", "--manifest", "test.json"])
    assert e_args.checkpoint == Path("ckpt.pt")
    assert e_args.manifest == Path("test.json")


def test_codec_discriminator_patch_outputs_and_multi_losses() -> None:
    torch.manual_seed(0)
    disc = CodecDiscriminator(
        msd_scales=3,
        msd_base_channels=8,
        stft_n_ffts=(128, 256),
        stft_hop_lengths=(32, 64),
        stft_win_lengths=(128, 256),
        stft_channels=8,
    )
    real = torch.randn(2, 1, 2048)
    fake = torch.randn(2, 1, 2048, requires_grad=True)

    r_logits, r_fmaps = disc(real)
    f_logits, f_fmaps = disc(fake)
    assert len(r_logits) == 5  # 3 MSD + 2 STFT-D
    assert all(lg.ndim in (3, 4) and lg.size(1) == 1 for lg in r_logits)

    loss_d = multi_disc_hinge_loss(r_logits, [lg.detach() for lg in f_logits])
    loss_g = multi_gen_hinge_loss(f_logits)
    loss_fm = multi_feature_matching_loss(r_fmaps, f_fmaps)
    assert loss_d.ndim == 0 and torch.isfinite(loss_d)
    assert loss_g.ndim == 0 and torch.isfinite(loss_g)
    assert loss_fm.ndim == 0 and torch.isfinite(loss_fm)

    (loss_g + loss_fm).backward()
    assert fake.grad is not None and fake.grad.abs().sum().item() > 0.0

    with pytest.raises(ValueError, match="mono waveform"):
        disc(torch.randn(2, 2, 2048))


def test_stage_b_trainer_init_from_stage_a_step_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model_cfg = ModelConfig(
        channels=8,
        latent_dim=16,
        strides=(2, 4),
        dilations=(1,),
        num_stages=2,
        num_embeddings=16,
    )
    # Save a mock Stage A checkpoint first.
    stage_a_model = build_codec(model_cfg)
    stage_a_opt = torch.optim.AdamW(stage_a_model.parameters(), lr=1e-3)
    stage_a_ckpt = save_checkpoint(
        tmp_path / "stage_a.pt",
        model=stage_a_model,
        optimizer=stage_a_opt,
        step=10,
        epoch=1,
        config=StageAConfig(model=model_cfg),
    )

    cfg = StageBConfig(
        seed=1,
        init_from_stage_a=str(stage_a_ckpt),
        lr_g=2e-4,
        lr_d=2e-4,
        min_lr=2e-5,
        warmup_steps=2,
        max_steps=3,
        log_every=0,
        val_every=2,
        checkpoint_every=2,
        checkpoint_dir=str(tmp_path / "stage_b_ckpts"),
        log_file=None,
        wandb_enabled=False,
        model=model_cfg,
        discriminator=DiscriminatorConfig(
            msd_scales=2,
            msd_base_channels=4,
            stft_n_ffts=(64, 128),
            stft_hop_lengths=(16, 32),
            stft_win_lengths=(64, 128),
            stft_channels=4,
        ),
        loss=StageBLossConfig(n_ffts=(64, 128), hop_lengths=(16, 32), win_lengths=(64, 128)),
    )
    trainer = StageBTrainer(
        build_codec(cfg.model), build_discriminator(cfg.discriminator), cfg, device="cpu"
    )
    trainer.init_generator_from_stage_a(stage_a_ckpt)
    for (k1, v1), (k2, v2) in zip(
        stage_a_model.state_dict().items(), trainer.model.state_dict().items(), strict=True
    ):
        assert k1 == k2 and torch.equal(v1, v2)

    mask = torch.zeros(2, 512, dtype=torch.bool)
    mask[:, 128:] = True
    batch = [{"waveform": torch.randn(2, 1, 512), "loss_mask": mask}]
    history = trainer.fit(batch, val_loader=batch)
    assert len(history) == 3
    assert all(
        math.isfinite(history[-1][k])
        for k in ("loss_g", "loss_d", "loss_recon", "loss_adv", "loss_fm", "lr_g")
    )
    ckpt_names = sorted(p.name for p in (tmp_path / "stage_b_ckpts").glob("*.pt"))
    assert ckpt_names == ["best.pt", "latest.pt"]

    # Resume and run 2 more steps cleanly.
    cfg2 = StageBConfig(**{**cfg.__dict__, "max_steps": 5})
    trainer2 = StageBTrainer(
        build_codec(cfg2.model), build_discriminator(cfg2.discriminator), cfg2, device="cpu"
    )
    trainer2.resume(tmp_path / "stage_b_ckpts" / "latest.pt")
    assert trainer2.step == 3
    assert trainer2.best_val_loss == pytest.approx(trainer.best_val_loss)
    history2 = trainer2.fit(batch, val_loader=batch)
    assert len(history2) == 2 and trainer2.step == 5


def test_metrics_and_checkpoint_evaluation_sweep(tmp_path: Path) -> None:
    ref = _speech_like_np(seconds=1.5, sr=16000)
    rng = np.random.default_rng(0)
    noisy = np.clip(ref + 0.05 * rng.standard_normal(ref.shape).astype(np.float32), -1.0, 1.0)

    assert compute_wb_pesq(ref, ref) > 4.5
    assert compute_wb_pesq(ref, noisy) < compute_wb_pesq(ref, ref)
    assert compute_stoi(ref, ref) > 0.99
    assert compute_stoi(ref, noisy) < compute_stoi(ref, ref)
    assert compute_log_mel_distance(ref, ref) < 1e-6
    assert compute_log_mel_distance(ref, noisy) > 0.0

    assert bitrate_kbps(1, 1024) == pytest.approx(0.5)
    assert bitrate_kbps(8, 1024) == pytest.approx(4.0)

    # Create a tiny synthetic manifest + checkpoint and run evaluate_checkpoint.
    split_dir = tmp_path / "split" / "10" / "1"
    split_dir.mkdir(parents=True)
    sf.write(str(split_dir / "10-1-0000.wav"), ref, 16000)
    manifest_path = tmp_path / "test.json"
    build_manifest(tmp_path / "split", manifest_path)

    model_cfg = ModelConfig(
        channels=8,
        latent_dim=16,
        strides=(2, 4, 5, 8),
        dilations=(1,),
        num_stages=4,
        num_embeddings=32,
    )
    codec = build_codec(model_cfg)
    opt = torch.optim.AdamW(codec.parameters(), lr=1e-3)
    ckpt = save_checkpoint(
        tmp_path / "codec.pt",
        model=codec,
        optimizer=opt,
        step=5,
        epoch=1,
        config=StageAConfig(model=model_cfg),
    )

    report = evaluate_checkpoint(
        ckpt,
        manifest_path,
        stages=(1, 4),
        device="cpu",
        save_audio_dir=tmp_path / "audio_out",
    )
    assert report["num_utterances"] == 1
    assert set(report["stages"].keys()) == {"1", "4"}
    assert (tmp_path / "audio_out" / "sample_00_orig.wav").is_file()
    assert (tmp_path / "audio_out" / "sample_00_s4.wav").is_file()

    # Reloaded checkpoint must remain bit-identical block-causal at hop=320.
    loaded, _ = load_codec_from_checkpoint(ckpt, device="cpu")
    x1 = torch.randn(1, 1, 960)
    x2 = x1.clone()
    x2[:, :, 320:] = torch.randn(1, 1, 640)
    with torch.no_grad():
        y1, _, _, _ = loaded(x1)
        y2, _, _, _ = loaded(x2)
    assert torch.equal(y1[:, :, :320], y2[:, :, :320])
