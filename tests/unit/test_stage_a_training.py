import json
import math
from pathlib import Path

import pytest
import torch

from rvq_codec.losses.commitment import CommitmentLoss
from rvq_codec.losses.reconstruction import ReconstructionLoss
from rvq_codec.training.checkpoint import load_checkpoint, save_checkpoint
from rvq_codec.training.quantizer_dropout import sample_num_active_stages
from rvq_codec.training.trainer import (
    LossConfig,
    ModelConfig,
    StageAConfig,
    StageATrainer,
    build_codec,
)
from rvq_codec.utils.config import load_config
from scripts.train import parse_args


def _make_speech_like_clip(seconds: float = 2.0, sr: int = 16000) -> torch.Tensor:
    """Synthesize a rich multi-harmonic, pitch-modulated speech-like 16 kHz clip."""
    n = int(round(seconds * sr))
    t = torch.arange(n, dtype=torch.float32) / sr
    f0 = 150.0 + 30.0 * torch.sin(2.0 * math.pi * 1.2 * t)
    phase = 2.0 * math.pi * torch.cumsum(f0 / sr, dim=0)
    signal = torch.zeros_like(t)
    for h in range(1, 26):
        signal = signal + (1.0 / h) * torch.sin(h * phase + 0.3 * h)
    env = 0.6 + 0.4 * torch.sin(2.0 * math.pi * 2.5 * t)
    signal = 0.35 * (signal / signal.abs().max()) * env
    return signal.view(1, 1, -1)


def test_stage_a_yaml_config_loads_strictly() -> None:
    cfg = load_config(Path("configs/training/stage_a_reconstruction.yaml"), StageAConfig)
    assert cfg.batch_size == 128
    assert cfg.lr == pytest.approx(6e-4)
    assert cfg.min_lr == pytest.approx(3e-5)
    assert cfg.warmup_steps == 500
    assert cfg.early_stopping_patience == 10
    assert cfg.early_stopping_min_delta == pytest.approx(1e-3)
    assert cfg.amp_dtype == "bf16"
    assert cfg.max_steps == 20000
    assert cfg.val_every == 500
    assert cfg.checkpoint_every == 2500
    assert cfg.wandb_enabled is True
    assert cfg.model.num_stages == 8
    assert cfg.model.num_embeddings == 1024
    assert cfg.model.update_mode == "ema"
    assert cfg.loss.n_ffts == (128, 256, 512, 1024, 2048)
    assert cfg.quantizer_dropout is True


def test_reconstruction_loss_identical_zero_silence_finite_and_mask_invariant() -> None:
    criterion = ReconstructionLoss()
    x = _make_speech_like_clip(seconds=0.5)

    # Identical waveforms -> exact 0.0 (within 1e-7).
    total_same, stft_same, l1_same = criterion(x, x.clone())
    assert total_same.item() < 1e-7
    assert stft_same.item() < 1e-7
    assert l1_same.item() < 1e-7

    # Silence stays finite in both forward and backward.
    zeros = torch.zeros(1, 1, 4096)
    zeros_hat = torch.zeros(1, 1, 4096, requires_grad=True)
    total_zero, _, _ = criterion(zeros, zeros_hat)
    assert torch.isfinite(total_zero).item()
    assert total_zero.item() < 1e-7
    total_zero.backward()
    assert zeros_hat.grad is not None
    assert torch.isfinite(zeros_hat.grad).all()

    # Perturbing masked leading context (2880 samples) leaves loss identical.
    ctx = 2880
    full = torch.cat([torch.zeros(1, 1, ctx), x], dim=-1)
    perturbed = full.clone()
    perturbed[:, :, :ctx] = torch.randn(1, 1, ctx) * 5.0
    mask = torch.zeros(1, full.size(-1), dtype=torch.bool)
    mask[:, ctx:] = True

    masked_loss, _, _ = criterion(full, perturbed, loss_mask=mask)
    assert masked_loss.item() < 1e-7


def test_quantizer_dropout_and_commitment_loss() -> None:
    gen = torch.Generator().manual_seed(0)
    samples = {sample_num_active_stages(8, enabled=True, generator=gen) for _ in range(200)}
    assert samples == set(range(1, 9))
    assert sample_num_active_stages(8, enabled=False) == 8

    commit = CommitmentLoss(weight=0.5)
    assert commit(torch.tensor(2.0)).item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="scalar"):
        commit(torch.zeros(2))


def test_checkpoint_saves_config_and_restores_weights_and_optimizer(tmp_path: Path) -> None:
    cfg = StageAConfig(
        model=ModelConfig(
            channels=8,
            latent_dim=16,
            strides=(2, 4),
            dilations=(1,),
            num_stages=2,
            num_embeddings=16,
        ),
        loss=LossConfig(n_ffts=(64, 128), hop_lengths=(16, 32), win_lengths=(64, 128)),
        checkpoint_dir=str(tmp_path),
        log_file=None,
    )
    model = build_codec(cfg.model)
    trainer = StageATrainer(model, cfg, device="cpu")
    trainer.train_step(torch.randn(2, 1, 256))

    ckpt_path = save_checkpoint(
        tmp_path / "test.pt",
        model=trainer.model,
        optimizer=trainer.optimizer,
        step=trainer.step,
        epoch=1,
        config=cfg,
        metrics={"loss_recon": 0.42},
    )

    reloaded = build_codec(cfg.model)
    loaded = load_checkpoint(ckpt_path, model=reloaded, map_location="cpu")
    assert loaded["step"] == 1
    assert loaded["epoch"] == 1
    assert loaded["config"]["lr"] == cfg.lr
    assert loaded["config"]["model"]["num_stages"] == 2
    for (k1, v1), (k2, v2) in zip(
        trainer.model.state_dict().items(), reloaded.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_trainer_resume_validate_zero_stages_and_cli_flags(tmp_path: Path) -> None:
    cfg = StageAConfig(
        max_steps=3,
        log_every=0,
        val_every=2,
        checkpoint_every=2,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_file=None,
        model=ModelConfig(
            channels=8,
            latent_dim=16,
            strides=(2, 4),
            dilations=(1,),
            num_stages=2,
            num_embeddings=16,
        ),
        loss=LossConfig(n_ffts=(64, 128), hop_lengths=(16, 32), win_lengths=(64, 128)),
    )
    batch = [{"waveform": torch.randn(2, 1, 256)}]
    t1 = StageATrainer(build_codec(cfg.model), cfg, device="cpu")
    t1.fit(batch, val_loader=batch)
    assert t1.step == 3
    ckpt_files = sorted(p.name for p in (tmp_path / "ckpts").glob("*.pt"))
    assert ckpt_files == ["best.pt", "latest.pt"]
    ckpt = tmp_path / "ckpts" / "latest.pt"

    cfg2 = StageAConfig(**{**cfg.__dict__, "max_steps": 5})
    t2 = StageATrainer(build_codec(cfg2.model), cfg2, device="cpu")
    t2.resume(ckpt)
    assert t2.step == 3
    assert t2.epoch == t1.epoch
    assert t2.best_val_loss == pytest.approx(t1.best_val_loss)
    history = t2.fit(batch, val_loader=batch)
    assert len(history) == 2
    assert t2.step == 5
    assert sorted(p.name for p in (tmp_path / "ckpts").glob("*.pt")) == ["best.pt", "latest.pt"]

    with pytest.raises(ValueError, match="num_active_stages"):
        t2.validate(batch, num_active_stages=0)

    args = parse_args(
        ["--train-manifest", "t.json", "--num-workers", "4", "--resume", str(ckpt)]
    )
    assert args.num_workers == 4
    assert args.resume == ckpt

    # Verify W&B audio logging (masked span) and clean finish() on fit exit.
    logged: list[dict[str, object]] = []
    finished = False

    class _FakeWandbRun:
        def log(self, data: dict[str, object], step: int = 0) -> None:
            logged.append(data)

        def finish(self) -> None:
            nonlocal finished
            finished = True

    cfg3 = StageAConfig(**{**cfg.__dict__, "max_steps": 1, "val_every": 1})
    t3 = StageATrainer(build_codec(cfg3.model), cfg3, device="cpu", sample_rate=16000)
    t3._wandb_run = _FakeWandbRun()
    mask = torch.zeros(2, 256, dtype=torch.bool)
    mask[:, 64:] = True
    masked_batch = [{"waveform": torch.randn(2, 1, 256), "loss_mask": mask}]
    t3.fit(masked_batch, val_loader=masked_batch)
    assert finished is True
    assert any("val/audio_1_orig" in entry and "val/audio_2_recon" in entry for entry in logged)


def test_stage_a_lr_schedule_early_stopping_and_nan_guard(tmp_path: Path) -> None:
    cfg = StageAConfig(
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        max_steps=10,
        val_every=1,
        checkpoint_every=0,
        log_every=0,
        early_stopping_patience=2,
        early_stopping_min_delta=1e9,  # Force non-improvement after step 1.
        max_non_finite_steps=2,
        checkpoint_dir=str(tmp_path / "es_ckpts"),
        log_file=None,
        model=ModelConfig(
            channels=8,
            latent_dim=16,
            strides=(2, 4),
            dilations=(1,),
            num_stages=2,
            num_embeddings=16,
        ),
        loss=LossConfig(n_ffts=(64, 128), hop_lengths=(16, 32), win_lengths=(64, 128)),
    )
    batch = [{"waveform": torch.randn(2, 1, 256)}]
    trainer = StageATrainer(build_codec(cfg.model), cfg, device="cpu")
    history = trainer.fit(batch, val_loader=batch)
    # Step 1 sets best; steps 2 and 3 fail to beat min_delta -> early stop at step 3.
    assert trainer.stopped_early is True
    assert trainer.step == 3
    assert len(history) == 3
    # Step 1 uses 0.5x warmup, step 2 peaks at 1.0x, step 3 enters cosine decay.
    assert history[0]["lr"] == pytest.approx(5e-4)
    assert history[1]["lr"] == pytest.approx(1e-3)
    assert history[2]["lr"] < 1e-3

    # Non-finite input must not corrupt weights and must abort at max_non_finite_steps=2.
    before = [p.detach().clone() for p in trainer.model.parameters()]
    nan_wave = torch.full((2, 1, 256), float("nan"))
    trainer.train_step(nan_wave)
    for p0, p1 in zip(before, trainer.model.parameters(), strict=True):
        assert torch.equal(p0, p1.detach())
    with pytest.raises(RuntimeError, match="consecutive non-finite"):
        trainer.train_step(nan_wave)


def test_single_clip_overfit_utilization_and_monotonic_residual_norm(tmp_path: Path) -> None:
    torch.manual_seed(0)
    clip = _make_speech_like_clip(seconds=2.0, sr=16000)  # 32,000 samples = 100 frames @ hop=320

    cfg = StageAConfig(
        seed=0,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip_norm=5.0,
        batch_size=1,
        max_steps=120,
        quantizer_dropout=False,
        log_every=60,
        val_every=120,
        checkpoint_every=120,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_file=str(tmp_path / "metrics.jsonl"),
        model=ModelConfig(
            channels=16,
            latent_dim=32,
            strides=(2, 4, 5, 8),
            dilations=(1, 3),
            num_stages=4,
            num_embeddings=32,
            commitment_cost=0.25,
            update_mode="ema",
            ema_decay=0.9,
            dead_code_patience=5,
        ),
        loss=LossConfig(
            stft_weight=0.5,
            l1_weight=1.0,
            commitment_weight=0.25,
            n_ffts=(128, 256, 512, 1024, 2048),
            hop_lengths=(32, 64, 128, 256, 512),
            win_lengths=(128, 256, 512, 1024, 2048),
        ),
    )
    model = build_codec(cfg.model)
    trainer = StageATrainer(model, cfg, device="cpu")

    batch = [{"waveform": clip}]
    history = trainer.fit(batch, val_loader=batch)
    val_metrics = trainer.validate(batch)

    assert len(history) == 120
    # Reconstruction loss drops steeply and waveform L1 drops well below 0.1 on the 2 s clip.
    assert val_metrics["loss_recon"] < history[0]["loss_recon"] * 0.35, val_metrics
    assert val_metrics["loss_l1"] < 0.1, val_metrics
    # Rolling codebook utilization >= 50% on every stage.
    assert all(u >= 0.5 for u in val_metrics["stage_utilization"]), val_metrics["stage_utilization"]
    # Mean residual norm decreases monotonically from stage 1 to stage N.
    norms = val_metrics["stage_residual_norm"]
    assert all(norms[i] > norms[i + 1] for i in range(len(norms) - 1)), norms

    # Verify structured JSONL log and checkpoint with embedded config were written.
    log_lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) >= 2
    parsed = json.loads(log_lines[-1])
    assert "stage_utilization" in parsed and "stage_residual_norm" in parsed
    assert sorted(p.name for p in (tmp_path / "ckpts").glob("*.pt")) == ["best.pt", "latest.pt"]
