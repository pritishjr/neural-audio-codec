"""Stream-VQ public CPU-only Gradio Space demo (strictly PyTorch- and PortAudio-free)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly, stft

from runtime.inference import ONNXCodecRuntime, Precision
from runtime.jitter_buffer.plc import PLCMode
from runtime.pipeline import PipelineConfig, PipelineStats, run_simulated_loopback
from runtime.transport.network_sim import NetworkSimConfig

HF_MODEL_REPO = os.environ.get("STREAM_VQ_HF_REPO", "pritishjr/stream-vq")
TARGET_SR = 16000
MAX_CLIP_SECONDS = 10.0

ARTIFACT_PATTERNS = [
    "encoder_step.onnx",
    "decoder_step.onnx",
    "encoder_step_int8.onnx",
    "decoder_step_int8.onnx",
    "codebooks.npy",
    "manifest.json",
    "examples/*.wav",
]


def resolve_artifact_dir(
    local_dir: str | Path | None = None,
    *,
    repo_id: str = HF_MODEL_REPO,
) -> Path:
    """Return local ONNX artifact dir if configured, else download & cache from HF Hub."""
    override = local_dir or os.environ.get("STREAM_VQ_ARTIFACT_DIR")
    if override:
        path = Path(override)
        if not (path / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing manifest.json in artifact dir: {path}")
        return path

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(repo_id=repo_id, allow_patterns=ARTIFACT_PATTERNS)
    return Path(downloaded)


def preprocess_audio(
    sample_rate: int,
    audio: np.ndarray,
    *,
    target_sr: int = TARGET_SR,
    max_seconds: float = MAX_CLIP_SECONDS,
) -> tuple[np.ndarray, bool]:
    """Convert raw Gradio audio to 1D float32 mono at 16 kHz, capped at max_seconds."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    arr = np.asarray(audio)
    if arr.size == 0:
        raise ValueError("Input audio is empty")

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        if info.min == 0:  # unsigned PCM (e.g. uint8)
            wav = ((arr.astype(np.float32) - (scale / 2.0)) / (scale / 2.0)).astype(np.float32)
        else:
            wav = (arr.astype(np.float32) / scale).astype(np.float32)
    else:
        wav = arr.astype(np.float32, copy=False)

    if wav.ndim == 2:
        # Gradio yields (T, C); downmix across the channel axis.
        axis = 1 if wav.shape[1] <= wav.shape[0] else 0
        wav = wav.mean(axis=axis, dtype=np.float32)
    elif wav.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {wav.shape}")

    if sample_rate != target_sr:
        g = math.gcd(int(sample_rate), int(target_sr))
        wav = resample_poly(wav, up=int(target_sr) // g, down=int(sample_rate) // g).astype(
            np.float32, copy=False
        )

    max_samples = int(round(max_seconds * target_sr))
    clipped = wav.size > max_samples
    if clipped:
        wav = wav[:max_samples]
    return np.clip(wav, -1.0, 1.0).astype(np.float32, copy=False), clipped


class RuntimePool:
    """Lazy cache of read-only ONNXCodecRuntime sessions (safe for concurrent Space requests)."""

    def __init__(self, artifact_dir: str | Path, *, num_threads: int = 1) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.num_threads = num_threads
        self._runtimes: dict[Precision, ONNXCodecRuntime] = {}

    def get(self, precision: Precision) -> ONNXCodecRuntime:
        rt = self._runtimes.get(precision)
        if rt is None:
            rt = ONNXCodecRuntime(
                self.artifact_dir, precision=precision, num_threads=self.num_threads
            )
            self._runtimes[precision] = rt
        return rt


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 64) -> np.ndarray:
    """Build a lightweight triangular mel filterbank in pure NumPy (no torch/librosa)."""
    f_max = sr / 2.0
    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
    return fb


def _log_mel_db(wav: np.ndarray, sr: int = TARGET_SR, n_fft: int = 512, hop: int = 160) -> Any:
    _, times, zxx = stft(wav, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(zxx).astype(np.float32)
    mel = _mel_filterbank(sr, n_fft) @ mag
    return times, 20.0 * np.log10(np.maximum(mel, 1e-5))


def render_comparison_plot(
    orig: np.ndarray,
    recon: np.ndarray,
    *,
    sample_rate: int = TARGET_SR,
) -> Any:
    """Create a 2x2 matplotlib figure comparing original vs reconstructed waveform & log-mel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(orig.size, dtype=np.float32) / float(sample_rate)
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), constrained_layout=True)

    for col, (sig, title) in enumerate(((orig, "Original (16 kHz)"), (recon, "Reconstructed"))):
        axes[0, col].plot(t, sig, linewidth=0.6)
        axes[0, col].set_title(f"{title} — Waveform")
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].set_xlabel("Time (s)")
        axes[0, col].set_ylabel("Amplitude")

        times, mel_db = _log_mel_db(sig, sr=sample_rate)
        im = axes[1, col].imshow(
            mel_db,
            origin="lower",
            aspect="auto",
            extent=(0.0, float(times[-1]) if times.size else 0.0, 0.0, 64.0),
            vmin=-80.0,
            vmax=0.0,
            cmap="magma",
        )
        axes[1, col].set_title(f"{title} — Log-Mel Spectrogram")
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_ylabel("Mel bin")
        fig.colorbar(im, ax=axes[1, col], format="%+.0f dB")

    return fig


def format_stats_markdown(
    stats: PipelineStats,
    *,
    stages: int,
    precision: Precision,
    plc_mode: PLCMode,
    clipped: bool = False,
) -> str:
    """Render a compact Markdown diagnostics table for the Gradio UI."""
    rows = [
        ("Bitrate", f"{stats.bitrate_kbps:.1f} kbps ({stages} RVQ stages)"),
        ("Precision / PLC", f"{precision.upper()} / {plc_mode}"),
        ("Encode RTF (CPU)", f"{stats.encode_rtf:.3f} (< 0.5 target)"),
        ("Decode RTF (CPU)", f"{stats.decode_rtf:.3f} (< 0.5 target)"),
        (
            "Simulated Codec Delay",
            f"p50 {stats.latency.p50_ms:.1f} ms / p95 {stats.latency.p95_ms:.1f} ms",
        ),
        (
            "Frames (sent / decoded / PLC)",
            f"{stats.frames_sent} / {stats.frames_decoded} / {stats.plc_invocations}",
        ),
        (
            "Dropped (late / dup / overflow)",
            f"{stats.dropped_late} / {stats.dropped_duplicate} / {stats.dropped_overflow}",
        ),
    ]
    lines = ["| Metric | Value |", "|---|---|"]
    lines.extend(f"| {k} | {v} |" for k, v in rows)
    if clipped:
        lines.append(f"\n_Note: input was capped to {MAX_CLIP_SECONDS:.0f} s._")
    return "\n".join(lines)


def run_inference(
    audio_input: tuple[int, np.ndarray] | None,
    *,
    stages: int = 8,
    loss_pct: float = 0.0,
    burst_enabled: bool = False,
    jitter_ms: float = 10.0,
    reorder_pct: float = 0.0,
    plc_mode: PLCMode = "v2",
    precision: Precision = "int8",
    seed: int = 42,
    pool: RuntimePool,
    include_plot: bool = True,
) -> tuple[tuple[int, np.ndarray], str, Any]:
    """End-to-end CPU inference handler shared by Gradio UI and headless smoke tests."""
    if audio_input is None:
        raise ValueError("Please record or upload an audio clip first.")

    sr, raw_audio = audio_input
    wav, clipped = preprocess_audio(sr, raw_audio, target_sr=TARGET_SR)
    rt = pool.get(precision)
    cfg = PipelineConfig(
        num_active_stages=int(stages),
        jitter_depth=3,
        plc_mode=plc_mode,
        precision=precision,
    )
    sim_cfg = NetworkSimConfig(
        loss_rate=float(loss_pct) / 100.0,
        burst_prob=0.03 if burst_enabled else 0.0,
        burst_length=4 if burst_enabled else 0,
        jitter_ms=float(jitter_ms),
        reorder_prob=float(reorder_pct) / 100.0,
        seed=int(seed),
    )
    recon, stats = run_simulated_loopback(wav, rt, config=cfg, sim_config=sim_cfg)
    pcm_out = np.round(np.clip(recon, -1.0, 1.0) * 32767.0).astype(np.int16)
    md = format_stats_markdown(
        stats,
        stages=int(stages),
        precision=precision,
        plc_mode=plc_mode,
        clipped=clipped,
    )
    fig = render_comparison_plot(wav, recon, sample_rate=TARGET_SR) if include_plot else None
    return (TARGET_SR, pcm_out), md, fig


def build_demo(artifact_dir: str | Path | None = None) -> Any:
    """Construct the Gradio Blocks application (lazy-imports gradio)."""
    import gradio as gr

    resolved = resolve_artifact_dir(artifact_dir)
    pool = RuntimePool(resolved, num_threads=1)
    example_wavs = sorted((resolved / "examples").glob("*.wav"))

    def _handle(
        audio_input: tuple[int, np.ndarray] | None,
        stages: int,
        loss_pct: float,
        burst_enabled: bool,
        jitter_ms: float,
        reorder_pct: float,
        plc_mode: PLCMode,
        precision: Precision,
        seed: int,
    ) -> tuple[tuple[int, np.ndarray], str, Any]:
        return run_inference(
            audio_input,
            stages=stages,
            loss_pct=loss_pct,
            burst_enabled=burst_enabled,
            jitter_ms=jitter_ms,
            reorder_pct=reorder_pct,
            plc_mode=plc_mode,
            precision=precision,
            seed=seed,
            pool=pool,
            include_plot=True,
        )

    with gr.Blocks(title="Stream-VQ — Real-Time Causal Neural Speech Codec") as demo:
        gr.Markdown(
            "# Stream-VQ — Real-Time Causal Neural Speech Codec\n"
            "Strictly causal `16 kHz` RVQ codec (`0.5–4.0 kbps`, `20 ms` frames) running "
            "**PyTorch-free on CPU** via ONNX Runtime + NumPy RVQ + jitter buffer + PLC."
        )
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="Input Speech (auto-resampled to 16 kHz mono, max 10 s)",
                )
                stages = gr.Slider(1, 8, value=8, step=1, label="RVQ Stages (0.5–4.0 kbps)")
                loss_pct = gr.Slider(0, 15, value=0, step=1, label="Packet Loss (%)")
                burst_enabled = gr.Checkbox(value=False, label="Burst Loss (4-frame bursts)")
                jitter_ms = gr.Slider(0, 40, value=10, step=1, label="Network Jitter (ms)")
                reorder_pct = gr.Slider(0, 20, value=0, step=1, label="Packet Reordering (%)")
                plc_mode = gr.Radio(
                    choices=["off", "v1", "v2"],
                    value="v2",
                    label="Packet-Loss Concealment (PLC)",
                )
                precision = gr.Radio(
                    choices=["int8", "fp32"],
                    value="int8",
                    label="ONNX Runtime Precision",
                )
                seed = gr.Number(value=42, precision=0, label="Deterministic Seed")
                run_btn = gr.Button("Encode → Network Sim → Decode", variant="primary")

            with gr.Column():
                audio_out = gr.Audio(type="numpy", label="Reconstructed Speech (16 kHz)")
                stats_md = gr.Markdown(label="Diagnostics")
                plot_out = gr.Plot(label="Waveform & Log-Mel Comparison")

        run_btn.click(
            fn=_handle,
            inputs=[
                audio_in,
                stages,
                loss_pct,
                burst_enabled,
                jitter_ms,
                reorder_pct,
                plc_mode,
                precision,
                seed,
            ],
            outputs=[audio_out, stats_md, plot_out],
        )

        if example_wavs:
            gr.Examples(
                examples=[[str(p)] for p in example_wavs],
                inputs=[audio_in],
                label="Bundled LibriSpeech test-clean Examples",
            )

    return demo


if __name__ == "__main__":
    build_demo().launch(ssr_mode=False)
