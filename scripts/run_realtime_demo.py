import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from runtime.inference import ONNXCodecRuntime, Precision
from runtime.jitter_buffer.plc import PLCMode
from runtime.pipeline import (
    PipelineConfig,
    StreamReceiver,
    StreamSender,
    compute_latency_stats,
    read_wav_mono_16k,
    run_live_loopback,
    run_simulated_loopback,
    write_wav_mono_16k,
)
from runtime.transport.network_sim import NetworkSimConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream-VQ real-time UDP demo (two-process WAV loopback, live mic, or sweep)."
    )
    parser.add_argument(
        "--mode",
        choices=("loopback-wav", "sender", "receiver", "live-loopback", "impairment-sweep"),
        default="loopback-wav",
    )
    parser.add_argument("--artifact-dir", type=Path, required=True, help="Exported ONNX directory.")
    parser.add_argument("--input-wav", type=Path, default=None, help="16 kHz mono input WAV.")
    parser.add_argument("--output-wav", type=Path, default=None, help="Output reconstructed WAV.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50007)
    parser.add_argument("--num-frames", type=int, default=0, help="Receiver frame count.")
    parser.add_argument("--stages", type=int, default=8, help="Active RVQ stages (1..8).")
    parser.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    parser.add_argument("--plc", choices=("off", "v1", "v2"), default="v2")
    parser.add_argument("--jitter-depth", type=int, default=3)
    parser.add_argument("--duration", type=float, default=5.0, help="Live loopback duration (s).")
    parser.add_argument("--timestamps-out", type=Path, default=None)
    parser.add_argument("--port-file", type=Path, default=None)
    parser.add_argument(
        "--eval-metrics",
        action="store_true",
        help="Compute WB-PESQ and STOI on output audio (requires [train] extras).",
    )
    return parser.parse_args(argv)


def _make_config(args: argparse.Namespace) -> PipelineConfig:
    precision: Precision = args.precision
    plc_mode: PLCMode = args.plc
    return PipelineConfig(
        num_active_stages=args.stages,
        jitter_depth=args.jitter_depth,
        plc_mode=plc_mode,
        precision=precision,
    )


def _compute_quality(ref: Any, deg: Any, sr: int = 16000) -> dict[str, float]:
    from rvq_codec.evaluation.metrics import compute_stoi, compute_wb_pesq

    return {
        "wb_pesq": compute_wb_pesq(ref, deg, sample_rate=sr),
        "stoi": compute_stoi(ref, deg, sample_rate=sr),
    }


def _run_sender(args: argparse.Namespace, cfg: PipelineConfig) -> None:
    if args.input_wav is None:
        raise ValueError("--input-wav is required for --mode sender")
    rt = ONNXCodecRuntime(args.artifact_dir, precision=cfg.precision, num_threads=cfg.num_threads)
    wav = read_wav_mono_16k(args.input_wav, expected_sample_rate=rt.sample_rate)
    sender = StreamSender(rt, (args.host, args.port), config=cfg, realtime=True)
    try:
        ts = sender.send_waveform(wav)
    finally:
        sender.close()
    payload = {
        "frames_sent": sender.frames_sent,
        "encode_rtf": sender.encode_rtf,
        "timestamps_ns": {str(k): v for k, v in ts.items()},
    }
    if args.timestamps_out is not None:
        args.timestamps_out.write_text(json.dumps(payload), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))


def _run_receiver(args: argparse.Namespace, cfg: PipelineConfig) -> None:
    if args.num_frames < 1:
        raise ValueError("--num-frames >= 1 is required for --mode receiver")
    rt = ONNXCodecRuntime(args.artifact_dir, precision=cfg.precision, num_threads=cfg.num_threads)
    receiver = StreamReceiver(rt, bind_addr=(args.host, args.port), config=cfg)
    if args.port_file is not None:
        tmp_port = args.port_file.with_suffix(".tmp")
        tmp_port.write_text(str(receiver.local_addr[1]), encoding="utf-8")
        tmp_port.replace(args.port_file)
    try:
        audio, ts = receiver.receive_frames(args.num_frames, realtime=True)
    finally:
        receiver.close()
    if args.output_wav is not None:
        write_wav_mono_16k(args.output_wav, audio, sample_rate=rt.sample_rate)
    jb = receiver.jitter_buffer.stats
    payload = {
        "frames_played": receiver.frames_played,
        "frames_decoded": receiver.frames_decoded,
        "plc_invocations": receiver.plc.plc_invocations,
        "parse_errors": receiver.receiver.counters.parse_errors,
        "dropped_late": jb.dropped_late,
        "dropped_duplicate": jb.dropped_duplicate,
        "dropped_overflow": jb.dropped_overflow,
        "underruns": receiver.underruns,
        "decode_rtf": receiver.decode_rtf,
        "timestamps_ns": {str(k): v for k, v in ts.items()},
    }
    if args.timestamps_out is not None:
        args.timestamps_out.write_text(json.dumps(payload), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))


def _run_two_process_wav_loopback(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    if args.input_wav is None:
        raise ValueError("--input-wav is required for --mode loopback-wav")
    manifest = json.loads((args.artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    sample_rate = int(manifest["sample_rate"])
    hop = int(manifest["hop"])
    frame_ms = (hop / float(sample_rate)) * 1000.0
    wav = read_wav_mono_16k(args.input_wav, expected_sample_rate=sample_rate)
    if wav.size == 0:
        raise ValueError(f"{args.input_wav}: input WAV must be non-empty")
    num_frames = (wav.size + hop - 1) // hop

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        port_file = tmp_dir / "port.txt"
        send_ts_file = tmp_dir / "send.json"
        recv_ts_file = tmp_dir / "recv.json"
        out_wav = args.output_wav or (tmp_dir / "out.wav")

        recv_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "receiver",
            "--artifact-dir",
            str(args.artifact_dir),
            "--host",
            args.host,
            "--port",
            "0",
            "--num-frames",
            str(num_frames),
            "--stages",
            str(cfg.num_active_stages),
            "--precision",
            cfg.precision,
            "--plc",
            cfg.plc_mode,
            "--jitter-depth",
            str(cfg.jitter_depth),
            "--output-wav",
            str(out_wav),
            "--port-file",
            str(port_file),
            "--timestamps-out",
            str(recv_ts_file),
        ]
        recv_proc = subprocess.Popen(recv_cmd)
        try:
            deadline = time.monotonic() + 10.0
            while not port_file.exists() and time.monotonic() < deadline:
                if recv_proc.poll() is not None:
                    raise RuntimeError(f"Receiver exited early with code {recv_proc.returncode}")
                time.sleep(0.02)
            if not port_file.exists():
                raise TimeoutError("Timed out waiting for receiver UDP port")
            bound_port = int(port_file.read_text(encoding="utf-8").strip())

            send_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--mode",
                "sender",
                "--artifact-dir",
                str(args.artifact_dir),
                "--input-wav",
                str(args.input_wav),
                "--host",
                args.host,
                "--port",
                str(bound_port),
                "--stages",
                str(cfg.num_active_stages),
                "--precision",
                cfg.precision,
                "--timestamps-out",
                str(send_ts_file),
            ]
            subprocess.run(send_cmd, check=True)
            recv_code = recv_proc.wait(timeout=max(10.0, num_frames * 0.03 + 5.0))
            if recv_code != 0:
                raise RuntimeError(f"Receiver failed with exit code {recv_code}")
        finally:
            if recv_proc.poll() is None:
                recv_proc.terminate()
                try:
                    recv_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    recv_proc.kill()
                    recv_proc.wait(timeout=2.0)

        send_data = json.loads(send_ts_file.read_text(encoding="utf-8"))
        recv_data = json.loads(recv_ts_file.read_text(encoding="utf-8"))
        send_ns = {int(k): int(v) for k, v in send_data["timestamps_ns"].items()}
        recv_ns = {int(k): int(v) for k, v in recv_data["timestamps_ns"].items()}
        latency = compute_latency_stats(send_ns, recv_ns, frame_accumulation_ms=frame_ms)

        summary: dict[str, Any] = {
            "frames_sent": send_data["frames_sent"],
            "frames_played": recv_data["frames_played"],
            "frames_decoded": recv_data["frames_decoded"],
            "plc_invocations": recv_data["plc_invocations"],
            "parse_errors": recv_data["parse_errors"],
            "dropped_late": recv_data["dropped_late"],
            "dropped_duplicate": recv_data["dropped_duplicate"],
            "underruns": recv_data["underruns"],
            "encode_rtf": send_data["encode_rtf"],
            "decode_rtf": recv_data["decode_rtf"],
            "latency": {
                "count": latency.count,
                "mean_ms": latency.mean_ms,
                "p50_ms": latency.p50_ms,
                "p95_ms": latency.p95_ms,
                "max_ms": latency.max_ms,
            },
        }
        if args.eval_metrics:
            deg = read_wav_mono_16k(out_wav, expected_sample_rate=sample_rate)[: wav.size]
            summary["quality"] = _compute_quality(wav, deg, sr=sample_rate)
        return summary


def _run_impairment_sweep(args: argparse.Namespace, cfg: PipelineConfig) -> dict[str, Any]:
    if args.input_wav is None:
        raise ValueError("--input-wav is required for --mode impairment-sweep")
    rt = ONNXCodecRuntime(args.artifact_dir, precision=cfg.precision, num_threads=cfg.num_threads)
    wav = read_wav_mono_16k(args.input_wav, expected_sample_rate=rt.sample_rate)
    results: dict[str, Any] = {}
    for loss_pct in (0, 5, 15):
        out, stats = run_simulated_loopback(
            wav,
            rt,
            config=cfg,
            sim_config=NetworkSimConfig(loss_rate=loss_pct / 100.0, jitter_ms=10.0, seed=42),
        )
        entry: dict[str, Any] = stats.to_dict()
        if args.eval_metrics:
            entry["quality"] = _compute_quality(wav, out, sr=rt.sample_rate)
        results[f"loss_{loss_pct}pct"] = entry
    return results


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = _make_config(args)
    if args.mode == "sender":
        _run_sender(args, cfg)
    elif args.mode == "receiver":
        _run_receiver(args, cfg)
    elif args.mode == "live-loopback":
        stats = run_live_loopback(args.artifact_dir, duration_s=args.duration, config=cfg)
        print(json.dumps(stats.to_dict(), indent=2))
    elif args.mode == "impairment-sweep":
        print(json.dumps(_run_impairment_sweep(args, cfg), indent=2))
    else:
        print(json.dumps(_run_two_process_wav_loopback(args, cfg), indent=2))


if __name__ == "__main__":
    main()
