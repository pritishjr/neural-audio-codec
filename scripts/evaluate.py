import argparse
import json
from pathlib import Path

from rvq_codec.evaluation.evaluate import evaluate_checkpoint, save_eval_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stream-VQ checkpoint across RVQ stages.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to eval manifest JSON.")
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=None,
        help="Active RVQ stage counts to evaluate (default: 1..N).",
    )
    parser.add_argument(
        "--max-utterances",
        type=int,
        default=None,
        help="Optional cap on utterances for quick spot checks.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save JSON report.",
    )
    parser.add_argument(
        "--save-audio-dir",
        type=Path,
        default=None,
        help="Optional directory to save sample original/reconstructed WAVs.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/mps/cuda).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = evaluate_checkpoint(
        args.checkpoint,
        args.manifest,
        stages=args.stages,
        device=args.device,
        max_utterances=args.max_utterances,
        save_audio_dir=args.save_audio_dir,
    )
    if args.output_json is not None:
        save_eval_report(report, args.output_json)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
