"""Command-line interface for voice cloning dataset preparation."""

from __future__ import annotations

import argparse
import shlex
import subprocess

from .adapters import LJSpeechAdapter, PiperAdapter
from .pipeline import prepare_dataset
from .transcribe import FasterWhisperTranscriber


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-clone")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare audio and transcripts for TTS training")
    prepare.add_argument("input", help="Audio file or directory")
    prepare.add_argument("output", help="Output directory")
    prepare.add_argument("--adapter", choices=("ljspeech", "piper"), default="ljspeech")
    prepare.add_argument("--max-seconds", type=float, default=10.0)
    prepare.add_argument("--sample-rate", type=int, default=22050)
    prepare.add_argument("--source", help="Optional source label for all clips")
    prepare.add_argument(
        "--transcriber",
        choices=("none", "faster-whisper"),
        default="none",
        help="ASR backend for clips without a sidecar transcript",
    )
    prepare.add_argument("--whisper-model", default="small.en")
    prepare.add_argument("--device", default="auto")
    train = commands.add_parser("train", help="Build or run a model-specific training command")
    train.add_argument("dataset", help="Prepared dataset directory")
    train.add_argument("output", help="Training run directory")
    train.add_argument("--adapter", choices=("piper",), default="piper")
    train.add_argument("--sample-rate", type=int, default=22050)
    train.add_argument("--language", default="en-us")
    train.add_argument("--warmstart-ckpt")
    train.add_argument("--max-epochs", type=int)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--dry-run", action="store_true", help="Print the command without running it")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        transcriber = None
        if args.transcriber == "faster-whisper":
            transcriber = FasterWhisperTranscriber(args.whisper_model, device=args.device)
        adapter = (
            PiperAdapter(sample_rate=args.sample_rate)
            if args.adapter == "piper"
            else LJSpeechAdapter()
        )
        clips = prepare_dataset(
            args.input,
            args.output,
            adapter=adapter,
            max_seconds=args.max_seconds,
            sample_rate=args.sample_rate,
            transcriber=transcriber,
            source=args.source,
        )
        print(f"Prepared {len(clips)} clips in {args.output}")
        return 0
    if args.command == "train":
        adapter = PiperAdapter(sample_rate=args.sample_rate, language=args.language)
        command = adapter.training_command(
            args.dataset,
            args.output,
            warmstart_ckpt=args.warmstart_ckpt,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
        )
        if args.dry_run:
            print(shlex.join(command))
            return 0
        subprocess.run(command, check=True)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
