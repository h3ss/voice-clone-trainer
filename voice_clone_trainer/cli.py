"""Command-line interface for voice cloning dataset preparation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .adapters import LJSpeechAdapter, OmniVoiceAdapter, PiperAdapter, StyleTTS2Adapter, espeak_phonemizer
from .clean import AudioCleaner, PyannoteDiarizer
from .dashboard import serve_dashboard
from .pipeline import prepare_dataset
from .review import ReviewSampleGenerator
from .runtime import TrainingRun, choose_batch_size, read_gpu_memory
from .transcribe import CohereTranscriber, FasterWhisperTranscriber


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-clone")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare audio and transcripts for TTS training")
    prepare.add_argument("input", help="Audio file or directory")
    prepare.add_argument("output", help="Output directory")
    prepare.add_argument("--adapter", choices=("ljspeech", "piper", "styletts2", "omnivoice"), default="ljspeech")
    prepare.add_argument("--omnivoice-repo", default="~/OmniVoice")
    prepare.add_argument("--tokenizer-path", default="bosonai/higgs-audio-v2-tokenizer")
    prepare.add_argument("--language-id", default="en")
    prepare.add_argument("--phonemize", action="store_true", help="Phonemize StyleTTS2 text with eSpeak-ng")
    prepare.add_argument("--max-seconds", type=float, default=10.0)
    prepare.add_argument("--sample-rate", type=int)
    prepare.add_argument("--source", help="Optional source label for all clips")
    prepare.add_argument(
        "--transcriber",
        choices=("none", "faster-whisper", "cohere"),
        default="none",
        help="ASR backend for clips without a sidecar transcript",
    )
    prepare.add_argument("--whisper-model", default="small.en")
    prepare.add_argument("--device", default="auto")
    prepare.add_argument("--cohere-host", default="10.250.42.226")
    prepare.add_argument("--cohere-port", type=int, default=10302)
    prepare.add_argument("--cohere-language", default="auto")
    prepare.add_argument("--clean", action="store_true", help="Reduce noise and trim edge silence")
    prepare.add_argument("--normalize", action="store_true", help="Normalize cleaned audio to -16 LUFS")
    prepare.add_argument("--diarize-speaker", help="Keep only this pyannote speaker label")
    train = commands.add_parser("train", help="Build or run a model-specific training command")
    train.add_argument("dataset", help="Prepared dataset directory")
    train.add_argument("output", help="Training run directory")
    train.add_argument("--adapter", choices=("piper", "styletts2", "omnivoice"), default="piper")
    train.add_argument("--styletts2-repo", default="~/StyleTTS2")
    train.add_argument("--styletts2-config", default="Configs/config_ft.yml")
    train.add_argument("--omnivoice-repo", default="~/OmniVoice")
    train.add_argument("--omnivoice-config")
    train.add_argument("--tokenizer-path", default="bosonai/higgs-audio-v2-tokenizer")
    train.add_argument("--language-id", default="en")
    train.add_argument("--sample-rate", type=int)
    train.add_argument("--language", default="en-us")
    train.add_argument("--voice-name", default="glados")
    train.add_argument("--warmstart-ckpt")
    train.add_argument("--resume-from", help="Resume optimizer and scheduler state from a checkpoint")
    train.add_argument("--max-epochs", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--save-freq", type=int, help="Checkpoint interval in epochs")
    train.add_argument("--eval-freq", type=int, help="OmniVoice evaluation interval in epochs")
    train.add_argument("--steps-per-epoch", type=int, default=1000, help="Scheduler steps per OmniVoice epoch")
    train.add_argument("--batch-tokens", type=int, default=8192, help="OmniVoice tokens per batch")
    train.add_argument("--num-workers", type=int, default=0, help="OmniVoice data-loader workers")
    train.add_argument("--attn-implementation", choices=("sdpa", "flex_attention"), default="sdpa")
    train.add_argument("--review-phrase", action="append", help="Override a review phrase; repeat for multiple samples")
    train.add_argument("--auto-gpu", action="store_true", help="Choose batch size from free VRAM")
    train.add_argument("--gpu-device", type=int, default=0)
    train.add_argument("--review-gpu-device", type=int, help="GPU used for checkpoint review inference")
    train.add_argument("--memory-reserve-mib", type=int, default=2048)
    train.add_argument("--memory-per-batch-mib", type=int, default=1024)
    train.add_argument("--max-batch-size", type=int, default=16)
    train.add_argument("--monitor-interval", type=float, default=5.0)
    train.add_argument("--cpu-threads", type=int, default=4)
    train.add_argument("--dry-run", action="store_true", help="Print the command without running it")
    dashboard = commands.add_parser("dashboard", help="Serve the local training dashboard")
    dashboard.add_argument("run_dir", help="Training run directory")
    dashboard.add_argument("--host", default="0.0.0.0")
    dashboard.add_argument("--port", type=int, default=16007)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "dashboard":
        serve_dashboard(args.run_dir, host=args.host, port=args.port)
        return 0
    if args.command == "prepare":
        transcriber = None
        if args.transcriber == "faster-whisper":
            transcriber = FasterWhisperTranscriber(args.whisper_model, device=args.device)
        elif args.transcriber == "cohere":
            transcriber = CohereTranscriber(
                args.cohere_host,
                args.cohere_port,
                args.cohere_language,
            )
        sample_rate = args.sample_rate or (24000 if args.adapter in {"styletts2", "omnivoice"} else 22050)
        cleaner = AudioCleaner(sample_rate=sample_rate, normalize=args.normalize) if args.clean or args.normalize else None
        diarizer = PyannoteDiarizer() if args.diarize_speaker else None
        if args.adapter == "piper":
            adapter = PiperAdapter(sample_rate=sample_rate)
        elif args.adapter == "styletts2":
            phonemizer = espeak_phonemizer() if args.phonemize else None
            adapter = StyleTTS2Adapter(sample_rate=sample_rate, phonemizer=phonemizer)
        elif args.adapter == "omnivoice":
            adapter = OmniVoiceAdapter(
                sample_rate=sample_rate,
                language_id=args.language_id,
                repo=args.omnivoice_repo,
                tokenizer_path=args.tokenizer_path,
            )
        else:
            adapter = LJSpeechAdapter()
        clips = prepare_dataset(
            args.input,
            args.output,
            adapter=adapter,
            max_seconds=args.max_seconds,
            sample_rate=sample_rate,
            transcriber=transcriber,
            source=args.source,
            cleaner=cleaner,
            diarizer=diarizer,
            diarization_speaker=args.diarize_speaker,
        )
        print(f"Prepared {len(clips)} clips in {args.output}")
        return 0
    if args.command == "train":
        sample_rate = args.sample_rate or (24000 if args.adapter in {"styletts2", "omnivoice"} else 22050)
        batch_size = args.batch_size
        if args.auto_gpu:
            memory = read_gpu_memory(args.gpu_device)
            batch_size = choose_batch_size(
                memory.free_mib,
                reserve_mib=args.memory_reserve_mib,
                memory_per_batch_mib=args.memory_per_batch_mib,
                max_batch=args.max_batch_size,
            )
            print(
                f"Auto-selected batch size {batch_size} with {memory.free_mib} MiB free on GPU {args.gpu_device}"
            )
        if batch_size is None:
            batch_size = 8 if args.adapter == "styletts2" else 32
        if args.adapter == "styletts2":
            adapter = StyleTTS2Adapter(sample_rate=sample_rate)
            command = adapter.training_command(
                args.dataset,
                args.output,
                repo=args.styletts2_repo,
                config_path=args.styletts2_config,
                warmstart_ckpt=args.warmstart_ckpt,
                resume_from=args.resume_from,
                max_epochs=args.max_epochs,
                batch_size=batch_size,
                save_freq=args.save_freq or 1,
            )
        elif args.adapter == "omnivoice":
            adapter = OmniVoiceAdapter(
                sample_rate=sample_rate,
                language_id=args.language_id,
                repo=args.omnivoice_repo,
                tokenizer_path=args.tokenizer_path,
            )
            command = adapter.training_command(
                args.dataset,
                args.output,
                config_path=args.omnivoice_config,
                warmstart_ckpt=args.warmstart_ckpt,
                resume_from=args.resume_from,
                max_epochs=args.max_epochs,
                steps_per_epoch=args.steps_per_epoch,
                save_freq=args.save_freq or 5,
                eval_freq=args.eval_freq,
                batch_tokens=args.batch_tokens,
                max_batch_size=args.max_batch_size,
                attn_implementation=args.attn_implementation,
                num_workers=args.num_workers,
            )
        else:
            adapter = PiperAdapter(sample_rate=sample_rate, language=args.language, voice_name=args.voice_name)
            command = adapter.training_command(
                args.dataset,
                args.output,
                warmstart_ckpt=args.warmstart_ckpt,
                max_epochs=args.max_epochs,
                batch_size=batch_size,
                accelerator="gpu" if args.auto_gpu else None,
                devices=1 if args.auto_gpu else None,
                length_bucketing=args.auto_gpu,
            )
        if args.resume_from:
            if args.warmstart_ckpt:
                raise ValueError("Use either --warmstart-ckpt or --resume-from, not both")
            if args.adapter not in {"styletts2", "omnivoice"}:
                command.extend(["--ckpt_path", args.resume_from])
        if args.dry_run:
            print(shlex.join(command))
            return 0
        review_generator = ReviewSampleGenerator(
            args.output,
            args.dataset,
            python_executable=sys.executable,
            adapter=args.adapter,
            styletts2_repo=args.styletts2_repo if args.adapter == "styletts2" else None,
            omnivoice_repo=args.omnivoice_repo if args.adapter == "omnivoice" else None,
            language_id=args.language_id if args.adapter == "omnivoice" else "en",
            phrases=args.review_phrase,
        )
        training_env = None
        if args.adapter == "omnivoice":
            repo = str(Path(args.omnivoice_repo).expanduser().resolve())
            pythonpath = repo + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
            training_env = {"PYTHONPATH": pythonpath}
        return TrainingRun(
            command,
            args.output,
            gpu_device=args.gpu_device,
            review_gpu_device=args.review_gpu_device,
            monitor_interval=args.monitor_interval,
            cpu_threads=args.cpu_threads,
            review_generator=review_generator,
            env=training_env,
        ).run()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
