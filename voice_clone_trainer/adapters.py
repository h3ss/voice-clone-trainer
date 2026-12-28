"""Output adapters for TTS training frameworks."""

from __future__ import annotations

import os
import json
import sys
from pathlib import Path
from typing import Sequence

from .models import PreparedClip


def normalize_text(text: str) -> str:
    """Normalize transcript text for line-oriented TTS metadata formats."""
    return " ".join(text.replace("|", "/").split())


class LJSpeechAdapter:
    """Write the standard LJSpeech ``metadata.csv`` format."""

    def write(self, clips: Sequence[PreparedClip], output_dir: str | Path) -> Path:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        metadata = destination / "metadata.csv"
        lines = []
        for clip in clips:
            relative_path = Path(os.path.relpath(clip.path, destination)).as_posix()
            lines.append(f"{relative_path}|{normalize_text(clip.text)}\n")
        metadata.write_text("".join(lines), encoding="utf-8")
        return metadata


class PiperAdapter(LJSpeechAdapter):
    """Write LJSpeech metadata plus a Piper training configuration."""

    def __init__(self, sample_rate: int = 22050, language: str = "en-us", voice_name: str = "glados") -> None:
        self.sample_rate = sample_rate
        self.language = language
        self.voice_name = voice_name

    def write(self, clips: Sequence[PreparedClip], output_dir: str | Path) -> Path:
        metadata = super().write(clips, output_dir)
        destination = Path(output_dir)
        (destination / "piper_config.json").write_text(
            json.dumps({
                "dataset_format": "ljspeech",
                "sample_rate": self.sample_rate,
                "language": self.language,
                "single_speaker": True,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        return metadata

    def training_command(
        self,
        dataset_dir: str | Path,
        output_dir: str | Path,
        *,
        warmstart_ckpt: str | Path | None = None,
        max_epochs: int | None = None,
        batch_size: int = 32,
        accelerator: str | None = None,
        devices: int | None = None,
        length_bucketing: bool = False,
    ) -> list[str]:
        """Build a command for the current OHF-Voice Piper trainer."""
        dataset = Path(dataset_dir)
        run = Path(output_dir)
        command = [
            sys.executable, "-m", "piper_tts.train", "fit",
            "--data.voice_name", self.voice_name,
            "--data.csv_path", str(dataset / "metadata.csv"),
            "--data.audio_dir", str(dataset),
            "--model.sample_rate", str(self.sample_rate),
            "--data.espeak_voice", self.language,
            "--data.cache_dir", str(run / "cache"),
            "--data.config_path", str(run / "config.json"),
            "--data.batch_size", str(batch_size),
            "--trainer.default_root_dir", str(run),
        ]
        if accelerator is not None:
            command.extend(["--trainer.accelerator", accelerator])
        if devices is not None:
            command.extend(["--trainer.devices", str(devices)])
        if length_bucketing:
            command.extend(["--data.length_bucketing", "true"])
        if warmstart_ckpt is not None:
            command.extend(["--model.warmstart_ckpt", str(warmstart_ckpt)])
        if max_epochs is not None:
            command.extend(["--trainer.max_epochs", str(max_epochs)])
        return command


ADAPTERS = {"ljspeech": LJSpeechAdapter, "piper": PiperAdapter}


def get_adapter(name: str) -> LJSpeechAdapter:
    """Instantiate a registered dataset adapter by name."""
    try:
        return ADAPTERS[name]()
    except KeyError as error:
        raise ValueError(f"Unknown adapter {name!r}; choose from {sorted(ADAPTERS)}") from error
