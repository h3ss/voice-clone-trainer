"""Output adapters for TTS training frameworks."""

from __future__ import annotations

import os
import json
import re
import sys
from pathlib import Path
from typing import Callable, Sequence

import yaml

from .models import PreparedClip


def _normalize_learning_rates(config: dict) -> None:
    """Keep scientific-notation learning rates numeric when YAML reloads JSON."""
    params = config.get("optimizer_params")
    if not isinstance(params, dict):
        return
    for key in ("lr", "bert_lr", "ft_lr"):
        value = params.get(key)
        if isinstance(value, str):
            try:
                params[key] = float(value)
            except ValueError:
                pass


def _yaml_compatible_json(config: dict) -> str:
    """Write JSON numbers in a form PyYAML 1.1 also reads as floats."""
    text = json.dumps(config, indent=2) + "\n"
    return re.sub(
        r"(?P<prefix>:\s*)(?P<mantissa>-?\d+)(?P<exponent>[eE][-+]?\d+)",
        lambda match: (
            match.group("prefix") + match.group("mantissa") + ".0" + match.group("exponent")
        ),
        text,
    )


def normalize_text(text: str) -> str:
    """Normalize transcript text for line-oriented TTS metadata formats."""
    return " ".join(text.replace("|", "/").split())


def espeak_phonemizer(language: str = "en-us") -> Callable[[str], str]:
    """Return an IPA phonemizer using Piper's bundled eSpeak-ng bridge."""
    from piper_tts.phonemize_espeak import EspeakPhonemizer

    backend = EspeakPhonemizer()

    def phonemize(text: str) -> str:
        sentences = backend.phonemize(language, text)
        return " ".join("".join(sentence) for sentence in sentences)

    return phonemize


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


class StyleTTS2Adapter(LJSpeechAdapter):
    """Write StyleTTS2's ``file|text|speaker`` training lists."""

    def __init__(
        self,
        sample_rate: int = 24000,
        speaker_id: int = 0,
        phonemizer: Callable[[str], str] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.speaker_id = speaker_id
        self.phonemizer = phonemizer

    def write(self, clips: Sequence[PreparedClip], output_dir: str | Path) -> Path:
        super().write(clips, output_dir)
        destination = Path(output_dir)
        if len(clips) > 1:
            split = max(1, int(len(clips) * 0.9))
            train_clips, val_clips = clips[:split], clips[split:]
        else:
            train_clips = val_clips = clips

        def prepare_text(text: str) -> str:
            normalized = normalize_text(text)
            return self.phonemizer(normalized) if self.phonemizer else normalized

        def lines(selected: Sequence[PreparedClip]) -> str:
            result = []
            for clip in selected:
                relative_path = Path(os.path.relpath(clip.path, destination)).as_posix()
                result.append(f"{relative_path}|{prepare_text(clip.text)}|{self.speaker_id}\n")
            return "".join(result)

        train_list = destination / "train_list.txt"
        train_list.write_text(lines(train_clips), encoding="utf-8")
        (destination / "val_list.txt").write_text(lines(val_clips), encoding="utf-8")
        from .review import REVIEW_PHRASE_CANDIDATES
        (destination / "OOD_texts.txt").write_text(
            "\n".join(prepare_text(text) for text in REVIEW_PHRASE_CANDIDATES) + "\n", encoding="utf-8"
        )
        return train_list

    def training_command(
        self,
        dataset_dir: str | Path,
        output_dir: str | Path,
        *,
        repo: str | Path,
        config_path: str | Path,
        warmstart_ckpt: str | Path | None = None,
        resume_from: str | Path | None = None,
        max_epochs: int | None = None,
        batch_size: int = 8,
    ) -> list[str]:
        """Build a StyleTTS2 finetuning command with a run-specific config."""
        repo_path = Path(repo).expanduser().resolve()
        dataset = Path(dataset_dir).expanduser().resolve()
        run = Path(output_dir).expanduser().resolve()
        source_config = Path(config_path).expanduser()
        if not source_config.is_absolute():
            source_config = repo_path / source_config
        config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"StyleTTS2 config must contain a mapping: {source_config}")

        # StyleTTS2 squeezes style tensors, which removes the batch dimension at size 1.
        batch_size = max(2, batch_size)
        config["log_dir"] = str(run / "Models")
        config["batch_size"] = batch_size
        # Review generation needs a checkpoint from every epoch.
        config["save_freq"] = 1
        if max_epochs is not None:
            config["epochs"] = max_epochs
        if warmstart_ckpt is not None:
            config["pretrained_model"] = str(Path(warmstart_ckpt).expanduser().resolve())
            config["second_stage_load_pretrained"] = True
        if resume_from is not None:
            config["pretrained_model"] = str(Path(resume_from).expanduser().resolve())
            config["second_stage_load_pretrained"] = True
            config["load_only_params"] = False
        data_params = config.setdefault("data_params", {})
        data_params.update({
            "train_data": str(dataset / "train_list.txt"),
            "val_data": str(dataset / "val_list.txt"),
            "root_path": str(dataset),
            "OOD_data": str(dataset / "OOD_texts.txt"),
        })
        config.setdefault("preprocess_params", {})["sr"] = self.sample_rate
        for key in ("F0_path", "ASR_config", "ASR_path", "PLBERT_dir"):
            value = config.get(key)
            if value and not os.path.isabs(value):
                config[key] = str(repo_path / value)

        run.mkdir(parents=True, exist_ok=True)
        _normalize_learning_rates(config)
        run_config = run / "styletts2_config.json"
        run_config.write_text(_yaml_compatible_json(config), encoding="utf-8")
        return [
            sys.executable,
            str(repo_path / "train_finetune.py"),
            "--config_path",
            str(run_config),
        ]


ADAPTERS = {"ljspeech": LJSpeechAdapter, "piper": PiperAdapter, "styletts2": StyleTTS2Adapter}


def get_adapter(name: str) -> LJSpeechAdapter:
    """Instantiate a registered dataset adapter by name."""
    try:
        return ADAPTERS[name]()
    except KeyError as error:
        raise ValueError(f"Unknown adapter {name!r}; choose from {sorted(ADAPTERS)}") from error
