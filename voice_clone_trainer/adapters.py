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
        save_freq: int = 1,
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

        # Allow the requested batch size while keeping it positive.
        batch_size = max(1, batch_size)
        config["log_dir"] = str(run / "Models")
        config["batch_size"] = batch_size
        # Review generation uses whatever checkpoints the trainer saves.
        config["save_freq"] = max(1, save_freq)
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


class OmniVoiceAdapter(LJSpeechAdapter):
    """Prepare OmniVoice JSONL data and build an epoch-controlled run."""

    def __init__(
        self,
        sample_rate: int = 24000,
        language_id: str = "en",
        repo: str | Path = "~/OmniVoice",
        tokenizer_path: str = "bosonai/higgs-audio-v2-tokenizer",
    ) -> None:
        self.sample_rate = sample_rate
        self.language_id = language_id
        self.repo = Path(repo).expanduser().resolve()
        self.tokenizer_path = tokenizer_path

    @staticmethod
    def _write_jsonl(path: Path, records: Sequence[dict]) -> None:
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )

    def _records(self, clips: Sequence[PreparedClip]) -> list[dict]:
        return [
            {
                "id": f"clip_{index:06d}",
                "audio_path": str(clip.path.expanduser().resolve()),
                "text": normalize_text(clip.text),
                "language_id": self.language_id,
            }
            for index, clip in enumerate(clips)
        ]

    def _write_splits(self, clips: Sequence[PreparedClip], destination: Path) -> None:
        records = self._records(clips)
        if len(records) > 1:
            split = max(1, int(len(records) * 0.9))
            train_records, dev_records = records[:split], records[split:]
        else:
            train_records = dev_records = records
        self._write_jsonl(destination / "omnivoice_train.jsonl", train_records)
        self._write_jsonl(destination / "omnivoice_dev.jsonl", dev_records)

    def write(self, clips: Sequence[PreparedClip], output_dir: str | Path) -> Path:
        metadata = super().write(clips, output_dir)
        self._write_splits(clips, Path(output_dir))
        return metadata

    def _ensure_jsonl(self, dataset: Path) -> None:
        train_path = dataset / "omnivoice_train.jsonl"
        dev_path = dataset / "omnivoice_dev.jsonl"
        if train_path.is_file() and dev_path.is_file():
            return
        metadata = dataset / "metadata.csv"
        if not metadata.is_file():
            raise FileNotFoundError(f"OmniVoice needs metadata.csv or JSONL splits: {dataset}")
        import csv

        clips = []
        with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle, delimiter="|"):
                if len(row) >= 2:
                    text = row[-2] if len(row) >= 3 else row[-1]
                    clips.append(PreparedClip(
                        dataset / row[0], text, dataset / row[0], 0.0
                    ))
        self._write_splits(clips, dataset)

    def training_command(
        self,
        dataset_dir: str | Path,
        output_dir: str | Path,
        *,
        config_path: str | Path | None = None,
        warmstart_ckpt: str | Path | None = None,
        resume_from: str | Path | None = None,
        max_epochs: int | None = None,
        steps_per_epoch: int = 1000,
        save_freq: int = 5,
        eval_freq: int | None = None,
        batch_tokens: int = 8192,
        max_batch_size: int = 64,
        attn_implementation: str = "sdpa",
        num_workers: int = 0,
    ) -> list[str]:
        dataset = Path(dataset_dir).expanduser().resolve()
        run = Path(output_dir).expanduser().resolve()
        run.mkdir(parents=True, exist_ok=True)
        self._ensure_jsonl(dataset)

        if config_path is not None:
            source = Path(config_path).expanduser()
            if not source.is_absolute():
                source = self.repo / source
            config = json.loads(source.read_text(encoding="utf-8"))
        else:
            default_config = self.repo / "examples/config/train_config_finetune_sdpa.json"
            config = json.loads(default_config.read_text(encoding="utf-8")) if default_config.is_file() else {}

        config.update({
            "attn_implementation": attn_implementation,
            "batch_tokens": max(1, batch_tokens),
            "max_batch_size": max(1, max_batch_size),
            "num_workers": max(0, num_workers),
            "save_steps": 1_000_000_000,
            "eval_steps": 1_000_000_000,
            "keep_last_n_checkpoints": -1,
        })
        if max_epochs is not None:
            config["max_epochs"] = max(1, max_epochs)
            config["steps"] = max(1, max_epochs) * max(1, steps_per_epoch)
        config["save_epoch_interval"] = max(1, save_freq)
        config["eval_epoch_interval"] = max(1, eval_freq or save_freq)
        if warmstart_ckpt is not None:
            config["init_from_checkpoint"] = str(Path(warmstart_ckpt).expanduser().resolve())
        if resume_from is not None:
            config["resume_from_checkpoint"] = str(Path(resume_from).expanduser().resolve())

        train_manifest = run / "tokenized/train/data.lst"
        dev_manifest = run / "tokenized/dev/data.lst"
        data_config = {
            "train": [{"language_id": self.language_id, "manifest_path": [str(train_manifest)]}],
            "dev": [{"language_id": self.language_id, "manifest_path": [str(dev_manifest)]}],
        }
        train_config_path = run / "train_config.json"
        data_config_path = run / "data_config.json"
        harness_config_path = run / "omnivoice_harness.json"
        train_config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        data_config_path.write_text(json.dumps(data_config, indent=2) + "\n", encoding="utf-8")
        harness_config = {
            "omnivoice_repo": str(self.repo),
            "tokenizer_path": self.tokenizer_path,
            "input_train_jsonl": str(dataset / "omnivoice_train.jsonl"),
            "input_dev_jsonl": str(dataset / "omnivoice_dev.jsonl"),
            "train_config": str(train_config_path),
            "data_config": str(data_config_path),
            "output_dir": str(run),
        }
        harness_config_path.write_text(json.dumps(harness_config, indent=2) + "\n", encoding="utf-8")
        return [sys.executable, "-m", "voice_clone_trainer.omnivoice_train", "--harness-config", str(harness_config_path)]


ADAPTERS = {"ljspeech": LJSpeechAdapter, "piper": PiperAdapter, "styletts2": StyleTTS2Adapter, "omnivoice": OmniVoiceAdapter}


def get_adapter(name: str) -> LJSpeechAdapter:
    """Instantiate a registered dataset adapter by name."""
    try:
        return ADAPTERS[name]()
    except KeyError as error:
        raise ValueError(f"Unknown adapter {name!r}; choose from {sorted(ADAPTERS)}") from error
