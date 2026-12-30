"""Generate fixed review phrases whenever a training checkpoint is saved."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence


REVIEW_PHRASE_CANDIDATES = (
    "The quick brown fox jumps over the lazy dog.",
    "This sentence was written specifically for voice evaluation.",
    "Hello, I am ready to begin a new test.",
    "Aperture Science laboratories, est. 2008.",
    "The future is waiting for you.",
    "Can you hear me now?",
    "This is not part of the training transcript.",
)


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def _training_texts(dataset_dir: Path) -> set[str]:
    metadata = dataset_dir / "metadata.csv"
    if not metadata.exists():
        return set()
    texts = set()
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle, delimiter="|"):
            if row:
                texts.add(_normalized(row[-1]))
    return texts


def select_review_phrases(
    dataset_dir: str | Path,
    candidates: Sequence[str] = REVIEW_PHRASE_CANDIDATES,
) -> list[str]:
    """Choose three phrases that do not occur in the training metadata."""
    existing = _training_texts(Path(dataset_dir))
    selected = [phrase for phrase in candidates if _normalized(phrase) not in existing]
    if len(selected) < 3:
        raise ValueError("Need at least three review phrases outside the training data")
    return selected[:3]


def _checkpoint_step(checkpoint: Path) -> int | None:
    """Read the trainer step without making checkpoint metadata mandatory."""
    match = re.search(r"checkpoint-epoch-(\d+)", checkpoint.name)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:epoch|step)=(\d+)", checkpoint.name)
    if match:
        return int(match.group(1))
    match = re.search(r"(?P<prefix>epochs?)_2nd_(?P<number>\d+)", checkpoint.name)
    if match:
        epoch = int(match.group("number"))
        return epoch + 1 if match.group("prefix").lower() == "epoch" else epoch
    try:
        import torch

        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("global_step", "epoch"):
        value = data.get(key)
        if isinstance(value, int):
            return value
    return None


def _first_reference_audio(dataset_dir: Path) -> Path | None:
    metadata = dataset_dir / "metadata.csv"
    if metadata.is_file():
        with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle, delimiter="|"):
                if row:
                    candidate = Path(row[0])
                    if not candidate.is_absolute():
                        candidate = dataset_dir / candidate
                    if candidate.is_file():
                        return candidate
    clips = dataset_dir / "clips"
    if clips.is_dir():
        return next((path for path in sorted(clips.glob("*.wav")) if path.is_file()), None)
    return None


def _first_reference_text(dataset_dir: Path) -> str:
    metadata = dataset_dir / "metadata.csv"
    if metadata.is_file():
        with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle, delimiter="|"):
                if len(row) >= 2:
                    return row[-2] if len(row) >= 3 else row[-1]
    return ""


class ReviewSampleGenerator:
    """Run Piper inference against a newly saved checkpoint."""

    def __init__(
        self,
        run_dir: str | Path,
        dataset_dir: str | Path,
        *,
        python_executable: str,
        phrases: Sequence[str] | None = None,
        runner: Callable[[Sequence[str], str], None] | None = None,
        env: dict[str, str] | None = None,
        adapter: str = "piper",
        styletts2_repo: str | Path | None = None,
        omnivoice_repo: str | Path | None = None,
        language_id: str = "en",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.dataset_dir = Path(dataset_dir)
        self.python_executable = python_executable
        self.adapter = adapter
        self.styletts2_repo = (
            Path(styletts2_repo).expanduser().resolve() if styletts2_repo is not None else None
        )
        self.omnivoice_repo = (
            Path(omnivoice_repo).expanduser().resolve() if omnivoice_repo is not None else None
        )
        self.language_id = language_id
        self.phrases = list(phrases) if phrases is not None else select_review_phrases(self.dataset_dir)
        if len(self.phrases) < 3:
            raise ValueError("Review generation requires at least three phrases")
        self.env = env
        self.runner = runner or self._default_runner

    def _default_runner(self, command: Sequence[str], input_text: str) -> None:
        subprocess.run(
            list(command),
            input=input_text,
            capture_output=True,
            text=True,
            check=True,
            env=self.env,
        )

    def generate(self, checkpoint: str | Path) -> Path:
        checkpoint = Path(checkpoint)
        if self.adapter == "styletts2":
            config = self.run_dir / "styletts2_config.json"
        elif self.adapter == "omnivoice":
            config = self.run_dir / "train_config.json"
        else:
            config = self.run_dir / "config.json"
        if not checkpoint.exists() or not config.is_file():
            raise FileNotFoundError(f"Review generation needs a checkpoint and config: {checkpoint}, {config}")
        stamp = int(time.time() * 1000)
        output_dir = self.run_dir / "review_samples" / f"{checkpoint.stem}_{stamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.adapter == "styletts2":
            command = [
                self.python_executable,
                "-m",
                "voice_clone_trainer.styletts2_infer",
                "--checkpoint",
                str(checkpoint),
                "--config",
                str(config),
                "--output-dir",
                str(output_dir),
            ]
            if self.styletts2_repo is not None:
                command.extend(["--repo", str(self.styletts2_repo)])
            reference_audio = _first_reference_audio(self.dataset_dir)
            if reference_audio is not None:
                command.extend(["--reference-audio", str(reference_audio)])
        elif self.adapter == "omnivoice":
            command = [
                self.python_executable,
                "-m",
                "voice_clone_trainer.omnivoice_infer",
                "--checkpoint",
                str(checkpoint),
                "--output-dir",
                str(output_dir),
                "--language-id",
                self.language_id,
            ]
            reference_audio = _first_reference_audio(self.dataset_dir)
            if reference_audio is not None:
                command.extend(["--reference-audio", str(reference_audio)])
                command.extend(["--reference-text", _first_reference_text(self.dataset_dir)])
        else:
            command = [
                self.python_executable,
                "-m",
                "piper_tts.train.infer_torch",
                "--checkpoint",
                str(checkpoint),
                "--config",
                str(config),
                "--output-dir",
                str(output_dir),
            ]
        input_text = "".join(json.dumps({"text": phrase}) + "\n" for phrase in self.phrases)
        self.runner(command, input_text)
        files = sorted(output_dir.glob("*.wav"))
        if not files:
            raise RuntimeError(f"{self.adapter} inference produced no review audio in {output_dir}")
        manifest = {
            "adapter": self.adapter,
            "checkpoint": str(checkpoint),
            "step": _checkpoint_step(checkpoint),
            "phrases": self.phrases,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": [str(path) for path in files],
        }
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return output_dir
