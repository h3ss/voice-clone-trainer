"""Dataset discovery and transcript helpers."""

from __future__ import annotations

from pathlib import Path
import re

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus"}


def discover_audio(input_path: str | Path) -> list[Path]:
    """Return supported audio files below input_path in deterministic order."""
    root = Path(input_path)
    if root.is_file():
        if root.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio format: {root.suffix}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS),
        key=lambda path: str(path),
    )


def read_sidecar_transcript(audio_path: str | Path) -> str | None:
    """Read a same-stem .txt transcript, if one exists."""
    audio = Path(audio_path)
    for candidate in (audio.with_suffix(".txt"), audio.with_suffix(".transcript.txt")):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()
    return None


def safe_filename(name: str) -> str:
    """Convert an untrusted dataset filename to a safe local filename."""
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("_")
    return value or "audio"
