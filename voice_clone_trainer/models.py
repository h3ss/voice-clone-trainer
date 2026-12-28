"""Shared data structures for prepared training clips."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreparedClip:
    """One audio snippet and the transcript used for training."""

    path: Path
    text: str
    source_path: Path
    duration_seconds: float
    source: str | None = None
