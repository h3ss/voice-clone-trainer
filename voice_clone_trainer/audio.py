"""Audio loading and duration-based clipping for voice-cloning datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib

from pydub import AudioSegment
from pydub.silence import detect_nonsilent


@dataclass(frozen=True)
class AudioClip:
    """A prepared audio snippet and its source metadata."""

    path: Path
    source_path: Path
    duration_seconds: float


def _export_clip(audio: AudioSegment, path: Path, sample_rate: int | None) -> None:
    if sample_rate is not None:
        audio = audio.set_frame_rate(sample_rate)
    audio.set_sample_width(2).export(str(path), format="wav")


def clip_audio(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    max_seconds: float = 10.0,
    sample_rate: int | None = 22050,
    min_silence_ms: int = 300,
    silence_threshold_db: float = -45.0,
) -> list[AudioClip]:
    """Split one audio file into speech-preserving snippets no longer than max_seconds."""
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")

    source = Path(source_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_file(str(source))
    max_length = int(max_seconds * 1000)
    ranges = detect_nonsilent(
        audio,
        min_silence_len=min_silence_ms,
        silence_thresh=silence_threshold_db,
    )
    if not ranges:
        ranges = [(0, len(audio))]

    clip_ranges: list[tuple[int, int]] = []
    current_start: int | None = None
    current_end: int | None = None

    for start, end in ranges:
        if current_start is None or current_end is None:
            current_start, current_end = start, end
        elif end - current_start <= max_length:
            current_end = end
        else:
            clip_ranges.append((current_start, current_end))
            current_start, current_end = start, end

        while current_end - current_start > max_length:
            split_at = current_start + max_length
            clip_ranges.append((current_start, split_at))
            current_start = split_at

    if current_start is not None and current_end is not None:
        clip_ranges.append((current_start, current_end))

    clips: list[AudioClip] = []
    for index, (start, end) in enumerate(clip_ranges, start=1):
        if end <= start:
            continue
        clip = audio[start:end]
        path = destination / f"{source.stem}_clip_{index:04d}.wav"
        if path.exists():
            source_id = hashlib.sha1(str(source.resolve()).encode()).hexdigest()[:8]
            path = destination / f"{source.stem}_{source_id}_clip_{index:04d}.wav"
        _export_clip(clip, path, sample_rate)
        clips.append(
            AudioClip(
                path=path,
                source_path=source,
                duration_seconds=len(clip) / 1000.0,
            )
        )
    return clips
