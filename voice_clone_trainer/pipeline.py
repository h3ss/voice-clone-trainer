"""End-to-end dataset preparation pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol, Sequence

from .adapters import LJSpeechAdapter, get_adapter
from .audio import clip_audio
from .clean import AudioCleaner, diarize_audio
from .dataset import discover_audio, read_sidecar_transcript
from .models import PreparedClip


class Transcriber(Protocol):
    def transcribe(self, audio_path: Path) -> str: ...


def split_transcript(text: str) -> list[str]:
    """Split a transcript into sentence-like pieces for clipped audio."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if part.strip()]


def distribute_transcript(transcript: str, clips: Sequence) -> list[str]:
    """Allocate transcript sentences across clips when their counts differ."""
    pieces = split_transcript(transcript)
    if not pieces:
        return [transcript] * len(clips)
    groups: list[list[str]] = [[] for _ in clips]
    for index, piece in enumerate(pieces):
        clip_index = min(index * len(clips) // len(pieces), len(clips) - 1)
        groups[clip_index].append(piece)
    for index, group in enumerate(groups):
        if not group:
            groups[index] = [pieces[min(index, len(pieces) - 1)]]
    return [" ".join(group) for group in groups]


def _infer_source(audio_path: Path, input_path: Path) -> str | None:
    if not input_path.is_dir():
        return None
    try:
        relative = audio_path.relative_to(input_path)
    except ValueError:
        return None
    return relative.parts[0] if len(relative.parts) > 1 else None


def _transcripts_for_clips(
    clips: Sequence,
    transcript: str | None,
    transcriber: Transcriber | None,
    source_path: Path,
) -> list[str]:
    if transcriber is not None and (transcript is None or len(clips) > 1):
        return [transcriber.transcribe(clip.path) for clip in clips]
    if transcript is None:
        raise ValueError(
            f"No transcript for {source_path}; provide a same-stem .txt file or a transcriber"
        )
    if len(clips) == 1:
        return [transcript]
    return distribute_transcript(transcript, clips)


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    adapter: str | LJSpeechAdapter = "ljspeech",
    max_seconds: float = 10.0,
    sample_rate: int | None = 22050,
    transcriber: Transcriber | None = None,
    source: str | None = None,
    cleaner: AudioCleaner | None = None,
    diarizer=None,
    diarization_speaker: str | None = None,
    min_silence_ms: int = 300,
    silence_threshold_db: float = -45.0,
) -> list[PreparedClip]:
    """Prepare audio clips and write model-specific training metadata."""
    input_root = Path(input_path)
    output = Path(output_dir)
    audio_files = discover_audio(input_root)
    adapter_writer = get_adapter(adapter) if isinstance(adapter, str) else adapter
    clips_dir = output / "clips"
    prepared: list[PreparedClip] = []

    for audio_path in audio_files:
        transcript = read_sidecar_transcript(audio_path)
        source_name = source or _infer_source(audio_path, input_root)
        source_for_clips = audio_path
        if diarizer is not None and diarization_speaker is not None:
            source_for_clips = diarize_audio(
                audio_path,
                output / "diarized",
                diarizer,
                diarization_speaker,
                sample_rate=sample_rate or 16000,
            ).path
        if cleaner is not None:
            source_for_clips = cleaner.clean(source_for_clips, output / "cleaned").path
        audio_clips = clip_audio(
            source_for_clips,
            clips_dir,
            max_seconds=max_seconds,
            sample_rate=sample_rate,
            min_silence_ms=min_silence_ms,
            silence_threshold_db=silence_threshold_db,
        )
        texts = _transcripts_for_clips(audio_clips, transcript, transcriber, audio_path)
        for audio_clip, text in zip(audio_clips, texts):
            prepared.append(
                PreparedClip(
                    path=audio_clip.path,
                    text=text,
                    source_path=audio_clip.source_path,
                    duration_seconds=audio_clip.duration_seconds,
                    source=source_name,
                )
            )

    output.mkdir(parents=True, exist_ok=True)
    with (output / "clips.jsonl").open("w", encoding="utf-8") as handle:
        for clip in prepared:
            handle.write(json.dumps({
                "path": str(clip.path),
                "text": clip.text,
                "source_path": str(clip.source_path),
                "duration_seconds": clip.duration_seconds,
                "source": clip.source,
            }) + "\n")
    adapter_writer.write(prepared, output)
    return prepared
