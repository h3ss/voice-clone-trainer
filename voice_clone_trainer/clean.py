"""Local audio cleaning and speaker-diarization helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pydub import AudioSegment


@dataclass(frozen=True)
class CleanedAudio:
    path: Path
    source_path: Path
    duration_seconds: float


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


def _output_path(destination: Path, source: Path, suffix: str = ".wav", label: str = "clean") -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{source.stem}_{label}{suffix}"
    if path.exists():
        source_id = hashlib.sha1(str(source.resolve()).encode()).hexdigest()[:8]
        path = destination / f"{source.stem}_{source_id}_{label}{suffix}"
    return path


def clean_audio(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    sample_rate: int = 16000,
    noise_reduction: bool = True,
    trim_silence: bool = True,
) -> CleanedAudio:
    """Reduce stationary noise, trim edge silence, and write mono PCM WAV."""
    source = Path(source_path)
    destination = Path(output_dir)
    output = _output_path(destination, source)
    filters: list[str] = []
    if noise_reduction:
        filters.append("afftdn=nr=12:nf=-25")
    if trim_silence:
        filters.extend([
            "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB",
            "areverse",
            "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB",
            "areverse",
        ])
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
    if filters:
        command.extend(["-af", ",".join(filters)])
    command.extend(["-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(output)])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg failed for {source}: {result.stderr.strip()}")
    audio = AudioSegment.from_file(str(output))
    return CleanedAudio(output, source, len(audio) / 1000.0)


def _loudnorm_measurement(source: Path) -> dict:
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(source), "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    blocks = re.findall(r"\{[^{}]*\}", result.stderr, re.S)
    if result.returncode or not blocks:
        raise RuntimeError(f"Could not measure loudness for {source}: {result.stderr[-1000:]}")
    return json.loads(blocks[-1])


def normalize_audio(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    sample_rate: int = 16000,
) -> CleanedAudio:
    """Normalize speech to -16 LUFS with a -1.5 dBTP true-peak ceiling."""
    source = Path(source_path)
    output = _output_path(Path(output_dir), source, label="normalized")
    measured = _loudnorm_measurement(source)
    loudnorm = (
        "loudnorm=I=-16:TP=-1.5:LRA=11:"
        f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
        f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
        f"offset={measured['target_offset']}:linear=true"
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-af", loudnorm, "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        # Very short clips can require dynamic rather than linear normalization.
        fallback_command = command.copy()
        fallback_command[fallback_command.index("-af") + 1] = loudnorm.replace("linear=true", "linear=false")
        result = subprocess.run(fallback_command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg loudness normalization failed for {source}: {result.stderr.strip()}")
    audio = AudioSegment.from_file(str(output))
    return CleanedAudio(output, source, len(audio) / 1000.0)


def select_speaker_turns(turns, speaker: str) -> list[SpeakerTurn]:
    """Select and chronologically order one speaker's diarization turns."""
    return sorted(
        (turn for turn in turns if turn.speaker == speaker),
        key=lambda turn: turn.start,
    )


def diarize_audio(
    source_path: str | Path,
    output_dir: str | Path,
    diarizer,
    speaker: str,
    *,
    sample_rate: int = 16000,
    padding_ms: int = 50,
) -> CleanedAudio:
    """Keep only the selected speaker's turns from a multi-speaker recording."""
    source = Path(source_path)
    turns = select_speaker_turns(diarizer.diarize(source), speaker)
    if not turns:
        raise ValueError(f"Speaker {speaker!r} was not found in {source}")
    audio = AudioSegment.from_file(str(source))
    pieces = []
    for turn in turns:
        start = max(0, int((turn.start * 1000) - padding_ms))
        end = min(len(audio), int((turn.end * 1000) + padding_ms))
        if end > start:
            pieces.append(audio[start:end])
    if not pieces:
        raise ValueError(f"Selected speaker turns are empty for {source}")
    combined = pieces[0]
    for piece in pieces[1:]:
        combined += piece
    output = _output_path(Path(output_dir), source)
    combined.set_frame_rate(sample_rate).set_sample_width(2).export(str(output), format="wav")
    return CleanedAudio(output, source, len(combined) / 1000.0)


class AudioCleaner:
    """Reusable cleaner suitable for the dataset preparation pipeline."""

    def __init__(self, *, sample_rate: int = 16000, noise_reduction: bool = True, trim_silence: bool = True, normalize: bool = False):
        self.sample_rate = sample_rate
        self.noise_reduction = noise_reduction
        self.trim_silence = trim_silence
        self.normalize = normalize

    def clean(self, source_path: str | Path, output_dir: str | Path) -> CleanedAudio:
        cleaned = clean_audio(
            source_path,
            output_dir,
            sample_rate=self.sample_rate,
            noise_reduction=self.noise_reduction,
            trim_silence=self.trim_silence,
        )
        if not self.normalize:
            return cleaned
        return normalize_audio(cleaned.path, output_dir, sample_rate=self.sample_rate)


class PyannoteDiarizer:
    """Lazy pyannote adapter; model weights are downloaded locally on first use."""

    def __init__(self, model: str = "pyannote/speaker-diarization-3.1", *, token: str | None = None, pipeline=None):
        if pipeline is None:
            from pyannote.audio import Pipeline
            pipeline = Pipeline.from_pretrained(model, use_auth_token=token)
        self.pipeline = pipeline

    def diarize(self, audio_path: str | Path) -> list[SpeakerTurn]:
        result = self.pipeline({"audio": str(audio_path)})
        return [
            SpeakerTurn(turn.start, turn.end, label)
            for turn, _, label in result.itertracks(yield_label=True)
        ]
