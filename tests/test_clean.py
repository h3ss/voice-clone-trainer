import math
import struct
import wave

from voice_clone_trainer.clean import clean_audio, diarize_audio, normalize_audio, select_speaker_turns, SpeakerTurn


def _write_test_wav(path, sample_rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        samples = []
        for index in range(sample_rate * 2):
            value = int(12000 * math.sin(2 * math.pi * 440 * index / sample_rate))
            samples.append(struct.pack("<h", value))
        wav.writeframes(b"".join(samples))


def test_select_speaker_turns_filters_and_sorts():
    turns = [
        SpeakerTurn(2.0, 3.0, "other"),
        SpeakerTurn(0.0, 1.0, "target"),
        SpeakerTurn(3.0, 4.0, "target"),
    ]

    selected = select_speaker_turns(turns, "target")

    assert [(turn.start, turn.end) for turn in selected] == [(0.0, 1.0), (3.0, 4.0)]


def test_clean_audio_removes_silence_and_writes_wav(tmp_path):
    source = tmp_path / "source.wav"
    _write_test_wav(source)

    cleaned = clean_audio(source, tmp_path / "clean", sample_rate=8000)

    assert cleaned.path.exists()
    assert cleaned.duration_seconds > 0
    assert cleaned.path.suffix == ".wav"


def test_diarize_audio_keeps_only_selected_speaker(tmp_path):
    source = tmp_path / "conversation.wav"
    _write_test_wav(source)

    class FakeDiarizer:
        def diarize(self, audio_path):
            return [SpeakerTurn(0.0, 1.0, "target"), SpeakerTurn(1.0, 2.0, "other")]

    cleaned = diarize_audio(
        source,
        tmp_path / "diarized",
        FakeDiarizer(),
        "target",
        sample_rate=8000,
        padding_ms=0,
    )

    assert cleaned.duration_seconds < 1.5
    assert cleaned.path.exists()


def test_normalize_audio_writes_a_normalized_wav(tmp_path):
    source = tmp_path / "source.wav"
    _write_test_wav(source)

    normalized = normalize_audio(source, tmp_path / "normalized", sample_rate=8000)

    assert normalized.path.exists()
    assert normalized.duration_seconds > 0
    assert normalized.path.stem.endswith("_normalized")
