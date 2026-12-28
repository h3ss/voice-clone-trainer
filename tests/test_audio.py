import math
import struct
import wave

from voice_clone_trainer.audio import clip_audio


def _write_test_wav(path, sample_rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        samples = []
        for index in range(sample_rate * 2):
            if index < sample_rate // 2 or sample_rate <= index < sample_rate * 3 // 2:
                value = int(12000 * math.sin(2 * math.pi * 440 * index / sample_rate))
            else:
                value = 0
            samples.append(struct.pack("<h", value))
        wav.writeframes(b"".join(samples))


def test_clip_audio_splits_a_long_file_into_multiple_clips(tmp_path):
    source = tmp_path / "long.wav"
    _write_test_wav(source)

    clips = clip_audio(source, tmp_path / "clips", max_seconds=1.0)

    assert len(clips) >= 2
    assert all(clip.path.exists() for clip in clips)
    assert all(clip.duration_seconds <= 1.0 for clip in clips)


def test_clip_audio_avoids_collisions_for_same_named_sources(tmp_path):
    first = tmp_path / "first" / "line.wav"
    second = tmp_path / "second" / "line.wav"
    first.parent.mkdir()
    second.parent.mkdir()
    _write_test_wav(first)
    _write_test_wav(second)
    output = tmp_path / "clips"

    first_clips = clip_audio(first, output)
    second_clips = clip_audio(second, output)

    assert first_clips[0].path != second_clips[0].path
    assert first_clips[0].path.exists()
    assert second_clips[0].path.exists()
