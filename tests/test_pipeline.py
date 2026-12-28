from pydub import AudioSegment

from voice_clone_trainer.pipeline import prepare_dataset


def test_prepare_dataset_uses_sidecar_transcripts(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    audio = source_dir / "line.wav"
    AudioSegment.silent(duration=500).export(str(audio), format="wav")
    audio.with_suffix(".txt").write_text("Hello world.", encoding="utf-8")
    output = tmp_path / "prepared"

    clips = prepare_dataset(source_dir, output, max_seconds=10)

    assert len(clips) == 1
    assert clips[0].text == "Hello world."
    assert (output / "metadata.csv").exists()
    assert (output / "clips.jsonl").exists()


def test_prepare_dataset_allocates_transcript_when_sentence_count_differs(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    audio = source_dir / "long.wav"
    AudioSegment.silent(duration=2500).export(str(audio), format="wav")
    audio.with_suffix(".txt").write_text("One. Two. Three.", encoding="utf-8")

    clips = prepare_dataset(source_dir, tmp_path / "prepared", max_seconds=2)

    assert len(clips) == 2
    assert all(clip.text for clip in clips)
    assert "One" in clips[0].text
    assert "Three" in clips[-1].text
