from voice_clone_trainer.adapters import LJSpeechAdapter
from voice_clone_trainer.models import PreparedClip


def test_ljspeech_adapter_writes_relative_paths_and_sanitizes_text(tmp_path):
    output = tmp_path / "prepared"
    audio = output / "clips" / "line.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    clip = PreparedClip(
        path=audio,
        text="Hello | world\nagain",
        source_path=tmp_path / "source.wav",
        duration_seconds=1.2,
        source="portal1",
    )

    LJSpeechAdapter().write([clip], output)

    assert (output / "metadata.csv").read_text() == "clips/line.wav|Hello / world again\n"
