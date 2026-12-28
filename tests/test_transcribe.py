from types import SimpleNamespace

from voice_clone_trainer.transcribe import FasterWhisperTranscriber


class FakeWhisperModel:
    def transcribe(self, audio_path, **kwargs):
        return iter([
            SimpleNamespace(text=" Hello"),
            SimpleNamespace(text=" world."),
        ])


def test_faster_whisper_transcriber_joins_segment_text():
    transcriber = FasterWhisperTranscriber(model=FakeWhisperModel())

    assert transcriber.transcribe("unused.wav") == "Hello world."
