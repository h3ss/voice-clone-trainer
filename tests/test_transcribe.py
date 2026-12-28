from types import SimpleNamespace

from voice_clone_trainer.transcribe import CohereTranscriber, FasterWhisperTranscriber


class FakeWhisperModel:
    def transcribe(self, audio_path, **kwargs):
        return iter([
            SimpleNamespace(text=" Hello"),
            SimpleNamespace(text=" world."),
        ])


def test_faster_whisper_transcriber_joins_segment_text():
    transcriber = FasterWhisperTranscriber(model=FakeWhisperModel())

    assert transcriber.transcribe("unused.wav") == "Hello world."


def test_cohere_transcriber_delegates_to_wyoming_client(tmp_path):
    calls = []

    def fake_client(*, host, port, wav_path, language):
        calls.append((host, port, wav_path, language))
        return "Hello from Cohere."

    transcriber = CohereTranscriber(
        host="bythios",
        port=10302,
        language="en",
        client=fake_client,
    )

    assert transcriber.transcribe(tmp_path / "clip.wav") == "Hello from Cohere."
    assert calls == [("bythios", 10302, tmp_path / "clip.wav", "en")]
