"""Optional faster-whisper transcription adapter."""

from __future__ import annotations

from pathlib import Path


class FasterWhisperTranscriber:
    """Transcribe audio with a locally cached faster-whisper model."""

    def __init__(
        self,
        model_size: str = "small.en",
        *,
        device: str = "auto",
        compute_type: str = "int8",
        model=None,
    ) -> None:
        if model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise RuntimeError(
                    "faster-whisper is required for ASR; install the 'asr' extra"
                ) from error
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.model = model

    def transcribe(self, audio_path: str | Path) -> str:
        result = self.model.transcribe(str(audio_path), beam_size=5, vad_filter=True)
        segments = result[0] if isinstance(result, tuple) else result
        return " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text and segment.text.strip()
        )
