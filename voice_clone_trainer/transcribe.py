"""Optional faster-whisper transcription adapter."""

from __future__ import annotations

import asyncio
import wave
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


class CohereTranscriber:
    """Transcribe WAV clips through a local Wyoming Cohere Transcribe service."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10302,
        language: str | None = "auto",
        *,
        client=None,
        connect_timeout: float = 10.0,
        read_timeout: float = 300.0,
    ) -> None:
        self.host = host
        self.port = port
        self.language = language
        self.client = client
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout

    def transcribe(self, audio_path: str | Path) -> str:
        if self.client is not None:
            return self.client(
                host=self.host,
                port=self.port,
                wav_path=Path(audio_path),
                language=self.language,
            )
        return asyncio.run(self._transcribe(audio_path))

    async def _transcribe(self, audio_path: str | Path) -> str:
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import wav_to_chunks
        from wyoming.client import AsyncTcpClient
        from wyoming.error import Error

        with wave.open(str(audio_path), "rb") as wav_file:
            async with AsyncTcpClient(
                self.host,
                self.port,
                connect_timeout=self.connect_timeout,
                read_timeout=self.read_timeout,
            ) as client:
                if self.language is not None:
                    await client.write_event(Transcribe(language=self.language).event())
                for event in wav_to_chunks(
                    wav_file, samples_per_chunk=1024, start_event=True, stop_event=True
                ):
                    await client.write_event(event.event())
                while True:
                    event = await client.read_event()
                    if event is None:
                        raise RuntimeError("Wyoming server closed the connection")
                    if Error.is_type(event.type):
                        error = Error.from_event(event)
                        raise RuntimeError(f"Wyoming error: {error.text}")
                    if Transcript.is_type(event.type):
                        return Transcript.from_event(event).text
        raise RuntimeError("Wyoming server returned no transcript")
