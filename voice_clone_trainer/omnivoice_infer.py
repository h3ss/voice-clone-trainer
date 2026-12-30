"""Generate fixed review phrases from an OmniVoice checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import soundfile as sf
import torch

from omnivoice.models.omnivoice import OmniVoice


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-audio")
    parser.add_argument("--reference-text", default="")
    parser.add_argument("--language-id", default="en")
    parser.add_argument("--num-step", type=int, default=16)
    args = parser.parse_args(argv)

    records = [json.loads(line) for line in sys.stdin if line.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = OmniVoice.from_pretrained(
        args.checkpoint,
        device_map=device,
        dtype=dtype,
        load_asr=False,
    )
    reference_audio = args.reference_audio
    for index, record in enumerate(records):
        phrase = record["text"]
        audio = model.generate(
            text=phrase,
            language=args.language_id,
            ref_audio=reference_audio,
            ref_text=args.reference_text or None,
            num_step=args.num_step,
        )
        wav_path = output_dir / f"sample_{index:03d}.wav"
        sf.write(wav_path, audio[0], model.sampling_rate)
        wav_path.with_suffix(".txt").write_text(phrase + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
