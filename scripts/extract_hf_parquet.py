#!/usr/bin/env python3
"""Extract one speaker's audio from Hugging Face parquet shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq


def extract_speaker_audio(
    shards,
    output_dir: str | Path,
    speaker: str,
    *,
    path_column: str = "path",
    audio_column: str = "opus",
) -> int:
    output = Path(output_dir)
    count = 0
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=32, columns=[path_column, audio_column]):
            for row in batch.to_pylist():
                source = row[path_column]
                if speaker not in source:
                    continue
                parts = Path(source).parts
                if "wav" in parts:
                    relative = Path(*parts[parts.index("wav") + 1:])
                else:
                    relative = Path(parts[-1])
                extension = ".opus" if audio_column == "opus" else ".wav"
                destination = output / relative.with_suffix(extension)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(row[audio_column]["bytes"])
                count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", help="Parquet shard paths")
    parser.add_argument("output", help="Output directory")
    parser.add_argument("--speaker", required=True, help="Speaker ID substring to select")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--audio-column", default="opus", choices=("opus", "audio"))
    args = parser.parse_args()
    count = extract_speaker_audio(
        args.shards,
        args.output,
        args.speaker,
        path_column=args.path_column,
        audio_column=args.audio_column,
    )
    print(f"Extracted {count} clips to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
