#!/usr/bin/env python3
"""Normalize an existing prepared dataset and optionally exclude source clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from voice_clone_trainer.adapters import PiperAdapter
from voice_clone_trainer.clean import normalize_audio
from voice_clone_trainer.models import PreparedClip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Existing prepared dataset directory")
    parser.add_argument("output", help="New normalized dataset directory")
    parser.add_argument("--exclude-source", action="append", default=[], help="Exclude source paths containing this text")
    parser.add_argument("--sample-rate", type=int, default=22050)
    args = parser.parse_args()

    source_dir = Path(args.input)
    output_dir = Path(args.output)
    rows = [json.loads(line) for line in (source_dir / "clips.jsonl").read_text().splitlines()]
    prepared = []
    excluded = 0
    for row in rows:
        source_path = str(row.get("source_path", "")).lower()
        if any(exclusion.lower() in source_path for exclusion in args.exclude_source):
            excluded += 1
            continue
        normalized = normalize_audio(row["path"], output_dir / "clips", sample_rate=args.sample_rate)
        prepared.append(PreparedClip(
            path=normalized.path,
            text=row["text"],
            source_path=Path(row["source_path"]),
            duration_seconds=normalized.duration_seconds,
            source=row.get("source"),
        ))

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "clips.jsonl").open("w", encoding="utf-8") as handle:
        for clip in prepared:
            handle.write(json.dumps({
                "path": str(clip.path),
                "text": clip.text,
                "source_path": str(clip.source_path),
                "duration_seconds": clip.duration_seconds,
                "source": clip.source,
            }) + "\n")
    PiperAdapter(sample_rate=args.sample_rate).write(prepared, output_dir)
    print(f"Normalized {len(prepared)} clips; excluded {excluded}; output {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
