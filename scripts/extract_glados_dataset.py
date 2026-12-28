#!/usr/bin/env python3
"""Extract the public GLaDOS Audio v2 parquet dataset into CLI-ready folders."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from voice_clone_trainer.dataset import safe_filename


def extract_dataset(raw_dir: Path, output_dir: Path) -> Counter:
    counts: Counter = Counter()
    skipped = 0
    for parquet_path in sorted(raw_dir.glob("*.parquet")):
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                audio = row.get("audio") or {}
                audio_bytes = audio.get("bytes")
                if not audio_bytes:
                    skipped += 1
                    continue
                source = safe_filename(row.get("source") or "unknown")
                original_name = row.get("filename") or audio.get("path") or "clip.wav"
                filename = safe_filename(original_name)
                source_dir = output_dir / source
                source_dir.mkdir(parents=True, exist_ok=True)
                destination = source_dir / filename
                if destination.exists():
                    destination = source_dir / f"{destination.stem}_{counts[source]:06d}{destination.suffix}"
                destination.write_bytes(audio_bytes)
                text = (row.get("text") or "").strip()
                if text:
                    destination.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
                counts[source] += 1
    if skipped:
        counts["skipped_without_audio"] = skipped
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    counts = extract_dataset(args.raw_dir, args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset_info.json").write_text(
        json.dumps({"sources": dict(counts), "total": sum(counts.values())}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"sources": dict(counts), "total": sum(counts.values())}, indent=2))


if __name__ == "__main__":
    main()
