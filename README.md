# Voice Clone Trainer

A modular, local Python pipeline for preparing voice-cloning datasets and handing them to TTS trainers.

## Features

- Recursively discovers WAV, MP3, OGG, FLAC, M4A, AAC, and Opus files.
- Reads same-stem `.txt` or `.transcript.txt` sidecar transcripts.
- Optionally transcribes missing audio with `faster-whisper`.
- Splits long recordings into speech-aware clips with a maximum duration and resamples them to a target rate.
- Allocates transcripts across clips when sentence counts do not match.
- Writes LJSpeech metadata, a detailed JSONL manifest, and Piper training configuration/command.
- Uses adapters so new TTS backends can be added without changing audio preparation.

## Install and test

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e '.[dev,asr,dataset]'
.venv/bin/pytest
```

## Prepare a dataset

```sh
.venv/bin/voice-clone prepare /path/to/audio data/prepared \
  --adapter piper --max-seconds 12 --sample-rate 22050
```

For ASR on files without sidecar transcripts:

```sh
.venv/bin/voice-clone prepare /path/to/audio data/prepared \
  --adapter piper --transcriber faster-whisper --whisper-model small.en
```

The output contains `clips/`, `metadata.csv`, `clips.jsonl`, and adapter-specific files. Existing sidecar transcripts are preferred; ASR is used for missing transcripts.

## Train

The Piper adapter generates a command for the current [OHF-Voice Piper trainer](https://github.com/OHF-Voice/piper1-gpl). Install that trainer and its training dependencies separately, then print or run the command:

```sh
.venv/bin/voice-clone train data/prepared runs/glados \
  --warmstart-ckpt /path/to/base.ckpt --max-epochs 2000 --dry-run

.venv/bin/voice-clone train data/prepared runs/glados \
  --warmstart-ckpt /path/to/base.ckpt --max-epochs 2000
```

Use `--auto-gpu` to choose a conservative batch size from the currently free VRAM and enable length bucketing:

```sh
.venv/bin/voice-clone train data/prepared runs/glados \
  --warmstart-ckpt /path/to/base.ckpt --max-epochs 2000 \
  --auto-gpu --gpu-device 0 --max-batch-size 16
```

The monitored run writes `training.log`, `progress.log`, and `status.json` inside the run directory. TensorBoard event files are written under `lightning_logs/` for epoch and validation progress.

To resume the latest checkpoint with its optimizer and learning-rate state, use `--resume-from` instead of `--warmstart-ckpt`:

```sh
.venv/bin/voice-clone train data/prepared runs/glados \
  --resume-from runs/glados/lightning_logs/version_0/checkpoints/last.ckpt \
  --max-epochs 2000 --auto-gpu
```

PyTorch CPU threading is capped at four threads by default for monitored runs; use `--cpu-threads` to change it.

## GLaDOS dataset

The included extraction utility reads the public [GLaDOS Audio v2](https://huggingface.co/datasets/ray0rf1re/GLaDOS-audio-v2) parquet dataset. The dataset contains Portal Wiki audio and transcripts labeled `portal1`, `portal2`, `portal2_coop`, and `other`. Audio is Valve property under the [Valve Content Usage Rules](https://www.valvesoftware.com/en/account/content-usage); this project does not redistribute the raw recordings through GitHub.

Download the two parquet shards into `data/glados/raw/`, then run:

```sh
.venv/bin/python scripts/extract_glados_dataset.py data/glados/raw data/glados/input
```

`data/` is gitignored. The extraction writes audio and same-stem transcript files that can be passed directly to `voice-clone prepare`.

## Adding an adapter

Implement `write(clips, output_dir)` for a new dataset format and register the class in `voice_clone_trainer.adapters.ADAPTERS`. Trainers with their own command-line interface can additionally implement `training_command(...)`, as `PiperAdapter` does.
