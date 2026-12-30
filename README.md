# Voice Clone Trainer

A modular, local Python pipeline for preparing voice-cloning datasets and handing them to TTS trainers.

## Features

- Recursively discovers WAV, MP3, OGG, FLAC, M4A, AAC, and Opus files.
- Reads same-stem `.txt` or `.transcript.txt` sidecar transcripts.
- Optionally transcribes missing audio with `faster-whisper` or a local Wyoming Cohere Transcribe 2 service.
- Cleans audio with FFmpeg noise reduction and edge-silence trimming.
- Optionally normalizes cleaned clips to -16 LUFS with a -1.5 dBTP ceiling.
- Generates three out-of-dataset review phrases whenever a checkpoint is saved.
- Serves a local dashboard with recent review audio, TensorBoard loss history, ETA, and stop control.
- Optionally keeps only a selected speaker with pyannote diarization.
- Extracts a single speaker from Hugging Face parquet shards without unpacking the full corpus.
- Splits long recordings into speech-aware clips with a maximum duration and resamples them to a target rate.
- Allocates transcripts across clips when sentence counts do not match.
- Writes LJSpeech metadata, a detailed JSONL manifest, and Piper or StyleTTS2 training configuration/command.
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

For local Cohere Transcribe 2 through Wyoming, enable noise reduction and silence trimming:

```sh
.venv/bin/voice-clone prepare /path/to/audio data/prepared \
  --adapter piper --clean --transcriber cohere \
  --cohere-host 10.250.42.226 --cohere-port 10302 --cohere-language en
```

For a multi-speaker recording, install the `diarization` extra and select a pyannote speaker label:

```sh
.venv/bin/voice-clone prepare /path/to/audio data/prepared \
  --adapter piper --clean --diarize-speaker SPEAKER_00 \
  --transcriber cohere
```

The output contains `clips/`, `metadata.csv`, `clips.jsonl`, and adapter-specific files. Existing sidecar transcripts are preferred; ASR is used for missing transcripts. Cleaning and diarization outputs are retained under `cleaned/` and `diarized/` for inspection. Add `--normalize` to apply two-pass loudness normalization to the cleaned clips.

## Dashboard and checkpoint review

Start the local dashboard with:

```sh
.venv/bin/voice-clone dashboard runs/glados --host 0.0.0.0 --port 16007
```

It serves recent checkpoint-review audio, TensorBoard loss history, an ETA, and a Stop button. The Stop button writes `stop_requested`; the training runtime observes it and terminates at its next monitoring pass. The loss panel has a metric selector and plots each metric against its trainer step. Review clips display their checkpoint step and UTC timestamp. Review generation uses Piper or StyleTTS2 inference with three phrases selected from candidates that are absent from the dataset's `metadata.csv`; StyleTTS2 review audio uses a clip from the prepared dataset as its style reference.

For an existing prepared dataset, normalize and filter it with:

```sh
.venv/bin/python scripts/normalize_dataset.py data/glados/prepared \
  data/glados/training_v2 --exclude-source potatos --sample-rate 22050
```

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

PyTorch CPU threading is capped at four threads by default for monitored runs; use `--cpu-threads` to change it. Set `--voice-name samuel` (or another name) when training a different voice; the default remains `glados`.

## StyleTTS2

The StyleTTS2 adapter prepares 24 kHz audio by default and writes `train_list.txt`, `val_list.txt`, `OOD_texts.txt`, and the shared `metadata.csv`. Its training command patches the official finetuning config with the dataset paths, checkpoint, epoch count, and batch size.

Install the optional `styletts2` extra and the official [StyleTTS2 repository](https://github.com/yl4579/StyleTTS2) with its requirements, including the pretrained ASR, JDC, and PL-BERT modules:

```sh
uv pip install --python .venv/bin/python -e '.[styletts2]'
```

Use `--phonemize` to convert training and OOD text to IPA with Piper's bundled eSpeak-ng bridge; no separate system eSpeak installation is required. The shared `metadata.csv` remains raw normalized text for review-phrase selection.

```sh
.venv/bin/voice-clone prepare /path/to/audio data/styletts2 --adapter styletts2 --phonemize
.venv/bin/voice-clone train data/styletts2 runs/glados-styletts2 \
  --adapter styletts2 \
  --styletts2-repo /path/to/StyleTTS2 \
  --styletts2-config Configs/config_ft.yml \
  --warmstart-ckpt /path/to/LibriTTS/checkpoint.pth \
  --max-epochs 50 --batch-size 8 --dry-run
```

Remove `--dry-run` to run the generated command. The dashboard recognizes StyleTTS2 `epoch_2nd_*.pth` checkpoints, its `Epoch […], … Loss: …` log format, TensorBoard events under `Models/tensorboard`, and the epoch count in the generated run config. StyleTTS2 review generation uses `voice_clone_trainer.styletts2_infer` with a reference clip from the prepared dataset.

## GLaDOS dataset

The included extraction utility reads the public [GLaDOS Audio v2](https://huggingface.co/datasets/ray0rf1re/GLaDOS-audio-v2) parquet dataset. The dataset contains Portal Wiki audio and transcripts labeled `portal1`, `portal2`, `portal2_coop`, and `other`. Audio is Valve property under the [Valve Content Usage Rules](https://www.valvesoftware.com/en/account/content-usage); this project does not redistribute the raw recordings through GitHub.

Download the two parquet shards into `data/glados/raw/`, then run:

```sh
.venv/bin/python scripts/extract_glados_dataset.py data/glados/raw data/glados/input
```

`data/` is gitignored. The extraction writes audio and same-stem transcript files that can be passed directly to `voice-clone prepare`.

## Samuel L. Jackson dataset

The local preparation uses VoxCeleb1 speaker `id11036` (Samuel L. Jackson), extracted from the public `danjacobellis/vox_celeb_v1` parquet mirror. The generic extractor can select any speaker without unpacking the full corpus:

```sh
.venv/bin/python scripts/extract_hf_parquet.py data/voxceleb/*.parquet \
  data/samuel_l_jackson/raw --speaker id11036
```

Prepare cleaned audio, Cohere transcripts, and Piper metadata with:

```sh
.venv/bin/voice-clone prepare data/samuel_l_jackson/raw \
  data/samuel_l_jackson/prepared --adapter piper --clean \
  --transcriber cohere --cohere-host 10.250.42.226 --cohere-port 10302 \
  --cohere-language en --sample-rate 22050 --max-seconds 10 --source voxceleb1
```

The current local preparation contains 95 clips totaling 541.85 seconds. Raw recordings are not redistributed through GitHub and remain subject to the source dataset and original media owners' terms.

## Adding an adapter

Implement `write(clips, output_dir)` for a new dataset format and register the class in `voice_clone_trainer.adapters.ADAPTERS`. Trainers with their own command-line interface can additionally implement `training_command(...)`, as `PiperAdapter` does.

## OmniVoice

Clone [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) and install it with `uv sync` in its own virtual environment. Apply the included compatibility patch from the OmniVoice clone:

```sh
git -C /path/to/OmniVoice apply /path/to/voice-clone-trainer/omnivoice/upstream_patch.patch
```

The harness can then prepare the existing cleaned dataset and run OmniVoice with the same dashboard:

```sh
voice-clone prepare INPUT PREPARED --adapter omnivoice
voice-clone train PREPARED RUN \
  --adapter omnivoice --omnivoice-repo /path/to/OmniVoice \
  --max-epochs 1000 --save-freq 5 --steps-per-epoch 1000 \
  --gpu-device 1 --review-gpu-device 0
voice-clone dashboard RUN --port 16008
```

OmniVoice natively trains in optimizer steps. The harness wrapper stops at actual epoch boundaries and writes `checkpoint-epoch-N` directories. `steps_per_epoch` controls the scheduler's step budget; set it to match the desired batching configuration. Checkpoints and review samples are produced every `--save-freq` epochs (5 by default). Review inference uses the training GPU by default; pass `--review-gpu-device` to use a separate GPU, such as GPU0 while training on GPU1.
