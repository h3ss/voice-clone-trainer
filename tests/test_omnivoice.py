import json

from pydub import AudioSegment

from voice_clone_trainer.adapters import OmniVoiceAdapter
from voice_clone_trainer.cli import main
from voice_clone_trainer.dashboard import _run_status
from voice_clone_trainer.models import PreparedClip
from voice_clone_trainer.review import ReviewSampleGenerator
from voice_clone_trainer.runtime import find_checkpoints


def _dataset(tmp_path):
    dataset = tmp_path / "dataset"
    audio = dataset / "clips/reference.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"wav")
    (dataset / "metadata.csv").write_text(
        "clips/reference.wav|Reference transcript.|0\n", encoding="utf-8"
    )
    return dataset


def test_omnivoice_adapter_writes_epoch_config(tmp_path):
    repo = tmp_path / "OmniVoice"
    (repo / "examples/config").mkdir(parents=True)
    (repo / "examples/config/train_config_finetune_sdpa.json").write_text(
        json.dumps({"init_from_checkpoint": "k2-fsa/OmniVoice", "steps": 5000}),
        encoding="utf-8",
    )
    dataset = _dataset(tmp_path)
    run = tmp_path / "run"

    command = OmniVoiceAdapter(repo=repo).training_command(
        dataset, run, max_epochs=20, steps_per_epoch=10, save_freq=5
    )

    config = json.loads((run / "train_config.json").read_text())
    assert config["max_epochs"] == 20
    assert config["steps"] == 200
    assert config["save_epoch_interval"] == 5
    assert config["eval_epoch_interval"] == 5
    assert config["save_steps"] == 1_000_000_000
    assert command[command.index("-m") + 1] == "voice_clone_trainer.omnivoice_train"
    harness = json.loads((run / "omnivoice_harness.json").read_text())
    assert harness["input_train_jsonl"] == str(dataset / "omnivoice_train.jsonl")
    records = [json.loads(line) for line in (dataset / "omnivoice_train.jsonl").read_text().splitlines()]
    assert records[0]["text"] == "Reference transcript."
    assert records[0]["language_id"] == "en"


def test_omnivoice_review_generator_accepts_checkpoint_directory(tmp_path):
    run = tmp_path / "run"
    checkpoint = run / "checkpoint-epoch-5"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (run / "train_config.json").write_text("{}", encoding="utf-8")
    dataset = _dataset(tmp_path)
    calls = []

    def fake_runner(command, input_text):
        calls.append((command, input_text))
        output_dir = tmp_path / command[command.index("--output-dir") + 1]
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(4):
            (output_dir / f"{index}.wav").write_bytes(b"wav")

    generator = ReviewSampleGenerator(
        run,
        dataset,
        python_executable="python",
        adapter="omnivoice",
        phrases=["One outside phrase.", "Two outside phrase.", "Three outside phrase.", "Four outside phrase."],
        runner=fake_runner,
    )
    output_dir = generator.generate(checkpoint)

    command = calls[0][0]
    assert "voice_clone_trainer.omnivoice_infer" in command
    assert command[command.index("--reference-audio") + 1].endswith("reference.wav")
    assert command[command.index("--reference-text") + 1] == "Reference transcript."
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["step"] == 5
    assert len(manifest["files"]) == 4
    assert checkpoint in find_checkpoints(run)


def test_dashboard_reads_omnivoice_epoch_checkpoint(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"state": "running"}), encoding="utf-8")
    (tmp_path / "train_config.json").write_text(json.dumps({"max_epochs": 20}), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-epoch-5"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")

    status = _run_status(tmp_path)

    assert status["current_epoch"] == 5
    assert status["max_epochs"] == 20
    assert status["latest_checkpoint"] == str(checkpoint.resolve())


def test_omnivoice_adapter_write_creates_jsonl_splits(tmp_path):
    output = tmp_path / "prepared"
    audio = output / "clips/line.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    clip = PreparedClip(audio, "Hello world.", tmp_path / "source.wav", 1.0)

    OmniVoiceAdapter().write([clip], output)

    record = json.loads((output / "omnivoice_train.jsonl").read_text())
    assert record["text"] == "Hello world."
    assert record["audio_path"] == str(audio.resolve())
    assert (output / "omnivoice_dev.jsonl").is_file()
    assert (output / "metadata.csv").is_file()


def test_cli_prepare_supports_omnivoice(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    audio = source / "line.wav"
    AudioSegment.silent(duration=500).export(str(audio), format="wav")
    audio.with_suffix(".txt").write_text("Hello world.", encoding="utf-8")
    output = tmp_path / "prepared"

    result = main(["prepare", str(source), str(output), "--adapter", "omnivoice"])

    assert result == 0
    record = json.loads((output / "omnivoice_train.jsonl").read_text())
    assert record["text"] == "Hello world."
    prepared_audio = next((output / "clips").glob("*.wav"))
    assert AudioSegment.from_wav(prepared_audio).frame_rate == 24000
