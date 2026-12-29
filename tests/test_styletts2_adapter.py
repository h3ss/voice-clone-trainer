import json
import sys

import yaml
from pydub import AudioSegment

from voice_clone_trainer.adapters import StyleTTS2Adapter, espeak_phonemizer, get_adapter
from voice_clone_trainer.cli import main
from voice_clone_trainer.models import PreparedClip


def test_styletts2_adapter_writes_official_metadata(tmp_path):
    output = tmp_path / "prepared"
    audio = output / "clips" / "line.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    clip = PreparedClip(audio, "Hello | world\nagain", tmp_path / "source.wav", 1.0)

    StyleTTS2Adapter().write([clip], output)

    expected = "clips/line.wav|Hello / world again|0\n"
    assert (output / "train_list.txt").read_text() == expected
    assert (output / "val_list.txt").read_text() == expected
    assert (output / "metadata.csv").exists()
    assert (output / "OOD_texts.txt").exists()


def test_styletts2_adapter_builds_command_and_patches_config(tmp_path):
    repo = tmp_path / "StyleTTS2"
    repo.mkdir()
    (repo / "train_finetune.py").touch()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "log_dir": "Models/LJSpeech",
        "epochs": 50,
        "batch_size": 8,
        "pretrained_model": "Models/LibriTTS/old.pth",
        "second_stage_load_pretrained": True,
        "F0_path": "Utils/JDC/bst.t7",
        "ASR_config": "Utils/ASR/config.yml",
        "ASR_path": "Utils/ASR/epoch_00080.pth",
        "PLBERT_dir": "Utils/PLBERT/",
        "data_params": {},
    }))
    dataset = tmp_path / "dataset"
    run = tmp_path / "run"

    command = StyleTTS2Adapter().training_command(
        dataset,
        run,
        repo=repo,
        config_path=config_path,
        warmstart_ckpt="/base.pth",
        max_epochs=2,
        batch_size=4,
    )

    assert command[0] == sys.executable
    assert command[1] == str(repo / "train_finetune.py")
    generated = json.loads((run / "styletts2_config.json").read_text())
    assert generated["pretrained_model"] == "/base.pth"
    assert generated["epochs"] == 2
    assert generated["batch_size"] == 4
    assert generated["data_params"]["root_path"] == str(dataset)
    assert generated["data_params"]["train_data"] == str(dataset / "train_list.txt")
    assert generated["F0_path"] == str(repo / "Utils/JDC/bst.t7")
    assert command[command.index("--config_path") + 1] == str(run / "styletts2_config.json")


def test_cli_train_supports_styletts2(tmp_path, capsys):
    repo = tmp_path / "StyleTTS2"
    repo.mkdir()
    (repo / "train_finetune.py").touch()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"data_params": {}}))
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "metadata.csv").touch()

    result = main([
        "train", str(dataset), str(tmp_path / "run"),
        "--adapter", "styletts2",
        "--styletts2-repo", str(repo),
        "--styletts2-config", str(config_path),
        "--warmstart-ckpt", "/base.pth",
        "--dry-run",
    ])

    assert result == 0
    output = capsys.readouterr().out
    assert "train_finetune.py" in output
    assert "styletts2_config.json" in output
    generated = json.loads((tmp_path / "run" / "styletts2_config.json").read_text())
    assert generated["preprocess_params"]["sr"] == 24000
    assert generated["batch_size"] == 8


def test_cli_prepare_supports_styletts2_at_24khz(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    audio = source_dir / "line.wav"
    AudioSegment.silent(duration=500).export(str(audio), format="wav")
    audio.with_suffix(".txt").write_text("Hello world.", encoding="utf-8")
    output = tmp_path / "prepared"

    result = main(["prepare", str(source_dir), str(output), "--adapter", "styletts2"])

    assert result == 0
    assert (output / "train_list.txt").exists()
    prepared_audio = next((output / "clips").glob("*.wav"))
    assert AudioSegment.from_wav(prepared_audio).frame_rate == 24000


def test_styletts2_adapter_is_registered():
    assert isinstance(get_adapter("styletts2"), StyleTTS2Adapter)


def test_cli_styletts2_resume_patches_config(tmp_path, capsys):
    repo = tmp_path / "StyleTTS2"
    repo.mkdir()
    (repo / "train_finetune.py").touch()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"data_params": {}, "load_only_params": True}))
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "metadata.csv").touch()

    result = main([
        "train", str(dataset), str(tmp_path / "run"),
        "--adapter", "styletts2",
        "--styletts2-repo", str(repo),
        "--styletts2-config", str(config_path),
        "--resume-from", "/tmp/last.pth",
        "--dry-run",
    ])

    assert result == 0
    generated = json.loads((tmp_path / "run" / "styletts2_config.json").read_text())
    assert generated["pretrained_model"] == "/tmp/last.pth"
    assert generated["load_only_params"] is False
    assert "--ckpt_path" not in capsys.readouterr().out


def test_styletts2_adapter_phonemizes_training_and_ood_text(tmp_path):
    output = tmp_path / "prepared"
    audio = output / "clips" / "line.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    clip = PreparedClip(audio, "Hello world.", tmp_path / "source.wav", 1.0)

    StyleTTS2Adapter(phonemizer=lambda text: "həloʊ").write([clip], output)

    assert (output / "train_list.txt").read_text() == "clips/line.wav|həloʊ|0\n"
    assert "həloʊ" in (output / "OOD_texts.txt").read_text()
    assert "Hello world." in (output / "metadata.csv").read_text()


def test_espeak_phonemizer_outputs_ipa():
    phonemize = espeak_phonemizer()

    result = phonemize("Hello world.")

    assert result != "Hello world."
    assert "ə" in result
    assert "ʊ" in result


def test_cli_prepare_phonemizes_styletts2(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    audio = source_dir / "line.wav"
    AudioSegment.silent(duration=500).export(str(audio), format="wav")
    audio.with_suffix(".txt").write_text("Hello world.", encoding="utf-8")
    output = tmp_path / "prepared"

    result = main([
        "prepare", str(source_dir), str(output),
        "--adapter", "styletts2", "--phonemize",
    ])

    assert result == 0
    train_text = (output / "train_list.txt").read_text()
    assert "ə" in train_text
    assert "Hello world." not in train_text


def test_styletts2_adapter_preserves_scientific_learning_rates(tmp_path):
    repo = tmp_path / "StyleTTS2"
    repo.mkdir()
    (repo / "train_finetune.py").touch()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "optimizer_params": {"lr": 0.0001, "bert_lr": 1e-05, "ft_lr": 0.0001},
    }), encoding="utf-8")
    run = tmp_path / "run"

    StyleTTS2Adapter().training_command(
        tmp_path / "dataset", run, repo=repo, config_path=config_path
    )

    generated = yaml.safe_load((run / "styletts2_config.json").read_text())
    assert generated["optimizer_params"]["bert_lr"] == 1e-05
    assert isinstance(generated["optimizer_params"]["bert_lr"], float)


def test_styletts2_adapter_saves_a_checkpoint_every_epoch(tmp_path):
    repo = tmp_path / "StyleTTS2"
    repo.mkdir()
    (repo / "train_finetune.py").touch()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"save_freq": 5, "data_params": {}}))
    run = tmp_path / "run"

    StyleTTS2Adapter().training_command(
        tmp_path / "dataset", run, repo=repo, config_path=config_path
    )

    generated = json.loads((run / "styletts2_config.json").read_text())
    assert generated["save_freq"] == 1


def test_styletts2_adapter_enforces_batch_size_two(tmp_path):
    repo = tmp_path / "StyleTTS2"
    repo.mkdir()
    (repo / "train_finetune.py").touch()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"data_params": {}}))
    run = tmp_path / "run"

    StyleTTS2Adapter().training_command(
        tmp_path / "dataset", run, repo=repo, config_path=config_path, batch_size=1
    )

    generated = json.loads((run / "styletts2_config.json").read_text())
    assert generated["batch_size"] == 2
