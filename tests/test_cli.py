from pydub import AudioSegment

from voice_clone_trainer.cli import main


def test_cli_prepare_writes_piper_dataset(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    audio = source_dir / "line.wav"
    AudioSegment.silent(duration=500).export(str(audio), format="wav")
    audio.with_suffix(".txt").write_text("Hello world.", encoding="utf-8")
    output = tmp_path / "prepared"

    result = main(["prepare", str(source_dir), str(output), "--adapter", "piper"])

    assert result == 0
    assert (output / "piper_config.json").exists()
    assert (output / "metadata.csv").exists()


def test_cli_train_prints_piper_command(tmp_path, capsys):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "metadata.csv").touch()

    result = main(["train", str(dataset), str(tmp_path / "run"), "--adapter", "piper", "--max-epochs", "2", "--dry-run"])

    assert result == 0
    assert "piper_tts.train" in capsys.readouterr().out
