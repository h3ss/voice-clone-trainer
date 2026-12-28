import json

from voice_clone_trainer.adapters import PiperAdapter
from voice_clone_trainer.models import PreparedClip


def test_piper_adapter_writes_training_configuration(tmp_path):
    output = tmp_path / "prepared"
    audio = output / "clips" / "line.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    clip = PreparedClip(audio, "Hello", tmp_path / "source.wav", 1.0, "portal2")

    PiperAdapter(sample_rate=22050, language="en-us").write([clip], output)

    config = json.loads((output / "piper_config.json").read_text())
    assert config["sample_rate"] == 22050
    assert config["language"] == "en-us"
    assert (output / "metadata.csv").exists()


def test_piper_adapter_builds_training_command(tmp_path):
    command = PiperAdapter().training_command(
        tmp_path / "dataset",
        tmp_path / "run",
        warmstart_ckpt="/base.ckpt",
        max_epochs=2,
    )

    assert command[:4] == ["python3", "-m", "piper_tts.train", "fit"]
    assert "--model.warmstart_ckpt" in command
    assert command[command.index("--trainer.max_epochs") + 1] == "2"
