import json

from voice_clone_trainer.adapters import PiperAdapter
from voice_clone_trainer.models import PreparedClip
import sys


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

    assert command[:4] == [sys.executable, "-m", "piper_tts.train", "fit"]
    assert "--model.warmstart_ckpt" in command
    assert command[command.index("--trainer.max_epochs") + 1] == "2"


def test_piper_adapter_adds_gpu_and_bucketing_options(tmp_path):
    command = PiperAdapter().training_command(
        tmp_path / "dataset",
        tmp_path / "run",
        accelerator="gpu",
        devices=1,
        length_bucketing=True,
    )

    assert command[command.index("--trainer.accelerator") + 1] == "gpu"
    assert command[command.index("--trainer.devices") + 1] == "1"
    assert command[command.index("--data.length_bucketing") + 1] == "true"


def test_piper_adapter_uses_custom_voice_name(tmp_path):
    command = PiperAdapter(voice_name="samuel").training_command(
        tmp_path / "dataset",
        tmp_path / "run",
    )

    assert command[command.index("--data.voice_name") + 1] == "samuel"
