import json

from voice_clone_trainer.review import ReviewSampleGenerator, select_review_phrases


def test_select_review_phrases_excludes_training_text(tmp_path):
    (tmp_path / "metadata.csv").write_text(
        "clips/a.wav|The quick brown fox jumps over the lazy dog.\n",
        encoding="utf-8",
    )

    phrases = select_review_phrases(tmp_path)

    assert len(phrases) == 3
    assert "The quick brown fox jumps over the lazy dog." not in phrases


def test_review_generator_writes_a_manifest(tmp_path):
    checkpoint = tmp_path / "epoch=123-last.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    calls = []

    def fake_runner(command, input_text):
        calls.append((command, input_text))
        output_dir = tmp_path / command[command.index("--output-dir") + 1]
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(3):
            (output_dir / f"{index}.wav").write_bytes(b"wav")

    generator = ReviewSampleGenerator(
        tmp_path,
        tmp_path,
        python_executable="python",
        phrases=["One outside phrase.", "Two outside phrase.", "Three outside phrase."],
        runner=fake_runner,
    )

    output_dir = generator.generate(checkpoint)

    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["phrases"] == generator.phrases
    assert manifest["checkpoint"] == str(checkpoint)
    assert manifest["step"] == 123
    assert len(calls) == 1
    assert "piper_tts.train.infer_torch" in calls[0][0]
    assert len(calls[0][1].splitlines()) == 3


def test_styletts2_review_generator_uses_inference_script(tmp_path):
    checkpoint = tmp_path / "Models" / "epoch_2nd_00002.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    (tmp_path / "styletts2_config.json").write_text("{}", encoding="utf-8")
    dataset = tmp_path / "dataset"
    audio = dataset / "clips" / "reference.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"wav")
    (dataset / "metadata.csv").write_text("clips/reference.wav|Reference text.|0\n", encoding="utf-8")
    calls = []

    def fake_runner(command, input_text):
        calls.append((command, input_text))
        output_dir = tmp_path / command[command.index("--output-dir") + 1]
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(3):
            (output_dir / f"{index}.wav").write_bytes(b"wav")

    generator = ReviewSampleGenerator(
        tmp_path,
        dataset,
        python_executable="python",
        adapter="styletts2",
        styletts2_repo=tmp_path / "StyleTTS2",
        phrases=["One outside phrase.", "Two outside phrase.", "Three outside phrase.", "Four outside phrase."],
        runner=fake_runner,
    )

    output_dir = generator.generate(checkpoint)

    command = calls[0][0]
    assert "voice_clone_trainer.styletts2_infer" in command
    assert command[command.index("--reference-audio") + 1] == str(audio)
    assert len(calls[0][1].splitlines()) == 4
    assert json.loads((output_dir / "manifest.json").read_text())["step"] == 3
