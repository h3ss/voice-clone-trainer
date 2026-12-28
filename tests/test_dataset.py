from voice_clone_trainer.dataset import discover_audio, safe_filename


def test_discover_audio_recurses_and_filters_supported_formats(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    for name in ("one.wav", "two.mp3", "three.ogg", "four.flac", "notes.txt"):
        (tmp_path / name).touch()
    (nested / "five.m4a").touch()

    found = discover_audio(tmp_path)

    assert {path.name for path in found} == {"one.wav", "two.mp3", "three.ogg", "four.flac", "five.m4a"}


def test_safe_filename_removes_paths_and_escapes_spaces():
    assert safe_filename("../GLaDOS 00 part1.wav") == "GLaDOS_00_part1.wav"
