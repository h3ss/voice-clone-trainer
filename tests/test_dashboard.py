import json
import os
import sys
import threading
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from voice_clone_trainer.dashboard import (
    collect_recent_samples,
    create_server,
    estimate_eta,
    parse_loss_history,
    request_stop,
    serve_dashboard,
)


@contextmanager
def running_server(run_dir):
    server = create_server(run_dir, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_request_stop_creates_flag_file(tmp_path):
    request_stop(tmp_path)

    assert (tmp_path / "stop_requested").is_file()


def test_parse_loss_history_extracts_epoch_loss_and_timestamp():
    history = parse_loss_history(
        "2026-01-02T03:04:05+00:00 epoch=2 loss=0.75\n"
        "not a loss line\n"
        "epoch=3 loss=0.25\n"
    )

    assert history == [
        {"epoch": 2, "loss": 0.75, "timestamp": "2026-01-02T03:04:05+00:00"},
        {"epoch": 3, "loss": 0.25, "timestamp": None},
    ]


def test_estimate_eta_uses_elapsed_time_and_completed_epochs():
    assert estimate_eta(elapsed_seconds=120, completed_epochs=2, max_epochs=10) == 480


def test_estimate_eta_handles_missing_or_completed_progress():
    assert estimate_eta(elapsed_seconds=120, completed_epochs=0, max_epochs=10) is None
    assert estimate_eta(elapsed_seconds=120, completed_epochs=10, max_epochs=10) == 0
    assert estimate_eta(elapsed_seconds=0, completed_epochs=2, max_epochs=10) is None


def test_collect_recent_samples_reads_review_manifest(tmp_path):
    output_dir = tmp_path / "review_samples" / "last_123"
    output_dir.mkdir(parents=True)
    audio = output_dir / "0.wav"
    audio.write_bytes(b"wav")
    manifest = {
        "checkpoint": "last.ckpt",
        "phrases": ["One outside phrase.", "Two outside phrase."],
        "created_at": "2026-01-02T03:04:05+00:00",
        "step": 123,
        "files": [str(audio)],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    samples = collect_recent_samples(tmp_path)

    assert len(samples) == 1
    assert samples[0]["url"] == "/samples/review_samples/last_123/0.wav"
    assert samples[0]["transcript"] == "One outside phrase."
    assert samples[0]["step"] == 123
    assert samples[0]["timestamp"] == "2026-01-02T03:04:05+00:00"


def test_sample_step_reads_checkpoint_metadata(tmp_path, monkeypatch):
    from voice_clone_trainer.dashboard import _sample_step

    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"checkpoint")

    class FakeTorch:
        @staticmethod
        def load(*args, **kwargs):
            return {"global_step": 456}

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    assert _sample_step(str(checkpoint)) == 456


def test_status_endpoint_reports_training_progress(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({
        "state": "running",
        "command": ["train", "--trainer.max_epochs", "20"],
    }), encoding="utf-8")
    (tmp_path / "training.log").write_text("epoch=2 loss=0.5\n", encoding="utf-8")
    checkpoint = tmp_path / "lightning_logs" / "version_0" / "checkpoints" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    with running_server(tmp_path) as base_url:
        with urlopen(base_url + "/api/status") as response:
            payload = json.load(response)

    assert payload["state"] == "running"
    assert payload["current_epoch"] == 2
    assert payload["max_epochs"] == 20
    assert payload["latest_checkpoint"] == str(checkpoint)
    assert payload["stop_requested"] is False
    assert payload["run_dir"] == str(tmp_path.resolve())


def test_dashboard_page_contains_monitor_controls(tmp_path):
    with running_server(tmp_path) as base_url:
        with urlopen(base_url + "/") as response:
            html = response.read().decode("utf-8")
            content_type = response.headers.get_content_type()

    assert content_type == "text/html"
    assert 'name="viewport"' in html
    assert "Loss" in html
    assert "Stop" in html
    assert "review" in html.lower()
    assert 'id="metric-select"' in html
    assert "sample-meta" in html


def test_loss_endpoint_returns_history_from_run_logs(tmp_path):
    (tmp_path / "training.log").write_text("epoch=1 loss=1.0\nepoch=2 loss=0.5\n", encoding="utf-8")
    (tmp_path / "progress.log").write_text("epoch=3 loss=0.25\n", encoding="utf-8")

    with running_server(tmp_path) as base_url:
        with urlopen(base_url + "/api/loss") as response:
            payload = json.load(response)

    assert [entry["loss"] for entry in payload["history"]] == [1.0, 0.5, 0.25]


def test_samples_endpoint_returns_audio_and_sidecar_transcript(tmp_path):
    output_dir = tmp_path / "review_samples" / "checkpoint_1"
    output_dir.mkdir(parents=True)
    (output_dir / "0.wav").write_bytes(b"wav")
    (output_dir / "0.txt").write_text("A review sentence.", encoding="utf-8")

    with running_server(tmp_path) as base_url:
        with urlopen(base_url + "/api/samples") as response:
            payload = json.load(response)

    assert payload["samples"][0]["transcript"] == "A review sentence."
    assert payload["samples"][0]["url"].endswith("/0.wav")


def test_stop_endpoint_writes_stop_requested_flag(tmp_path):
    with running_server(tmp_path) as base_url:
        request = Request(base_url + "/api/stop", data=b"", method="POST")
        with urlopen(request) as response:
            payload = json.load(response)

    assert payload["stop_requested"] is True
    assert (tmp_path / "stop_requested").is_file()


def test_wav_endpoint_serves_audio_and_rejects_paths_outside_run(tmp_path):
    run_dir = tmp_path / "run"
    audio = run_dir / "review_samples" / "clip.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"wav audio")
    (tmp_path / "outside.wav").write_bytes(b"outside")

    with running_server(run_dir) as base_url:
        with urlopen(base_url + "/samples/review_samples/clip.wav") as response:
            assert response.read() == b"wav audio"
            assert response.headers.get_content_type() == "audio/wav"
        for path in ("/samples/../outside.wav", "/samples/status.json", "/samples/missing.wav"):
            try:
                urlopen(base_url + path)
            except HTTPError as error:
                assert error.code == 404
            else:
                raise AssertionError(f"Expected 404 for {path}")


def test_api_handles_missing_run_files(tmp_path):
    with running_server(tmp_path / "missing") as base_url:
        with urlopen(base_url + "/api/status") as response:
            status = json.load(response)
        with urlopen(base_url + "/api/loss") as response:
            loss = json.load(response)
        with urlopen(base_url + "/api/samples") as response:
            samples = json.load(response)

    assert status["state"] == "unknown"
    assert status["current_epoch"] is None
    assert status["eta_seconds"] is None
    assert status["latest_checkpoint"] is None
    assert loss == {"history": []}
    assert samples == {"samples": []}


def test_serve_dashboard_runs_blocking_server_and_closes_it(monkeypatch, tmp_path):
    events = []

    class FakeServer:
        def serve_forever(self):
            events.append("serve")

        def server_close(self):
            events.append("close")

    def fake_create_server(run_dir, host, port):
        events.append((run_dir, host, port))
        return FakeServer()

    monkeypatch.setattr("voice_clone_trainer.dashboard.create_server", fake_create_server)
    serve_dashboard(tmp_path, "127.0.0.1", 16007)

    assert events == [(tmp_path, "127.0.0.1", 16007), "serve", "close"]


def test_eta_from_checkpoints_uses_epoch_rate(tmp_path):
    from voice_clone_trainer.dashboard import _eta_from_checkpoints

    checkpoint_dir = tmp_path / "lightning_logs" / "version_0" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    first = checkpoint_dir / "epoch=10-val_mel=0.5.ckpt"
    second = checkpoint_dir / "epoch=20-val_mel=0.4.ckpt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    os.utime(first, (100, 100))
    os.utime(second, (200, 200))

    assert _eta_from_checkpoints(tmp_path, 40) == 200


def test_parse_loss_history_extracts_styletts2_log_format():
    history = parse_loss_history(
        "Epoch [3/50], Step [10/100], Loss: 0.12345, Disc Loss: 0.5\n"
    )

    assert history == [{"epoch": 3, "loss": 0.12345, "timestamp": None}]


def test_status_endpoint_reads_styletts2_config_and_checkpoints(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({
        "state": "running",
        "command": ["python", "train_finetune.py", "--config_path", "styletts2_config.json"],
    }), encoding="utf-8")
    (tmp_path / "styletts2_config.json").write_text(json.dumps({"epochs": 7}), encoding="utf-8")
    checkpoint = tmp_path / "Models" / "epoch_2nd_00002.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    with running_server(tmp_path) as base_url:
        with urlopen(base_url + "/api/status") as response:
            payload = json.load(response)

    assert payload["current_epoch"] == 3
    assert payload["max_epochs"] == 7
    assert payload["latest_checkpoint"] == str(checkpoint)
