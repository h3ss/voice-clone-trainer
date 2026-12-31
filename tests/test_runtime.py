from voice_clone_trainer.runtime import TrainingRun, choose_batch_size, find_checkpoints, parse_gpu_memory
import json


def test_choose_batch_size_uses_available_vram():
    assert choose_batch_size(
        free_mib=12000,
        reserve_mib=2000,
        memory_per_batch_mib=1000,
        max_batch=16,
    ) == 10


def test_choose_batch_size_respects_bounds():
    assert choose_batch_size(
        free_mib=500,
        reserve_mib=2000,
        memory_per_batch_mib=1000,
    ) == 1
    assert choose_batch_size(
        free_mib=50000,
        reserve_mib=2000,
        memory_per_batch_mib=1000,
        max_batch=4,
    ) == 4


def test_parse_gpu_memory():
    memory = parse_gpu_memory("24564, 9201, 72\n")

    assert memory.total_mib == 24564
    assert memory.used_mib == 9201
    assert memory.free_mib == 15363
    assert memory.utilization_percent == 72


def test_training_run_writes_logs_and_status(tmp_path):
    run = TrainingRun(
        ["python3", "-c", "import os; print(os.environ.get('CUDA_VISIBLE_DEVICES'))"],
        tmp_path,
        gpu_device=7,
        monitor_interval=0.01,
    )

    assert run.run() == 0
    assert "7" in run.log_path.read_text()
    assert run.progress_path.exists()
    status = json.loads(run.status_path.read_text())
    assert status["state"] == "completed"
    assert status["returncode"] == 0


def test_training_run_limits_cpu_threads(tmp_path):
    run = TrainingRun(
        ["python3", "-c", "import os; print(os.environ.get('OMP_NUM_THREADS'))"],
        tmp_path,
        cpu_threads=4,
        monitor_interval=0.01,
    )

    assert run.run() == 0
    assert "4" in run.log_path.read_text()


def test_training_run_honors_a_stop_request(tmp_path):
    run = TrainingRun(
        ["python3", "-c", "import time; time.sleep(30)"],
        tmp_path,
        monitor_interval=0.01,
    )
    run.request_stop()

    run.run()

    status = json.loads(run.status_path.read_text())
    assert status["state"] == "stopped"


def test_training_run_checks_for_new_review_checkpoints(tmp_path):
    class FakeReviewGenerator:
        def __init__(self):
            self.checkpoints = []

        def generate(self, checkpoint):
            self.checkpoints.append(checkpoint)

    review = FakeReviewGenerator()
    run = TrainingRun(["python3"], tmp_path, review_generator=review)
    checkpoint = tmp_path / "lightning_logs" / "version_0" / "checkpoints" / "last.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    run._check_review_samples()

    assert review.checkpoints == [checkpoint]


def test_training_run_checks_for_styletts2_review_checkpoints(tmp_path):
    class FakeReviewGenerator:
        def __init__(self):
            self.checkpoints = []

        def generate(self, checkpoint):
            self.checkpoints.append(checkpoint)

    review = FakeReviewGenerator()
    run = TrainingRun(["python3"], tmp_path, review_generator=review)
    checkpoint = tmp_path / "Models" / "epoch_2nd_00002.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    run._check_review_samples()

    assert review.checkpoints == [checkpoint]


def test_training_run_checks_all_new_review_checkpoints(tmp_path):
    class FakeReviewGenerator:
        def __init__(self):
            self.checkpoints = []

        def generate(self, checkpoint):
            self.checkpoints.append(checkpoint)

    review = FakeReviewGenerator()
    run = TrainingRun(["python3"], tmp_path, review_generator=review)
    first = tmp_path / "Models" / "epoch_2nd_00001.pth"
    second = tmp_path / "Models" / "epoch_2nd_00002.pth"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    run._check_review_samples()

    assert set(review.checkpoints) == {first, second}


def test_training_run_uses_gpu_for_styletts2_review_by_default(tmp_path):
    class FakeReviewGenerator:
        adapter = "styletts2"
        env = None

        def generate(self, checkpoint):
            pass

    review = FakeReviewGenerator()
    run = TrainingRun(
        ["python3", "-c", "print('ok')"],
        tmp_path,
        review_generator=review,
        monitor_interval=0.01,
    )

    assert run.run() == 0
    assert review.env["CUDA_VISIBLE_DEVICES"] == "0"


def test_training_run_uses_requested_review_gpu(tmp_path):
    class FakeReviewGenerator:
        adapter = "omnivoice"
        env = None

        def generate(self, checkpoint):
            pass

    review = FakeReviewGenerator()
    run = TrainingRun(
        ["python3", "-c", "print('ok')"],
        tmp_path,
        gpu_device=1,
        review_gpu_device=0,
        review_generator=review,
        monitor_interval=0.01,
    )

    assert run.run() == 0
    assert review.env["CUDA_VISIBLE_DEVICES"] == "0"


def test_review_discovery_ignores_missing_checkpoint(tmp_path, monkeypatch):
    class FakeReviewGenerator:
        def __init__(self):
            self.checkpoints = []

        def generate(self, checkpoint):
            self.checkpoints.append(checkpoint)

    review = FakeReviewGenerator()
    run = TrainingRun(["python3"], tmp_path, review_generator=review)
    missing = tmp_path / "checkpoint-1"
    monkeypatch.setattr("voice_clone_trainer.runtime.find_checkpoints", lambda _: [missing])

    run._check_review_samples()

    assert review.checkpoints == []


def test_resume_skips_existing_review_manifests(tmp_path):
    checkpoint = tmp_path / "checkpoint-epoch-5"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    review_dir = tmp_path / "review_samples" / "old"
    review_dir.mkdir(parents=True)
    (review_dir / "manifest.json").write_text(json.dumps({"checkpoint": str(checkpoint)}))

    class FakeReviewGenerator:
        def __init__(self):
            self.checkpoints = []

        def generate(self, checkpoint):
            self.checkpoints.append(checkpoint)

    review = FakeReviewGenerator()
    run = TrainingRun(["python3"], tmp_path, review_generator=review)
    run._load_reviewed_checkpoint_signatures()
    run._check_review_samples()

    assert review.checkpoints == []


def test_checkpoint_discovery_prunes_large_checkpoint_directories(tmp_path):
    checkpoint = tmp_path / "checkpoint-epoch-5"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    nested = checkpoint / "nested" / "ignored.pth"
    nested.parent.mkdir()
    nested.write_bytes(b"ignored")
    styletts2 = tmp_path / "Models" / "epoch_2nd_00002.pth"
    styletts2.parent.mkdir()
    styletts2.write_bytes(b"checkpoint")

    found = find_checkpoints(tmp_path)

    assert checkpoint in found
    assert styletts2 in found
    assert nested not in found
