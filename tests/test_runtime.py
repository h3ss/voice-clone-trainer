from voice_clone_trainer.runtime import TrainingRun, choose_batch_size, parse_gpu_memory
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
