"""GPU-aware training runtime and progress monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class GpuMemory:
    total_mib: int
    used_mib: int
    utilization_percent: int

    @property
    def free_mib(self) -> int:
        return self.total_mib - self.used_mib


def parse_gpu_memory(output: str) -> GpuMemory:
    """Parse one nvidia-smi CSV row containing total, used, and utilization."""
    values = [int(value.strip()) for value in output.strip().splitlines()[0].split(",")]
    if len(values) != 3:
        raise ValueError(f"Expected three GPU statistics, got {values!r}")
    return GpuMemory(*values)


def read_gpu_memory(device: int = 0) -> GpuMemory:
    command = [
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
        "-i",
        str(device),
    ]
    output = subprocess.check_output(command, text=True)
    return parse_gpu_memory(output)


def choose_batch_size(
    free_mib: int,
    *,
    reserve_mib: int = 2048,
    memory_per_batch_mib: int = 1024,
    min_batch: int = 1,
    max_batch: int = 16,
) -> int:
    """Choose a conservative batch size from currently free VRAM."""
    if memory_per_batch_mib <= 0:
        raise ValueError("memory_per_batch_mib must be positive")
    usable_mib = max(0, free_mib - reserve_mib)
    return max(min_batch, min(max_batch, usable_mib // memory_per_batch_mib))


def find_checkpoints(run_dir: str | Path) -> list[Path]:
    """Find checkpoints without recursively scanning large OmniVoice directories."""
    run_path = Path(run_dir)
    checkpoints = []
    for root, dirs, files in os.walk(run_path):
        root_path = Path(root)
        kept_dirs = []
        for dirname in dirs:
            candidate = root_path / dirname
            if dirname.startswith("checkpoint-"):
                if (candidate / "config.json").is_file():
                    checkpoints.append(candidate)
                # Checkpoint contents are large and are not nested checkpoints.
                continue
            kept_dirs.append(dirname)
        dirs[:] = kept_dirs
        for filename in files:
            path = root_path / filename
            if path.suffix.lower() in {".ckpt", ".pth"}:
                checkpoints.append(path)
    return sorted(checkpoints, key=_checkpoint_sort_key)


def _checkpoint_sort_key(path: Path) -> tuple[int, str]:
    try:
        return (path.stat().st_mtime_ns, str(path))
    except FileNotFoundError:
        return (0, str(path))


class TrainingRun:
    """Run a training command while recording GPU and CPU progress."""

    def __init__(
        self,
        command: Sequence[str],
        run_dir: str | Path,
        *,
        gpu_device: int = 0,
        review_gpu_device: int | None = None,
        monitor_interval: float = 5.0,
        cpu_threads: int | None = None,
        review_generator=None,
        review_env: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = list(command)
        self.run_dir = Path(run_dir)
        self.gpu_device = gpu_device
        self.review_gpu_device = review_gpu_device
        self.monitor_interval = monitor_interval
        self.cpu_threads = cpu_threads
        self.review_generator = review_generator
        self.review_env = review_env
        self.env = env or {}
        self._reviewed_checkpoint_signatures: set[tuple[str, int, int]] = set()
        self.process: subprocess.Popen | None = None

    @property
    def log_path(self) -> Path:
        return self.run_dir / "training.log"

    @property
    def progress_path(self) -> Path:
        return self.run_dir / "progress.log"

    @property
    def status_path(self) -> Path:
        return self.run_dir / "status.json"

    def _write_status(self, state: str, returncode: int | None = None) -> None:
        status = {
            "state": state,
            "pid": self.process.pid if self.process else None,
            "returncode": returncode,
            "command": self.command,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "log": str(self.log_path),
            "progress": str(self.progress_path),
        }
        self.status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    def _cpu_percent(self) -> float:
        if self.process is None:
            return 0.0
        try:
            output = subprocess.check_output(
                ["ps", "-o", "%cpu=", "-p", str(self.process.pid)], text=True
            )
            return float(output.strip())
        except (OSError, subprocess.CalledProcessError, ValueError):
            return 0.0

    def _write_progress(self) -> None:
        try:
            memory = read_gpu_memory(self.gpu_device)
            gpu_stats = (
                f"gpu_used_mib={memory.used_mib} "
                f"gpu_free_mib={memory.free_mib} gpu_util={memory.utilization_percent}"
            )
        except (OSError, subprocess.CalledProcessError, ValueError):
            gpu_stats = "gpu_stats=unavailable"
        timestamp = datetime.now(timezone.utc).isoformat()
        line = (
            f"{timestamp} pid={self.process.pid if self.process else 'none'} "
            f"cpu_percent={self._cpu_percent():.1f} {gpu_stats}\n"
        )
        with self.progress_path.open("a", encoding="utf-8") as progress:
            progress.write(line)

    @property
    def stop_requested_path(self) -> Path:
        return self.run_dir / "stop_requested"

    def request_stop(self) -> None:
        """Ask the monitor loop to terminate the trainer gracefully."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stop_requested_path.touch()

    def _load_reviewed_checkpoint_signatures(self) -> None:
        if self.review_generator is None:
            return
        review_root = self.run_dir / "review_samples"
        if not review_root.is_dir():
            return
        for manifest_path in review_root.rglob("manifest.json"):
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                value = data.get("checkpoint")
                if not value:
                    continue
                checkpoint = Path(value)
                if not checkpoint.is_absolute():
                    checkpoint = self.run_dir / checkpoint
                stat = checkpoint.stat()
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            self._reviewed_checkpoint_signatures.add((str(checkpoint), stat.st_mtime_ns, stat.st_size))

    def _check_review_samples(self) -> None:
        if self.review_generator is None:
            return
        checkpoints = find_checkpoints(self.run_dir)
        for checkpoint in sorted(checkpoints, key=_checkpoint_sort_key):
            try:
                stat = checkpoint.stat()
            except FileNotFoundError:
                # OmniVoice renames raw checkpoints to checkpoint-epoch-N.
                continue
            signature = (str(checkpoint), stat.st_mtime_ns, stat.st_size)
            if signature in self._reviewed_checkpoint_signatures:
                continue
            try:
                self.review_generator.generate(checkpoint)
            except FileNotFoundError:
                continue
            except Exception as error:  # Review audio must not stop training.
                with self.log_path.open("a", encoding="utf-8") as log:
                    log.write(f"Review sample generation failed for {checkpoint}: {error}\n")
                continue
            self._reviewed_checkpoint_signatures.add(signature)

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def run(self) -> int:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._load_reviewed_checkpoint_signatures()
        with self.log_path.open("a", encoding="utf-8") as log:
            env = {**os.environ, **self.env, "CUDA_VISIBLE_DEVICES": str(self.gpu_device)}
            if self.cpu_threads is not None:
                for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    env[variable] = str(self.cpu_threads)
            review_env = self.review_env
            if review_env is None and getattr(self.review_generator, "adapter", None) in {"styletts2", "omnivoice"}:
                # GPU review inference keeps the monitor from falling behind the
                # checkpoint cadence; CPU inference can take minutes per checkpoint.
                review_device = self.review_gpu_device if self.review_gpu_device is not None else self.gpu_device
                review_env = {**env, "CUDA_VISIBLE_DEVICES": str(review_device)}
            if self.review_generator is not None and hasattr(self.review_generator, "env"):
                self.review_generator.env = review_env or env
            self.process = subprocess.Popen(
                self.command,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            self._write_status("running")
            stopped = False
            try:
                while self.process.poll() is None:
                    if self.stop_requested_path.exists():
                        self.stop()
                        stopped = True
                        break
                    self._check_review_samples()
                    self._write_progress()
                    time.sleep(self.monitor_interval)
                self._write_progress()
            except KeyboardInterrupt:
                self.stop()
                stopped = True
            returncode = self.process.wait()
            # The final checkpoint may appear just after the last monitor pass.
            self._check_review_samples()
            state = "stopped" if stopped else ("completed" if returncode == 0 else "failed")
            self._write_status(state, returncode)
            return returncode
