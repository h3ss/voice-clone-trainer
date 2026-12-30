"""Local HTTP dashboard for monitoring a training run."""

from __future__ import annotations

from pathlib import Path
import json
import re
import shlex
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote, urlsplit

from .runtime import find_checkpoints


STOP_REQUESTED_FILENAME = "stop_requested"


def request_stop(run_dir: str | Path) -> None:
    """Create the flag that tells the training runtime to stop."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    (run_path / STOP_REQUESTED_FILENAME).write_text("stop requested\n", encoding="utf-8")


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LOSS_RE = re.compile(rf"(?<![\w])(?:train_)?loss\s*[:=]\s*({_NUMBER})", re.IGNORECASE)
_EPOCH_RE = re.compile(r"(?<![\w])epoch\s*[:=]\s*(\d+)", re.IGNORECASE)
_EPOCH_WORD_RE = re.compile(r"(?<![\w])epoch\s+(\d+)(?:\s|/|:|$)", re.IGNORECASE)
_STYLETTS2_EPOCH_RE = re.compile(r"\bEpoch\s+\[(\d+)\s*/\s*(\d+)\]", re.IGNORECASE)
_CHECKPOINT_EPOCH_RE = re.compile(r"(?P<prefix>epochs?)_2nd_(?P<number>\d+)", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _source_text(source: str | Path) -> str:
    if isinstance(source, Path):
        path = source
    else:
        if "\n" in source or _LOSS_RE.search(source):
            return source
        path = Path(source)
    if path.is_dir():
        return "\n".join(_read_text(path / name) for name in ("training.log", "progress.log"))
    return _read_text(path) if path.exists() else source if isinstance(source, str) else ""


def _tensorboard_loss_history(run_path: Path) -> list[dict]:
    """Read scalar loss events when TensorBoard is available."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    history = []
    for event_path in run_path.rglob("events.out.tfevents*"):
        try:
            accumulator = EventAccumulator(str(event_path), size_guidance={"scalars": 10000})
            accumulator.Reload()
            tags = accumulator.Tags().get("scalars", [])
            for tag in tags:
                if not any(name in tag for name in ("loss", "mel")):
                    continue
                for event in accumulator.Scalars(tag):
                    history.append({
                        "step": event.step,
                        "loss": event.value,
                        "timestamp": None,
                        "tag": tag,
                    })
        except (OSError, ValueError, EOFError):
            continue
    return history


def parse_loss_history(source: str | Path) -> list[dict]:
    """Parse epoch/loss records from TensorBoard events or log text."""
    if isinstance(source, Path) and source.is_dir():
        tensorboard_history = _tensorboard_loss_history(source)
        if tensorboard_history:
            return tensorboard_history
    history = []
    for line in _source_text(source).splitlines():
        loss_match = _LOSS_RE.search(line)
        if loss_match is None:
            continue
        epoch_match = (
            _EPOCH_RE.search(line)
            or _EPOCH_WORD_RE.search(line)
            or _STYLETTS2_EPOCH_RE.search(line)
        )
        timestamp_match = _TIMESTAMP_RE.search(line)
        history.append({
            "epoch": int(epoch_match.group(1)) if epoch_match else None,
            "loss": float(loss_match.group(1)),
            "timestamp": timestamp_match.group(0) if timestamp_match else None,
        })
    return history


def estimate_eta(
    elapsed_seconds: float,
    completed_epochs: int,
    max_epochs: int,
) -> float | None:
    """Estimate remaining seconds from average time per completed epoch."""
    if max_epochs <= 0 or completed_epochs <= 0 or elapsed_seconds <= 0:
        return None
    remaining_epochs = max(0, max_epochs - completed_epochs)
    return elapsed_seconds * remaining_epochs / completed_epochs


def _sample_url(run_path: Path, audio_path: Path) -> str:
    relative = audio_path.resolve().relative_to(run_path.resolve())
    return "/samples/" + quote(relative.as_posix(), safe="/")


def _sidecar_transcript(audio_path: Path) -> str:
    for candidate in (audio_path.with_suffix(".txt"), audio_path.with_suffix(".transcript.txt")):
        text = _read_text(candidate).strip()
        if text:
            return text
    return ""


def _checkpoint_epoch_from_name(value: str) -> int | None:
    """Return the completed epoch encoded in a trainer checkpoint name."""
    match = re.search(r"checkpoint-epoch-(\d+)", Path(value).name)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:epoch|step)=(\d+)", Path(value).name)
    if match:
        return int(match.group(1))
    match = _CHECKPOINT_EPOCH_RE.search(Path(value).name)
    if match is None:
        return None
    epoch = int(match.group("number"))
    # StyleTTS2 saves zero-based epoch_2nd_* files after completing an epoch.
    return epoch + 1 if match.group("prefix").lower() == "epoch" else epoch


def _checkpoint_paths(run_path: Path) -> list[Path]:
    try:
        return find_checkpoints(run_path)
    except OSError:
        return []


def _step_from_checkpoint(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    return _checkpoint_epoch_from_name(value)


_SAMPLE_STEP_CACHE: dict[tuple[str, int], int | None] = {}


def _sample_step(value: object) -> int | None:
    """Read a clip's step from its checkpoint, including older manifests."""
    step = _step_from_checkpoint(value)
    if step is not None or not isinstance(value, str):
        return step
    try:
        path = Path(value)
        key = (value, path.stat().st_mtime_ns)
    except OSError:
        return None
    if key in _SAMPLE_STEP_CACHE:
        return _SAMPLE_STEP_CACHE[key]
    try:
        import torch

        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        step = None
    else:
        step = None
        if isinstance(data, dict):
            for key_name in ("global_step", "epoch"):
                candidate = data.get(key_name)
                if isinstance(candidate, int):
                    step = candidate
                    break
    _SAMPLE_STEP_CACHE[key] = step
    return step


def collect_recent_samples(run_dir: str | Path, limit: int = 6) -> list[dict]:
    """Collect review clips from newest manifests, with sidecar fallback."""
    run_path = Path(run_dir)
    review_root = run_path / "review_samples"
    if not review_root.is_dir() or limit <= 0:
        return []

    manifests = []
    for manifest_path in review_root.rglob("manifest.json"):
        try:
            data = json.loads(_read_text(manifest_path))
            modified = manifest_path.stat().st_mtime_ns
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        manifests.append((str(data.get("created_at") or ""), modified, manifest_path, data))
    manifests.sort(key=lambda item: (item[0], item[1]), reverse=True)

    samples = []
    seen = set()
    for _, _, manifest_path, data in manifests:
        files = data.get("files")
        phrases = data.get("phrases")
        if not isinstance(files, list):
            continue
        if not isinstance(phrases, list):
            phrases = []
        for index, file_value in enumerate(files):
            if not isinstance(file_value, str):
                continue
            audio_path = Path(file_value)
            if not audio_path.is_absolute():
                audio_path = manifest_path.parent / audio_path
            try:
                audio_path = audio_path.resolve()
                audio_path.relative_to(run_path.resolve())
            except (OSError, ValueError):
                continue
            if audio_path.suffix.lower() != ".wav" or not audio_path.is_file() or audio_path in seen:
                continue
            seen.add(audio_path)
            transcript = phrases[index] if index < len(phrases) and isinstance(phrases[index], str) else ""
            samples.append({
                "url": _sample_url(run_path, audio_path),
                "transcript": transcript or _sidecar_transcript(audio_path),
                "created_at": data.get("created_at"),
                "timestamp": data.get("created_at"),
                "step": data.get("step") if isinstance(data.get("step"), int) else _sample_step(data.get("checkpoint")),
                "checkpoint": data.get("checkpoint"),
            })
            if len(samples) >= limit:
                return samples

    if not samples:
        audio_files = sorted(
            (path for path in review_root.rglob("*.wav") if path.is_file()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for audio_path in audio_files[:limit]:
            try:
                audio_path = audio_path.resolve()
                audio_path.relative_to(run_path.resolve())
            except (OSError, ValueError):
                continue
            samples.append({
                "url": _sample_url(run_path, audio_path),
                "transcript": _sidecar_transcript(audio_path),
                "created_at": None,
                "timestamp": None,
                "step": None,
                "checkpoint": None,
            })
    return samples


def _read_status(run_path: Path) -> dict:
    try:
        value = json.loads(_read_text(run_path / "status.json"))
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _command_option(command, option: str) -> str | None:
    if isinstance(command, str):
        try:
            tokens = shlex.split(command)
        except ValueError:
            return None
    elif isinstance(command, (list, tuple)):
        tokens = [str(token) for token in command]
    else:
        return None
    for index, token in enumerate(tokens):
        if token == option and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(option + "="):
            return token.split("=", 1)[1]
    return None


def _as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_timestamp(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _elapsed_seconds(run_path: Path, status: dict) -> float | None:
    started = _parse_timestamp(status.get("started_at"))
    if started is not None:
        return max(0.0, (datetime.now(timezone.utc) - started).total_seconds())
    timestamps = []
    for name in ("training.log", "progress.log"):
        for match in _TIMESTAMP_RE.finditer(_read_text(run_path / name)):
            parsed = _parse_timestamp(match.group(0))
            if parsed is not None:
                timestamps.append(parsed)
    if len(timestamps) < 2:
        return None
    return max(0.0, (max(timestamps) - min(timestamps)).total_seconds())


def _latest_checkpoint(run_path: Path) -> str | None:
    checkpoints = _checkpoint_paths(run_path)
    if not checkpoints:
        return None
    try:
        latest = max(checkpoints, key=lambda path: path.stat().st_mtime_ns)
    except OSError:
        return None
    return str(latest.resolve())


def _checkpoint_epochs(run_path: Path) -> list[tuple[int, float]]:
    entries = []
    for path in _checkpoint_paths(run_path):
        epoch = _checkpoint_epoch_from_name(path.name)
        if epoch is not None:
            try:
                entries.append((epoch, path.stat().st_mtime))
            except OSError:
                continue
    return sorted(entries)


def _eta_from_checkpoints(run_path: Path, max_epochs: int | None) -> float | None:
    if max_epochs is None:
        return None
    entries = _checkpoint_epochs(run_path)
    if len(entries) < 2:
        return None
    first_epoch, first_time = entries[0]
    last_epoch, last_time = entries[-1]
    epoch_delta = last_epoch - first_epoch
    seconds = last_time - first_time
    if epoch_delta <= 0 or seconds <= 0:
        return None
    return seconds * max(0, max_epochs - last_epoch) / epoch_delta


def _config_max_epochs(run_path: Path) -> int | None:
    """Read the epoch limit from a generated StyleTTS2 run config."""
    try:
        config = json.loads(_read_text(run_path / "styletts2_config.json"))
    except (ValueError, TypeError):
        try:
            config = json.loads(_read_text(run_path / "train_config.json"))
        except (ValueError, TypeError):
            return None
    if isinstance(config, dict):
        return _as_int(config.get("epochs", config.get("max_epochs")))
    return None


def _run_status(run_dir: str | Path) -> dict:
    run_path = Path(run_dir).resolve()
    status = _read_status(run_path)
    history = parse_loss_history(run_path)
    logged_epochs = []
    for name in ("training.log", "progress.log"):
        text = _read_text(run_path / name)
        for pattern in (_EPOCH_RE, _EPOCH_WORD_RE, _STYLETTS2_EPOCH_RE):
            logged_epochs.extend(int(match.group(1)) for match in pattern.finditer(text))
    history_epochs = [entry["epoch"] for entry in history if entry.get("epoch") is not None]
    current_epoch = _as_int(status.get("current_epoch", status.get("epoch")))
    if current_epoch is None and logged_epochs + history_epochs:
        current_epoch = max(logged_epochs + history_epochs)
    checkpoint_epochs = _checkpoint_epochs(run_path)
    if checkpoint_epochs:
        current_epoch = checkpoint_epochs[-1][0]
    max_epochs = _as_int(status.get("max_epochs"))
    if max_epochs is None:
        max_epochs = _as_int(_command_option(status.get("command"), "--trainer.max_epochs"))
    if max_epochs is None:
        max_epochs = _config_max_epochs(run_path)
    state = str(status.get("state") or "unknown")
    eta = None
    if state in {"completed", "failed"}:
        eta = 0.0
    elif max_epochs is not None:
        eta = _eta_from_checkpoints(run_path, max_epochs)
        if eta is None and current_epoch is not None:
            eta = estimate_eta(_elapsed_seconds(run_path, status) or 0.0, current_epoch, max_epochs)
    payload = dict(status)
    payload.update({
        "state": state,
        "current_epoch": current_epoch,
        "max_epochs": max_epochs,
        "eta_seconds": eta,
        "eta": eta,
        "latest_checkpoint": _latest_checkpoint(run_path),
        "run_dir": str(run_path),
        "stop_requested": (run_path / STOP_REQUESTED_FILENAME).exists(),
    })
    return payload


class _DashboardHandler(BaseHTTPRequestHandler):
    server_version = "VoiceCloneDashboard/1.0"

    def log_message(self, format, *args):
        return

    @property
    def run_path(self) -> Path:
        return self.server.run_dir

    def _send_bytes(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, status: int, payload) -> None:
        self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _not_found(self) -> None:
        self._send_json(404, {"error": "not found"})

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            template = Path(__file__).parent / "templates" / "dashboard.html"
            try:
                content = template.read_bytes()
            except OSError:
                self._send_json(500, {"error": "dashboard template unavailable"})
            else:
                self._send_bytes(200, content, "text/html; charset=utf-8")
        elif path == "/api/status":
            self._send_json(200, _run_status(self.run_path))
        elif path == "/api/loss":
            self._send_json(200, {"history": parse_loss_history(self.run_path)})
        elif path == "/api/samples":
            self._send_json(200, {"samples": collect_recent_samples(self.run_path)})
        elif path.startswith("/samples/"):
            self._serve_wav(path[len("/samples/"):])
        else:
            self._not_found()

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/stop":
            self._not_found()
            return
        request_stop(self.run_path)
        self._send_json(200, {"ok": True, "stop_requested": True})

    def _serve_wav(self, encoded_path: str) -> None:
        relative = unquote(encoded_path)
        if not relative or relative.startswith("/") or "\x00" in relative:
            self._not_found()
            return
        try:
            audio_path = (self.run_path / relative).resolve()
            audio_path.relative_to(self.run_path)
        except (OSError, ValueError):
            self._not_found()
            return
        if audio_path.suffix.lower() != ".wav" or not audio_path.is_file():
            self._not_found()
            return
        try:
            content = audio_path.read_bytes()
        except OSError:
            self._not_found()
            return
        self._send_bytes(200, content, "audio/wav")


def create_server(run_dir: str | Path, host: str = "0.0.0.0", port: int = 16007) -> ThreadingHTTPServer:
    """Create a server without starting it, useful for embedding and tests."""
    server = ThreadingHTTPServer((host, port), _DashboardHandler)
    server.daemon_threads = True
    server.run_dir = Path(run_dir).resolve()
    return server


def serve_dashboard(run_dir: str | Path, host: str = "0.0.0.0", port: int = 16007) -> None:
    """Serve the dashboard until interrupted."""
    server = create_server(run_dir, host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
