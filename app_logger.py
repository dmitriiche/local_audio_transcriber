"""Optional file logging for model errors and warnings.

Logs are written next to the application when the user enables
"Save logs" in the menu. When the active file would exceed 1 GB a new
file is started and the old one is kept under a timestamped name.
"""
from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

APP_DIR = Path(__file__).parent.resolve()
LOG_PATH = APP_DIR / "whisper.log"
MAX_LOG_BYTES = 1 * 1024 * 1024 * 1024  # 1 GB

_LOGGER_NAME = "whisper"
_lock = threading.RLock()
_enabled = False
_handler: logging.Handler | None = None
_stderr_guard = threading.local()
_saved_stderr = None
_python_stderr_replacement = None
_stderr_fd_backup: int | None = None
_stderr_reader_thread: threading.Thread | None = None
_stderr_pipe_r: int | None = None
_stderr_pipe_w: int | None = None
_prev_root_level: int | None = None

log = logging.getLogger(_LOGGER_NAME)
log.addHandler(logging.NullHandler())
log.setLevel(logging.DEBUG)
log.propagate = False


class _SizeRotatingFileHandler(logging.FileHandler):
    """Append to *filename*; archive it and start a new file past *max_bytes*."""

    def __init__(self, filename: Path, max_bytes: int) -> None:
        super().__init__(str(filename), mode="a", encoding="utf-8", delay=True)
        self._path = filename
        self.max_bytes = max_bytes

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record) + self.terminator
            incoming = len(msg.encode("utf-8", errors="replace"))
            self._rotate_if_needed(incoming)
            super().emit(record)
            self.flush()
        except Exception:  # noqa: BLE001
            self.handleError(record)

    def _rotate_if_needed(self, incoming: int) -> None:
        if self.max_bytes <= 0:
            return
        try:
            current = self._path.stat().st_size if self._path.exists() else 0
        except OSError:
            return
        if current == 0 or current + incoming <= self.max_bytes:
            return
        if self.stream:
            self.stream.close()
            self.stream = None
        dest = _archived_path(self._path)
        try:
            self._path.rename(dest)
        except OSError:
            return
        self.stream = self._open()


def _archived_path(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    n = 1
    while dest.exists():
        dest = path.with_name(f"{path.stem}_{stamp}_{n}{path.suffix}")
        n += 1
    return dest


def _formatter() -> logging.Formatter:
    return logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def is_enabled() -> bool:
    return _enabled


def get_log_path() -> Path:
    return LOG_PATH


def set_enabled(enabled: bool) -> Path | None:
    """Turn file logging on or off. Returns the active log path when enabled."""
    with _lock:
        if enabled:
            _start()
            return LOG_PATH
        _stop()
        return None


def warning(message: str, *args: object) -> None:
    if _enabled:
        log.warning(message, *args)


def error(message: str, *args: object) -> None:
    if _enabled:
        log.error(message, *args)


def info(message: str, *args: object) -> None:
    if _enabled:
        log.info(message, *args)


def exception(message: str, *args: object) -> None:
    if _enabled:
        log.exception(message, *args)


def _start() -> None:
    global _enabled, _handler, _prev_root_level
    if _enabled:
        return

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = _SizeRotatingFileHandler(LOG_PATH, MAX_LOG_BYTES)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_formatter())

    log.addHandler(handler)
    _handler = handler

    root = logging.getLogger()
    _prev_root_level = root.level
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    logging.captureWarnings(True)

    for name, level in (
        ("faster_whisper", logging.INFO),
        ("ctranslate2", logging.INFO),
        ("huggingface_hub", logging.WARNING),
        ("py.warnings", logging.WARNING),
    ):
        lg = logging.getLogger(name)
        lg.setLevel(level)
        if handler not in lg.handlers:
            lg.addHandler(handler)
        lg.propagate = False

    _enabled = True
    _capture_stderr()
    info("======== log session start ========")
    for line in _diagnostics_lines():
        info("%s", line)


def _stop() -> None:
    global _enabled, _handler, _prev_root_level
    if not _enabled:
        return

    info("======== log session end ========")
    _restore_stderr()
    _enabled = False
    logging.captureWarnings(False)

    handler = _handler
    _handler = None
    if handler is not None:
        log.removeHandler(handler)
        root = logging.getLogger()
        root.removeHandler(handler)
        for name in ("faster_whisper", "ctranslate2", "huggingface_hub", "py.warnings"):
            logging.getLogger(name).removeHandler(handler)
        handler.close()

    if _prev_root_level is not None:
        logging.getLogger().setLevel(_prev_root_level)
        _prev_root_level = None


def _diagnostics_lines() -> list[str]:
    lines = [
        f"platform={platform.platform()}",
        f"python={sys.version.replace(chr(10), ' ')}",
        f"executable={sys.executable}",
        f"app_dir={APP_DIR}",
    ]
    # Only inspect libraries that are already imported so enabling logs
    # does not initialize CUDA by itself.
    ct2 = sys.modules.get("ctranslate2")
    if ct2 is not None:
        lines.append(f"ctranslate2={getattr(ct2, '__version__', 'unknown')}")
        try:
            lines.append(f"ctranslate2.cuda_device_count={ct2.get_cuda_device_count()}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"ctranslate2.cuda_device_count=error ({exc})")
    else:
        lines.append("ctranslate2=not imported yet")

    fw = sys.modules.get("faster_whisper")
    if fw is not None:
        lines.append(f"faster_whisper={getattr(fw, '__version__', 'unknown')}")
    else:
        lines.append("faster_whisper=not imported yet")

    try:
        completed = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        text = (completed.stdout or completed.stderr or "").strip()
        if text:
            lines.append(f"nvidia-smi: {text.splitlines()[0]}")
        else:
            lines.append(f"nvidia-smi: exit {completed.returncode}")
    except FileNotFoundError:
        lines.append("nvidia-smi=not found")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"nvidia-smi=error ({exc})")

    return lines


def _log_stderr_line(line: str) -> None:
    if not _enabled or not line.strip():
        return
    if getattr(_stderr_guard, "active", False):
        return
    _stderr_guard.active = True
    try:
        log.warning("stderr: %s", line.rstrip("\r\n"))
    finally:
        _stderr_guard.active = False


def _capture_stderr() -> None:
    """Capture Python stderr and, when possible, native fd 2 (CUDA / CTranslate2)."""
    global _saved_stderr, _python_stderr_replacement
    _saved_stderr = sys.stderr
    if _capture_fd2():
        # Point Python stderr at the pipe (fd 2) so lines are logged once by the reader.
        try:
            _python_stderr_replacement = os.fdopen(
                os.dup(2), "w", encoding="utf-8", errors="replace", buffering=1
            )
            sys.stderr = _python_stderr_replacement
            return
        except OSError:
            _python_stderr_replacement = None
    sys.stderr = _StderrTee(_saved_stderr, _log_stderr_line)


def _restore_stderr() -> None:
    global _saved_stderr, _python_stderr_replacement
    global _stderr_fd_backup, _stderr_pipe_r, _stderr_pipe_w, _stderr_reader_thread
    replacement = _python_stderr_replacement
    _python_stderr_replacement = None
    reader = _stderr_reader_thread
    if _saved_stderr is not None:
        sys.stderr = _saved_stderr
        _saved_stderr = None
    if replacement is not None:
        try:
            replacement.close()
        except Exception:  # noqa: BLE001
            pass
    if _stderr_fd_backup is not None:
        try:
            os.dup2(_stderr_fd_backup, 2)
            os.close(_stderr_fd_backup)
        except OSError:
            pass
        _stderr_fd_backup = None
    if _stderr_pipe_w is not None:
        try:
            os.close(_stderr_pipe_w)
        except OSError:
            pass
        _stderr_pipe_w = None
    # Closing the read end unblocks os.read if any extra write handles remain.
    if _stderr_pipe_r is not None:
        try:
            os.close(_stderr_pipe_r)
        except OSError:
            pass
        _stderr_pipe_r = None
    if reader is not None:
        reader.join(timeout=1.0)
    _stderr_reader_thread = None


def _capture_fd2() -> bool:
    """Redirect OS-level stderr so C/CUDA messages reach the log under pythonw."""
    global _stderr_fd_backup, _stderr_pipe_r, _stderr_pipe_w, _stderr_reader_thread
    try:
        backup = os.dup(2)
        pipe_r, pipe_w = os.pipe()
        os.dup2(pipe_w, 2)
    except OSError:
        return False
    _stderr_fd_backup = backup
    _stderr_pipe_r = pipe_r
    _stderr_pipe_w = pipe_w
    thread = threading.Thread(target=_drain_fd2, args=(pipe_r, backup), daemon=True)
    _stderr_reader_thread = thread
    thread.start()
    return True


def _drain_fd2(pipe_r: int, echo_fd: int) -> None:
    buf = b""
    try:
        while True:
            chunk = os.read(pipe_r, 4096)
            if not chunk:
                break
            try:
                os.write(echo_fd, chunk)
            except OSError:
                pass
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                text = raw.decode("utf-8", errors="replace").rstrip("\r")
                if text.strip():
                    _log_stderr_line(text)
    except OSError:
        pass


class _StderrTee:
    def __init__(self, original, write_line) -> None:  # noqa: ANN001
        self._original = original
        self._write_line = write_line
        self._buf = ""

    def write(self, data) -> int:  # noqa: ANN001
        if not isinstance(data, str):
            data = data.decode("utf-8", errors="replace")
        if self._original is not None:
            try:
                self._original.write(data)
            except Exception:  # noqa: BLE001
                pass
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._write_line(line)
        return len(data)

    def flush(self) -> None:
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str):
        return getattr(self._original, name)
