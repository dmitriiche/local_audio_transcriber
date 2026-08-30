"""CUDA runtime discovery for CTranslate2 / faster-whisper.

CTranslate2 4.x is built against CUDA 12 and cuDNN 9 but does not ship those
libraries. On Windows the interpreter ignores PATH when an extension module
resolves its dependencies, so the folders installed by the ``nvidia-*`` pip
packages have to be registered with ``os.add_dll_directory`` before
CTranslate2 loads them — otherwise the GPU is detected, the model loads on
``cuda`` and the first encoder call fails with
``Library cublas64_12.dll is not found or cannot be loaded``.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import sysconfig
import threading
from dataclasses import dataclass, field
from pathlib import Path

import app_logger as applog

IS_WINDOWS = sys.platform == "win32"

# Names checked on Windows; CTranslate2 needs cuBLAS 12 and cuDNN 9 for
# Whisper's convolutional encoder.
CRITICAL_LIBS: tuple[str, ...] = (
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
)

PIP_INSTALL_HINT = (
    r".\.venv\Scripts\pip install -r requirements-gpu.txt"
)

DEVICE_AUTO = "auto"
DEVICE_GPU = "gpu"
DEVICE_CPU = "cpu"

DEVICE_LABELS: dict[str, str] = {
    DEVICE_AUTO: "Auto (GPU if available)",
    DEVICE_GPU: "GPU (CUDA)",
    DEVICE_CPU: "CPU",
}

_lock = threading.RLock()
_registered_dirs: list[Path] = []
_dll_dir_handles: list = []
_registration_done = False
_cached_status: GpuStatus | None = None


@dataclass
class GpuStatus:
    """Result of a CUDA runtime check."""

    on_windows: bool = IS_WINDOWS
    libs: dict[str, bool] = field(default_factory=dict)
    registered_dirs: list[str] = field(default_factory=list)
    cuda_device_count: int = 0
    cuda_error: str | None = None
    gpu_names: list[str] = field(default_factory=list)

    @property
    def missing_libs(self) -> list[str]:
        return [name for name, ok in self.libs.items() if not ok]

    @property
    def libs_registered(self) -> bool:
        return bool(self.libs) and not self.missing_libs

    @property
    def cuda_usable(self) -> bool:
        if self.cuda_device_count <= 0:
            return False
        if not self.on_windows:
            return True
        return self.libs_registered

    def short_text(self) -> str:
        """One-line summary for the main window."""
        if self.cuda_device_count <= 0:
            return "GPU: not detected — CPU mode"
        if self.on_windows and not self.libs_registered:
            return "GPU: CUDA libraries not registered — CPU mode"
        return "GPU: CUDA ready (float16)"

    def report(self) -> str:
        """Multi-line report shown in the check dialog."""
        lines: list[str] = []
        if self.gpu_names:
            for name in self.gpu_names:
                lines.append(f"Device: {name}")
        lines.append(f"CUDA devices visible to CTranslate2: {self.cuda_device_count}")
        if self.cuda_error:
            lines.append(f"CTranslate2 error: {self.cuda_error}")

        lines.append("")
        if self.on_windows:
            lines.append("CUDA libraries:")
            for name, ok in self.libs.items():
                lines.append(f"  [{'OK' if ok else 'MISSING'}]  {name}")
        else:
            lines.append("CUDA library check is only performed on Windows.")

        lines.append("")
        lines.append("Registered library folders:")
        if self.registered_dirs:
            lines.extend(f"  {d}" for d in self.registered_dirs)
        else:
            lines.append("  (none found)")

        lines.append("")
        if self.cuda_usable:
            lines.append("Result: GPU inference is available.")
        elif self.cuda_device_count <= 0:
            lines.append(
                "Result: no CUDA device is visible. Transcription will run on the CPU.\n"
                "Check that the NVIDIA driver is installed (run nvidia-smi)."
            )
        else:
            lines.append(
                "Result: the GPU is present but the CUDA libraries above are missing,\n"
                "so transcription will run on the CPU.\n\n"
                "Install them into this virtual environment and restart the app:\n"
                f"  {PIP_INSTALL_HINT}"
            )
        return "\n".join(lines)


# ── DLL directory registration ────────────────────────────────────────────────

def _candidate_dirs() -> list[Path]:
    """Folders that may hold cuBLAS / cuDNN DLLs, in search order."""
    dirs: list[Path] = []

    site_packages = sysconfig.get_paths().get("purelib")
    roots = [Path(site_packages)] if site_packages else []
    roots.append(Path(sys.prefix) / "Lib" / "site-packages")

    for root in roots:
        nvidia = root / "nvidia"
        if not nvidia.is_dir():
            continue
        for package in sorted(nvidia.iterdir()):
            for sub in ("bin", "lib"):
                candidate = package / sub
                if candidate.is_dir():
                    dirs.append(candidate)

    for env_var in ("CUDA_PATH", "CUDNN_PATH"):
        value = os.environ.get(env_var)
        if value:
            candidate = Path(value) / "bin"
            if candidate.is_dir():
                dirs.append(candidate)

    unique: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def register_dll_directories() -> list[Path]:
    """Make NVIDIA DLL folders visible to the loader. Safe to call repeatedly."""
    global _registration_done
    with _lock:
        if _registration_done:
            return list(_registered_dirs)
        _registration_done = True

        if not IS_WINDOWS:
            return []

        for directory in _candidate_dirs():
            try:
                _dll_dir_handles.append(os.add_dll_directory(str(directory)))
            except OSError as exc:
                applog.warning("Could not register DLL folder %s: %s", directory, exc)
                continue
            # Some CUDA libraries locate their siblings through PATH.
            os.environ["PATH"] = f"{directory}{os.pathsep}{os.environ.get('PATH', '')}"
            _registered_dirs.append(directory)

        if _registered_dirs:
            applog.info(
                "Registered CUDA library folders: %s",
                ", ".join(str(d) for d in _registered_dirs),
            )
        else:
            applog.warning(
                "No NVIDIA library folders found; GPU inference needs: %s",
                PIP_INSTALL_HINT,
            )
        return list(_registered_dirs)


# ── Probing ───────────────────────────────────────────────────────────────────

def probe(*, refresh: bool = False) -> GpuStatus:
    """Check CUDA libraries and device visibility. Results are cached."""
    global _cached_status
    with _lock:
        if _cached_status is not None and not refresh:
            return _cached_status
        if refresh:
            _reset_registration()

    register_dll_directories()

    status = GpuStatus(registered_dirs=[str(d) for d in _registered_dirs])
    if IS_WINDOWS:
        for name in CRITICAL_LIBS:
            status.libs[name] = _can_load(name)

    count, error = _cuda_device_count()
    status.cuda_device_count = count
    status.cuda_error = error
    status.gpu_names = _driver_gpu_names()

    applog.info(
        "GPU probe: devices=%s libs_ok=%s missing=%s",
        status.cuda_device_count,
        status.libs_registered,
        ", ".join(status.missing_libs) or "none",
    )

    with _lock:
        _cached_status = status
    return status


def _reset_registration() -> None:
    """Drop cached state so a fresh probe re-scans the environment."""
    global _registration_done, _cached_status
    _registered_dirs.clear()
    _dll_dir_handles.clear()
    _registration_done = False
    _cached_status = None


def _can_load(name: str) -> bool:
    try:
        ctypes.WinDLL(name)
    except OSError:
        return False
    return True


def _cuda_device_count() -> tuple[int, str | None]:
    try:
        import ctranslate2  # noqa: PLC0415

        return int(ctranslate2.get_cuda_device_count()), None
    except Exception as exc:  # noqa: BLE001
        return 0, str(exc)


def _driver_gpu_names() -> list[str]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:  # noqa: BLE001
        return []
    if completed.returncode != 0:
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


# ── Device selection ──────────────────────────────────────────────────────────

def resolve_device(preference: str) -> tuple[str, str]:
    """Map a UI preference to a CTranslate2 ``(device, compute_type)`` pair.

    Raises RuntimeError when the GPU is requested explicitly but unusable —
    failing here is preferable to CTranslate2 crashing or stalling mid-encode.
    """
    if preference == DEVICE_CPU:
        return "cpu", "int8"

    status = probe()
    if preference == DEVICE_GPU:
        if not status.cuda_usable:
            raise RuntimeError(_unusable_gpu_message(status))
        return "cuda", "float16"

    if status.cuda_usable:
        return "cuda", "float16"

    applog.warning("Falling back to CPU: %s", status.short_text())
    return "cpu", "int8"


def _unusable_gpu_message(status: GpuStatus) -> str:
    if status.cuda_device_count <= 0:
        detail = "no CUDA device is visible to CTranslate2"
        if status.cuda_error:
            detail += f" ({status.cuda_error})"
        return (
            f"GPU transcription was requested but {detail}.\n"
            "Choose CPU in the Compute menu or check the NVIDIA driver."
        )
    return (
        "GPU transcription was requested but these CUDA libraries are missing:\n"
        f"  {', '.join(status.missing_libs)}\n\n"
        "Install them into the virtual environment and restart the app:\n"
        f"  {PIP_INSTALL_HINT}"
    )
