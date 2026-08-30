"""Whisper transcription service.

Supports two model formats:
- CTranslate2 (faster-whisper, downloaded automatically via HuggingFace Hub)
- GGML (.bin files placed manually in the models/ folder, used via pywhispercpp)
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import app_logger as applog
import gpu_support

# Disable HuggingFace Hub SSL verification so downloads work in environments
# where a corporate proxy intercepts TLS with a self-signed certificate.
os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFICATION", "1")
os.environ.setdefault("CURL_CA_BUNDLE", "")

APP_DIR = Path(__file__).parent.resolve()
MODELS_DIR = APP_DIR / "models"

_HF_PREFIX = "models--Systran--faster-whisper-"

AVAILABLE_MODELS: list[str] = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v2",
    "large-v3",
]

MODEL_SIZES: dict[str, str] = {
    "tiny":     "~75 MB",
    "base":     "~145 MB",
    "small":    "~460 MB",
    "medium":   "~1.5 GB",
    "large-v2": "~2.9 GB",
    "large-v3": "~2.9 GB",
}

# Approximate total bytes for each model (used for download progress)
_MODEL_BYTES: dict[str, int] = {
    "tiny":     75 * 1024 * 1024,
    "base":     145 * 1024 * 1024,
    "small":    460 * 1024 * 1024,
    "medium":   1_500 * 1024 * 1024,
    "large-v2": 2_900 * 1024 * 1024,
    "large-v3": 2_900 * 1024 * 1024,
}


@dataclass
class Segment:
    """Unified segment representation used by both backends."""
    start: float
    end: float
    text: str


# ── Model discovery ───────────────────────────────────────────────────────────

def _ct2_model_path(size: str) -> Path:
    hf_folder = MODELS_DIR / f"{_HF_PREFIX}{size}"
    snapshots = hf_folder / "snapshots"
    if snapshots.exists():
        for snap in snapshots.iterdir():
            if snap.is_dir() and any(snap.glob("model.bin")):
                return snap
    return hf_folder


def _ggml_path_for(size: str) -> Path | None:
    if not MODELS_DIR.exists():
        return None
    for f in MODELS_DIR.glob("ggml-*.bin"):
        stem = f.stem
        if stem == f"ggml-{size}" or stem.startswith(f"ggml-{size}-"):
            return f
    return None


def get_downloaded_models() -> list[str]:
    downloaded: list[str] = []
    for size in AVAILABLE_MODELS:
        ct2 = _ct2_model_path(size)
        ggml = _ggml_path_for(size)
        if (ct2 / "model.bin").exists() or ggml is not None:
            downloaded.append(size)
    return downloaded


def is_model_downloaded(model_size: str) -> bool:
    return model_size in get_downloaded_models()


def model_format(model_size: str) -> str | None:
    """Return 'ct2', 'ggml', or None if not downloaded."""
    if (_ct2_model_path(model_size) / "model.bin").exists():
        return "ct2"
    if _ggml_path_for(model_size) is not None:
        return "ggml"
    return None


# ── Download ──────────────────────────────────────────────────────────────────

def download_model(
    model_size: str,
    *,
    on_status: Callable[[str], None] | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> None:
    """Download *model_size* in CTranslate2 format.

    Parameters
    ----------
    on_progress:
        Called periodically with ``(downloaded_bytes, total_bytes, percent)``.
    """
    _require_faster_whisper()
    from faster_whisper import WhisperModel  # noqa: PLC0415

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    hf_folder = MODELS_DIR / f"{_HF_PREFIX}{model_size}"
    expected_bytes = _MODEL_BYTES.get(model_size, 0)

    size_hint = MODEL_SIZES.get(model_size, "")
    _status(on_status, f"Downloading '{model_size}' {size_hint}…")

    stop_event = threading.Event()
    if on_progress and expected_bytes > 0:
        monitor = threading.Thread(
            target=_monitor_folder_bytes,
            args=(hf_folder, expected_bytes, on_progress, stop_event),
            daemon=True,
        )
        monitor.start()

    try:
        applog.info("Downloading model '%s' into %s", model_size, MODELS_DIR)
        WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(MODELS_DIR),
        )
    except Exception:
        applog.exception("Failed to download model '%s'", model_size)
        raise
    finally:
        stop_event.set()

    if on_progress:
        on_progress(expected_bytes, expected_bytes, 100)

    _status(on_status, f"Model '{model_size}' downloaded successfully.")


def _monitor_folder_bytes(
    folder: Path,
    expected: int,
    on_progress: Callable[[int, int, int], None],
    stop: threading.Event,
) -> None:
    """Poll *folder* size every 0.5 s and report progress until *stop* is set."""
    while not stop.wait(0.5):
        try:
            downloaded = sum(
                f.stat().st_size for f in folder.rglob("*") if f.is_file()
            )
            pct = min(int(downloaded * 100 / expected), 99)
            on_progress(downloaded, expected, pct)
        except Exception:  # noqa: BLE001
            pass


# ── Transcription ─────────────────────────────────────────────────────────────

def transcribe(
    audio_path: str | Path,
    model_size: str = "medium",
    *,
    language: str | None = None,
    device_preference: str = gpu_support.DEVICE_AUTO,
    on_status: Callable[[str], None] | None = None,
    on_segment: Callable[[Segment], None] | None = None,
) -> list[Segment]:
    """Transcribe *audio_path* and return a list of :class:`Segment`.

    Parameters
    ----------
    device_preference:
        One of ``gpu_support.DEVICE_AUTO``, ``DEVICE_GPU`` or ``DEVICE_CPU``.
    on_segment:
        Called immediately after each segment is decoded so the UI can
        display it without waiting for the full transcription to finish.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    fmt = model_format(model_size)
    applog.info(
        "Transcribe start: audio=%s model=%s format=%s language=%s device_preference=%s",
        audio_path, model_size, fmt or "ct2-download", language, device_preference,
    )
    if fmt == "ggml":
        return _transcribe_ggml(
            audio_path, model_size,
            language=language, on_status=on_status, on_segment=on_segment,
        )
    return _transcribe_ct2(
        audio_path, model_size,
        language=language, device_preference=device_preference,
        on_status=on_status, on_segment=on_segment,
    )


def _transcribe_ct2(
    audio_path: Path,
    model_size: str,
    *,
    language: str | None,
    device_preference: str = gpu_support.DEVICE_AUTO,
    on_status: Callable[[str], None] | None,
    on_segment: Callable[[Segment], None] | None,
) -> list[Segment]:
    _require_faster_whisper()
    from faster_whisper import WhisperModel  # noqa: PLC0415

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = _ct2_model_path(model_size)
    # Resolve first: this registers the CUDA DLL folders before CTranslate2 loads.
    device, compute_type = gpu_support.resolve_device(device_preference)
    _log_runtime_backend()
    _status(on_status, f"Loading model '{model_size}' on {device.upper()}…")
    applog.info(
        "Loading CTranslate2 model '%s' from %s (device=%s, compute_type=%s)",
        model_size, model_path, device, compute_type,
    )
    try:
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(MODELS_DIR),
        )
    except Exception:
        applog.exception(
            "Failed to load CTranslate2 model '%s' on %s", model_size, device
        )
        raise
    ct2 = getattr(model, "model", None)
    applog.info(
        "CTranslate2 model loaded: device=%s compute_type=%s",
        getattr(ct2, "device", "unknown"),
        getattr(ct2, "compute_type", "unknown"),
    )
    _status(on_status, f"Transcribing '{audio_path.name}'…")

    # vad_filter=True makes faster-whisper process each speech region
    # independently and yield segments continuously instead of in 30-second
    # batches, which is what drives the live preview in the UI.
    try:
        raw_segments, tr_info = model.transcribe(
            str(audio_path),
            language=language,
            task="transcribe",
            beam_size=5,
            vad_filter=True,
        )
        applog.info(
            "CTranslate2 transcribe() started: language=%s duration=%s",
            getattr(tr_info, "language", "unknown"),
            getattr(tr_info, "duration", "unknown"),
        )
        result: list[Segment] = []
        for raw in raw_segments:
            seg = Segment(start=raw.start, end=raw.end, text=raw.text)
            result.append(seg)
            if on_segment:
                on_segment(seg)
    except Exception:
        applog.exception("CTranslate2 transcription failed for '%s'", audio_path.name)
        raise

    applog.info("Transcription complete: %s segments", len(result))

    _status(on_status, "Transcription complete.")
    return result


def _transcribe_ggml(
    audio_path: Path,
    model_size: str,
    *,
    language: str | None,
    on_status: Callable[[str], None] | None,
    on_segment: Callable[[Segment], None] | None,
) -> list[Segment]:
    try:
        from pywhispercpp.model import Model  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "pywhispercpp is required for GGML models.\n"
            "Run: pip install pywhispercpp"
        ) from exc

    ggml_file = _ggml_path_for(model_size)
    if ggml_file is None:
        raise FileNotFoundError(
            f"GGML model file for '{model_size}' not found in {MODELS_DIR}"
        )

    _status(on_status, f"Loading GGML model '{ggml_file.name}'…")
    applog.info("Loading GGML model from %s", ggml_file)

    # print_realtime/print_progress write to C stdout — disable both so
    # all output goes through our Python on_segment callback instead.
    try:
        model = Model(str(ggml_file), print_realtime=False, print_progress=False)
    except Exception:
        applog.exception("Failed to load GGML model '%s'", ggml_file.name)
        raise

    kwargs: dict = {}
    if language:
        kwargs["language"] = language

    _status(on_status, f"Transcribing '{audio_path.name}' (GGML)…")
    applog.info("Starting GGML transcription of '%s'", audio_path.name)

    # model.transcribe() is synchronous — it returns the complete list only
    # after all audio is processed. on_segment fires for each item afterward.
    # (new_segment_callback from C threads causes GIL violations / segfaults)
    try:
        raw_segments = model.transcribe(str(audio_path), **kwargs)
    except Exception:
        applog.exception("GGML transcription failed for '%s'", audio_path.name)
        raise

    result: list[Segment] = []
    for raw in raw_segments:
        seg = Segment(start=raw.t0 / 100.0, end=raw.t1 / 100.0, text=raw.text)
        result.append(seg)
        if on_segment:
            on_segment(seg)

    applog.info("GGML transcription complete: %s segments", len(result))
    _status(on_status, "Transcription complete.")
    return result


# ── Internal helpers ──────────────────────────────────────────────────────────

def _log_runtime_backend() -> None:
    """Record CUDA / CTranslate2 details now that the libraries are in use."""
    try:
        import ctranslate2  # noqa: PLC0415

        try:
            ctranslate2.set_log_level(logging.INFO)
        except Exception:  # noqa: BLE001
            pass
        applog.info("ctranslate2=%s", getattr(ctranslate2, "__version__", "unknown"))
        try:
            applog.info("ctranslate2.cuda_device_count=%s", ctranslate2.get_cuda_device_count())
        except Exception as exc:  # noqa: BLE001
            applog.warning("ctranslate2.cuda_device_count failed: %s", exc)
    except Exception as exc:  # noqa: BLE001
        applog.warning("ctranslate2 unavailable: %s", exc)
    try:
        import faster_whisper  # noqa: PLC0415

        applog.info("faster_whisper=%s", getattr(faster_whisper, "__version__", "unknown"))
    except Exception as exc:  # noqa: BLE001
        applog.warning("faster_whisper unavailable: %s", exc)


def _require_faster_whisper() -> None:
    try:
        import faster_whisper  # noqa: F401, PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run: pip install faster-whisper"
        ) from exc


def _status(cb: Callable[[str], None] | None, message: str) -> None:
    if cb is not None:
        cb(message)
    else:
        print(message, file=sys.stderr)
