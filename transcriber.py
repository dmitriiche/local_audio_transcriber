"""Whisper transcription service.

Supports two model formats:
- CTranslate2 (faster-whisper, downloaded automatically via HuggingFace Hub)
- GGML (.bin files placed manually in the models/ folder, used via pywhispercpp)
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

# Disable HuggingFace Hub SSL verification so downloads work in environments
# where a corporate proxy intercepts TLS with a self-signed certificate.
os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFICATION", "1")
# Same flag used by older versions of huggingface_hub
os.environ.setdefault("CURL_CA_BUNDLE", "")

APP_DIR = Path(__file__).parent.resolve()
MODELS_DIR = APP_DIR / "models"

# HuggingFace Hub cache folder prefix (faster-whisper / CTranslate2 format)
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
    "tiny": "~75 MB",
    "base": "~145 MB",
    "small": "~460 MB",
    "medium": "~1.5 GB",
    "large-v2": "~2.9 GB",
    "large-v3": "~2.9 GB",
}


@dataclass
class Segment:
    """Unified segment representation used by both backends."""
    start: float
    end: float
    text: str


# ── Model discovery ───────────────────────────────────────────────────────────

def _ct2_model_path(size: str) -> Path:
    """Return the CTranslate2 snapshot dir for *size* (may not exist)."""
    hf_folder = MODELS_DIR / f"{_HF_PREFIX}{size}"
    snapshots = hf_folder / "snapshots"
    if snapshots.exists():
        for snap in snapshots.iterdir():
            if snap.is_dir() and any(snap.glob("model.bin")):
                return snap
    return hf_folder  # non-existent path → not downloaded


def _ggml_path_for(size: str) -> Path | None:
    """Return path to a GGML .bin file for *size* if one exists in models/."""
    if not MODELS_DIR.exists():
        return None
    for f in MODELS_DIR.glob("ggml-*.bin"):
        stem = f.stem  # e.g. "ggml-medium-q8_0"
        # Accept ggml-{size}.bin or ggml-{size}-{quant}.bin
        if stem == f"ggml-{size}" or stem.startswith(f"ggml-{size}-"):
            return f
    return None


def get_downloaded_models() -> list[str]:
    """Return model sizes available locally (CTranslate2 or GGML format)."""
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
    ct2 = _ct2_model_path(model_size)
    if (ct2 / "model.bin").exists():
        return "ct2"
    if _ggml_path_for(model_size) is not None:
        return "ggml"
    return None


# ── Download (CTranslate2 only) ───────────────────────────────────────────────

def download_model(
    model_size: str,
    *,
    on_status: Callable[[str], None] | None = None,
) -> None:
    """Download *model_size* in CTranslate2 format via HuggingFace Hub."""
    _require_faster_whisper()
    from faster_whisper import WhisperModel  # noqa: PLC0415

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    size_hint = MODEL_SIZES.get(model_size, "")
    _status(on_status, f"Downloading '{model_size}' {size_hint}…")
    WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(MODELS_DIR),
    )
    _status(on_status, f"Model '{model_size}' downloaded successfully.")


# ── Transcription ─────────────────────────────────────────────────────────────

def transcribe(
    audio_path: str | Path,
    model_size: str = "medium",
    *,
    language: str | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[Segment]:
    """Transcribe *audio_path* and return a list of :class:`Segment`.

    Automatically picks the right backend based on which format is cached:
    CTranslate2 → faster-whisper, GGML → pywhispercpp.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    fmt = model_format(model_size)

    if fmt == "ggml":
        return _transcribe_ggml(audio_path, model_size, language=language, on_status=on_status)
    else:
        # Falls back to CTranslate2 / faster-whisper (downloads if needed)
        return _transcribe_ct2(audio_path, model_size, language=language, on_status=on_status)


def _transcribe_ct2(
    audio_path: Path,
    model_size: str,
    *,
    language: str | None,
    on_status: Callable[[str], None] | None,
) -> list[Segment]:
    _require_faster_whisper()
    from faster_whisper import WhisperModel  # noqa: PLC0415

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _status(on_status, f"Loading model '{model_size}' (CTranslate2)…")
    model = WhisperModel(
        model_size,
        device="auto",
        compute_type="default",
        download_root=str(MODELS_DIR),
    )
    _status(on_status, f"Transcribing '{audio_path.name}'…")
    raw_segments, _ = model.transcribe(
        str(audio_path),
        language=language,      # None = auto-detect
        task="transcribe",      # never translate to English
        beam_size=5,
    )
    result = [Segment(start=s.start, end=s.end, text=s.text) for s in raw_segments]
    _status(on_status, "Transcription complete.")
    return result


def _transcribe_ggml(
    audio_path: Path,
    model_size: str,
    *,
    language: str | None,
    on_status: Callable[[str], None] | None,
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
        raise FileNotFoundError(f"GGML model file for '{model_size}' not found in {MODELS_DIR}")

    _status(on_status, f"Loading GGML model '{ggml_file.name}'…")
    kwargs: dict = {}
    if language:
        kwargs["language"] = language
    model = Model(str(ggml_file), print_realtime=False, print_progress=False)
    _status(on_status, f"Transcribing '{audio_path.name}' (GGML)…")
    raw_segments = model.transcribe(str(audio_path), **kwargs)

    # pywhispercpp timestamps are in centiseconds (1/100 s)
    result = [
        Segment(start=s.t0 / 100.0, end=s.t1 / 100.0, text=s.text)
        for s in raw_segments
    ]
    _status(on_status, "Transcription complete.")
    return result


# ── Internal helpers ──────────────────────────────────────────────────────────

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
