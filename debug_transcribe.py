"""Debug transcription script — uses only locally cached models, no download."""
import sys
import io

# Force UTF-8 output so Cyrillic and other non-ASCII text displays correctly
# in Windows PowerShell / cmd regardless of the active code page.
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"
AUDIO_FILE = sys.argv[1] if len(sys.argv) > 1 else None
LANGUAGE   = sys.argv[2] if len(sys.argv) > 2 else "ru"

if not AUDIO_FILE:
    print("Usage:  python debug_transcribe.py <audio_file> [language]")
    print("Example: python debug_transcribe.py audio.m4a ru")
    sys.exit(1)

# ── Detect available models ───────────────────────────────────────────────────

def find_ct2_models():
    found = {}
    for folder in MODELS_DIR.glob("models--Systran--faster-whisper-*"):
        size = folder.name.replace("models--Systran--faster-whisper-", "")
        snapshots = folder / "snapshots"
        if snapshots.exists():
            for snap in snapshots.iterdir():
                if snap.is_dir() and any(snap.glob("model.bin")):
                    found[size] = snap
    return found

def find_ggml_models():
    found = {}
    for f in MODELS_DIR.glob("ggml-*.bin"):
        stem = f.stem  # e.g. ggml-medium-q8_0
        parts = stem.split("-")
        if len(parts) >= 2:
            size = parts[1]
            if len(parts) >= 3 and parts[2].startswith("v"):
                size = f"{parts[1]}-{parts[2]}"
            found[size] = f
    return found

ct2_models  = find_ct2_models()
ggml_models = find_ggml_models()

print("=" * 60)
print(f"Models directory : {MODELS_DIR}")
print(f"CTranslate2 found: {list(ct2_models.keys()) or 'none'}")
print(f"GGML found       : {list(ggml_models.keys()) or 'none'}")
print(f"Audio file       : {AUDIO_FILE}")
print(f"Language         : {LANGUAGE}")
print("=" * 60)

if not ct2_models and not ggml_models:
    print("ERROR: No models found in models/ folder.")
    sys.exit(1)

# ── Transcribe ────────────────────────────────────────────────────────────────

if ct2_models:
    # Use first CTranslate2 model found
    size, model_path = next(iter(ct2_models.items()))
    print(f"\nUsing CTranslate2 model '{size}' from:\n  {model_path}\n")

    from faster_whisper import WhisperModel
    model = WhisperModel(
        str(model_path),        # local path, no download
        device="auto",
        compute_type="default",
    )
    segs, info = model.transcribe(
        AUDIO_FILE,
        language=LANGUAGE,
        task="transcribe",
        beam_size=5,
        vad_filter=True,
    )
    print(f"Detected language: {info.language}\n")
    count = 0
    for s in segs:
        count += 1
        print(f"[{s.start:6.1f}s --> {s.end:6.1f}s]  {s.text.strip()}", flush=True)
    print(f"\nDone — {count} segments.")

elif ggml_models:
    # Use first GGML model found
    size, model_path = next(iter(ggml_models.items()))
    print(f"\nUsing GGML model '{size}' from:\n  {model_path}\n")

    try:
        from pywhispercpp.model import Model
    except ImportError:
        print("ERROR: pywhispercpp not installed.")
        print("Run: .venv\\Scripts\\pip install pywhispercpp")
        sys.exit(1)

    model = Model(str(model_path), print_realtime=True, print_progress=False)
    segs = model.transcribe(AUDIO_FILE, language=LANGUAGE)
    count = 0
    print()
    for s in segs:
        count += 1
        print(f"[{s.t0/100:.1f}s --> {s.t1/100:.1f}s]  {s.text.strip()}", flush=True)
    print(f"\nDone — {count} segments.")
