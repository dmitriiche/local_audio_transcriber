# Whisper Transcriber

Desktop application for transcribing audio files to text using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (a local, offline Whisper implementation). No OpenAI API key required.

## Requirements

- Python 3.9 or newer
- Windows 10/11 (the UI uses Tkinter which ships with standard Python on Windows)

## Setup

Open a terminal in the project folder and run the following commands once:

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

## GPU acceleration

CTranslate2 (the engine behind `faster-whisper`) is built against CUDA 12 and cuDNN 9 but does not bundle those libraries. Install them into the same virtual environment:

```powershell
.\.venv\Scripts\pip install -r requirements-gpu.txt
```

The current state is always visible in the top-right corner of the main window:

| Indicator | Meaning |
|---|---|
| `GPU: CUDA ready (float16)` | GPU will be used |
| `GPU: CUDA libraries not registered — CPU mode` | driver present, cuBLAS/cuDNN missing |
| `GPU: not detected — CPU mode` | no CUDA device visible |

Click the indicator, or use **Compute → Check CUDA libraries…**, to see which DLLs are missing, the folders that were registered, and the exact install command. **Compute** also lets you force the device: *Auto* falls back to the CPU when the GPU is unusable, *GPU (CUDA)* reports a clear error instead of failing mid-transcription, and *CPU* skips CUDA entirely.

Without these libraries the GPU is still detected and the model loads on `cuda`, but the first encoder call fails with `Library cublas64_12.dll is not found or cannot be loaded` — which is why the app now verifies the libraries up front.

On CPU transcription still works but is much slower — choose a smaller model (`tiny`, `base`, or `small`).

## Running the application

```powershell
# Make sure the virtual environment is active
.\.venv\Scripts\Activate.ps1

# Launch the UI
python app.py
```

Cursor / VS Code users: the `.vscode/settings.json` already points to the `.venv` interpreter, so the integrated terminal activates the environment automatically.

## Usage

1. **Audio file** — click *Browse…* to pick your `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.aac`, `.wma`, `.mp4`, `.mkv`, or `.webm` file.
2. **Model** — select a model from the drop-down. The output path is auto-filled next to the audio file.
3. **Save transcript to** — adjust the output `.txt` path or click *Browse…* to choose a different location.
4. Click **Transcribe** and wait. The status bar at the bottom shows live progress.

When transcription finishes the `.txt` file is written automatically. Each segment looks like:

```
00:00:00.000 --> 00:00:04.320
Hello, this is the first sentence of the transcript.

00:00:04.320 --> 00:00:09.180
And this is the second one.
```

## Models

| Model    | Size on disk | Speed (CPU) | Accuracy |
|----------|-------------|-------------|----------|
| tiny     | ~75 MB      | fastest     | lowest   |
| base     | ~145 MB     | fast        | low      |
| small    | ~460 MB     | moderate    | good     |
| medium   | ~1.5 GB     | slow        | better   |
| large-v2 | ~2.9 GB     | slowest     | best     |
| large-v3 | ~2.9 GB     | slowest     | best     |

Models are downloaded **automatically on first use** and stored in the `models/` folder next to the application. Subsequent runs with the same model are instant (no re-download).

## Project structure

```
Audio_encoding/
├── app.py                 # UI entry point (Tkinter)
├── transcriber.py         # faster-whisper wrapper with auto-download
├── gpu_support.py         # CUDA library registration, checks, device selection
├── app_logger.py          # Optional log file with 1 GB rotation
├── io_utils.py            # .txt writer with HH:MM:SS.mmm timestamps
├── requirements.txt       # Python dependencies
├── requirements-gpu.txt   # CUDA 12 libraries for GPU transcription
├── README.md
├── models/                # Created automatically; stores downloaded models
└── .vscode/
    └── settings.json      # Points VS Code / Cursor to the .venv interpreter
```

## Logging

**Logs → Save logs** writes model warnings, errors and tracebacks to `whisper.log` next to the application, together with system details (Python, GPU, CUDA library state). Native CUDA messages sent to `stderr` are captured too, which matters when the app runs through `pythonw.exe` and has no console.

When the file reaches 1 GB it is renamed to `whisper_YYYYMMDD_HHMMSS.log` and logging continues in a fresh `whisper.log`.
