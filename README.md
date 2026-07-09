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

> **Note for GPU acceleration:** If you have an NVIDIA GPU with CUDA installed, `faster-whisper` will use it automatically. For CPU-only machines, transcription still works but is slower — choose a smaller model (`tiny`, `base`, or `small`) for faster results.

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
├── app.py            # UI entry point (Tkinter)
├── transcriber.py    # faster-whisper wrapper with auto-download
├── io_utils.py       # .txt writer with HH:MM:SS.mmm timestamps
├── requirements.txt  # Python dependencies
├── README.md
├── models/           # Created automatically; stores downloaded models
└── .vscode/
    └── settings.json # Points VS Code / Cursor to the .venv interpreter
```
