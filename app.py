"""Whisper Desktop Transcriber — Tkinter UI entry point."""
from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import transcriber as _svc
from io_utils import write_transcript

# ── Language options ──────────────────────────────────────────────────────────
# Display name → ISO 639-1 code (None = auto-detect)
LANGUAGES: dict[str, str | None] = {
    "Русский":        "ru",
    "Auto-detect":    None,
    "English":        "en",
    "Українська":     "uk",
    "Беларуская":     "be",
    "Deutsch":        "de",
    "Français":       "fr",
    "Español":        "es",
    "Italiano":       "it",
    "Polski":         "pl",
    "Português":      "pt",
    "Türkçe":         "tr",
    "中文":           "zh",
    "日本語":         "ja",
    "한국어":         "ko",
    "العربية":        "ar",
    "हिन्दी":         "hi",
}

# ── Supported audio extensions shown in the file picker ──────────────────────
AUDIO_EXTENSIONS = (
    ("Audio files", "*.mp3 *.wav *.m4a *.flac *.ogg *.opus *.aac *.wma *.mp4 *.mkv *.webm"),
    ("All files", "*.*"),
)

# ── Colour palette ────────────────────────────────────────────────────────────
BG = "#1e1e2e"
SURFACE = "#2a2a3e"
SURFACE2 = "#313244"
ACCENT = "#7c6af7"
ACCENT_HOVER = "#9c8bf8"
TEXT = "#cdd6f4"
TEXT_DIM = "#7f849c"
SUCCESS = "#a6e3a1"
ERROR = "#f38ba8"
WARN = "#f9e2af"
BORDER = "#45475a"


class App(tk.Tk):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Whisper Transcriber")
        self.resizable(False, False)
        self.configure(bg=BG)

        self._busy = False  # True while download or transcription is running

        self._build_styles()
        self._build_ui()
        self._refresh_model_list()

        self.update_idletasks()
        w = self.winfo_width()
        h = self.winfo_height()
        x = (self.winfo_screenwidth() - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"+{x}+{y}")

    # ── Styles ────────────────────────────────────────────────────────────────

    def _build_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=SURFACE, relief="flat")
        style.configure("Card2.TFrame", background=SURFACE2, relief="flat")
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Dim.TLabel", background=BG, foreground=TEXT_DIM, font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=SURFACE, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Card2.TLabel", background=SURFACE2, foreground=TEXT, font=("Segoe UI", 10))
        style.configure(
            "Header.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 14, "bold")
        )
        style.configure(
            "Section.TLabel", background=BG, foreground=TEXT_DIM, font=("Segoe UI", 9, "bold")
        )
        style.configure(
            "Status.TLabel",
            background=SURFACE,
            foreground=TEXT_DIM,
            font=("Segoe UI", 9),
            anchor="w",
        )
        style.configure(
            "Badge.TLabel",
            background=BG,
            foreground=SUCCESS,
            font=("Segoe UI", 9, "bold"),
        )
        style.configure(
            "BadgeDim.TLabel",
            background=BG,
            foreground=TEXT_DIM,
            font=("Segoe UI", 9),
        )

        style.configure(
            "Accent.TButton",
            background=ACCENT,
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
            focuscolor=ACCENT,
            padding=(10, 6),
        )
        style.map(
            "Accent.TButton",
            background=[("active", ACCENT_HOVER), ("disabled", BORDER)],
            foreground=[("disabled", TEXT_DIM)],
        )
        style.configure(
            "Browse.TButton",
            background=SURFACE,
            foreground=TEXT,
            font=("Segoe UI", 9),
            borderwidth=1,
            relief="flat",
            padding=(8, 4),
        )
        style.map("Browse.TButton", background=[("active", BORDER), ("disabled", SURFACE)])
        style.configure(
            "Download.TButton",
            background=SURFACE2,
            foreground=ACCENT,
            font=("Segoe UI", 9, "bold"),
            borderwidth=1,
            relief="flat",
            padding=(8, 4),
        )
        style.map(
            "Download.TButton",
            background=[("active", BORDER), ("disabled", SURFACE)],
            foreground=[("disabled", TEXT_DIM)],
        )
        style.configure(
            "TCombobox",
            fieldbackground=SURFACE,
            background=SURFACE,
            foreground=TEXT,
            selectbackground=ACCENT,
            selectforeground="#ffffff",
            bordercolor=BORDER,
            arrowcolor=TEXT,
        )
        style.map("TCombobox", fieldbackground=[("readonly", SURFACE)])
        style.configure(
            "TEntry",
            fieldbackground=SURFACE,
            foreground=TEXT,
            insertcolor=TEXT,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
        )
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor=SURFACE,
            background=ACCENT,
            bordercolor=SURFACE,
        )
        style.configure("TSeparator", background=BORDER)

    # ── UI layout ─────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=20)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.columnconfigure(2, weight=0)

        # ── Header ────────────────────────────────────────────────────────────
        ttk.Label(root, text="Whisper Transcriber", style="Header.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 16)
        )

        # ── Audio file ────────────────────────────────────────────────────────
        ttk.Label(root, text="Audio file").grid(row=1, column=0, sticky="w", pady=(0, 4))
        self._audio_var = tk.StringVar()
        ttk.Entry(root, textvariable=self._audio_var, width=52).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=(0, 6)
        )
        ttk.Button(
            root, text="Browse…", style="Browse.TButton", command=self._pick_audio
        ).grid(row=2, column=2, sticky="ew")

        # ── Model selection ───────────────────────────────────────────────────
        ttk.Label(root, text="Model").grid(row=3, column=0, sticky="w", pady=(14, 4))

        model_row = ttk.Frame(root)
        model_row.grid(row=4, column=0, columnspan=3, sticky="ew")
        model_row.columnconfigure(1, weight=1)

        self._model_var = tk.StringVar()
        self._model_combo = ttk.Combobox(
            model_row,
            textvariable=self._model_var,
            state="readonly",
            width=16,
        )
        self._model_combo.grid(row=0, column=0, sticky="w")
        self._model_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_model_selected())

        # Badge: "Local" or "Not downloaded"
        self._model_badge_var = tk.StringVar()
        self._model_badge = ttk.Label(
            model_row, textvariable=self._model_badge_var, style="Badge.TLabel"
        )
        self._model_badge.grid(row=0, column=1, sticky="w", padx=(10, 0))

        # Refresh button
        ttk.Button(
            model_row,
            text="↻ Refresh",
            style="Browse.TButton",
            command=self._refresh_model_list,
        ).grid(row=0, column=2, sticky="e")

        # ── Language row ──────────────────────────────────────────────────────
        ttk.Label(root, text="Language").grid(row=5, column=0, sticky="w", pady=(14, 4))

        lang_row = ttk.Frame(root)
        lang_row.grid(row=6, column=0, columnspan=3, sticky="ew")

        self._lang_var = tk.StringVar(value="Русский")
        ttk.Combobox(
            lang_row,
            textvariable=self._lang_var,
            values=list(LANGUAGES.keys()),
            state="readonly",
            width=18,
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            lang_row,
            text="  (если язык не определяется автоматически)",
            style="Dim.TLabel",
        ).grid(row=0, column=1, sticky="w")

        # ── Separator + Download section ──────────────────────────────────────
        ttk.Separator(root, orient="horizontal").grid(
            row=7, column=0, columnspan=3, sticky="ew", pady=(14, 8)
        )
        ttk.Label(root, text="DOWNLOAD A MODEL", style="Section.TLabel").grid(
            row=8, column=0, columnspan=3, sticky="w", pady=(0, 6)
        )

        dl_frame = ttk.Frame(root, style="Card2.TFrame")
        dl_frame.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        dl_frame.configure(padding=(10, 8))
        dl_frame.columnconfigure(1, weight=1)

        ttk.Label(dl_frame, text="Model:", style="Card2.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self._dl_model_var = tk.StringVar(value=_svc.AVAILABLE_MODELS[3])  # default medium
        self._dl_combo = ttk.Combobox(
            dl_frame,
            textvariable=self._dl_model_var,
            values=_svc.AVAILABLE_MODELS,
            state="readonly",
            width=14,
        )
        self._dl_combo.grid(row=0, column=1, sticky="w")
        self._dl_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_dl_model_selected())

        self._dl_size_var = tk.StringVar()
        ttk.Label(dl_frame, textvariable=self._dl_size_var, style="Dim.TLabel").grid(
            row=0, column=2, sticky="w", padx=(10, 0)
        )

        self._dl_btn = ttk.Button(
            dl_frame,
            text="Download",
            style="Download.TButton",
            command=self._start_download,
        )
        self._dl_btn.grid(row=0, column=3, sticky="e", padx=(12, 0))

        self._on_dl_model_selected()  # populate size hint

        # ── Separator ─────────────────────────────────────────────────────────
        ttk.Separator(root, orient="horizontal").grid(
            row=10, column=0, columnspan=3, sticky="ew", pady=(10, 10)
        )

        # ── Output file ───────────────────────────────────────────────────────
        ttk.Label(root, text="Save transcript to").grid(
            row=11, column=0, sticky="w", pady=(0, 4)
        )
        self._output_var = tk.StringVar()
        ttk.Entry(root, textvariable=self._output_var, width=52).grid(
            row=12, column=0, columnspan=2, sticky="ew", padx=(0, 6)
        )
        ttk.Button(
            root, text="Browse…", style="Browse.TButton", command=self._pick_output
        ).grid(row=12, column=2, sticky="ew")

        # ── Progress bar ──────────────────────────────────────────────────────
        self._progress = ttk.Progressbar(
            root, mode="indeterminate", style="Horizontal.TProgressbar"
        )
        self._progress.grid(row=13, column=0, columnspan=3, sticky="ew", pady=(18, 4))

        # ── Status label ──────────────────────────────────────────────────────
        self._status_var = tk.StringVar(value="Ready.")
        status_frame = ttk.Frame(root, style="Card.TFrame", padding=(8, 4))
        status_frame.grid(row=14, column=0, columnspan=3, sticky="ew", pady=(0, 14))
        status_frame.columnconfigure(0, weight=1)
        self._status_label = ttk.Label(
            status_frame, textvariable=self._status_var, style="Status.TLabel"
        )
        self._status_label.grid(row=0, column=0, sticky="ew")

        # ── Transcribe button ─────────────────────────────────────────────────
        self._run_btn = ttk.Button(
            root,
            text="Transcribe",
            style="Accent.TButton",
            command=self._start_transcription,
        )
        self._run_btn.grid(row=15, column=0, columnspan=3, sticky="ew", ipady=4)

    # ── Model list refresh ────────────────────────────────────────────────────

    def _refresh_model_list(self) -> None:
        """Scan models/ and repopulate the transcription model combobox."""
        downloaded = _svc.get_downloaded_models()
        if downloaded:
            self._model_combo.configure(values=downloaded)
            current = self._model_var.get()
            if current not in downloaded:
                self._model_var.set(downloaded[0])
            self._on_model_selected()
        else:
            self._model_combo.configure(values=[])
            self._model_var.set("")
            self._model_badge_var.set("No models downloaded yet")
            self._model_badge.configure(style="BadgeDim.TLabel")

    def _on_model_selected(self) -> None:
        model = self._model_var.get()
        if not model:
            return
        fmt = _svc.model_format(model)
        if fmt == "ct2":
            self._model_badge_var.set("✓ Local  (CTranslate2)")
            self._model_badge.configure(style="Badge.TLabel")
        elif fmt == "ggml":
            self._model_badge_var.set("✓ Local  (GGML)")
            self._model_badge.configure(style="Badge.TLabel")
        else:
            size = _svc.MODEL_SIZES.get(model, "")
            self._model_badge_var.set(f"Will download {size}")
            self._model_badge.configure(style="BadgeDim.TLabel")

    def _on_dl_model_selected(self) -> None:
        model = self._dl_model_var.get()
        size = _svc.MODEL_SIZES.get(model, "")
        if _svc.is_model_downloaded(model):
            self._dl_size_var.set(f"{size}  ✓ already downloaded")
        else:
            self._dl_size_var.set(size)

    # ── File pickers ──────────────────────────────────────────────────────────

    def _pick_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="Select audio file",
            filetypes=AUDIO_EXTENSIONS,
        )
        if path:
            self._audio_var.set(path)
            if not self._output_var.get():
                self._output_var.set(str(Path(path).with_suffix(".txt")))

    def _pick_output(self) -> None:
        initial = self._output_var.get() or str(
            Path(self._audio_var.get()).with_suffix(".txt")
            if self._audio_var.get()
            else Path.home() / "transcript.txt"
        )
        path = filedialog.asksaveasfilename(
            title="Save transcript as…",
            initialfile=Path(initial).name,
            initialdir=str(Path(initial).parent),
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self._output_var.set(path)

    # ── Download model ────────────────────────────────────────────────────────

    def _start_download(self) -> None:
        model = self._dl_model_var.get()
        if _svc.is_model_downloaded(model):
            self._set_status(f"Model '{model}' is already downloaded.", WARN)
            return
        self._set_busy(True)
        self._set_status(f"Preparing to download '{model}'…", TEXT_DIM)
        threading.Thread(
            target=self._run_download, args=(model,), daemon=True
        ).start()

    def _run_download(self, model: str) -> None:
        try:
            _svc.download_model(
                model,
                on_status=lambda msg: self.after(0, self._set_status, msg, TEXT_DIM),
            )
            self.after(0, self._set_status, f"Model '{model}' is ready.", SUCCESS)
            self.after(0, self._refresh_model_list)
            self.after(0, self._on_dl_model_selected)
        except Exception as exc:  # noqa: BLE001
            self.after(0, self._set_status, f"Download error: {exc}", ERROR)
        finally:
            self.after(0, self._set_busy, False)

    # ── Transcription ─────────────────────────────────────────────────────────

    def _start_transcription(self) -> None:
        audio = self._audio_var.get().strip()
        output = self._output_var.get().strip()
        model = self._model_var.get()
        lang_code = LANGUAGES.get(self._lang_var.get())  # None = auto-detect

        if not model:
            messagebox.showwarning(
                "No model selected",
                "Please download at least one model first using the Download section.",
            )
            return
        if not audio:
            messagebox.showwarning("Missing input", "Please select an audio file.")
            return
        if not Path(audio).exists():
            messagebox.showerror("File not found", f"Audio file not found:\n{audio}")
            return
        if not output:
            messagebox.showwarning("Missing output", "Please specify a save location.")
            return

        self._set_busy(True)
        self._set_status("Starting…", TEXT_DIM)
        threading.Thread(
            target=self._run_transcription,
            args=(audio, output, model, lang_code),
            daemon=True,
        ).start()

    def _run_transcription(self, audio: str, output: str, model: str, lang_code: str | None) -> None:
        try:
            segments = _svc.transcribe(
                audio,
                model,
                language=lang_code,
                on_status=lambda msg: self.after(0, self._set_status, msg, TEXT_DIM),
            )
            write_transcript(output, segments)
            self.after(0, self._set_status, f"Done! Saved to: {output}", SUCCESS)
        except Exception as exc:  # noqa: BLE001
            self.after(0, self._set_status, f"Error: {exc}", ERROR)
        finally:
            self.after(0, self._set_busy, False)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._progress.start(12)
            self._run_btn.configure(state="disabled")
            self._dl_btn.configure(state="disabled")
        else:
            self._progress.stop()
            self._run_btn.configure(state="normal")
            self._dl_btn.configure(state="normal")

    def _set_status(self, message: str, colour: str = TEXT_DIM) -> None:
        self._status_var.set(message)
        self._status_label.configure(foreground=colour)


if __name__ == "__main__":
    app = App()
    app.mainloop()
