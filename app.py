"""Whisper Desktop Transcriber — Tkinter UI entry point."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import app_logger as applog
import gpu_support

# Must happen before CTranslate2 is imported so it can find cuBLAS / cuDNN.
gpu_support.register_dll_directories()

import transcriber as _svc  # noqa: E402
from io_utils import write_transcript  # noqa: E402

# ── Language options ──────────────────────────────────────────────────────────
LANGUAGES: dict[str, str | None] = {
    "Русский":     "ru",
    "Auto-detect": None,
    "English":     "en",
    "Українська":  "uk",
    "Беларуская":  "be",
    "Deutsch":     "de",
    "Français":    "fr",
    "Español":     "es",
    "Italiano":    "it",
    "Polski":      "pl",
    "Português":   "pt",
    "Türkçe":      "tr",
    "中文":        "zh",
    "日本語":      "ja",
    "한국어":      "ko",
    "العربية":     "ar",
    "हिन्दी":      "hi",
}

AUDIO_EXTENSIONS = (
    ("Audio files", "*.mp3 *.wav *.m4a *.flac *.ogg *.opus *.aac *.wma *.mp4 *.mkv *.webm"),
    ("All files", "*.*"),
)

# ── Colour palette ────────────────────────────────────────────────────────────
BG      = "#1e1e2e"
SURFACE = "#2a2a3e"
SURF2   = "#313244"
ACCENT  = "#7c6af7"
ACCENT2 = "#9c8bf8"
TEXT    = "#cdd6f4"
DIM     = "#7f849c"
SUCCESS = "#a6e3a1"
ERROR   = "#f38ba8"
WARN    = "#f9e2af"
BORDER  = "#45475a"


def _fmt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms  = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _fmt_bytes(b: int) -> str:
    if b >= 1024 ** 3:
        return f"{b / 1024**3:.1f} GB"
    return f"{b / 1024**2:.0f} MB"


class App(tk.Tk):

    def __init__(self) -> None:
        super().__init__()
        self.title("Whisper Transcriber")
        self.resizable(False, False)
        self.configure(bg=BG)

        self._busy = False
        self._gpu_status: gpu_support.GpuStatus | None = None
        # Thread-safe queues: background threads put Segment objects and UI
        # callables here; the main thread polls both every 80 ms.
        self._seg_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._ui_queue: queue.SimpleQueue = queue.SimpleQueue()

        self._build_styles()
        self._build_menu()
        self._build_ui()
        self._refresh_model_list()
        self._poll_seg_queue()  # start polling loop
        self._check_gpu()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.update_idletasks()
        w, h = self.winfo_width(), self.winfo_height()
        x = (self.winfo_screenwidth()  - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"+{x}+{y}")

    # ── Styles ────────────────────────────────────────────────────────────────

    def _build_styles(self) -> None:
        s = ttk.Style(self)
        s.theme_use("clam")

        s.configure(".",           background=BG,    foreground=TEXT, font=("Segoe UI", 10))
        s.configure("TFrame",      background=BG)
        s.configure("Card.TFrame", background=SURFACE, relief="flat")
        s.configure("Card2.TFrame",background=SURF2,   relief="flat")
        s.configure("TLabel",      background=BG,    foreground=TEXT,    font=("Segoe UI", 10))
        s.configure("Dim.TLabel",  background=BG,    foreground=DIM,     font=("Segoe UI", 9))
        s.configure("Card.TLabel", background=SURFACE,foreground=TEXT,   font=("Segoe UI", 10))
        s.configure("Card2.TLabel",background=SURF2,  foreground=TEXT,   font=("Segoe UI", 10))
        s.configure("Head.TLabel", background=BG,    foreground=TEXT,    font=("Segoe UI", 14, "bold"))
        s.configure("Sect.TLabel", background=BG,    foreground=DIM,     font=("Segoe UI", 9, "bold"))
        s.configure("Badge.TLabel",background=BG,    foreground=SUCCESS, font=("Segoe UI", 9, "bold"))
        s.configure("Warn.TLabel", background=BG,    foreground=WARN,    font=("Segoe UI", 9, "bold"))
        s.configure("Err.TLabel",  background=BG,    foreground=ERROR,   font=("Segoe UI", 9, "bold"))
        s.configure("Dim2.TLabel", background=BG,    foreground=DIM,     font=("Segoe UI", 9))
        s.configure("Status.TLabel",background=SURFACE,foreground=DIM,
                    font=("Segoe UI", 9), anchor="w")
        s.configure("Pct.TLabel",  background=BG,    foreground=TEXT,    font=("Segoe UI", 9, "bold"))

        s.configure("Accent.TButton",  background=ACCENT,  foreground="#fff",
                    font=("Segoe UI", 10, "bold"), borderwidth=0, focuscolor=ACCENT, padding=(10, 6))
        s.map("Accent.TButton",
              background=[("active", ACCENT2), ("disabled", BORDER)],
              foreground=[("disabled", DIM)])

        s.configure("Browse.TButton", background=SURFACE, foreground=TEXT,
                    font=("Segoe UI", 9), borderwidth=1, relief="flat", padding=(8, 4))
        s.map("Browse.TButton", background=[("active", BORDER), ("disabled", SURFACE)])

        s.configure("Dl.TButton", background=SURF2, foreground=ACCENT,
                    font=("Segoe UI", 9, "bold"), borderwidth=1, relief="flat", padding=(8, 4))
        s.map("Dl.TButton",
              background=[("active", BORDER), ("disabled", SURFACE)],
              foreground=[("disabled", DIM)])

        s.configure("TCombobox",
                    fieldbackground=SURFACE, background=SURFACE, foreground=TEXT,
                    selectbackground=ACCENT, selectforeground="#fff",
                    bordercolor=BORDER, arrowcolor=TEXT)
        s.map("TCombobox", fieldbackground=[("readonly", SURFACE)])

        s.configure("TEntry",
                    fieldbackground=SURFACE, foreground=TEXT, insertcolor=TEXT,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)

        s.configure("Horizontal.TProgressbar",
                    troughcolor=SURFACE, background=ACCENT, bordercolor=SURFACE)
        s.configure("TSeparator", background=BORDER)

    # ── Menu ──────────────────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        self._save_logs_var = tk.BooleanVar(value=False)
        self._device_var = tk.StringVar(value=gpu_support.DEVICE_AUTO)
        menubar = tk.Menu(self)

        compute_menu = tk.Menu(menubar, tearoff=False)
        for value in (gpu_support.DEVICE_AUTO, gpu_support.DEVICE_GPU, gpu_support.DEVICE_CPU):
            compute_menu.add_radiobutton(
                label=gpu_support.DEVICE_LABELS[value],
                value=value,
                variable=self._device_var,
                command=self._on_device_selected,
            )
        compute_menu.add_separator()
        compute_menu.add_command(
            label="Check CUDA libraries…",
            command=lambda: self._check_gpu(show_dialog=True),
        )
        menubar.add_cascade(label="Compute", menu=compute_menu)

        logs_menu = tk.Menu(menubar, tearoff=False)
        logs_menu.add_checkbutton(
            label="Save logs",
            variable=self._save_logs_var,
            command=self._on_save_logs_toggled,
        )
        menubar.add_cascade(label="Logs", menu=logs_menu)
        self.config(menu=menubar)

    def _on_device_selected(self) -> None:
        choice = self._device_var.get()
        applog.info("Compute device preference set to '%s'", choice)
        if choice == gpu_support.DEVICE_CPU:
            self._gpu_status_var.set("GPU: disabled (CPU selected)")
            self._gpu_badge.configure(style="Dim2.TLabel")
            self._set_status("Compute device: CPU.", DIM)
            return
        self._set_status(f"Compute device: {gpu_support.DEVICE_LABELS[choice]}.", DIM)
        self._check_gpu(refresh=True)

    # ── GPU status ────────────────────────────────────────────────────────────

    def _check_gpu(self, *, refresh: bool = False, show_dialog: bool = False) -> None:
        """Probe CUDA in the background; importing CTranslate2 takes a moment."""
        self._gpu_status_var.set("GPU: checking…")
        self._gpu_badge.configure(style="Dim2.TLabel")
        threading.Thread(
            target=self._run_gpu_check,
            args=(refresh, show_dialog),
            daemon=True,
        ).start()

    def _run_gpu_check(self, refresh: bool, show_dialog: bool) -> None:
        try:
            status = gpu_support.probe(refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            applog.exception("GPU check failed")
            error = str(exc)
            self._ui_queue.put(
                lambda: self._apply_gpu_status(None, show_dialog, error)
            )
            return
        self._ui_queue.put(
            lambda: self._apply_gpu_status(status, show_dialog, None)
        )

    def _apply_gpu_status(
        self,
        status: gpu_support.GpuStatus | None,
        show_dialog: bool,
        error: str | None,
    ) -> None:
        if status is None:
            self._gpu_status_var.set("GPU: check failed")
            self._gpu_badge.configure(style="Err.TLabel")
            if show_dialog:
                messagebox.showerror("CUDA check", error or "Unknown error")
            return

        self._gpu_status = status
        self._gpu_status_var.set(status.short_text())
        if status.cuda_usable:
            self._gpu_badge.configure(style="Badge.TLabel")
        elif status.cuda_device_count > 0:
            self._gpu_badge.configure(style="Warn.TLabel")
        else:
            self._gpu_badge.configure(style="Dim2.TLabel")

        if show_dialog:
            self._show_gpu_dialog(status)

    def _show_gpu_dialog(self, status: gpu_support.GpuStatus) -> None:
        win = tk.Toplevel(self)
        win.title("CUDA libraries")
        win.configure(bg=BG)
        win.transient(self)

        frame = ttk.Frame(win, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)

        ttk.Label(frame, text=status.short_text(), style="Head.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 10))

        text = tk.Text(
            frame, width=76, height=20, wrap="word", bg=SURFACE, fg=TEXT,
            font=("Consolas", 9), relief="flat", borderwidth=0, padx=8, pady=6,
            insertbackground=TEXT, selectbackground=ACCENT, selectforeground="#fff",
        )
        text.grid(row=1, column=0, sticky="nsew")
        text.insert("1.0", status.report())
        text.configure(state="disabled")

        buttons = ttk.Frame(frame)
        buttons.grid(row=2, column=0, sticky="e", pady=(12, 0))
        ttk.Button(
            buttons, text="Copy install command", style="Browse.TButton",
            command=lambda: self._copy_to_clipboard(gpu_support.PIP_INSTALL_HINT),
        ).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(
            buttons, text="Re-check", style="Browse.TButton",
            command=lambda: (win.destroy(), self._check_gpu(refresh=True, show_dialog=True)),
        ).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(buttons, text="Close", style="Accent.TButton",
                   command=win.destroy).grid(row=0, column=2)

        win.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - win.winfo_width()) // 2
        y = self.winfo_rooty() + 60
        win.geometry(f"+{max(x, 0)}+{max(y, 0)}")

    def _copy_to_clipboard(self, value: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(value)
        self._set_status("Install command copied to clipboard.", SUCCESS)

    def _on_save_logs_toggled(self) -> None:
        enabled = bool(self._save_logs_var.get())
        try:
            path = applog.set_enabled(enabled)
        except Exception as exc:  # noqa: BLE001
            self._save_logs_var.set(False)
            messagebox.showerror("Logging error", str(exc))
            return
        if enabled and path is not None:
            self._set_status(f"Log saving on: {path}", SUCCESS)
        else:
            self._set_status("Log saving off.", DIM)

    def _on_close(self) -> None:
        if applog.is_enabled():
            applog.set_enabled(False)
        self.destroy()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=20)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.columnconfigure(2, weight=0)

        R = 0  # row counter

        # Header: title on the left, compute-device status on the right
        header = ttk.Frame(root)
        header.grid(row=R, column=0, columnspan=3, sticky="ew", pady=(0, 16))
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="Whisper Transcriber", style="Head.TLabel").grid(
            row=0, column=0, sticky="w")
        self._gpu_status_var = tk.StringVar(value="GPU: checking…")
        self._gpu_badge = ttk.Label(header, textvariable=self._gpu_status_var,
                                     style="Dim2.TLabel", cursor="hand2")
        self._gpu_badge.grid(row=0, column=1, sticky="e")
        self._gpu_badge.bind("<Button-1>", lambda _e: self._check_gpu(show_dialog=True))
        R += 1

        # ── Audio file ────────────────────────────────────────────────────────
        ttk.Label(root, text="Audio file").grid(row=R, column=0, sticky="w", pady=(0, 4))
        R += 1
        self._audio_var = tk.StringVar()
        ttk.Entry(root, textvariable=self._audio_var, width=52).grid(
            row=R, column=0, columnspan=2, sticky="ew", padx=(0, 6))
        ttk.Button(root, text="Browse…", style="Browse.TButton",
                   command=self._pick_audio).grid(row=R, column=2, sticky="ew")
        R += 1

        # ── Model ─────────────────────────────────────────────────────────────
        ttk.Label(root, text="Model").grid(row=R, column=0, sticky="w", pady=(14, 4))
        R += 1
        mr = ttk.Frame(root);  mr.grid(row=R, column=0, columnspan=3, sticky="ew")
        mr.columnconfigure(1, weight=1)
        self._model_var = tk.StringVar()
        self._model_combo = ttk.Combobox(mr, textvariable=self._model_var,
                                          state="readonly", width=16)
        self._model_combo.grid(row=0, column=0, sticky="w")
        self._model_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_model_selected())
        self._model_badge_var = tk.StringVar()
        self._model_badge = ttk.Label(mr, textvariable=self._model_badge_var, style="Badge.TLabel")
        self._model_badge.grid(row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Button(mr, text="↻ Refresh", style="Browse.TButton",
                   command=self._refresh_model_list).grid(row=0, column=2, sticky="e")
        R += 1

        # ── Language ──────────────────────────────────────────────────────────
        ttk.Label(root, text="Language").grid(row=R, column=0, sticky="w", pady=(14, 4))
        R += 1
        lr = ttk.Frame(root);  lr.grid(row=R, column=0, columnspan=3, sticky="ew")
        self._lang_var = tk.StringVar(value="Русский")
        ttk.Combobox(lr, textvariable=self._lang_var, values=list(LANGUAGES.keys()),
                     state="readonly", width=18).grid(row=0, column=0, sticky="w")
        ttk.Label(lr, text="  (если язык не определяется автоматически)",
                  style="Dim.TLabel").grid(row=0, column=1, sticky="w")
        R += 1

        # ── Download section ──────────────────────────────────────────────────
        ttk.Separator(root, orient="horizontal").grid(
            row=R, column=0, columnspan=3, sticky="ew", pady=(14, 8)); R += 1
        ttk.Label(root, text="DOWNLOAD A MODEL", style="Sect.TLabel").grid(
            row=R, column=0, columnspan=3, sticky="w", pady=(0, 6)); R += 1

        df = ttk.Frame(root, style="Card2.TFrame", padding=(10, 8))
        df.grid(row=R, column=0, columnspan=3, sticky="ew"); df.columnconfigure(1, weight=1)
        ttk.Label(df, text="Model:", style="Card2.TLabel").grid(row=0, column=0, padx=(0, 8))
        self._dl_model_var = tk.StringVar(value=_svc.AVAILABLE_MODELS[3])
        self._dl_combo = ttk.Combobox(df, textvariable=self._dl_model_var,
                                       values=_svc.AVAILABLE_MODELS, state="readonly", width=14)
        self._dl_combo.grid(row=0, column=1, sticky="w")
        self._dl_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_dl_model_selected())
        self._dl_size_var = tk.StringVar()
        ttk.Label(df, textvariable=self._dl_size_var, style="Dim.TLabel").grid(
            row=0, column=2, sticky="w", padx=(10, 0))
        self._dl_btn = ttk.Button(df, text="Download", style="Dl.TButton",
                                   command=self._start_download)
        self._dl_btn.grid(row=0, column=3, sticky="e", padx=(12, 0))
        self._on_dl_model_selected()
        R += 1

        # ── Output file ───────────────────────────────────────────────────────
        ttk.Separator(root, orient="horizontal").grid(
            row=R, column=0, columnspan=3, sticky="ew", pady=(10, 10)); R += 1
        ttk.Label(root, text="Save transcript to").grid(
            row=R, column=0, sticky="w", pady=(0, 4)); R += 1
        self._output_var = tk.StringVar()
        ttk.Entry(root, textvariable=self._output_var, width=52).grid(
            row=R, column=0, columnspan=2, sticky="ew", padx=(0, 6))
        ttk.Button(root, text="Browse…", style="Browse.TButton",
                   command=self._pick_output).grid(row=R, column=2, sticky="ew")
        R += 1

        # ── Progress bar + percent label ──────────────────────────────────────
        pb_row = ttk.Frame(root)
        pb_row.grid(row=R, column=0, columnspan=3, sticky="ew", pady=(18, 4))
        pb_row.columnconfigure(0, weight=1)
        self._progress = ttk.Progressbar(pb_row, mode="indeterminate",
                                          style="Horizontal.TProgressbar")
        self._progress.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._pct_var = tk.StringVar(value="")
        ttk.Label(pb_row, textvariable=self._pct_var, style="Pct.TLabel", width=12,
                  anchor="e").grid(row=0, column=1, sticky="e")
        R += 1

        # ── Status label ──────────────────────────────────────────────────────
        self._status_var = tk.StringVar(value="Ready.")
        sf = ttk.Frame(root, style="Card.TFrame", padding=(8, 4))
        sf.grid(row=R, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        sf.columnconfigure(0, weight=1)
        self._status_lbl = ttk.Label(sf, textvariable=self._status_var, style="Status.TLabel")
        self._status_lbl.grid(row=0, column=0, sticky="ew")
        R += 1

        # ── Transcribe button ─────────────────────────────────────────────────
        self._run_btn = ttk.Button(root, text="Transcribe", style="Accent.TButton",
                                    command=self._start_transcription)
        self._run_btn.grid(row=R, column=0, columnspan=3, sticky="ew", ipady=4)
        R += 1

        # ── Live preview panel ────────────────────────────────────────────────
        ttk.Separator(root, orient="horizontal").grid(
            row=R, column=0, columnspan=3, sticky="ew", pady=(14, 6)); R += 1
        ttk.Label(root, text="LIVE PREVIEW", style="Sect.TLabel").grid(
            row=R, column=0, columnspan=3, sticky="w", pady=(0, 4)); R += 1

        preview_frame = ttk.Frame(root, style="Card.TFrame")
        preview_frame.grid(row=R, column=0, columnspan=3, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self._preview = tk.Text(
            preview_frame,
            height=10,
            wrap="word",
            state="disabled",
            bg=SURFACE,
            fg=TEXT,
            font=("Segoe UI", 9),
            relief="flat",
            borderwidth=0,
            padx=8,
            pady=6,
            insertbackground=TEXT,
            selectbackground=ACCENT,
            selectforeground="#fff",
            spacing3=4,   # gap between paragraphs
        )
        self._preview.grid(row=0, column=0, sticky="nsew")

        sb = ttk.Scrollbar(preview_frame, orient="vertical", command=self._preview.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self._preview.configure(yscrollcommand=sb.set)

        # tag for timestamp part of each segment
        self._preview.tag_configure("ts", foreground=DIM, font=("Segoe UI", 8))

    # ── Model list ────────────────────────────────────────────────────────────

    def _refresh_model_list(self) -> None:
        downloaded = _svc.get_downloaded_models()
        if downloaded:
            self._model_combo.configure(values=downloaded)
            if self._model_var.get() not in downloaded:
                self._model_var.set(downloaded[0])
            self._on_model_selected()
        else:
            self._model_combo.configure(values=[])
            self._model_var.set("")
            self._model_badge_var.set("No models downloaded yet")
            self._model_badge.configure(style="Dim2.TLabel")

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
            self._model_badge_var.set(f"Will download {_svc.MODEL_SIZES.get(model,'')}")
            self._model_badge.configure(style="Dim2.TLabel")

    def _on_dl_model_selected(self) -> None:
        model = self._dl_model_var.get()
        size  = _svc.MODEL_SIZES.get(model, "")
        if _svc.is_model_downloaded(model):
            self._dl_size_var.set(f"{size}  ✓ already downloaded")
        else:
            self._dl_size_var.set(size)

    # ── File pickers ──────────────────────────────────────────────────────────

    def _pick_audio(self) -> None:
        path = filedialog.askopenfilename(title="Select audio file",
                                           filetypes=AUDIO_EXTENSIONS)
        if path:
            self._audio_var.set(path)
            if not self._output_var.get():
                self._output_var.set(str(Path(path).with_suffix(".txt")))

    def _pick_output(self) -> None:
        initial = self._output_var.get() or str(
            Path(self._audio_var.get()).with_suffix(".txt")
            if self._audio_var.get() else Path.home() / "transcript.txt"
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

    # ── Download ──────────────────────────────────────────────────────────────

    def _start_download(self) -> None:
        model = self._dl_model_var.get()
        if _svc.is_model_downloaded(model):
            self._set_status(f"Model '{model}' is already downloaded.", WARN)
            return
        self._set_busy(True, mode="download")
        self._set_status(f"Preparing to download '{model}'…", DIM)
        threading.Thread(target=self._run_download, args=(model,), daemon=True).start()

    def _run_download(self, model: str) -> None:
        def on_prog(downloaded: int, total: int, pct: int) -> None:
            label = f"{_fmt_bytes(downloaded)} / {_fmt_bytes(total)}  ({pct}%)"
            self.after(0, self._set_progress_pct, pct, label)

        try:
            _svc.download_model(
                model,
                on_status=lambda m: self.after(0, self._set_status, m, DIM),
                on_progress=on_prog,
            )
            self.after(0, self._set_progress_pct, 100, "100%")
            self.after(0, self._set_status, f"Model '{model}' is ready.", SUCCESS)
            self.after(0, self._refresh_model_list)
            self.after(0, self._on_dl_model_selected)
        except Exception as exc:  # noqa: BLE001
            applog.exception("Download error")
            self.after(0, self._set_status, f"Download error: {exc}", ERROR)
        finally:
            self.after(0, self._set_busy, False)

    # ── Transcription ─────────────────────────────────────────────────────────

    def _start_transcription(self) -> None:
        audio     = self._audio_var.get().strip()
        output    = self._output_var.get().strip()
        model     = self._model_var.get()
        lang_code = LANGUAGES.get(self._lang_var.get())

        if not model:
            messagebox.showwarning("No model selected",
                "Please download at least one model first using the Download section.")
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

        self._clear_preview()
        self._set_busy(True, mode="transcribe")
        self._set_status("Starting…", DIM)
        threading.Thread(
            target=self._run_transcription,
            args=(audio, output, model, lang_code, self._device_var.get()),
            daemon=True,
        ).start()

    def _run_transcription(
        self, audio: str, output: str, model: str, lang_code: str | None, device: str
    ) -> None:
        collected: list[_svc.Segment] = []

        def on_seg(seg: _svc.Segment) -> None:
            collected.append(seg)
            self._seg_queue.put(seg)  # thread-safe; picked up by _poll_seg_queue

        def on_status(msg: str) -> None:
            self.after(0, self._set_status, msg, DIM)

        try:
            _svc.transcribe(
                audio, model,
                language=lang_code,
                device_preference=device,
                on_status=on_status,
                on_segment=on_seg,
            )
            write_transcript(output, collected)
            self.after(0, self._set_status, f"Done! Saved to: {output}", SUCCESS)
        except Exception as exc:  # noqa: BLE001
            import traceback
            err = traceback.format_exc()
            print(err, flush=True)          # visible if run from terminal
            applog.exception("Transcription error")
            self.after(0, self._set_status, f"Error: {exc}", ERROR)
        finally:
            self.after(0, self._set_busy, False)

    # ── Preview helpers ───────────────────────────────────────────────────────

    def _poll_seg_queue(self) -> None:
        """Drain the segment and UI queues — runs on the main thread."""
        try:
            while True:
                seg = self._seg_queue.get_nowait()
                self._append_segment(seg)
        except queue.Empty:
            pass
        try:
            while True:
                callback = self._ui_queue.get_nowait()
                callback()
        except queue.Empty:
            pass
        self.after(80, self._poll_seg_queue)

    def _clear_preview(self) -> None:
        # drain stale segments from a previous run
        while not self._seg_queue.empty():
            try:
                self._seg_queue.get_nowait()
            except queue.Empty:
                break
        self._preview.configure(state="normal")
        self._preview.delete("1.0", "end")
        self._preview.configure(state="disabled")

    def _append_segment(self, seg: _svc.Segment) -> None:
        self._preview.configure(state="normal")
        ts = f"{_fmt_time(seg.start)} → {_fmt_time(seg.end)}\n"
        self._preview.insert("end", ts, "ts")
        self._preview.insert("end", seg.text.strip() + "\n\n")
        self._preview.see("end")
        self._preview.configure(state="disabled")

    # ── Busy / progress helpers ───────────────────────────────────────────────

    def _set_busy(self, busy: bool, *, mode: str = "transcribe") -> None:
        if busy:
            if mode == "download":
                self._progress.configure(mode="determinate", maximum=100, value=0)
                self._pct_var.set("0%")
            else:
                self._progress.configure(mode="indeterminate")
                self._progress.start(12)
                self._pct_var.set("")
            self._run_btn.configure(state="disabled")
            self._dl_btn.configure(state="disabled")
        else:
            self._progress.stop()
            self._progress.configure(mode="determinate", value=0)
            self._pct_var.set("")
            self._run_btn.configure(state="normal")
            self._dl_btn.configure(state="normal")

    def _set_progress_pct(self, pct: int, label: str = "") -> None:
        self._progress.configure(value=pct)
        self._pct_var.set(label)

    def _set_status(self, message: str, colour: str = DIM) -> None:
        self._status_var.set(message)
        self._status_lbl.configure(foreground=colour)


if __name__ == "__main__":
    app = App()
    app.mainloop()
