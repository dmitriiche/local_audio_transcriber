from __future__ import annotations

from pathlib import Path
from typing import Iterable


def _format_time(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS.mmm string."""
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def write_transcript(
    output_path: str | Path,
    segments: Iterable,
    *,
    encoding: str = "utf-8",
) -> None:
    """Write transcription segments to *output_path* with timestamps.

    Each segment produces two lines::

        HH:MM:SS.mmm --> HH:MM:SS.mmm
        <segment text>

    followed by a blank separator line.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding=encoding) as fh:
        for seg in segments:
            start = _format_time(seg.start)
            end = _format_time(seg.end)
            fh.write(f"{start} --> {end}\n")
            fh.write(seg.text.strip() + "\n\n")
