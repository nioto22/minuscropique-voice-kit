"""Real duration of an audio file, via ffprobe.

Provenance: copied from
`transcription/audio.py` of an earlier private
audio-note watcher ("the watcher"), translated to English.

Whisper skips silent windows, so the end of the last segment is the end of SPEECH, not
of the file (16 s with 12 s of silence gave 4.1 s). Deepgram returns the file duration;
measuring it here keeps one meaning for `duration_seconds` across providers.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

PROBE_TIMEOUT_SECONDS = 20


def ffprobe_bin(env=None) -> str:
    """FFPROBE_BIN, else ffprobe next to an absolute FFMPEG_BIN, else the PATH one."""
    source = env if env is not None else os.environ
    explicit = source.get("FFPROBE_BIN")
    if explicit:
        return explicit

    ffmpeg = source.get("FFMPEG_BIN")
    if ffmpeg and os.path.sep in ffmpeg:
        sibling = Path(ffmpeg).with_name("ffprobe")
        if sibling.exists():
            return str(sibling)

    return shutil.which("ffprobe") or "ffprobe"


def probe_duration(audio_path: Path, env=None) -> float | None:
    """Duration in seconds, or None if ffprobe is missing or silent (not an error)."""
    try:
        result = subprocess.run(
            [
                ffprobe_bin(env),
                "-v", "error",
                "-print_format", "json",
                "-show_entries", "format=duration",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0:
        return None

    try:
        payload = json.loads(result.stdout or "{}")
        duration = float((payload.get("format") or {}).get("duration"))
    except (ValueError, TypeError, json.JSONDecodeError):
        return None

    return duration if duration > 0 else None
