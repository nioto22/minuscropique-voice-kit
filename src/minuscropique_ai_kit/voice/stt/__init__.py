"""Speech to text: an audio file in, a `Transcript` out, whatever the provider.

    from minuscropique_ai_kit.voice import stt
    t = stt.transcribe("note.m4a", stt.Config(providers=("mlx", "deepgram")))
    t.text; t.segments; t.provider; t.kept_segments; t.to_dict()

Raises `stt.TranscriptionError` when every provider fails.
"""

from .config import Config
from .core import TranscriptionError, artifact_paths, select_providers, transcribe, write_artifacts
from .schema import SCHEMA_VERSION, Segment, Transcript

__all__ = [
    "SCHEMA_VERSION",
    "Config",
    "Segment",
    "Transcript",
    "TranscriptionError",
    "artifact_paths",
    "select_providers",
    "transcribe",
    "write_artifacts",
]
