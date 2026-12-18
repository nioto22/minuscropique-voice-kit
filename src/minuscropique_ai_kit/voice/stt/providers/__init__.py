"""Concrete providers behind `transcribe`; each has `is_available(config)` and `transcribe(path, config)`."""

from . import deepgram, mlx_local

REGISTRY = {"mlx": mlx_local, "deepgram": deepgram}
