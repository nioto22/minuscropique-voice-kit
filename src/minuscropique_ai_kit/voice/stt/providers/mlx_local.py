"""Local provider: mlx-whisper (Apple Silicon). No audio leaves the Mac.

Provenance:
- structure, segment mapping and duration from
  `transcription/providers/mlx_local.py` of an earlier private
  audio-note watcher ("the watcher");
- decoding settings and offline model resolution from
  `fva/audio/stt.py` of family-voice-agent
  ("Bob", a home voice assistant), where they were measured.

Decoding settings (verified on mlx-whisper 0.4.3 by Bob):
- `temperature=0.0` as a FLOAT: a tuple triggers temperature fallback, and the metrics
  are then those of the last attempt, not of the kept text;
- `no_speech_threshold=None`: otherwise mlx-whisper skips the segment and returns it
  without metrics; our post-decoding filter judges silence instead;
- `condition_on_previous_text=False`: no hallucination propagation between windows.
With a float temperature the decoder's own compression/logprob fallbacks are inert,
so `postprocess` is the only guard: keep `filter_enabled` on.

Offline: the repo id is resolved in the local Hugging Face cache
(`local_files_only=True`) and the LOCAL PATH is passed to mlx-whisper, whose
`load_model` skips `snapshot_download` when the path exists. No global
HF_HUB_OFFLINE is set, so the consumer's process is left alone.
"""

import importlib.util
import time
from pathlib import Path

from .. import audio, postprocess
from ..schema import Segment, Transcript

# Files mlx_whisper.load_models.load_model looks for.
_WEIGHTS = ("weights.safetensors", "weights.npz")


class MlxUnavailable(RuntimeError):
    """mlx-whisper is not importable, or the model is not in the local cache."""


def is_available(config=None) -> bool:
    return importlib.util.find_spec("mlx_whisper") is not None


def resolve_model(repo_id: str, allow_download: bool = False) -> str:
    """Local directory of `repo_id`; a local path is returned as is."""
    if Path(repo_id).expanduser().exists():
        return str(Path(repo_id).expanduser())

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    how = f"download it once, network open: `hf download {repo_id}` (or Config(allow_download=True))"
    try:
        path = Path(snapshot_download(repo_id=repo_id, local_files_only=not allow_download))
    except LocalEntryNotFoundError as err:
        raise MlxUnavailable(f"Whisper model not in the local cache: {repo_id}. {how}") from err
    if not (path / "config.json").is_file() or not any((path / w).is_file() for w in _WEIGHTS):
        raise MlxUnavailable(f"Whisper model incomplete in the local cache: {path}. {how}")
    return str(path)


def decode_options(config, model_path: str) -> dict:
    """Keyword arguments of mlx_whisper.transcribe (pure, tested)."""
    options = {
        "path_or_hf_repo": model_path,
        "task": "transcribe",
        "temperature": 0.0,
        "no_speech_threshold": None,
        "condition_on_previous_text": False,
        "word_timestamps": False,
        "initial_prompt": config.whisper_prompt(),
        "verbose": None,
    }
    if config.language:
        options["language"] = config.language
    return options


def transcribe(audio_path: Path, config) -> Transcript:
    try:
        import mlx_whisper
    except ImportError as err:
        raise MlxUnavailable(
            f"mlx-whisper cannot be imported by this interpreter ({err}); "
            "install minuscropique-ai-kit[mlx], Apple Silicon only"
        ) from err

    options = decode_options(config, resolve_model(config.model, config.allow_download))

    started = time.monotonic()
    result = mlx_whisper.transcribe(str(audio_path), **options)
    elapsed = time.monotonic() - started

    segments = []
    for index, raw in enumerate(result.get("segments") or []):
        avg_logprob = raw.get("avg_logprob")
        segments.append(Segment(
            index=index,
            start_ms=int(round(float(raw.get("start", 0.0)) * 1000)),
            end_ms=int(round(float(raw.get("end", 0.0)) * 1000)),
            text=(raw.get("text") or "").strip(),
            confidence=postprocess.confidence_from_logprob(avg_logprob),
            no_speech_prob=raw.get("no_speech_prob"),
            avg_logprob=avg_logprob,
            compression_ratio=raw.get("compression_ratio"),
        ))

    if config.filter_enabled:
        postprocess.apply_filter(segments, config)

    # File duration from ffprobe, not the last segment's end (see audio.py).
    duration = audio.probe_duration(audio_path)
    if duration is None:
        duration = max((s.end_ms for s in segments), default=0) / 1000.0

    return Transcript(
        provider="mlx",
        model=config.model,
        language=result.get("language") or config.language,
        text=postprocess.assemble_text(segments),
        segments=segments,
        duration_seconds=round(duration, 2) if duration else None,
        confidence=postprocess.overall_confidence(segments),
        cost_eur=0.0,
        processing_seconds=round(elapsed, 2),
    )
