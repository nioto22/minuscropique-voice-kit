"""Public entry point: provider order, fallback, artefacts.

Provenance: copied from
`transcription/core.py` of an earlier private
audio-note watcher ("the watcher"), translated to English. Change: the order
comes from `Config.providers` instead of the `auto`/`mlx`/`deepgram` switch. Warning
strings and artefact names are kept verbatim: they are the watcher's data contract.
"""

from pathlib import Path

from .config import Config
from .providers import REGISTRY
from .schema import Transcript

# Not plain ".json": the watcher's runner already writes "<base>.json" next to the audio.
TRANSCRIPT_SUFFIX = ".transcript.json"


class TranscriptionError(RuntimeError):
    """No provider could produce a transcript."""


def select_providers(config: Config) -> list[str]:
    """Configured providers that are usable right now, in fallback order."""
    return [name for name in config.providers if REGISTRY[name].is_available(config)]


def transcribe(
    audio_path: Path | str,
    config: Config | None = None,
    source: dict | None = None,
    on_event=None,
) -> Transcript:
    """Transcribe an audio file; try each provider in order, fall back on failure.

    `source` is copied into the transcript so an artefact is self-contained;
    `on_event(message)` reports progress (logs).
    """
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        raise TranscriptionError(f"audio file not found: {path}")

    settings = config if config is not None else Config()
    order = select_providers(settings)
    if not order:
        raise TranscriptionError(
            f"no usable transcription provider among {settings.providers}: mlx needs "
            "mlx-whisper in this interpreter, deepgram needs DEEPGRAM_API_KEY in the environment"
        )

    failures = []
    for index, name in enumerate(order):
        if on_event:
            on_event(f"transcription via {name} ({settings.language or 'auto language'})")
        try:
            transcript = REGISTRY[name].transcribe(path, settings)
        except Exception as err:  # noqa: BLE001 - try the next provider
            failures.append(f"{name}: {err}")
            if on_event:
                remaining = order[index + 1:]
                suffix = f", falling back to {remaining[0]}" if remaining else ""
                on_event(f"{name} failed ({err}){suffix}")
            continue

        if source:
            transcript.source = dict(source)
        for failure in failures:
            transcript.warnings.append(f"repli apres echec -- {failure}")
        return transcript

    raise TranscriptionError("all providers failed:\n  " + "\n  ".join(failures))


def artifact_paths(audio_path: Path | str, out_dir: Path | None = None) -> dict:
    """Paths of the two artefacts, next to the audio by default."""
    # expanduser only: resolving would rewrite the watcher's paths (/tmp -> /private/tmp).
    audio_path = Path(audio_path).expanduser()
    directory = Path(out_dir).expanduser() if out_dir else audio_path.parent
    return {
        "json": directory / f"{audio_path.stem}{TRANSCRIPT_SUFFIX}",
        "txt": directory / f"{audio_path.stem}.txt",
    }


def write_artifacts(
    transcript: Transcript,
    audio_path: Path | str,
    out_dir: Path | None = None,
    write_txt: bool = True,
) -> dict:
    """Write the structured JSON and, optionally, a human-readable .txt."""
    paths = artifact_paths(audio_path, out_dir)
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(transcript.to_json(), encoding="utf-8")
    written = {"json": paths["json"]}
    if write_txt:
        paths["txt"].write_text(transcript.text + "\n", encoding="utf-8")
        written["txt"] = paths["txt"]
    return written
