"""Cloud provider: Deepgram Nova-3, batch (pre-recorded). Only runs when listed.

Provenance: copied from
`transcription/providers/deepgram.py` of an earlier private
audio-note watcher ("the watcher"), translated to English. Change: the API key
is read from the DEEPGRAM_API_KEY environment variable (set by the caller's secrets
tooling), never from a config object or a file.

Hard defaults: the EU endpoint (api.eu.deepgram.com) and `mip_opt_out=true` (no model
training on the audio). Standard library `urllib` only, so the module imports anywhere.

Caution: the watcher noted this provider had never been executed against the real API
(no key on that project). The kit's tests use synthetic responses only.
"""

import json
import os
import time
import urllib.parse
from pathlib import Path

from .. import postprocess
from ..schema import Segment, Transcript

KEY_VARIABLE = "DEEPGRAM_API_KEY"

CONTENT_TYPES = {
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


class DeepgramUnavailable(RuntimeError):
    """No API key in the environment."""


class DeepgramError(RuntimeError):
    """The call failed (network, authentication, quota)."""


def api_key() -> str | None:
    # A key made of spaces is an absent key, not a valid one.
    return (os.environ.get(KEY_VARIABLE) or "").strip() or None


def is_available(config=None) -> bool:
    return api_key() is not None


def content_type_for(audio_path: Path) -> str:
    return CONTENT_TYPES.get(audio_path.suffix.lower(), "application/octet-stream")


def build_url(config) -> str:
    params = [
        ("model", config.deepgram_model),
        ("smart_format", "true"),
        ("punctuate", "true"),
        # Utterances are the batch equivalent of Whisper segments: they carry timestamps.
        ("utterances", "true"),
    ]
    if config.language:
        params.append(("language", config.language))
    else:
        # Without a language Deepgram assumes English: ask it to detect instead.
        params.append(("detect_language", "true"))
    if config.deepgram_mip_opt_out:
        params.append(("mip_opt_out", "true"))
    if config.deepgram_diarize:
        params.append(("diarize", "true"))
    for term in config.keyterms:
        params.append(("keyterm", term))

    return f"{config.deepgram_base_url}/v1/listen?" + urllib.parse.urlencode(params)


def _segments_from_response(payload: dict) -> list[Segment]:
    """Utterances if present, else one segment from the first channel's best alternative."""
    results = payload.get("results") or {}

    utterances = results.get("utterances") or []
    if utterances:
        segments = []
        for index, utterance in enumerate(utterances):
            speaker = utterance.get("speaker")
            segments.append(Segment(
                index=index,
                start_ms=int(round(float(utterance.get("start", 0.0)) * 1000)),
                end_ms=int(round(float(utterance.get("end", 0.0)) * 1000)),
                text=(utterance.get("transcript") or "").strip(),
                confidence=utterance.get("confidence"),
                speaker=None if speaker is None else f"speaker_{speaker}",
            ))
        return segments

    channels = results.get("channels") or []
    if not channels:
        return []
    alternatives = channels[0].get("alternatives") or []
    if not alternatives:
        return []

    best = alternatives[0]
    words = best.get("words") or []
    start = float(words[0].get("start", 0.0)) if words else 0.0
    end = float(words[-1].get("end", 0.0)) if words else 0.0

    text = (best.get("transcript") or "").strip()
    if not text:
        return []

    return [Segment(
        index=0,
        start_ms=int(round(start * 1000)),
        end_ms=int(round(end * 1000)),
        text=text,
        confidence=best.get("confidence"),
    )]


def transcribe(audio_path: Path, config) -> Transcript:
    import urllib.error  # lazy: urllib.request costs ~20 ms of import for mlx-only users
    import urllib.request

    key = api_key()
    if key is None:
        raise DeepgramUnavailable(f"{KEY_VARIABLE} is not set: deepgram is unavailable")

    request = urllib.request.Request(
        build_url(config),
        data=audio_path.read_bytes(),
        method="POST",
        headers={"Authorization": f"Token {key}", "Content-Type": content_type_for(audio_path)},
    )

    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=config.deepgram_timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            detail = err.read().decode("utf-8", errors="replace")[:500]
        except Exception:  # noqa: BLE001 - the detail is a bonus, never a blocker
            pass
        raise DeepgramError(f"Deepgram answered {err.code}: {detail}") from err
    except urllib.error.URLError as err:
        raise DeepgramError(f"Deepgram unreachable: {err.reason}") from err
    elapsed = time.monotonic() - started

    segments = _segments_from_response(payload)

    # Deepgram returns neither no_speech_prob nor compression_ratio: those tests switch
    # themselves off (None inputs); text signatures and deduplication remain.
    if config.filter_enabled:
        postprocess.apply_filter(segments, config)

    duration = (payload.get("metadata") or {}).get("duration")
    if duration is None:
        duration = max((s.end_ms for s in segments), default=0) / 1000.0

    cost = (float(duration) / 3600.0) * config.deepgram_eur_per_hour

    # Kept verbatim (French) from the watcher: these strings land in its artefacts.
    warnings = []
    if not config.deepgram_mip_opt_out:
        warnings.append(
            "mip_opt_out desactive : l'audio peut servir a entrainer les modeles Deepgram."
        )
    if "eu." not in config.deepgram_base_url:
        warnings.append(f"endpoint non-UE utilise ({config.deepgram_base_url}).")

    channels = (payload.get("results") or {}).get("channels") or []
    detected_language = channels[0].get("detected_language") if channels else None

    return Transcript(
        provider="deepgram",
        model=config.deepgram_model,
        language=detected_language or config.language,
        text=postprocess.assemble_text(segments),
        segments=segments,
        duration_seconds=round(float(duration), 2) if duration else None,
        confidence=postprocess.overall_confidence(segments),
        cost_eur=round(cost, 6),
        processing_seconds=round(elapsed, 2),
        warnings=warnings,
    )
