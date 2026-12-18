"""The stable type every transcription provider returns.

Provenance: copied from
`transcription/schema.py` of an earlier private
audio-note watcher ("the watcher"), translated to English. Field names and
SCHEMA_VERSION are unchanged: the watcher's artefacts must stay readable.

Three rules from the watcher's study:

- per-segment timestamps are ALWAYS kept, so an odd interpretation can be traced back
  to the second of audio;
- a segment dropped by the hallucination filter is MARKED (`dropped`, `drop_reason`),
  never deleted, so the filter stays auditable;
- `text` is assembled from kept segments only.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

SCHEMA_VERSION = 1


def _json_safe(value):
    """Replace non-finite floats with None, recursively.

    Whisper sometimes returns avg_logprob = NaN; `json.dumps` then writes a bare `NaN`,
    which is not valid JSON and which non-Python readers (Node) refuse.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class Segment:
    index: int
    start_ms: int
    end_ms: int
    text: str
    # Approximate probability (0-1): from avg_logprob for Whisper, given by Deepgram.
    # Comparable within one provider, not across providers.
    confidence: float | None = None
    speaker: str | None = None
    dropped: bool = False
    drop_reason: str | None = None
    # Raw decoder signals, kept so a filtering decision can be re-judged later.
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    compression_ratio: float | None = None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass
class Transcript:
    provider: str
    model: str | None
    language: str | None
    text: str
    segments: list[Segment] = field(default_factory=list)
    duration_seconds: float | None = None
    confidence: float | None = None
    # Estimated cost: 0.0 locally, an estimate (not an invoice) for the cloud.
    cost_eur: float = 0.0
    processing_seconds: float | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    # Metadata of the original message, so an artefact is self-contained.
    source: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    @property
    def kept_segments(self) -> list[Segment]:
        return [s for s in self.segments if not s.dropped]

    @property
    def dropped_count(self) -> int:
        return sum(1 for s in self.segments if s.dropped)

    def to_dict(self) -> dict:
        data = _json_safe(asdict(self))
        data["dropped_segments"] = self.dropped_count
        return data

    def to_json(self) -> str:
        # allow_nan=False: to_dict() already removed non-finite floats; failing loudly
        # beats writing JSON a non-Python reader cannot parse.
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
