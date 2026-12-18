"""Cleaning of raw decoder output: the hallucination filter.

Provenance: copied from
`transcription/postprocess.py` of an earlier private
audio-note watcher ("the watcher"), translated to English. The `drop_reason`
strings and the signature lists are kept verbatim: they are data in the watcher's
artefacts, not messages.

Whisper hallucinates on silence (it was trained on subtitles where silence was paired
with arbitrary text). Rule: MARK, never delete. Pure logic, no I/O.
"""

import math
import re
import unicodedata

from .schema import Segment

# Whisper's own decoder thresholds, used here to judge after the fact.
DEFAULT_NO_SPEECH_THRESHOLD = 0.6
DEFAULT_LOGPROB_THRESHOLD = -1.0
DEFAULT_COMPRESSION_THRESHOLD = 2.4
DEFAULT_MIN_LOGPROB = -1.5

# Subtitling artefacts never said in a voice note: dropped unconditionally.
STRONG_SIGNATURES = [
    "amara org",
    "soustitreur com",
    "sous titrage societe radio canada",
    "sous titrage st 501",
    "sous titres realises par la communaute",
    "sous titres realises par",
    "merci d avoir regarde cette video",
    "merci d avoir regarde la video",
    "abonnez vous a la chaine",
    "n oubliez pas de vous abonner",
    "like et abonne toi",
    "sous titres par",
]

# Generic phrases that CAN be legitimate ("Merci."): dropped only on likely silence.
WEAK_SIGNATURES = [
    "merci",
    "merci a tous",
    "merci beaucoup",
    "a bientot",
    "sous titres",
    "c est parti",
    "au revoir",
]


def strip_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize(value: str) -> str:
    """Lower case, no accents, no punctuation, single spaces."""
    lowered = strip_accents(value or "").lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return cleaned.strip()


def confidence_from_logprob(avg_logprob: float | None) -> float | None:
    """exp(avg_logprob), clamped to 0-1; None for missing, NaN or infinite input."""
    if avg_logprob is None or not math.isfinite(avg_logprob):
        return None
    try:
        return round(min(1.0, max(0.0, math.exp(avg_logprob))), 4)
    except (OverflowError, ValueError):
        return None


def levenshtein(left: str, right: str) -> int:
    """Edit distance, two rows of memory (the watcher's spoken triggers use it)."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 1
            current.append(min(
                previous[j] + 1,         # deletion
                current[j - 1] + 1,      # insertion
                previous[j - 1] + cost,  # substitution
            ))
        previous = current
    return previous[-1]


def contains_phrase(normalized: str, phrase: str) -> bool:
    """Whole-word match: "amara org" must not match "Amara organise la visite"."""
    return f" {phrase} " in f" {normalized} "


def is_strong_hallucination(text: str) -> bool:
    normalized = normalize(text)
    if not normalized:
        return False
    return any(contains_phrase(normalized, signature) for signature in STRONG_SIGNATURES)


def is_weak_hallucination(text: str) -> bool:
    normalized = normalize(text)
    if not normalized:
        return False
    return normalized in WEAK_SIGNATURES


def looks_repetitive(text: str) -> bool:
    """Whisper's loop: the same word or words repeated to the end of the 30 s window.

    compression_ratio catches most loops, but not short ones.
    """
    words = normalize(text).split()
    if len(words) < 6:
        return False
    distinct = len(set(words))
    return distinct <= max(2, len(words) // 6)


def evaluate_segment(
    text: str,
    no_speech_prob: float | None,
    avg_logprob: float | None,
    compression_ratio: float | None,
    *,
    no_speech_threshold: float = DEFAULT_NO_SPEECH_THRESHOLD,
    logprob_threshold: float = DEFAULT_LOGPROB_THRESHOLD,
    compression_threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
) -> str | None:
    """Drop reason, or None if the segment is kept. Tests run by decreasing certainty."""
    if not (text or "").strip():
        return "vide"

    if is_strong_hallucination(text):
        return "signature d'hallucination"

    silent = no_speech_prob is not None and no_speech_prob > no_speech_threshold

    if silent and avg_logprob is not None and avg_logprob < logprob_threshold:
        return "silence probable"

    if silent and is_weak_hallucination(text):
        return "formule generique sur silence"

    if compression_ratio is not None and compression_ratio > compression_threshold:
        return "texte repetitif"

    if looks_repetitive(text):
        return "boucle de repetition"

    if avg_logprob is not None and avg_logprob < min_logprob:
        return "confiance trop faible"

    return None


def apply_filter(segments: list[Segment], config) -> None:
    """Mark hallucinated and duplicated segments in place (shared by both providers)."""
    for segment in segments:
        reason = evaluate_segment(
            segment.text,
            segment.no_speech_prob,
            segment.avg_logprob,
            segment.compression_ratio,
            no_speech_threshold=config.no_speech_threshold,
            logprob_threshold=config.logprob_threshold,
            compression_threshold=config.compression_threshold,
            min_logprob=config.min_logprob,
        )
        if reason:
            segment.dropped = True
            segment.drop_reason = reason
    drop_consecutive_duplicates(segments)


def drop_consecutive_duplicates(segments: list[Segment]) -> None:
    """Mark consecutive repeats of the same text (Whisper re-emitting a sentence)."""
    previous = None
    for segment in segments:
        if segment.dropped:
            continue
        current = normalize(segment.text)
        if not current:
            continue
        if previous is not None and current == previous:
            segment.dropped = True
            segment.drop_reason = "doublon consecutif"
            continue
        previous = current


def assemble_text(segments: list[Segment]) -> str:
    """Rebuild the text from kept segments only."""
    parts = [s.text.strip() for s in segments if not s.dropped and s.text.strip()]
    return " ".join(parts).strip()


def overall_confidence(segments: list[Segment]) -> float | None:
    """Mean confidence of kept segments, weighted by duration."""
    total_weight = 0.0
    total = 0.0
    for segment in segments:
        if segment.dropped or segment.confidence is None:
            continue
        weight = max(segment.duration_ms, 1)
        total += segment.confidence * weight
        total_weight += weight
    if total_weight == 0:
        return None
    return round(total / total_weight, 4)
