"""Consumer vocabulary passed to the decoder.

Provenance: copied from
`transcription/keyterms.py` of an earlier private
audio-note watcher ("the watcher"), translated to English. The watcher's
domain term list and its prompt prefix stay in the watcher:
each consumer passes its own `Config.keyterms`.

Deepgram has real keyterm prompting (one parameter per term). Whisper only has an
`initial_prompt`, which primes the decoder but does not constrain it: every word put
there is a word Whisper may write without hearing it. Hence no keyterms by default.
"""

# Whisper's initial_prompt is capped at 224 tokens (~900 French characters);
# exceeding it truncates silently, so keep a margin.
WHISPER_PROMPT_MAX_CHARS = 700
PROMPT_PREFIX = "Vocabulaire : "


def merge_terms(*lists) -> list[str]:
    """Merge term lists without duplicates (case-insensitive), keeping order."""
    seen = set()
    out = []
    for term in (term for terms in lists for term in terms):
        cleaned = term.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def whisper_initial_prompt(
    terms, prefix: str = PROMPT_PREFIX, max_chars: int = WHISPER_PROMPT_MAX_CHARS
) -> str | None:
    """A sentence-like priming prompt, cut on a whole term, never mid-term."""
    if not terms:
        return None

    suffix = "."
    budget = max_chars - len(prefix) - len(suffix)
    if budget <= 0:
        return None

    kept = []
    used = 0
    for term in terms:
        addition = len(term) + (2 if kept else 0)  # ", "
        if used + addition > budget:
            break
        kept.append(term)
        used += addition

    if not kept:
        return None
    return prefix + ", ".join(kept) + suffix
