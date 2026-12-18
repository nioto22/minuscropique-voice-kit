"""Transcription settings, built by the consumer (no .env reading here).

Provenance: field set and defaults from
`transcription/config.py` of an earlier private
audio-note watcher ("the watcher"). Changes: `providers` (an explicit fallback
order, mlx only by default) replaces `provider="auto"`; `model` replaces `whisper_model`;
keyterms default to none; the Deepgram key is NOT a field, it is read from the
DEEPGRAM_API_KEY environment variable by the provider, so it never sits in a repr.
"""

from dataclasses import dataclass

from . import keyterms as keyterms_module
from . import postprocess

PROVIDERS = ("mlx", "deepgram")
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


@dataclass
class Config:
    # Fallback order. Offline by default: Deepgram runs only if listed here.
    providers: tuple[str, ...] = ("mlx",)
    # None lets the model detect the language.
    language: str | None = "fr"

    # --- Local (mlx-whisper) ---
    model: str = DEFAULT_MODEL
    # False: the model must already be in the Hugging Face cache, no network access.
    allow_download: bool = False
    # Explicit Whisper priming; otherwise derived from keyterms (None when there are none).
    initial_prompt: str | None = None

    # --- Cloud (Deepgram batch) ---
    deepgram_model: str = "nova-3"
    # EU endpoint by default: a GDPR condition, not a preference.
    deepgram_base_url: str = "https://api.eu.deepgram.com"
    # Without it, the audio may be used to train Deepgram's models.
    deepgram_mip_opt_out: bool = True
    deepgram_diarize: bool = False
    deepgram_timeout_seconds: float = 300.0
    # Estimate, not an invoice.
    deepgram_eur_per_hour: float = 0.26

    # --- Consumer vocabulary ---
    keyterms: tuple[str, ...] = ()

    # --- Hallucination filter (post-decoding only; the decoder settings are fixed) ---
    filter_enabled: bool = True
    no_speech_threshold: float = postprocess.DEFAULT_NO_SPEECH_THRESHOLD
    logprob_threshold: float = postprocess.DEFAULT_LOGPROB_THRESHOLD
    compression_threshold: float = postprocess.DEFAULT_COMPRESSION_THRESHOLD
    min_logprob: float = postprocess.DEFAULT_MIN_LOGPROB

    def __post_init__(self):
        if isinstance(self.providers, str) or isinstance(self.keyterms, str):
            raise TypeError("providers and keyterms are sequences of strings, not a string")
        self.providers = tuple(self.providers)
        unknown = [name for name in self.providers if name not in PROVIDERS]
        if unknown or not self.providers:
            raise ValueError(
                f"invalid providers {self.providers!r}: choose from {', '.join(PROVIDERS)}"
            )
        self.keyterms = tuple(keyterms_module.merge_terms(self.keyterms))
        self.deepgram_base_url = self.deepgram_base_url.rstrip("/")

    def whisper_prompt(self) -> str | None:
        """Whisper priming: the explicit prompt, else one built from keyterms."""
        if self.initial_prompt:
            return self.initial_prompt
        return keyterms_module.whisper_initial_prompt(self.keyterms)
