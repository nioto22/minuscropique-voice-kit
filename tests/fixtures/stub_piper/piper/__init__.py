"""Stub of the `piper` package for the worker tests: same API surface, no model, no GPL code.

Put on PYTHONPATH so the REAL `piper_worker/__main__.py` runs against it. Produces a
440 Hz-ish square wave: `len(text) * 20 ms` of audio per sentence at 22 050 Hz. Texts
drive failures:

- "CRASH": the process dies abruptly;
- "FAIL": synthesis raises (the worker must survive and answer type 2);
- "STALL": one sentence, then 5 s stuck before the next (a cancellation cannot land,
  like a running ONNX computation);
- "SLOW": 50 ms between sentences of 10 characters each (cancellable);
- model path containing "broken": PiperVoice.load raises.

Environment: STUB_PIPER_CHATTY=1 writes 200 kB to stderr while loading;
STUB_PIPER_LOAD_DELAY=<s> delays loading. Loading always prints to stdout, which the
worker must keep out of its protocol stream.
"""

import os
import sys
import time
from dataclasses import dataclass

RATE = 22050


@dataclass
class SynthesisConfig:
    length_scale: float | None = None


class _Samples:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def astype(self, *_args, **_kwargs):
        return self

    def tobytes(self) -> bytes:
        return self._data


@dataclass
class _Chunk:
    audio_int16_array: _Samples


@dataclass
class _Config:
    sample_rate: int = RATE


def _square(samples: int) -> bytes:
    period = RATE // 440
    high, low = (8000).to_bytes(2, "little", signed=True), (-8000).to_bytes(2, "little", signed=True)
    return b"".join(high if (n % period) < period // 2 else low for n in range(samples))


class PiperVoice:
    config = _Config()

    @staticmethod
    def load(model, config_path=None):
        print("stub piper: noise on stdout that must not reach the protocol")
        if os.environ.get("STUB_PIPER_CHATTY"):
            sys.stderr.write(("chatty stub log " + "x" * 1000 + "\n") * 200)
            sys.stderr.flush()
        time.sleep(float(os.environ.get("STUB_PIPER_LOAD_DELAY", "0")))
        if "broken" in str(model):
            raise FileNotFoundError(f"no voice at {model}")
        return PiperVoice()

    def synthesize(self, text, syn_config=None):
        if text == "CRASH":
            os._exit(3)
        if text == "FAIL":
            raise RuntimeError("simulated synthesis failure")
        if text == "STALL":
            yield _Chunk(_Samples(_square(RATE // 10)))
            time.sleep(5)
        slow = text.startswith("SLOW")
        for sentence in [text[i:i + 10] for i in range(0, len(text), 10)] if slow else [text]:
            if slow:
                time.sleep(0.05)
            yield _Chunk(_Samples(_square(RATE * len(sentence) * 20 // 1000)))
