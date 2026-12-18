# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent Piper worker: text -> PCM, one voice loaded once.

Provenance: copied from
`fva/audio/piper_worker/__main__.py` of family-voice-agent
("Bob", a home voice assistant), translated to English. The wire protocol is
UNCHANGED (flags `--modele`/`--config`, JSON keys `id`/`texte`/`length_scale`/`annuler`/
`ping`, ready payload `{"frequence": ...}`, frame format), so Bob can later run this
same worker.

Isolation notice
================

This file is the only one in the kit that imports `piper` (GPL-3.0-or-later); it is
distributed under that licence (see `COPYING`). It imports nothing from the kit and
only the standard library besides Piper: it is run BY PATH with the interpreter of a
dedicated environment that has piper-tts and does not have the kit. The protocol
constants are duplicated below; a test checks they match the client's.

Protocol
========

stdin: one UTF-8 JSON line per message.

- ``{"id": 7, "texte": "Bonjour.", "length_scale": 1.1}``: synthesize. `id` is an
  integer from 1 to 2**32-1 chosen by the client; `length_scale` is optional (voice
  default). Requests are served in arrival order, one at a time.
- ``{"annuler": 7}``: abandon request 7. If still queued, it is acknowledged at once
  by the reader thread (type 1) and never synthesized; if running, it stops at the next
  checkpoint, between two PCM chunks. A running ONNX computation cannot be interrupted:
  that is why the client kills the process when the end does not come in time.
  Unknown or finished id: ignored.
- ``{"ping": true}`` or ``{"ping": true, "id": 8}``: answer "pong" (type 3) with the
  given id or 0. Answered by the reader thread, so even during a synthesis.

stdout: binary messages, each a 9-byte little-endian header (`HEADER_FORMAT` =
``<IBI``: id uint32, type uint8, length uint32) followed by `length` payload bytes.

====  ==========  ======================================================
type  name        payload
====  ==========  ======================================================
0     PCM         s16le mono PCM at the voice's rate (announced by "ready"),
                  in chunks of at most `CHUNK_MS` milliseconds
1     end         empty; TERMINAL for this id (done, cancelled, or no phoneme)
2     error       UTF-8 message; TERMINAL for this id. id 0: error outside a
                  request (unreadable line, voice impossible to load)
3     pong        empty; id of the ping, or 0
4     ready       UTF-8 JSON ``{"frequence": 22050}``, sent ONCE after the voice
                  is loaded; id 0
====  ==========  ======================================================

Every request receives exactly one terminal message (1 or 2).

stderr: logs only, never the text to say. The client must drain it continuously: a
full pipe would block the worker.

Three run-time precautions
==========================

1. stdout is reserved for the protocol: fd 1 is duplicated for the protocol, then
   redirected to stderr BEFORE importing Piper, so a print or a C library write
   (eSpeak NG) cannot corrupt the binary stream.
2. stdin is read in a separate thread, so "annuler" and "ping" are seen while the main
   thread synthesizes.
3. End of stdin = end of the worker: if the client dies, the pipe closes and the worker
   stops, never an orphan. SIGINT is ignored, so a Ctrl+C in the client's terminal does
   not kill the worker mid-write: closing stdin is what stops it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import signal
import struct
import sys
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, BinaryIO

# --------------------------------------------------------------------------- #
# Protocol constants: duplicated in minuscropique_ai_kit.voice.tts (matching test)
# --------------------------------------------------------------------------- #

HEADER_FORMAT = "<IBI"
TYPE_PCM = 0
TYPE_END = 1
TYPE_ERROR = 2
TYPE_PONG = 3
TYPE_READY = 4
ID_NO_REQUEST = 0
ID_MAX = 0xFFFFFFFF

#: Longest PCM message: also the cancellation granularity once a sentence is computed.
CHUNK_MS = 100

HEADER = struct.Struct(HEADER_FORMAT)

log = logging.getLogger("minuscropique_ai_kit.voice.piper_worker")


# --------------------------------------------------------------------------- #
# Protocol output
# --------------------------------------------------------------------------- #


def open_protocol_output() -> BinaryIO:
    """Reserve the real stdout for the protocol and send everything else to stderr.

    Call BEFORE importing Piper.
    """
    sys.stdout.flush()
    descriptor = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(descriptor, "wb")


class Output:
    """Writes protocol messages; shared by both threads, hence locked."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, ident: int, kind: int, payload: bytes = b"") -> None:
        message = HEADER.pack(ident, kind, len(payload)) + payload
        with self._lock:
            try:
                self._stream.write(message)
                self._stream.flush()
            except (OSError, ValueError):  # broken pipe or closed stream
                # The client is gone: nobody left to talk to.
                os._exit(0)


# --------------------------------------------------------------------------- #
# State shared by the reader thread and the synthesis thread
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Request:
    ident: int
    text: str
    length_scale: float | None


class State:
    """Queue of requests and cancellations, under a single lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.queue: queue.Queue[Request | None] = queue.Queue()
        self._waiting: set[int] = set()
        self._acknowledged: set[int] = set()
        self._current: int | None = None
        self._cancel_current = False
        self._closing = False

    def receive(self, request: Request) -> None:
        with self._lock:
            self._waiting.add(request.ident)
        self.queue.put(request)

    def cancel(self, ident: int) -> bool:
        """True if the request was queued: the caller must acknowledge it itself."""
        with self._lock:
            if ident == self._current:
                self._cancel_current = True
                return False
            if ident in self._waiting:
                self._waiting.discard(ident)
                self._acknowledged.add(ident)
                return True
            return False

    def begin(self, ident: int) -> bool:
        """False if the request was already acknowledged (cancelled while queued) or closing."""
        with self._lock:
            if ident in self._acknowledged:
                self._acknowledged.discard(ident)
                return False
            self._waiting.discard(ident)
            if self._closing:
                return False
            self._current = ident
            self._cancel_current = False
            return True

    def must_stop(self, ident: int) -> bool:
        with self._lock:
            return self._closing or (self._current == ident and self._cancel_current)

    def finish(self) -> None:
        with self._lock:
            self._current = None
            self._cancel_current = False

    def close(self) -> None:
        with self._lock:
            self._closing = True
        self.queue.put(None)


# --------------------------------------------------------------------------- #
# stdin reader thread
# --------------------------------------------------------------------------- #


def identifier(value: Any) -> int | None:
    """A valid id (1 to 2**32-1) or None. `True` is not an integer here."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 1 <= value <= ID_MAX else None


def read_input(stream: Iterable[bytes], state: State, output: Output) -> None:
    """Read stdin line by line until it closes, then ask for shutdown."""
    try:
        for raw in stream:
            line = raw.strip()
            if line:
                handle_line(line, state, output)
    finally:
        state.close()


def handle_line(line: bytes, state: State, output: Output) -> None:
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        output.send(ID_NO_REQUEST, TYPE_ERROR, b"unreadable line (JSON expected)")
        return
    if not isinstance(message, dict):
        output.send(ID_NO_REQUEST, TYPE_ERROR, b"JSON object expected")
        return

    if message.get("ping") is True:
        output.send(identifier(message.get("id")) or ID_NO_REQUEST, TYPE_PONG)
        return

    if "annuler" in message:
        ident = identifier(message["annuler"])
        if ident is not None and state.cancel(ident):
            output.send(ident, TYPE_END)
        return

    ident = identifier(message.get("id"))
    text = message.get("texte")
    scale = message.get("length_scale")
    if ident is None or not isinstance(text, str):
        output.send(
            ident or ID_NO_REQUEST,
            TYPE_ERROR,
            b"invalid request: `id` (1 to 2**32-1) and `texte` (string) expected",
        )
        return
    if scale is not None and (
        isinstance(scale, bool)
        or not isinstance(scale, int | float)
        or not math.isfinite(scale)
        or scale <= 0
    ):
        output.send(ident, TYPE_ERROR, b"invalid length_scale: real > 0 expected")
        return
    state.receive(Request(ident, text, None if scale is None else float(scale)))


# --------------------------------------------------------------------------- #
# Main thread: voice loading and synthesis
# --------------------------------------------------------------------------- #


def load_voice(model: str, config: str | None) -> tuple[Any, Any, int]:
    """Import Piper (the kit's only import of it) and load the voice: (voice, SynthesisConfig, Hz)."""
    from piper import PiperVoice, SynthesisConfig

    voice = PiperVoice.load(model, config_path=config)
    return voice, SynthesisConfig, int(voice.config.sample_rate)


def synthesize(
    voice: Any, config_factory: Any, rate: int, request: Request, state: State, output: Output
) -> None:
    """Synthesize one request, chunk by chunk, checking for cancellation in between."""
    chunk_bytes = max(1, rate * CHUNK_MS // 1000) * 2
    config = config_factory(length_scale=request.length_scale)
    try:
        # `synthesize` yields one chunk per sentence (API verified by Bob on piper-tts 1.8.0).
        for chunk in voice.synthesize(request.text, syn_config=config):
            pcm = chunk.audio_int16_array.astype("<i2", copy=False).tobytes()
            for start in range(0, len(pcm), chunk_bytes):
                if state.must_stop(request.ident):
                    output.send(request.ident, TYPE_END)
                    return
                output.send(request.ident, TYPE_PCM, pcm[start : start + chunk_bytes])
    except Exception as error:  # noqa: BLE001 - one failed sentence must not kill the worker
        log.warning("synthesis %d failed: %s", request.ident, type(error).__name__)
        output.send(request.ident, TYPE_ERROR, f"{type(error).__name__}: {error}".encode())
        return
    output.send(request.ident, TYPE_END)


def parse_arguments(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="piper_worker",
        description="Persistent Piper worker (protocol: see the module docstring).",
    )
    parser.add_argument("--modele", required=True, help="path of the voice's .onnx file")
    parser.add_argument(
        "--config", default=None, help="path of the .onnx.json (default: model + .json)"
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    options = parse_arguments(arguments)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    output = Output(open_protocol_output())

    try:
        voice, config_factory, rate = load_voice(options.modele, options.config)
    except Exception as error:  # noqa: BLE001 - clear message to the client, then exit
        log.error("voice cannot be loaded: %s", error)
        output.send(
            ID_NO_REQUEST,
            TYPE_ERROR,
            f"voice cannot be loaded: {type(error).__name__}: {error}".encode(),
        )
        return 2

    state = State()
    reader = threading.Thread(
        target=read_input, args=(sys.stdin.buffer, state, output), name="piper-stdin", daemon=True
    )
    reader.start()
    log.info("voice loaded (%d Hz), worker ready", rate)
    output.send(ID_NO_REQUEST, TYPE_READY, json.dumps({"frequence": rate}).encode())

    while (request := state.queue.get()) is not None:
        if not state.begin(request.ident):
            continue
        try:
            synthesize(voice, config_factory, rate, request, state, output)
        finally:
            state.finish()
    log.info("stdin closed: worker stopping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
