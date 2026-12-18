"""Text to speech with Piper, through the isolated GPL worker.

    from minuscropique_ai_kit.voice import tts
    with tts.Piper(voice="fr_FR-siwis-medium") as piper:
        piper.to_wav("Bonjour !", "sortie.wav")
        for chunk in piper.stream("Bonjour !"):   # s16le mono PCM at piper.sample_rate
            ...

This module never imports `piper` (GPL-3.0-or-later). It starts
`piper_worker/__main__.py` BY FILE PATH with the interpreter of a dedicated environment
that holds piper-tts, and only speaks the worker's pipe protocol (documented in that
file). So piper-tts is never a dependency of a consumer, whatever its version.

Provenance: protocol constants and the client rules (drain stderr continuously, cancel
an abandoned request then kill the worker if the end does not come within 0.2 s, ready
timeout reporting the stderr tail, reject oversized frames) come from
`fva/audio/tts_piper.py` of family-voice-agent
("Bob", a home voice assistant). Bob's client is asyncio, resamples to 24 kHz and
relaunches in the background; this one is synchronous, keeps the voice's own rate and
restarts a dead worker lazily on the next request.
"""

from __future__ import annotations

import json
import os
import queue
import struct
import subprocess
import threading
import time
import uuid
import wave
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path

# Protocol constants, duplicated in piper_worker/__main__.py (matching test).
HEADER_FORMAT = "<IBI"
TYPE_PCM = 0
TYPE_END = 1
TYPE_ERROR = 2
TYPE_PONG = 3
TYPE_READY = 4
ID_NO_REQUEST = 0
ID_MAX = 0xFFFFFFFF
HEADER = struct.Struct(HEADER_FORMAT)

#: Internal pseudo-type (never on the pipe): the worker's stdout ended.
_TYPE_DEAD = -1
_REQUEST_TYPES = (TYPE_PCM, TYPE_END, TYPE_ERROR)
#: Larger payloads mean a corrupted stream.
MAX_PAYLOAD = 16 * 1024 * 1024

#: Default home of the dedicated Piper environment and voices ({venv,voices}).
PIPER_HOME = Path.home() / ".local" / "share" / "piper"
PYTHON_VARIABLE = "MKIT_PIPER_PYTHON"
VOICES_VARIABLES = ("MKIT_PIPER_VOICES", "PIPER_VOICES")
WORKER = Path(__file__).resolve().parent / "piper_worker" / "__main__.py"

DEFAULT_VOICE = "fr_FR-siwis-medium"
#: Phoneme duration scale (> 1 is slower); Bob's value.
DEFAULT_LENGTH_SCALE = 1.1
READY_TIMEOUT_S = 30.0
#: Longest wait for the next message of a request before the worker is judged stuck.
MESSAGE_TIMEOUT_S = 30.0
CANCEL_TIMEOUT_S = 0.2
STOP_TIMEOUT_S = 1.0
LOG_LINES_KEPT = 20


class PiperError(RuntimeError):
    """The worker cannot serve: missing setup, not ready, dead, stuck, or synthesis refused."""


def piper_python(python: str | os.PathLike | None = None) -> str:
    """Interpreter of the dedicated Piper environment (never this one)."""
    candidate = python or os.environ.get(PYTHON_VARIABLE)
    if candidate:
        return str(candidate)
    shared = PIPER_HOME / "venv" / "bin" / "python"
    if shared.exists():
        return str(shared)
    raise PiperError(
        f"no Piper interpreter: set {PYTHON_VARIABLE} to the python of a dedicated venv with "
        f"piper-tts, or create {shared.parent.parent} (python3 -m venv {shared.parent.parent} "
        f"&& {shared.parent}/pip install piper-tts==1.8.0)"
    )


def voice_files(voice: str, voices_dir: str | os.PathLike | None = None) -> tuple[Path, Path]:
    """(model .onnx, config .onnx.json) of a voice name or of a path to its .onnx."""
    if voice.endswith(".onnx"):
        model = Path(voice).expanduser()
    else:
        directory = voices_dir or next(
            (os.environ[name] for name in VOICES_VARIABLES if os.environ.get(name)),
            PIPER_HOME / "voices",
        )
        model = Path(directory).expanduser() / f"{voice}.onnx"
    config = model.with_name(model.name + ".json")
    if not model.is_file() or not config.is_file():
        raise PiperError(
            f"Piper voice not found: {model} (and its .onnx.json). Download it once: "
            f"<piper python> -m piper.download_voices --download-dir {model.parent} {model.stem}"
        )
    return model, config


class _Worker:
    """One worker process, its two pipe-reading threads and its message queue."""

    def __init__(self, command: Sequence[str]) -> None:
        try:
            self.process = subprocess.Popen(
                list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError as err:
            raise PiperError(f"cannot start the Piper worker: {err}") from err
        self.messages: queue.Queue[tuple[int, int, bytes]] = queue.Queue()
        self.log: deque[str] = deque(maxlen=LOG_LINES_KEPT)
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._drain_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        stream = self.process.stdout
        try:
            while len(header := stream.read(HEADER.size)) == HEADER.size:
                ident, kind, length = HEADER.unpack(header)
                if length > MAX_PAYLOAD:
                    self.log.append(f"protocol violated: {length}-byte message")
                    self.kill()
                    break
                self.messages.put((ident, kind, stream.read(length) if length else b""))
        finally:
            self.messages.put((ID_NO_REQUEST, _TYPE_DEAD, b""))

    def _drain_stderr(self) -> None:
        # A full stderr pipe would block the worker: read it all, keep the tail.
        for raw in self.process.stderr:
            if line := raw.decode("utf-8", "replace").rstrip():
                self.log.append(line)

    def tail(self) -> str:
        return " | ".join(self.log) or "empty stderr"

    def alive(self) -> bool:
        return self.process.poll() is None

    def send(self, message: dict) -> bool:
        try:
            self.process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
            self.process.stdin.flush()
        except (ValueError, OSError):
            return False
        return True

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()

    def stop(self) -> None:
        try:
            self.process.stdin.close()
            self.process.wait(timeout=STOP_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()


class Piper:
    """A persistent Piper worker for one voice. Not thread-safe: one stream at a time.

    `command` replaces the worker command (tests run a fake worker); otherwise the
    voice is resolved and the worker runs with `piper_python(python)`.
    """

    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        *,
        python: str | os.PathLike | None = None,
        voices_dir: str | os.PathLike | None = None,
        length_scale: float = DEFAULT_LENGTH_SCALE,
        command: Sequence[str] | None = None,
        ready_timeout: float = READY_TIMEOUT_S,
        message_timeout: float = MESSAGE_TIMEOUT_S,
        cancel_timeout: float = CANCEL_TIMEOUT_S,
    ) -> None:
        self._command = list(command) if command is not None else None
        self._voice, self._python, self._voices_dir = voice, python, voices_dir
        self.length_scale = length_scale
        self._ready_timeout = ready_timeout
        self._message_timeout = message_timeout
        self._cancel_timeout = cancel_timeout
        self._worker: _Worker | None = None
        self._last_id = 0
        self._streaming = False
        self.sample_rate: int | None = None

    # ------------------------------------------------------------- lifecycle --

    def __enter__(self) -> Piper:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def pid(self) -> int | None:
        worker = self._worker
        return worker.process.pid if worker is not None and worker.alive() else None

    def start(self) -> None:
        """Start the worker and wait for "ready"; no-op if it is running."""
        if self._worker is not None and self._worker.alive():
            return
        if self._command is None:
            model, config = voice_files(self._voice, self._voices_dir)
            self._command = [
                piper_python(self._python), str(WORKER), "--modele", str(model), "--config", str(config)
            ]
        worker = _Worker(self._command)
        try:  # any failure before the handshake completes must not leak the process
            try:
                _, kind, payload = worker.messages.get(timeout=self._ready_timeout)
            except queue.Empty:
                raise PiperError(
                    f"Piper worker not ready within {self._ready_timeout:g} s ({worker.tail()})"
                ) from None
            if kind != TYPE_READY:
                detail = payload.decode("utf-8", "replace") if kind == TYPE_ERROR else worker.tail()
                raise PiperError(f"Piper worker stopped before being ready: {detail}")
            try:
                rate = json.loads(payload).get("frequence")
            except (ValueError, AttributeError):
                rate = None
            if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
                raise PiperError(f"'ready' without a valid rate: {payload!r}")
        except BaseException:
            worker.kill()
            raise
        self._worker, self.sample_rate = worker, rate

    def close(self) -> None:
        """Close stdin, let the worker exit, kill it if it lingers."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.stop()

    # -------------------------------------------------------------- synthesis --

    def stream(self, text: str, length_scale: float | None = None) -> Iterator[bytes]:
        """s16le mono PCM at `sample_rate`, chunk by chunk, as it is synthesized.

        Abandoning the iterator sends "annuler"; without the end within
        `cancel_timeout`, the worker is killed (and restarted by the next request).
        """
        if self._streaming:
            raise PiperError("one stream at a time: finish or close the previous one")
        self.start()
        worker = self._worker
        self._last_id = self._last_id % ID_MAX + 1
        ident = self._last_id
        scale = self.length_scale if length_scale is None else length_scale
        request = {"id": ident, "texte": text, "length_scale": scale}
        if not worker.send(request):
            self._discard(worker)
            raise PiperError(f"Piper worker unreachable ({worker.tail()})")
        self._streaming = True
        done = False
        try:
            while True:
                kind, payload = self._next(worker, ident, self._message_timeout)
                if kind == TYPE_PCM:
                    yield payload
                    continue
                done = True
                if kind == TYPE_END:
                    return
                raise PiperError(f"synthesis refused by the Piper worker: {payload.decode('utf-8', 'replace')}")
        finally:
            self._streaming = False
            if not done:
                self._cancel(worker, ident)

    def to_wav(self, text: str, path: str | os.PathLike, length_scale: float | None = None) -> Path:
        """Synthesize `text` into a WAV file; never leaves a half-written file behind."""
        target = Path(path)
        # Unique per call; plain open() (not mkstemp) so umask permissions apply.
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
        self.start()
        try:
            with wave.open(str(temporary), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(self.sample_rate)
                for chunk in self.stream(text, length_scale):
                    out.writeframes(chunk)
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return target

    # --------------------------------------------------------------- internal --

    def _next(self, worker: _Worker, ident: int, timeout: float) -> tuple[int, bytes]:
        """Next message of request `ident`; others (leftovers of cancelled requests) are dropped."""
        while True:
            try:
                got, kind, payload = worker.messages.get(timeout=timeout)
            except queue.Empty:
                self._discard(worker)
                raise PiperError(f"Piper worker silent for {timeout:g} s: killed") from None
            if kind == _TYPE_DEAD:
                self._discard(worker)
                raise PiperError(f"Piper worker died during synthesis ({worker.tail()})")
            if got == ident and kind in _REQUEST_TYPES:
                return kind, payload
            if kind not in _REQUEST_TYPES and kind != TYPE_PONG:
                self._discard(worker)
                raise PiperError(f"Piper protocol violated: unknown message type {kind}")

    def _cancel(self, worker: _Worker, ident: int) -> None:
        if self._worker is not worker:
            return  # already discarded
        if worker.send({"annuler": ident}):
            deadline = time.monotonic() + self._cancel_timeout
            try:
                while (left := deadline - time.monotonic()) > 0:
                    if self._next(worker, ident, left)[0] != TYPE_PCM:
                        return  # cancellation honoured
            except PiperError:
                return  # _next already discarded the worker
            # Still streaming past the deadline: cancellation ignored.
        self._discard(worker)

    def _discard(self, worker: _Worker) -> None:
        worker.kill()
        if self._worker is worker:
            self._worker = None
