"""Piper client against the REAL worker file, with a stub `piper` package (no model, offline)."""

import os
import sys
import time
import wave
from pathlib import Path

import pytest

from minuscropique_ai_kit.voice import tts

STUB = Path(__file__).parent / "fixtures" / "stub_piper"
RATE = 22050


def bytes_for(text: str) -> int:
    return RATE * len(text) * 20 // 1000 * 2


@pytest.fixture
def voice(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(STUB))
    for name in ("voice.onnx", "voice.onnx.json"):
        (tmp_path / name).write_bytes(b"")
    return tmp_path / "voice.onnx"


@pytest.fixture
def piper(voice):
    made = []

    def make(model=None, **kwargs):
        model = model or voice
        command = [sys.executable, str(tts.WORKER), "--modele", str(model), "--config", f"{model}.json"]
        kwargs.setdefault("ready_timeout", 5.0)
        made.append(tts.Piper(command=command, **kwargs))
        return made[-1]

    yield make
    for instance in made:
        instance.close()


def test_ready_announces_rate_despite_stdout_noise(piper):
    with piper() as p:
        assert p.sample_rate == RATE and p.pid


def test_stream_returns_all_pcm_in_100ms_chunks(piper):
    with piper() as p:
        chunks = list(p.stream("Bonjour tout le monde"))
    assert sum(map(len, chunks)) == bytes_for("Bonjour tout le monde")
    assert max(map(len, chunks)) <= RATE // 10 * 2


def test_to_wav_writes_a_valid_wav_at_the_announced_rate(piper, tmp_path):
    with piper() as p:
        out = p.to_wav("Il était une fois", tmp_path / "story.wav")
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        assert w.getnframes() * 2 == bytes_for("Il était une fois")
    assert [f.name for f in tmp_path.iterdir() if f.suffix == ".part"] == []
    assert out.stat().st_mode & 0o044  # umask permissions, not mkstemp's 0600


def test_bad_ready_payload_is_a_piper_error_and_kills(tmp_path):
    fake = tmp_path / "fake.py"
    pid_file = tmp_path / "pid"
    fake.write_text("import os, struct, sys, time\n"
                    f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
                    "sys.stdout.buffer.write(struct.pack('<IBI', 0, 4, 3) + b'nop'); sys.stdout.flush()\n"
                    "time.sleep(30)\n")
    p = tts.Piper(command=[sys.executable, str(fake)], ready_timeout=5)
    with pytest.raises(tts.PiperError, match="valid rate"):
        p.start()
    with pytest.raises(ProcessLookupError):  # killed and reaped, not left running
        os.kill(int(pid_file.read_text()), 0)


def test_zero_length_scale_reaches_the_worker_and_is_refused(piper):
    with piper() as p, pytest.raises(tts.PiperError, match="length_scale"):
        list(p.stream("x", length_scale=0))


def test_empty_text_gives_an_empty_stream(piper):
    with piper() as p:
        assert list(p.stream("")) == []


def test_synthesis_error_raises_and_worker_survives(piper):
    with piper() as p:
        pid = p.pid
        with pytest.raises(tts.PiperError, match="simulated synthesis failure"):
            list(p.stream("FAIL"))
        assert list(p.stream("encore")) and p.pid == pid


def test_failed_to_wav_leaves_no_file(piper, tmp_path):
    with piper() as p, pytest.raises(tts.PiperError):
        p.to_wav("FAIL", tmp_path / "story.wav")
    assert list(tmp_path.glob("*story.wav*")) == []


def test_abandoned_stream_is_cancelled_without_killing_the_worker(piper):
    with piper() as p:
        pid = p.pid
        stream = p.stream("SLOW" * 10)
        next(stream)
        stream.close()
        assert p.pid == pid
        assert sum(map(len, p.stream("suite"))) == bytes_for("suite")


def test_ignored_cancellation_kills_within_cancel_timeout_then_restarts(piper):
    with piper(cancel_timeout=0.2) as p:
        pid = p.pid
        stream = p.stream("STALL")
        next(stream)
        started = time.monotonic()
        stream.close()
        assert time.monotonic() - started < 2
        assert p.pid is None
        assert list(p.stream("ok")) and p.pid != pid


def test_silent_worker_is_killed_after_message_timeout(piper):
    with piper(message_timeout=0.3) as p:
        with pytest.raises(tts.PiperError, match="silent"):
            list(p.stream("STALL"))
        assert p.pid is None
        assert list(p.stream("ok"))


def test_worker_crash_raises_then_restarts(piper):
    with piper() as p:
        with pytest.raises(tts.PiperError, match="died"):
            list(p.stream("CRASH"))
        assert list(p.stream("relance"))


def test_voice_that_fails_to_load_reports_the_worker_error(piper, voice):
    broken = voice.with_name("broken.onnx")
    broken.write_bytes(b"")
    with pytest.raises(tts.PiperError, match="no voice at"):
        piper(broken).start()


def test_ready_timeout_kills_and_reports(piper, monkeypatch):
    monkeypatch.setenv("STUB_PIPER_LOAD_DELAY", "3")
    with pytest.raises(tts.PiperError, match="not ready within"):
        piper(ready_timeout=0.3).start()


def test_chatty_stderr_is_drained(piper, monkeypatch):
    monkeypatch.setenv("STUB_PIPER_CHATTY", "1")
    with piper() as p:
        assert list(p.stream("bavard"))


def test_one_stream_at_a_time(piper):
    with piper() as p:
        first = p.stream("SLOW" * 10)
        next(first)
        with pytest.raises(tts.PiperError, match="one stream at a time"):
            next(p.stream("second"))
        first.close()


def test_worker_exits_when_stdin_closes(piper):
    p = piper()
    p.start()
    process = p._worker.process
    p.close()
    assert process.returncode is not None


def test_missing_command_is_a_clear_error():
    with pytest.raises(tts.PiperError, match="cannot start"):
        tts.Piper(command=["/nonexistent/python"]).start()


def test_setup_errors_name_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv(tts.PYTHON_VARIABLE, raising=False)
    monkeypatch.setattr(tts, "PIPER_HOME", tmp_path)
    with pytest.raises(tts.PiperError, match=tts.PYTHON_VARIABLE):
        tts.piper_python()
    with pytest.raises(tts.PiperError, match="download_voices"):
        tts.voice_files("fr_FR-siwis-medium", tmp_path)


def test_real_worker_command_runs_by_path_with_the_dedicated_interpreter(voice, monkeypatch):
    monkeypatch.setenv(tts.PYTHON_VARIABLE, "/venvs/piper/bin/python")
    p = tts.Piper(voice=str(voice))
    commands = []

    def capture(command):
        commands.append(command)
        raise RuntimeError("not started")

    monkeypatch.setattr(tts, "_Worker", capture)
    with pytest.raises(RuntimeError):
        p.start()
    assert commands[0] == [
        "/venvs/piper/bin/python", str(tts.WORKER), "--modele", str(voice), "--config", f"{voice}.json",
    ]
