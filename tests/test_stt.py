"""Provider order and fallback, Deepgram with recorded (synthetic) responses, mlx settings, schema.

All offline: fake providers, a fake `mlx_whisper`, a patched `urlopen`. The Deepgram
fixtures are SYNTHETIC (shaped after Deepgram's documented response), not recordings of
a real call: the watcher's Deepgram provider was never executed against the real API.
"""

import importlib.machinery
import io
import json
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from minuscropique_ai_kit.voice import stt
from minuscropique_ai_kit.voice.stt import providers
from minuscropique_ai_kit.voice.stt.providers import deepgram, mlx_local

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "note.m4a"
    path.write_bytes(b"not really audio")
    return path


class FakeProvider:
    def __init__(self, name, available=True, error=None):
        self.name, self.available, self.error, self.calls = name, available, error, 0

    def is_available(self, config):
        return self.available

    def transcribe(self, path, config):
        self.calls += 1
        if self.error:
            raise RuntimeError(self.error)
        return stt.Transcript(provider=self.name, model="m", language="fr", text=f"via {self.name}")


@pytest.fixture
def fakes(monkeypatch):
    def install(mlx, dg):
        monkeypatch.setitem(providers.REGISTRY, "mlx", mlx)
        monkeypatch.setitem(providers.REGISTRY, "deepgram", dg)
        return mlx, dg
    return install


# --- provider order and fallback ---------------------------------------------

def test_mlx_unavailable_falls_back_to_deepgram(fakes, audio):
    fakes(FakeProvider("mlx", available=False), FakeProvider("deepgram"))
    t = stt.transcribe(audio, stt.Config(providers=("mlx", "deepgram")))
    assert t.provider == "deepgram" and t.warnings == []


def test_mlx_failure_falls_back_with_a_warning(fakes, audio):
    fakes(FakeProvider("mlx", error="model missing"), FakeProvider("deepgram"))
    events = []
    t = stt.transcribe(audio, stt.Config(providers=("mlx", "deepgram")), source={"id": 1}, on_event=events.append)
    assert t.provider == "deepgram" and t.source == {"id": 1}
    assert t.warnings == ["repli apres echec -- mlx: model missing"]
    assert any("falling back to deepgram" in e for e in events)


def test_all_failing_raises_transcription_error(fakes, audio):
    fakes(FakeProvider("mlx", error="boom"), FakeProvider("deepgram", error="401"))
    with pytest.raises(stt.TranscriptionError, match="mlx: boom"):
        stt.transcribe(audio, stt.Config(providers=("mlx", "deepgram")))


def test_no_usable_provider_raises(fakes, audio):
    fakes(FakeProvider("mlx", available=False), FakeProvider("deepgram", available=False))
    with pytest.raises(stt.TranscriptionError, match="no usable"):
        stt.transcribe(audio, stt.Config(providers=("mlx", "deepgram")))


def test_offline_by_default_deepgram_never_runs_unless_listed(fakes, audio, monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    mlx, dg = fakes(FakeProvider("mlx", error="boom"), FakeProvider("deepgram"))
    with pytest.raises(stt.TranscriptionError):
        stt.transcribe(audio)
    assert stt.Config().providers == ("mlx",) and dg.calls == 0


def test_missing_file_raises(audio):
    with pytest.raises(stt.TranscriptionError, match="not found"):
        stt.transcribe(audio.with_name("absent.m4a"))


def test_config_validation():
    with pytest.raises(ValueError):
        stt.Config(providers=("whisperx",))
    with pytest.raises(ValueError):
        stt.Config(providers=())
    with pytest.raises(TypeError):
        stt.Config(keyterms="Mealie")
    assert stt.Config(keyterms=["a", "A", "b"]).keyterms == ("a", "b")


# --- Deepgram -----------------------------------------------------------------

def test_deepgram_key_comes_only_from_the_environment(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    assert not deepgram.is_available(stt.Config())
    monkeypatch.setenv("DEEPGRAM_API_KEY", "   ")
    assert not deepgram.is_available(stt.Config())
    monkeypatch.setenv("DEEPGRAM_API_KEY", "secret")
    assert deepgram.is_available(stt.Config())
    assert "secret" not in repr(stt.Config())


def test_deepgram_url_eu_opt_out_utterances_keyterms():
    url = deepgram.build_url(stt.Config(keyterms=("Mealie", "Intermarché")))
    assert url.startswith("https://api.eu.deepgram.com/v1/listen?")
    for part in ("mip_opt_out=true", "utterances=true", "language=fr", "keyterm=Mealie", "model=nova-3"):
        assert part in url
    assert url.count("keyterm=") == 2 and "diarize" not in url
    auto = deepgram.build_url(stt.Config(language=None))
    assert "detect_language=true" in auto and "language=" not in auto.replace("detect_language=", "")


def test_deepgram_content_type():
    assert deepgram.content_type_for(Path("a.M4A")) == "audio/mp4"
    assert deepgram.content_type_for(Path("a.xyz")) == "application/octet-stream"


def test_deepgram_transcribes_recorded_utterances(monkeypatch, audio):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    sent = {}

    def urlopen(request, timeout):
        sent.update(url=request.full_url, auth=request.headers["Authorization"], timeout=timeout)
        return io.BytesIO((FIXTURES / "deepgram_utterances.json").read_bytes())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    t = stt.transcribe(audio, stt.Config(providers=("deepgram",)))
    assert sent["auth"] == "Token test-key" and sent["url"].startswith("https://api.eu.deepgram.com")
    assert (t.provider, t.model, t.duration_seconds) == ("deepgram", "nova-3", 6.5)
    assert [s.speaker for s in t.segments] == [None, "speaker_0", None]
    assert t.segments[2].dropped and t.segments[2].drop_reason == "signature d'hallucination"
    assert t.text == "Bonjour. Le mandat est signé."
    assert t.cost_eur == round(6.5 / 3600 * 0.26, 6) and t.warnings == []


def test_deepgram_channels_fallback_fixture():
    payload = json.loads((FIXTURES / "deepgram_channels.json").read_text(encoding="utf-8"))
    [only] = deepgram._segments_from_response(payload)
    assert (only.start_ms, only.end_ms, only.text) == (500, 2250, "Une seule phrase.")
    assert deepgram._segments_from_response({}) == []


def test_deepgram_http_error_becomes_deepgram_error(monkeypatch, audio):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "bad")

    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"err":"auth"}'))

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(deepgram.DeepgramError, match="401"):
        deepgram.transcribe(audio, stt.Config())


# --- mlx-whisper ----------------------------------------------------------------

@pytest.fixture
def fake_mlx(monkeypatch, tmp_path):
    """A fake `mlx_whisper` recording its kwargs, and a fake HF cache entry."""
    calls = []
    module = types.ModuleType("mlx_whisper")
    module.__spec__ = importlib.machinery.ModuleSpec("mlx_whisper", None)  # seen by find_spec

    def transcribe(path, **options):
        calls.append(options)
        return {"language": "fr", "segments": [
            {"start": 0.0, "end": 1.5, "text": " Bonjour Bob.", "avg_logprob": -0.1,
             "no_speech_prob": 1e-10, "compression_ratio": 1.1},
            {"start": 1.5, "end": 3.0, "text": " Merci d'avoir regardé cette vidéo.", "avg_logprob": float("nan"),
             "no_speech_prob": 1e-10, "compression_ratio": 1.0},
        ]}

    module.transcribe = transcribe
    monkeypatch.setitem(sys.modules, "mlx_whisper", module)
    model_dir = tmp_path / "snapshot"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "weights.safetensors").write_bytes(b"")
    hub_calls = []

    class LocalEntryNotFoundError(Exception):
        pass

    def snapshot_download(repo_id, local_files_only):
        hub_calls.append((repo_id, local_files_only))
        if repo_id != stt.config.DEFAULT_MODEL:
            raise LocalEntryNotFoundError(repo_id)
        return str(model_dir)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.LocalEntryNotFoundError = LocalEntryNotFoundError
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    monkeypatch.setattr(mlx_local.audio, "probe_duration", lambda path: 4.0)
    return calls, hub_calls, model_dir


def test_mlx_uses_bobs_measured_decoding_settings(fake_mlx, audio):
    calls, hub_calls, model_dir = fake_mlx
    t = stt.transcribe(audio)
    [options] = calls
    assert options["temperature"] == 0.0 and type(options["temperature"]) is float
    assert options["condition_on_previous_text"] is False
    assert options["no_speech_threshold"] is None
    assert options["initial_prompt"] is None
    assert options["language"] == "fr" and options["task"] == "transcribe"
    # Offline: resolved in the local cache, local path given to mlx-whisper.
    assert hub_calls == [(stt.config.DEFAULT_MODEL, True)]
    assert options["path_or_hf_repo"] == str(model_dir)
    assert (t.provider, t.model, t.duration_seconds) == ("mlx", stt.config.DEFAULT_MODEL, 4.0)
    assert t.text == "Bonjour Bob." and t.dropped_count == 1
    assert json.loads(json.dumps(t.to_dict(), allow_nan=False))["segments"][1]["avg_logprob"] is None


def test_mlx_allow_download_and_keyterm_priming(fake_mlx, audio):
    calls, hub_calls, _ = fake_mlx
    stt.transcribe(audio, stt.Config(allow_download=True, keyterms=("Mealie",), language=None))
    assert hub_calls[-1][1] is False
    assert calls[-1]["initial_prompt"] == "Vocabulaire : Mealie." and "language" not in calls[-1]


def test_mlx_model_not_cached_is_a_clear_failure(fake_mlx, audio):
    with pytest.raises(stt.TranscriptionError, match="hf download"):
        stt.transcribe(audio, stt.Config(model="mlx-community/whisper-small-mlx"))


# --- schema and artefacts -------------------------------------------------------

def test_transcript_serialisation_keeps_dropped_segments_and_nulls_non_finite():
    t = stt.Transcript(
        provider="mlx", model="m", language="fr", text="Bonjour.", confidence=float("nan"),
        duration_seconds=float("inf"),
        segments=[stt.Segment(0, 0, 1000, "Bonjour.", confidence=0.9),
                  stt.Segment(1, 1000, 2000, "Amara.", dropped=True, drop_reason="signature",
                              avg_logprob=float("nan"), compression_ratio=float("-inf"), no_speech_prob=0.5)],
    )
    payload = json.loads(json.dumps(t.to_dict(), allow_nan=False))
    assert payload["schema_version"] == 1 and payload["dropped_segments"] == 1
    assert payload["confidence"] is None and payload["duration_seconds"] is None
    assert payload["segments"][1]["drop_reason"] == "signature"
    assert payload["segments"][1]["avg_logprob"] is None and payload["segments"][1]["no_speech_prob"] == 0.5
    assert [s.text for s in t.kept_segments] == ["Bonjour."]


def test_artifact_paths_keep_the_given_directory_like_the_watcher():
    # The watcher's own assertion; /tmp is a symlink on macOS, so no resolve() here.
    assert stt.artifact_paths(Path("/tmp/a/note.mp4"), Path("/tmp/b"))["json"].parent == Path("/tmp/b")
    assert stt.artifact_paths("~/note.mp4")["txt"] == Path.home() / "note.txt"


def test_artifacts_named_like_the_watcher(tmp_path):
    audio = tmp_path / "2026-08-14_ABC.mp4"
    paths = stt.artifact_paths(audio)
    assert (paths["json"].name, paths["txt"].name) == ("2026-08-14_ABC.transcript.json", "2026-08-14_ABC.txt")
    written = stt.write_artifacts(stt.Transcript("mlx", "m", "fr", "Bonjour."), str(audio), tmp_path / "out")
    assert json.loads(written["json"].read_text())["text"] == "Bonjour."
    assert written["txt"].read_text() == "Bonjour.\n"


def test_probe_duration_without_ffprobe_is_none():
    from minuscropique_ai_kit.voice.stt import audio
    assert audio.probe_duration(Path("/nonexistent.mp4"), {"FFPROBE_BIN": "/no/ffprobe"}) is None
    assert audio.ffprobe_bin({"FFPROBE_BIN": "/x/ffprobe", "FFMPEG_BIN": "/y/ffmpeg"}) == "/x/ffprobe"
