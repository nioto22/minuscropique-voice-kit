"""mkit-voice: arguments reach the API, errors become exit codes."""

import json

from minuscropique_ai_kit.voice import cli, stt, tts


def test_stt_json_and_config_mapping(monkeypatch, capsys, tmp_path):
    seen = {}

    def transcribe(path, config):
        seen.update(path=path, config=config)
        return stt.Transcript("deepgram", "nova-3", "fr", "Bonjour.", warnings=["w"])

    monkeypatch.setattr(stt, "transcribe", transcribe)
    code = cli.main(["stt", "note.m4a", "--json", "--provider", "mlx", "--provider", "deepgram",
                     "--language", "auto", "--keyterm", "Mealie", "--no-filter"])
    out = capsys.readouterr()
    assert code == 0 and json.loads(out.out)["text"] == "Bonjour." and "warning: w" in out.err
    config = seen["config"]
    assert (config.providers, config.language, config.keyterms, config.filter_enabled) == (
        ("mlx", "deepgram"), None, ("Mealie",), False)


def test_stt_failure_exit_code(monkeypatch, capsys):
    def transcribe(path, config):
        raise stt.TranscriptionError("nothing usable")

    monkeypatch.setattr(stt, "transcribe", transcribe)
    assert cli.main(["stt", "note.m4a"]) == 1
    assert "nothing usable" in capsys.readouterr().err


def test_tts_reports_setup_errors(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MKIT_PIPER_VOICES", str(tmp_path))
    assert cli.main(["tts", "Bonjour", "-o", str(tmp_path / "x.wav")]) == 1
    assert "download_voices" in capsys.readouterr().err


class FakePiper:
    """Records its arguments; `to_wav` returns the path or raises `FakePiper.error`."""

    error = None
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def to_wav(self, text, path):
        FakePiper.calls.append((text, self.kwargs))
        if self.error:
            raise self.error
        return path


def test_tts_unwritable_output_is_an_error_not_a_traceback(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(tts, "Piper", FakePiper)
    monkeypatch.setattr(FakePiper, "error", FileNotFoundError("missing"))
    assert cli.main(["tts", "Bonjour", "-o", str(tmp_path / "missing" / "x.wav")]) == 1
    assert "error:" in capsys.readouterr().err


def test_tts_writes_through_piper(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(tts, "Piper", FakePiper)
    monkeypatch.setattr(FakePiper, "calls", [])
    out = str(tmp_path / "x.wav")
    assert cli.main(["tts", "Salut", "-o", out, "--voice", "fr_FR-gilles-low", "--length-scale", "1"]) == 0
    assert capsys.readouterr().out.strip() == out
    assert FakePiper.calls == [("Salut", {"voice": "fr_FR-gilles-low", "length_scale": 1.0})]
