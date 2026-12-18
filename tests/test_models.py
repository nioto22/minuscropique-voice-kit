"""Real models, opt-in: `pytest -m modele`. Skipped when the model or tool is not on this Mac.

Piper needs MKIT_PIPER_PYTHON (a venv with piper-tts) and the voice in MKIT_PIPER_VOICES;
the Whisper test needs mlx-whisper in this interpreter and the turbo model in the HF cache.
Nothing is downloaded.
"""

import wave

import pytest

from minuscropique_ai_kit.voice import stt, tts
from minuscropique_ai_kit.voice.stt.providers import mlx_local

pytestmark = pytest.mark.modele

SENTENCE = "Bonjour, ceci est un essai de la voix."


def _piper_or_skip():
    try:
        tts.piper_python()
        tts.voice_files(tts.DEFAULT_VOICE)
    except tts.PiperError as err:
        pytest.skip(str(err))
    return tts.Piper()


@pytest.fixture(scope="module")
def spoken_wav(tmp_path_factory):
    with _piper_or_skip() as piper:
        return piper.to_wav(SENTENCE, tmp_path_factory.mktemp("voice") / "essai.wav")


def test_real_piper_wav_rate_and_duration(spoken_wav):
    with wave.open(str(spoken_wav)) as w:
        assert w.getframerate() == 22050
        assert 1.0 < w.getnframes() / w.getframerate() < 6.0


def test_real_piper_cancel_then_next_sentence():
    with _piper_or_skip() as piper:
        pid = piper.pid
        stream = piper.stream(SENTENCE * 5)
        next(stream)
        stream.close()
        assert sum(map(len, piper.stream("Encore."))) > 0 and piper.pid == pid


def test_real_mlx_transcribes_the_piper_sentence(spoken_wav):
    if not mlx_local.is_available():
        pytest.skip("mlx-whisper not installed in this interpreter")
    try:
        mlx_local.resolve_model(stt.config.DEFAULT_MODEL)
    except mlx_local.MlxUnavailable as err:
        pytest.skip(str(err))
    t = stt.transcribe(spoken_wav)
    words = stt.postprocess.normalize(t.text).split()
    assert t.provider == "mlx" and {"bonjour", "essai", "voix"} <= set(words), t.text
    assert 1.0 < t.duration_seconds < 6.0
