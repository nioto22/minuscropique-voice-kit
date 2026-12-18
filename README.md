# minuscropique-ai-kit

Small, offline-first voice building blocks for Python 3.12+. Version 0.2.0 ships one subpackage, **`voice`**:

- **STT** (`voice.stt`): audio file → `Transcript` (text, timestamped segments, confidence, with hallucinated segments *marked*, never deleted). Runs [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) locally. Falls back to Deepgram Nova-3 (EU endpoint) **only if you list it**.
- **TTS** (`voice.tts`): text → streamed PCM or a WAV file, through a [Piper](https://github.com/OHF-Voice/piper1-gpl) worker that runs **in its own interpreter**, so the GPL code stays in a separate process.
- **CLI** `mkit-voice`, for non-Python tools.

Nothing is downloaded and no audio leaves the machine unless you ask for it.

## Platforms

| Platform | Status |
|---|---|
| macOS on Apple Silicon, Python 3.12 | **Tested**: offline test suite, plus the real-model tests (`-m modele`) by hand |
| Python 3.13+ | **Untested.** |
| Linux, Intel macOS, Windows | **Untested.** mlx-whisper needs Apple Silicon, so on these platforms only the Deepgram provider and Piper TTS can work. Neither has been tried there. |
| Deepgram provider | **Never run against the real API.** Covered by tests with recorded-shape synthetic responses only. |

## Install

```bash
pip install "minuscropique-ai-kit[mlx] @ git+https://github.com/nioto22/minuscropique-voice-kit@v0.2.0"
# or
uv add "minuscropique-ai-kit[mlx] @ git+https://github.com/nioto22/minuscropique-voice-kit@v0.2.0"
```

- `[mlx]`: mlx-whisper (Apple Silicon only). Without it, only Deepgram is usable.
- `[deepgram]` is empty: the provider uses the standard library only.
- There is **no Piper extra**, on purpose: piper-tts lives in its own environment (below), so it is never a dependency of your project.
- FFmpeg on `PATH`: mlx-whisper decodes audio with `ffmpeg`, and the kit measures duration with `ffprobe` (without it, `duration_seconds` is `None` for the mlx provider).

### Whisper model (once)

The kit reads the model from the Hugging Face cache and **does not download by default**:

```bash
hf download mlx-community/whisper-large-v3-turbo      # default model
```

Or pass `stt.Config(allow_download=True)` to allow a first download.

### Piper (once per machine, only for TTS)

The kit runs the worker with the interpreter named by `MKIT_PIPER_PYTHON`, else `~/.local/share/piper/venv/bin/python`.

```bash
python3.12 -m venv ~/.local/share/piper/venv
~/.local/share/piper/venv/bin/pip install piper-tts==1.8.0        # the tested version
~/.local/share/piper/venv/bin/python -m piper.download_voices \
    --download-dir ~/.local/share/piper/voices fr_FR-siwis-medium
```

Voices are looked up in `MKIT_PIPER_VOICES`, else `PIPER_VOICES`, else `~/.local/share/piper/voices`. A path to an `.onnx` file also works.

## Usage

```python
from pathlib import Path
from minuscropique_ai_kit.voice import stt, tts

t = stt.transcribe("note.m4a", stt.Config(
    providers=("mlx", "deepgram"),            # fallback order; default ("mlx",)
    language="fr",                             # None = auto-detect
    model="mlx-community/whisper-large-v3-turbo",
    keyterms=("Kubernetes", "PostgreSQL"),     # your vocabulary; default none
))
print(t.text, t.provider)
for s in t.kept_segments:
    print(s.start_ms, s.end_ms, s.text)
stt.write_artifacts(t, Path("note.m4a"))      # note.transcript.json + note.txt
# stt.TranscriptionError if no provider succeeds.

with tts.Piper(voice="fr_FR-siwis-medium") as piper:   # starts the isolated worker
    piper.to_wav("Bonjour !", "out.wav")                # atomic write
    for chunk in piper.stream("Bonjour !"):             # s16le mono PCM at piper.sample_rate
        ...
# tts.PiperError: missing install, dead or stuck worker, or refused synthesis.
```

Useful `stt.Config` fields: `initial_prompt` (explicit Whisper priming; otherwise derived from `keyterms`, none by default), `allow_download`, `filter_enabled` and the hallucination-filter thresholds, `deepgram_model`, `deepgram_base_url` (EU by default), `deepgram_mip_opt_out` (true by default), `deepgram_diarize`.

**Deepgram key:** only the `DEEPGRAM_API_KEY` environment variable. It is never a config field and never logged. Deepgram is a paid service.

Out of scope: VAD, chunking, real-time streaming, in-memory PCM input.

Some data strings are in French on purpose: the hallucination filter's `drop_reason` values and fallback warnings, and the Piper worker's wire protocol keys (`texte`, `annuler`, `frequence`). They are a frozen data contract.

## CLI

```bash
mkit-voice stt note.m4a --json [--provider mlx --provider deepgram] [--keyterm PostgreSQL]
mkit-voice tts "Bonjour !" -o out.wav [--voice fr_FR-siwis-medium]
echo "Bonjour" | mkit-voice tts - -o out.wav
```

## Development

```bash
uv sync
uv run pytest                 # offline, no model needed
```

Real-model tests (marker `modele`, run by hand): mlx-whisper in the interpreter, the turbo model in the cache, `MKIT_PIPER_PYTHON` and the siwis voice.

```bash
uv sync --extra mlx && uv run pytest -m modele
```

## Licence

- The kit: **MIT** (see `LICENSE`).
- Exception: `src/minuscropique_ai_kit/voice/piper_worker/` is **GPL-3.0-or-later** (see `COPYING` there), because it imports Piper. The rest of the kit never imports it. It runs the worker as a separate program and talks to it over pipes. This is the authors' reading, not legal advice.
- Installed separately by you, not distributed here: piper-tts and the espeak-ng it embeds (GPL-3.0-or-later), mlx-whisper (MIT).
- Models are **not distributed** with the kit:
  - Whisper weights are OpenAI's (MIT). The `mlx-community` conversions carry no licence tag of their own.
  - Piper voices each have their own licence, listed in their `MODEL_CARD` on [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).
  - The default voice, `fr_FR-siwis-medium`, is trained on CC BY 4.0 data (SIWIS, fine-tuned from NVIDIA Hi-Fi TTS), so attribute it if you publish its audio.
  - Some voices (e.g. `fr_FR-gilles-low`, fine-tuned from a CC BY-NC-SA voice) may not be usable commercially.

## Provenance

The STT module was extracted from an earlier private audio-note transcription tool ("the watcher"). The Piper worker, the TTS client rules and the measured Whisper decoding settings come from family-voice-agent ("Bob", a home voice assistant).
