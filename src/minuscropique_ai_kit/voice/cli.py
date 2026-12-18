"""`mkit-voice`: thin command line over stt and tts, for tools that are not Python.

    mkit-voice stt note.m4a [--json] [--provider mlx --provider deepgram] [--model …]
    mkit-voice tts "Bonjour !" -o sortie.wav [--voice fr_FR-siwis-medium]
"""

import argparse
import sys

from . import stt, tts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mkit-voice", description="Local speech to text and text to speech.")
    commands = parser.add_subparsers(dest="command", required=True)

    s = commands.add_parser("stt", help="transcribe an audio file")
    s.add_argument("audio")
    s.add_argument("--provider", action="append", choices=stt.config.PROVIDERS,
                   help="fallback order, repeatable (default: mlx only)")
    s.add_argument("--model", default=stt.config.DEFAULT_MODEL)
    s.add_argument("--language", default="fr", help='language code, or "auto"')
    s.add_argument("--keyterm", action="append", default=[], help="consumer vocabulary, repeatable")
    s.add_argument("--no-filter", action="store_true", help="disable the hallucination filter")
    s.add_argument("--json", action="store_true", help="print the full Transcript as JSON")

    t = commands.add_parser("tts", help="synthesize text into a WAV file")
    t.add_argument("text", help='text to say, or "-" to read stdin')
    t.add_argument("-o", "--output", required=True)
    t.add_argument("--voice", default=tts.DEFAULT_VOICE, help="voice name or path to its .onnx")
    t.add_argument("--length-scale", type=float, default=tts.DEFAULT_LENGTH_SCALE)
    return parser


def run_stt(args) -> int:
    config = stt.Config(
        providers=tuple(args.provider or ("mlx",)),
        language=None if args.language.lower() in ("auto", "detect") else args.language,
        model=args.model,
        keyterms=tuple(args.keyterm),
        filter_enabled=not args.no_filter,
    )
    try:
        transcript = stt.transcribe(args.audio, config)
    except stt.TranscriptionError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    for warning in transcript.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if args.json:
        print(transcript.to_json())
    else:
        print(transcript.text)
    return 0


def run_tts(args) -> int:
    text = sys.stdin.read() if args.text == "-" else args.text
    try:
        with tts.Piper(voice=args.voice, length_scale=args.length_scale) as piper:
            print(piper.to_wav(text, args.output))
    except (tts.PiperError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run_stt(args) if args.command == "stt" else run_tts(args)


if __name__ == "__main__":
    sys.exit(main())
