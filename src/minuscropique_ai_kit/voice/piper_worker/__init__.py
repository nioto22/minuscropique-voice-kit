# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated Piper worker: the kit's only GPL-3.0-or-later island.

Provenance: copied from
`fva/audio/piper_worker/__init__.py` of family-voice-agent
("Bob", a home voice assistant), translated to English.

Isolation notice. Piper (`piper-tts`) is GPL-3.0-or-later. So that the rest of the kit
is not a derivative work of Piper, one rule:

- `piper_worker/__main__.py` is the only file of the kit that imports `piper`; it is
  distributed under GPL-3.0-or-later (SPDX header above and in that file, licence text
  in `COPYING` next to it);
- this package imports nothing;
- no other kit module imports this package or `piper`: `minuscropique_ai_kit.voice.tts`
  runs the worker as a separate program, BY FILE PATH, with the interpreter of a
  dedicated environment that holds piper-tts, and talks to it only through stdin and
  stdout;
- `tests/test_licence.py` walks `src/` and fails if Piper is imported anywhere else.

That pipe communication between separate programs keeps the derivative work away is the
interpretation retained by Bob's project, not legal advice.
"""
