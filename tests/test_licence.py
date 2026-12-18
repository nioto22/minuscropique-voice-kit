"""GPL isolation of Piper: only the worker imports it, and the worker imports nothing else.

Detector adapted from Bob's tests/unit/test_tts_piper.py (family-voice-agent, commit 40fd3a6).
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

from minuscropique_ai_kit.voice import tts

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
WORKER_DIR = tts.WORKER.parent
SPDX = "# SPDX-License-Identifier: GPL-3.0-or-later"
_DYNAMIC_IMPORT = re.compile(r"""(?:import_module|__import__)\(\s*["']piper["'.]""")


def imported_roots(source: str) -> list[tuple[str, int]]:
    """(top-level module, line) of every absolute import, including inside functions."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(alias.name.split(".")[0], node.lineno) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.append(((node.module or "").split(".")[0], node.lineno))
    return found


def lines_importing_piper(source: str) -> list[int]:
    lines = [line for root, line in imported_roots(source) if root == "piper"]
    return lines + [source.count("\n", 0, m.start()) + 1 for m in _DYNAMIC_IMPORT.finditer(source)]


def test_detector_recognises_known_forms():
    """A licence check that cannot fail guarantees nothing."""
    for source in (
        "import piper",
        "import os, piper.voice",
        "from piper import PiperVoice",
        "def f():\n    from piper.config import SynthesisConfig",
        "importlib.import_module('piper')",
        '__import__("piper.voice")',
    ):
        assert lines_importing_piper(source), source
    for source in (
        "from minuscropique_ai_kit.voice import piper_worker",
        "import piper_worker",
        "text = 'import piper'",
    ):
        assert not lines_importing_piper(source), source


def test_no_piper_import_outside_the_worker():
    offenders = {
        str(path.relative_to(ROOT)): lines
        for path in sorted(SRC.rglob("*.py"))
        if path != tts.WORKER and (lines := lines_importing_piper(path.read_text(encoding="utf-8")))
    }
    assert not offenders, f"Piper (GPL-3.0-or-later) imported outside the isolated worker: {offenders}"
    assert lines_importing_piper(tts.WORKER.read_text(encoding="utf-8")), "the worker must import piper"


def test_worker_imports_only_stdlib_and_piper():
    """It runs by path in an interpreter that has piper-tts and not the kit."""
    roots = {root for root, _ in imported_roots(tts.WORKER.read_text(encoding="utf-8"))}
    assert roots - set(sys.stdlib_module_names) == {"piper"}


def test_worker_files_carry_spdx_and_licence_text():
    for name in ("__init__.py", "__main__.py"):
        assert (WORKER_DIR / name).read_text(encoding="utf-8").splitlines()[0] == SPDX
    assert "GNU GENERAL PUBLIC LICENSE" in (WORKER_DIR / "COPYING").read_text(encoding="utf-8")


def test_importing_the_kit_loads_neither_piper_nor_the_worker():
    script = (
        "import sys\n"
        "import minuscropique_ai_kit.voice.tts, minuscropique_ai_kit.voice.stt, minuscropique_ai_kit.voice.cli\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'piper' or 'piper_worker' in m)\n"
        "print(loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def _constants(path: Path) -> dict:
    values = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        ):
            values[node.targets[0].id] = node.value.value
    return values


def test_protocol_constants_match():
    names = ("HEADER_FORMAT", "TYPE_PCM", "TYPE_END", "TYPE_ERROR", "TYPE_PONG", "TYPE_READY",
             "ID_NO_REQUEST", "ID_MAX")
    worker = _constants(tts.WORKER)
    assert {name: worker[name] for name in names} == {name: getattr(tts, name) for name in names}
    # Bob's frozen wire format.
    assert (tts.HEADER_FORMAT, tts.HEADER.size, tts.TYPE_READY) == ("<IBI", 9, 4)
