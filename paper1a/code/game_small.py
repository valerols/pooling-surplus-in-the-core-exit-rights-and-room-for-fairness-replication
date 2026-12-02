"""Compatibility module: game_small.py moved whole to the shared library (lib/game_small.py, version 0.3).

This module puts the repository root on the path and replaces itself by lib.game_small, so `import game_small` and
`from game_small import ...` give the library's module object.
"""
import importlib as _importlib
import sys as _sys
from pathlib import Path as _Path

_root = str(_Path(__file__).resolve().parents[2])
if _root not in _sys.path:
    _sys.path.append(_root)
_sys.modules[__name__] = _importlib.import_module("lib.game_small")
