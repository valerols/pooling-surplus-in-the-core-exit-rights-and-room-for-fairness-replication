"""Compatibility module: common_apps.py moved to the shared library (lib/common_apps.py, version 0.2).

This module puts the repository root on the path and replaces itself by lib.common_apps, so `import common_apps` and
`from apps.common_apps import ...` give the library's module object.
"""
import importlib as _importlib
import sys as _sys
from pathlib import Path as _Path

_root = str(_Path(__file__).resolve().parents[3])
if _root not in _sys.path:
    _sys.path.append(_root)
_sys.modules[__name__] = _importlib.import_module("lib.common_apps")
