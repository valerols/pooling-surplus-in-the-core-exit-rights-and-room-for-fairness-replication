"""Compatibility layer: `nbfast` lives in the shared library `lib/` at the repository root.

Every existing `import nbfast` and `from nbfast import ...`, in Paper 1A's code and in the code of the companion papers that puts
`paper1a/code` on its path, keeps working: this module puts the repository root on the path and replaces itself by
`lib.nbfast`, so both names are the same module object. New code imports `lib.nbfast` directly. See `lib/README.md`.
"""
import importlib as _importlib
import sys as _sys
from pathlib import Path as _Path

_root = str(_Path(__file__).resolve().parents[2])
if _root not in _sys.path:
    _sys.path.append(_root)
_sys.modules[__name__] = _importlib.import_module("lib.nbfast")
