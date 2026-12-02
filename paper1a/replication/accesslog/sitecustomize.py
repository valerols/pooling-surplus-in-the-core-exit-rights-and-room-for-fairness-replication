"""File-access log for the replication package of Paper 1A.

When the environment variable REPLICATION_ACCESS_LOG names a file, every file a script opens under REPLICATION_ROOT is
appended to it as "r<TAB>path" or "w<TAB>path" (paths relative to the root). run_all.py puts this folder on PYTHONPATH,
so the log needs no change to any script. Without the variable this module does nothing.
"""
import builtins
import io
import os

_LOG = os.environ.get("REPLICATION_ACCESS_LOG")
_ROOT = os.environ.get("REPLICATION_ROOT")
if _LOG and _ROOT:
    _ROOT = os.path.realpath(_ROOT)
    _real_open = io.open
    _seen = set()

    def _note(file, mode):
        try:
            if isinstance(file, int):
                return
            p = os.path.realpath(os.fspath(file))
            if not p.startswith(_ROOT + os.sep) or "__pycache__" in p or p.endswith((".py", ".pyc")):
                return
            key = ("w" if any(c in mode for c in "wax+") else "r", os.path.relpath(p, _ROOT).replace(os.sep, "/"))
            if key not in _seen:
                _seen.add(key)
                with _real_open(_LOG, "a", encoding="utf-8") as f:
                    f.write("%s\t%s\n" % key)
        except Exception:
            pass

    def _open(file, mode="r", *a, **k):
        _note(file, mode)
        return _real_open(file, mode, *a, **k)

    builtins.open = _open
    io.open = _open
