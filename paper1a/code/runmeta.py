"""runmeta.py: the documentation every run writes into its record (the author's decision).

Every printed number comes from one documented run. A script that writes a record calls `start` when the run begins
and `finish` when it ends; the dictionary they fill holds what a reader needs to repeat the run:

  script, version        the script's file name and its VERSION constant
  script_commit          the last commit that changed the script, with " (modified)" when the working copy differs
  repo_commit, dirty     the commit checked out, and the files under paper1a/code and lib/ that differ from it
  command                the exact command line
  master_seed, seeds     the master seed and the rule that derives every seed from it (each record line also carries
                         its own seed where the script draws at random)
  repetitions, settings  the plan (sizes, counts per cell) and the solver settings (time limits, tolerances, threads)
  python, libraries      Python and the versions of numpy, scipy, pandas, highspy, cvxpy, clarabel, mpmath, sympy
  platform, cpus         the operating system and the number of logical cores
  started, ended         UTC timestamps; seconds is the wall-clock runtime of this run

A JSON record holds this dictionary under the key "run". A jsonl record (one line per instance) keeps its lines as
they were, each line carrying its own "seed" and the "run_id" of the session that wrote it, and the dictionary goes to
the sidecar file <record>.run.json, which lists every session of a resumable run in "sessions". Files are written with
Unix line endings (results/ is staged byte for byte).

`fresh_path` serves the reruns that replace an old record: the new run writes to <stem>.new<suffix>, which a restart
of the same command resumes, and `promote` moves it over the old record only once every planned instance succeeded.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata as _md
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
NBCORE_SETTINGS = {"separation_mip": "HiGHS (highspy), mip_rel_gap 0, mip_abs_gap 1e-10, threads 1",
                   "lp": "scipy linprog (HiGHS), primal and dual feasibility tolerance 1e-10"}
NO_LIMIT = float("inf")


def time_limit_arg(argv=None, flag="--time-limit"):
    """The time limit per solver call from the command line; no limit (inf) unless the flag is given."""
    argv = sys.argv if argv is None else argv
    return float(argv[argv.index(flag) + 1]) if flag in argv else NO_LIMIT


def limit_text(tl):
    """How a time limit is written into a record (JSON has no infinity)."""
    return "none" if tl == NO_LIMIT else tl


class Heartbeat:
    """Prints a line every `every` seconds while a run is alive, also while a long solver call returns nothing:
    the time, the minutes elapsed, how many instances are done of how many, and the minutes since the last result.
    Use as `with Heartbeat(total) as hb:` and call `hb.tick()` after each finished instance."""

    def __init__(self, total, every=60.0, label="heartbeat"):
        import threading
        self.total, self.every, self.label = total, every, label
        self.done, self.t0 = 0, time.time()
        self.last = self.t0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def tick(self, n=1):
        self.done += n
        self.last = time.time()

    def _run(self):
        while not self._stop.wait(self.every):
            now = time.time()
            print(f"[{self.label} {time.strftime('%H:%M:%S')}] alive; {(now - self.t0) / 60:.1f} min elapsed; "
                  f"{self.done} of {self.total} done; last result {(now - self.last) / 60:.1f} min ago", flush=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        return False


LIBRARIES = ("numpy", "scipy", "pandas", "highspy", "cvxpy", "clarabel", "mpmath", "sympy", "python-flint")


def _git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=CODE, capture_output=True, text=True, timeout=30)
        return r.stdout.rstrip("\n") if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _now():
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def libraries():
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            pass
    return out


def start(script_file, version, master_seed=None, seeds=None, repetitions=None, settings=None, **extra):
    """The run's documentation at its start. `seeds` says how every seed derives from `master_seed`."""
    script = Path(script_file).resolve()
    rel = os.path.relpath(script, REPO).replace(os.sep, "/")
    last = _git("log", "-1", "--format=%h", "--", str(script))
    modified = _git("status", "--porcelain", "--", str(script))
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", str(CODE), str(REPO / "lib"))
    meta = dict(script=rel, version=version,
                script_commit=(last or "unknown") + (" (modified)" if modified else ""),
                repo_commit=_git("rev-parse", "--short", "HEAD") or "unknown",
                dirty=[l[3:] for l in dirty.splitlines()] if dirty else [],
                command=" ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
                master_seed=master_seed, seeds=seeds, repetitions=repetitions, settings=settings or {},
                python=platform.python_version(), libraries=libraries(),
                platform=platform.platform(), cpus=os.cpu_count(), started=_now())
    meta.update(extra)
    meta["run_id"] = meta["started"]
    meta["_t0"] = time.time()
    return meta


def finish(meta, **extra):
    """Stamp the end of the run on `meta` and return a copy without the private clock."""
    meta.update(extra)
    meta["ended"] = _now()
    meta["seconds"] = round(time.time() - meta.pop("_t0", time.time()), 1)
    return meta


def public(meta):
    return {k: v for k, v in meta.items() if not k.startswith("_")}


def write_json(path, obj, indent=1):
    """Write a JSON file with Unix line endings."""
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, indent=indent, default=float) + "\n")


def sidecar(record):
    record = Path(record)
    return record.with_name(record.stem + ".run.json")


def append_session(record, meta, plan_total=None, done_total=None):
    """Add this run's documentation to the sidecar of a jsonl record (a resumable run has several sessions)."""
    path = sidecar(record)
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"record": Path(record).name,
                                                                             "sessions": []}
    m = public(meta)
    doc["sessions"].append(m)
    for key in ("script", "version", "master_seed", "seeds", "repetitions", "settings"):
        doc[key] = m.get(key)
    if plan_total is not None:
        doc["planned"], doc["completed"] = plan_total, done_total
    doc["seconds_total"] = round(sum(s.get("seconds", 0) for s in doc["sessions"]), 1)
    write_json(path, doc)
    return path


def fresh_path(record):
    """Where a replacing run writes: <stem>.new<suffix> next to the record."""
    record = Path(record)
    return record.with_name(record.stem + ".new" + record.suffix)


def promote(new, record):
    """Move a completed replacing run (and its sidecar) over the old record."""
    new, record = Path(new), Path(record)
    os.replace(new, record)
    if sidecar(new).exists():
        doc = json.loads(sidecar(new).read_text(encoding="utf-8"))
        doc["record"] = record.name
        write_json(sidecar(record), doc)
        os.remove(sidecar(new))


def ok_keys(path, key):
    """The keys of the successful lines of a jsonl record (key: a function of one line)."""
    done = set()
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("ok", True):
                done.add(key(r))
    return done


def close_session(out, record, meta, planned, key, fresh):
    """End one session of a jsonl run: document it in the sidecar of `out`, and when `fresh` and every planned
    instance has a successful line, move `out` over `record`. Returns the path that now holds the run."""
    done = ok_keys(out, key) & set(planned)
    finish(meta)
    append_session(out, meta, plan_total=len(planned), done_total=len(done))
    if fresh and Path(out) != Path(record):
        if len(done) == len(set(planned)):
            promote(out, record)
            print(f"all {len(done)} planned instances done: {Path(out).name} replaces {Path(record).name}", flush=True)
            return Path(record)
        print(f"{len(done)} of {len(set(planned))} planned instances done; rerun the same command to finish "
              f"{Path(out).name}", flush=True)
    return Path(out)


def repair_record(record):
    """Cut a torn last line (no final newline) off a jsonl record and keep it in <record>.torn. Returns its length."""
    record = Path(record)
    if not record.exists():
        return 0
    data = record.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    torn = data[keep:]
    with open(record.with_name(record.name + ".torn"), "ab") as fh:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        fh.write(f"# cut from {record.name} at {stamp} ({len(torn)} bytes, no final newline)\n".encode() + torn + b"\n")
        fh.flush(); os.fsync(fh.fileno())
    with open(record, "r+b") as fh:
        fh.truncate(keep)
        fh.flush(); os.fsync(fh.fileno())
    print(f"{record.name}: a torn last line of {len(torn)} bytes (a write cut short) moved to {record.name}.torn; "
          f"its instance will be computed again", flush=True)
    return len(torn)


def open_record(record):
    """Open a jsonl record for appending, after repair_record."""
    repair_record(record)
    return open(record, "a", newline="\n", encoding="utf-8")


def append_record(fh, line):
    """Append one JSON line to a record opened by open_record, and put it on disk before returning."""
    fh.write(line.rstrip("\n") + "\n")
    fh.flush()
    os.fsync(fh.fileno())
