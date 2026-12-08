"""run_all.py: the master script of the replication package of Paper 1A.

  python paper1a/replication/run_all.py --mode smoke     the items that only format saved records (under a minute)
  python paper1a/replication/run_all.py --mode quick     every item, from the saved records (the default)
  python paper1a/replication/run_all.py --mode full      every item; the items redo their own simulations from seeds
  python paper1a/replication/run_all.py --item ID [--item ID ...]     only these items (with any mode)
  options:  --figures   also compile the figures and tables (needs pdflatex)
            --resume    skip the items that the log of an earlier run of the same mode shows as done
            --keep      leave the rewritten records in place (default: the committed files are put back)
            --python P  the interpreter for the items (default: the one that runs this script)
            --record    also write the log to paper1a/replication/runs/<mode>-<date>-<system>.json, to be committed

What it does. The items and their order are those of manifest.toml. Before an item runs, its generated files and
the records it rewrites are saved. The item runs from paper1a/code with a log of the files it opens switched on. Then
  1. every generated file is compared with the committed one, BYTE FOR BYTE (line endings set aside, since a
     checkout on Windows has CRLF where the repository has LF);
  2. every record the item rewrote is compared with the committed one after the volatile fields (VOLATILE below: run
     times, time stamps, software versions, machine, commit identifiers) are set aside. Numbers that are not
     identical are accepted when they agree to a relative 1e-9 (or an absolute 1e-12), which is reported apart, with
     the largest difference: the records hold floating-point results of solvers and quadratures in full precision,
     and their last digit can depend on the machine. Text logs and pictures that an item rewrites are listed as
     not compared. A difference that manifest.toml documents for an item ("known_differences", with its reason)
     is reported as such and does not fail the run;
  3. the files the item opened are compared with the manifest's lists; a file read that the manifest does not name
     is reported.
The new files of the run are copied to paper1a/replication/_run/<mode>/ and the committed files are put back, so
the package is left as it was and a second run starts from the same state (--keep leaves the new records in place).

It prints one line per item, a heartbeat line every minute while an item runs (time, minutes elapsed, items done of
planned, minutes since the last result), and a summary. There is no time limit. The log is
paper1a/replication/_run/<mode>/run_all.log.json. Exit status 0 only if every item ran and every comparison held.

No seed is set here: each script sets its own, from the master seeds listed in manifest.toml.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pkgtools as P  # noqa: E402

VOLATILE = {"seconds", "secs", "sec", "elapsed", "elapsed_s", "runtime", "runtime_s", "wall", "wall_seconds",
            "duration", "duration_s", "time_s", "started", "ended", "start_utc", "end_utc", "start", "end",
            "timestamp", "timestamps", "utc", "date", "generated", "generated_at", "written", "python", "libraries",
            "numpy", "scipy", "platform", "machine", "cpus", "cpu_count", "host", "hostname", "command", "argv",
            "repo_commit", "script_commit", "git_commit", "commit", "dirty", "git_dirty", "generated_from_commit",
            "run_id", "run", "sessions", "workers", "threads", "processes", "environment", "versions", "script_sha256",
            "rows_before", "generator_sha256"}
APPEND_ONLY = {"run_manifest.json"}


def strip_top(obj):
    """The record without its volatile fields, at every depth."""
    if isinstance(obj, dict):
        return {k: strip_top(v) for k, v in obj.items()
                if k.lower() not in VOLATILE and not k.lower().endswith(("_seconds", "_secs", "_time", "_utc", "_commit"))}
    if isinstance(obj, list):
        return [strip_top(v) for v in obj]
    return obj


def load_record(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    return json.loads(text)


REL_TOL, ABS_TOL = 1e-9, 1e-12


def close(a, b, worst, path="", why=None):
    """True when a and b are equal, or are numbers within REL_TOL (relative) or ABS_TOL. worst[0] keeps the largest
    relative difference met between two numbers that are not identical, and worst[1] where it was met. why (a list)
    receives the first difference that is not accepted. Two strings are compared with backslashes read as slashes,
    since a record written on Windows holds its paths with backslashes."""
    def no(msg):
        if why is not None and not why:
            why.append("%s: %s" % (path or ".", msg))
        return False
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if type(a) is not type(b):
            return no("%s against %s" % (type(a).__name__, type(b).__name__))
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return no("different fields: %s" % sorted(set(a) ^ set(b))[:4])
            return all([close(a[k], b[k], worst, path + "/" + str(k), why) for k in a])
        if isinstance(a, list):
            if len(a) != len(b):
                return no("%d against %d entries" % (len(a), len(b)))
            return all([close(x, y, worst, "%s[%d]" % (path, i), why) for i, (x, y) in enumerate(zip(a, b))])
        if isinstance(a, str):
            return a.replace("\\", "/") == b.replace("\\", "/") or no("%s against %s" % (a[:60], b[:60]))
        return a == b or no("%s against %s" % (str(a)[:60], str(b)[:60]))
    if a == b or (a != a and b != b):
        return True
    d = abs(a - b)
    if d <= ABS_TOL:
        return True
    r = d / max(abs(a), abs(b))
    if r > worst[0]:
        worst[0] = r
        if len(worst) > 1:
            worst[1] = path
    return r <= REL_TOL or no("%r against %r (relative difference %.1e)" % (a, b, r))


def compare_record(old: Path, new: Path):
    """(status, detail). status: equal, equal-up-to-run-fields, equal-within-1e-9, differs, not-compared."""
    if old.read_bytes().replace(b"\r\n", b"\n") == new.read_bytes().replace(b"\r\n", b"\n"):
        return "equal", ""
    if new.suffix not in (".json", ".jsonl"):
        return "not-compared", "a log, a text table or a picture, rewritten with its run times"
    if new.name in APPEND_ONLY:
        return "not-compared", "an append-only list of runs, which gains one entry at each run"
    try:
        a, b = strip_top(load_record(old)), strip_top(load_record(new))
    except Exception as e:  # noqa: BLE001
        return "differs", f"cannot be read as JSON: {e}"
    if a == b:
        return "equal-up-to-run-fields", ""
    worst, why = [0.0, ""], []
    if close(a, b, worst, "", why):
        if worst[0] == 0.0:
            return "equal-up-to-run-fields", "paths written with backslashes"
        return "equal-within-1e-9", "floating point: largest relative difference %.1e" % worst[0]
    return "differs", "%s; largest relative difference of a number %.1e at %s" % (why[0] if why else "?", worst[0],
                                                                                  worst[1] or "none")


def first_difference(a, b, path=""):
    if type(a) is not type(b):
        return f"{path or '.'}: {type(a).__name__} against {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}: only in the {'new' if k in b else 'committed'} record"
            if a[k] != b[k]:
                return first_difference(a[k], b[k], f"{path}/{k}")
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} against {len(b)} entries"
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_difference(x, y, f"{path}[{i}]")
    return f"{path}: {str(a)[:60]} against {str(b)[:60]}"


def first_diff_line(old: bytes, new: bytes) -> str:
    ol, nl = old.split(b"\n"), new.split(b"\n")
    for i, (x, y) in enumerate(zip(ol, nl), 1):
        if x != y:
            return "line %d: %r against %r" % (i, x[:70], y[:70])
    return "%d lines against %d" % (len(ol), len(nl))


class Heartbeat(threading.Thread):
    def __init__(self, state):
        super().__init__(daemon=True)
        self.state, self.stop = state, threading.Event()

    def run(self):
        while not self.stop.wait(60):
            s = self.state
            now = time.time()
            print("  heartbeat %s: %.0f minutes elapsed, %d of %d items done, %.0f minutes since the last result, "
                  "running %s" % (datetime.datetime.now().strftime("%H:%M:%S"), (now - s["t0"]) / 60, s["done"],
                                  s["planned"], (now - s["last"]) / 60, s["current"]), flush=True)


def arg_values(flag):
    return [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == flag and i + 1 < len(sys.argv)]


def main():
    mode = (arg_values("--mode") or ["quick"])[0]
    if mode not in ("smoke", "quick", "full"):
        sys.exit("run_all.py: --mode is smoke, quick or full")
    only = arg_values("--item")
    python = (arg_values("--python") or [sys.executable])[0]
    keep, resume = "--keep" in sys.argv, "--resume" in sys.argv
    man = P.manifest()
    items = [i for i in man["item"] if (i["id"] in only if only else (mode != "smoke" or i["tier"] == "smoke"))]
    unknown = set(only) - {i["id"] for i in man["item"]}
    if unknown:
        sys.exit("run_all.py: no such item: %s" % ", ".join(sorted(unknown)))
    run_dir = P.REPL / "_run" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = P.REPL / "_run" / "run_all.lock"
    if lock.exists():
        sys.exit("run_all.py: another run seems to be active (%s exists, written %s). Two runs at once write the same "
                 "files. If no run is active, delete that file and start again."
                 % (lock, lock.read_text(encoding="utf-8").strip()))
    lock.write_text(datetime.datetime.now().isoformat(timespec="seconds") + ", mode " + mode, encoding="utf-8")
    import atexit
    atexit.register(lambda: lock.exists() and lock.unlink())
    log_path = run_dir / "run_all.log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if resume and log_path.exists() else {"items": {}}
    log.update(mode=mode, python=subprocess.run([python, "--version"], capture_output=True, text=True).stdout.strip(),
               started=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               volatile_fields=sorted(VOLATILE))
    state = dict(t0=time.time(), last=time.time(), done=0, planned=len(items), current="")
    hb = Heartbeat(state)
    hb.start()
    missing = subprocess.run([python, "-c", "import importlib.util as u; print(' '.join(m for m in ('numpy', 'scipy', "
                              "'highspy', 'mpmath', 'sympy', 'flint', 'pandas', 'matplotlib') if u.find_spec(m) is None))"],
                             capture_output=True, text=True).stdout.split()
    if missing:
        lock.unlink()
        sys.exit("run_all.py: these packages are not installed for %s: %s. Install them first:  %s -m pip install -r "
                 "requirements.txt  (in the author's repository: paper1a/replication/requirements.txt)"
                 % (python, ", ".join(missing), python))
    print("run_all: mode %s, %d items, interpreter %s" % (mode, len(items), python), flush=True)
    for it in items:
        iid = it["id"]
        if resume and log["items"].get(iid, {}).get("ok"):
            state["done"] += 1
            print("%-22s done in an earlier run, skipped" % iid, flush=True)
            continue
        state["current"] = iid
        cmd = it.get("full", it["command"]) if mode == "full" else it["command"]
        watched = it["generated"] + it["records"] + it.get("also_writes", [])
        saved = run_dir / "_committed" / iid
        if saved.exists():
            shutil.rmtree(saved)
        for w in watched:
            (saved / w).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(P.ROOT / w, saved / w)
        access_log = run_dir / (iid + ".opened.txt")
        if access_log.exists():
            access_log.unlink()
        env = dict(os.environ, REPLICATION_ACCESS_LOG=str(access_log), REPLICATION_ROOT=str(P.ROOT),
                   PYTHONPATH=str(P.REPL / "accesslog") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        t = time.time()
        proc = subprocess.run([python, *cmd.split()], cwd=P.PAPER / "code", capture_output=True, text=True, env=env,
                              encoding="utf-8", errors="replace")
        secs = time.time() - t
        (run_dir / (iid + ".console.txt")).write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr,
                                                      encoding="utf-8")
        res = dict(command="python " + cmd, seconds=round(secs, 1), returncode=proc.returncode, generated={},
                   records={}, unlisted_reads=[], new_files=[])
        ok = proc.returncode == 0
        if proc.returncode != 0:
            last = (proc.stderr.strip().splitlines() or ["no message"])[-1][:200]
            res.update(ok=False, error=last, generated={g: "NOT REGENERATED, the script stopped" for g in it["generated"]})
            for w in watched:
                shutil.copy2(saved / w, P.ROOT / w)
            log["items"][iid] = res
            log_path.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
            state["done"] += 1
            state["last"] = time.time()
            print("%-22s FAIL %6.0f s  the script stopped: %s" % (iid, secs, last), flush=True)
            continue
        for g in it["generated"]:
            old, new = ((saved / g).read_bytes().replace(b"\r\n", b"\n"),
                        (P.ROOT / g).read_bytes().replace(b"\r\n", b"\n"))
            same = old == new
            res["generated"][g] = "byte-equal" if same else "DIFFERS, " + first_diff_line(old, new)
            ok &= same
        for r in it["records"] + it.get("also_writes", []):
            st, detail = compare_record(saved / r, P.ROOT / r)
            if st == "differs" and r in it.get("known_differences", {}):
                st, detail = "differs-as-documented", it["known_differences"][r] + " (found: " + detail + ")"
            res["records"][r] = st + (", " + detail if detail else "")
            ok &= st != "differs"
        opened = [l.rstrip("\n").split("\t") for l in access_log.read_text(encoding="utf-8").splitlines()] \
            if access_log.exists() else []
        listed = it["reads"] + watched
        for m, p in opened:
            inside = any(p == l or (l.endswith("/") and p.startswith(l)) for l in listed)
            if m == "r" and not inside and p.startswith("paper1a/results/"):
                res["unlisted_reads"].append(p)
            if m == "w" and p not in watched:
                res["new_files"].append(p)
        ok &= not res["unlisted_reads"]
        out = run_dir / "outputs"
        for w in watched:
            (out / w).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(P.ROOT / w, out / w)
            if not keep or w in it["generated"]:
                shutil.copy2(saved / w, P.ROOT / w)
        for p in res["new_files"]:
            q = P.ROOT / p
            if q.exists() and not keep and not tracked_file(p):
                (out / p).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(q), str(out / p))
        res["ok"] = bool(ok)
        log["items"][iid] = res
        log_path.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
        state["done"] += 1
        state["last"] = time.time()
        ngen = sum(v == "byte-equal" for v in res["generated"].values())
        print("%-22s %-4s %6.0f s  generated %d of %d byte-equal; records %s%s%s" % (
            iid, "ok" if ok else "FAIL", secs, ngen, len(res["generated"]),
            ", ".join(sorted({v.split(",")[0] for v in res["records"].values()})) or "none",
            ("; reads not in the manifest: " + ", ".join(res["unlisted_reads"][:3])) if res["unlisted_reads"] else "",
            ("; exit status %d, see %s.console.txt" % (proc.returncode, iid)) if proc.returncode else ""), flush=True)
    hb.stop.set()
    if "--figures" in sys.argv:
        log["figures"] = figures(run_dir)
        log_path.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
    ran = [log["items"][i["id"]] for i in items if i["id"] in log["items"]]
    bad = [i["id"] for i in items if not log["items"].get(i["id"], {}).get("ok")]
    gen = [v for r in ran for v in r["generated"].values()]
    rec = [v.split(",")[0] for r in ran for v in r["records"].values()]
    print("\nrun_all %s: %d of %d items ok in %.1f minutes. Generated files: %d of %d byte-equal. Records rewritten: "
          "%d equal, %d equal up to run fields, %d equal within 1e-9 (floating point), %d not compared (logs, pictures), "
          "%d differ as the manifest documents, %d differ."
          % (mode, len(items) - len(bad), len(items), (time.time() - state["t0"]) / 60,
             sum(v == "byte-equal" for v in gen), len(gen), rec.count("equal"), rec.count("equal-up-to-run-fields"),
             rec.count("equal-within-1e-9"), rec.count("not-compared"), rec.count("differs-as-documented"),
             rec.count("differs")))
    if bad:
        print("not ok: " + ", ".join(bad))
    if "--record" in sys.argv:
        import platform
        rec = P.REPL / "runs" / ("%s-%s-%s.json" % (mode, datetime.date.today().isoformat(), platform.system().lower()))
        rec.parent.mkdir(exist_ok=True)
        libs = subprocess.run([python, "-c", "import importlib.metadata as m, json\nd = {}\nfor k in ('numpy', 'scipy', "
                               "'highspy', 'mpmath', 'sympy', 'python-flint', 'pandas', 'matplotlib'):\n    try:\n        "
                               "d[k] = m.version(k)\n    except Exception:\n        d[k] = 'not installed'\nprint(json.dumps(d))"],
                              capture_output=True, text=True).stdout.strip()
        log.update(system=platform.system(), cpus=os.cpu_count(), libraries=json.loads(libs) if libs else {},
                   minutes=round((time.time() - state["t0"]) / 60, 1), items_ok=len(items) - len(bad),
                   items_planned=len(items), in_git_checkout=(P.ROOT / ".git").exists())
        rec.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("record written: " + P.rel(rec))
    fig_bad = "figures" in log and not log["figures"].get("ok")
    sys.exit(1 if bad or fig_bad else 0)


_TRACKED = None


def tracked_file(p: str) -> bool:
    global _TRACKED
    if _TRACKED is None:
        _TRACKED = set(P.tracked())
    return p in _TRACKED


def figures(run_dir: Path) -> dict:
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    cmd = ["pdflatex", "-interaction=nonstopmode", "-jobname=figures", "-output-directory=" + str(out),
           str(P.REPL / "figures.tex")]
    try:
        for _ in range(2):
            p = subprocess.run(cmd, cwd=P.THEORY, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        print("figures: pdflatex is not installed, the figures were not compiled")
        return dict(ok=False, reason="pdflatex not found")
    logt = (out / "figures.log").read_text(encoding="utf-8", errors="replace") if (out / "figures.log").exists() else ""
    pages = re.search(r"Output written on .*?\((\d+) pages", logt.replace("\n", ""))
    errors = len(re.findall(r"^! ", logt, re.M))
    want = dict(re.findall(r"\\csname pkgfp@([^\\]+)\\endcsname\{(\d+)\}",
                           (P.THEORY / "package-data.tex").read_text(encoding="utf-8")))
    aux = (out / "figures.aux").read_text(encoding="utf-8", errors="replace") if (out / "figures.aux").exists() else ""
    got = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{[^}]*\}\{(\d+)\}", aux))
    wrong = sorted(lab for lab, pg in want.items() if got.get(lab) != pg)
    res = dict(ok=bool(pages) and errors == 0 and not wrong, pages=int(pages.group(1)) if pages else 0, errors=errors,
               pages_not_as_printed=wrong, pdf=P.rel(out / "figures.pdf") if pages else None)
    print("figures: %s pages, %d LaTeX errors, %d floats on another page than Part II prints (%s)"
          % (res["pages"], errors, len(wrong), res["pdf"]))
    return res


if __name__ == "__main__":
    main()
