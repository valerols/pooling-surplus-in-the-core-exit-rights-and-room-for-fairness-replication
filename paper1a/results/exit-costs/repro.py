r"""repro.py: runs and reproducibility records of the second study of exit-cost (the budget with exit costs).

  python repro.py run <name> [--workers W]   run one named computation and record it in run_manifest.json
  python repro.py env                        -> environment.json (overwritten: it describes the current machine and tree)
  python repro.py provenance                 -> data_provenance.json (overwritten)
  python repro.py log                        -> appends to run_log.md one entry per manifest run not yet logged
  python repro.py list                       the names and their commands

Run from this folder, with the Python that has numpy and scipy. The computations use no data set: every input is a
script under paper1a/code/checks, and every random draw comes from the master seed 20261116 through a documented
seed list that is written into each output row. run_manifest.json is append-only, one `start` and one `end` entry
per run: command, UTC times, duration, exit status, SHA-256 of the scripts and of the outputs before and after,
versions, threads, git commit and dirty list.
"""
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ROOT = PAPER.parent
CODE = PAPER / "code"
SCRIPTS = ["exitcost_lib.py", "exitcost_small.py", "exitcost_limit.py", "exitcost_transfer.py", "exitcost_model.py",
           "exitcost_analyze.py"]
MASTER = 20261116

RUNS = {
    "small": (["checks/exitcost_small.py"], ["small_exact.jsonl", "small_exact_summary.json"],
              "[20261116, family code (1 random, 2 gauss), n, replication]", False),
    "limit": (["checks/exitcost_limit.py"],
              ["limit_game.json", "limit_game_partA.jsonl", "limit_game_partB.jsonl", "limit_game_summary.md"],
              "[20261116, 3, n] for the profile 'random' only; everything else is deterministic", False),
    "transfer": (["checks/exitcost_transfer.py"], ["transfer_check.json"], "[20261116, 5, n, T, replication]", False),
    "pilot": (["checks/exitcost_model.py", "--mode", "pilot"], ["model_pilot.jsonl"],
              "[20261116, 7, n, theta, replication]", True),
    "pilot-analyze": (["checks/exitcost_analyze.py", "--mode", "pilot"], ["pilot_summary.json", "pilot_table.md"], "none", False),
    "prereg-a": (["checks/exitcost_model.py", "--mode", "prereg", "--only-n", "8", "12", "16"], ["model_prereg.jsonl"],
                 "[20261116, 8, n, theta, replication]", True),
    "prereg-b": (["checks/exitcost_model.py", "--mode", "prereg", "--only-n", "20"], ["model_prereg.jsonl"],
                 "[20261116, 8, n, theta, replication]", True),
    "prereg-analyze": (["checks/exitcost_analyze.py", "--mode", "prereg"], ["prereg_summary.json", "prereg_table.md"], "none", False),
    "pc": (["checks/exitcost_model.py", "--mode", "pc"], ["model_windows.jsonl"], "[20261116, 9, n, theta, replication]", True),
    "pc-analyze": (["checks/exitcost_analyze.py", "--mode", "pc"], ["pc_summary.json", "pc_table.md"], "none", False),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    return subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True).stdout


def versions():
    import numpy
    import scipy
    try:
        import highspy
        hv = getattr(highspy, "__version__", None)
    except Exception:
        hv = None
    return dict(python=platform.python_version(), os=platform.platform(), numpy=numpy.__version__, scipy=scipy.__version__,
                highspy=hv, solver="HiGHS as bundled with scipy.optimize.linprog(method='highs')")


def git_state():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def file_state(names):
    out = {}
    for n in names:
        p = HERE / n
        out[n] = dict(sha256=sha(p), bytes=p.stat().st_size, lines=sum(1 for _ in open(p, "rb"))) if p.exists() else None
    return out


def append_manifest(entry):
    with open(HERE / "run_manifest.json", "a", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")


def run(name, workers):
    args, outputs, seed, takes_workers = RUNS[name]
    cmd = [sys.executable] + args + (["--workers", str(workers)] if takes_workers and workers else [])
    shown = "python " + " ".join(cmd[1:])
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + name
    threads = (workers or os.cpu_count()) if takes_workers else 1
    start = dict(run_id=run_id, event="start", name=name, command=shown, cwd="paper1a/code", start_utc=utcnow(),
                 master_seed=MASTER, seeds=seed, deterministic=True, versions=versions(), threads=threads,
                 cores=os.cpu_count(), git=git_state(),
                 inputs_sha256={"code/checks/" + s: sha(CODE / "checks" / s) for s in SCRIPTS},
                 outputs_before=file_state(outputs))
    append_manifest(start)
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    pr = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True, env=env)
    dur = round(time.time() - t0, 1)
    tail = (pr.stdout or "").strip().splitlines()[-12:]
    end = dict(run_id=run_id, event="end", name=name, command=shown, start_utc=start["start_utc"], end_utc=utcnow(),
               duration_s=dur, exit_status=("success" if pr.returncode == 0 else f"failure ({pr.returncode})"),
               outputs_after=file_state(outputs), stdout_tail=tail, stderr_tail=(pr.stderr or "").strip().splitlines()[-12:])
    append_manifest(end)
    print("\n".join(tail))
    print(f"[{name}] {end['exit_status']} in {dur} s")
    return pr.returncode


def env():
    cpu = ram = None
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                cpu = l.split(":", 1)[1].strip()
                break
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal"):
                ram = l.split(":", 1)[1].strip()
                break
    except FileNotFoundError:
        cpu = platform.processor()
    out = dict(recorded_utc=utcnow(), **versions(), cpu=cpu, cores=os.cpu_count(), ram=ram, git=git_state(),
               thread_settings="OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS are set to 1 for every run; "
                               "the model runs use one process per core (--workers)",
               note="Cloud session (Linux, 4 cores). The machine name is not recorded.")
    with open(HERE / "environment.json", "w", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))


def provenance():
    made_by = {}
    for name, (args, outputs, seed, _) in RUNS.items():
        for o in outputs:
            made_by.setdefault(o, []).append(name)
    files = []
    for s in SCRIPTS:
        p = CODE / "checks" / s
        files.append(dict(path="code/checks/" + s, kind="script", sha256=sha(p), bytes=p.stat().st_size,
                          source="written in this run (rerun of exit-cost)"))
    for o in sorted(made_by):
        p = HERE / o
        if p.exists():
            files.append(dict(path="results/exit-costs/" + o, kind="output", sha256=sha(p), bytes=p.stat().st_size,
                              lines=sum(1 for _ in open(p, "rb")), created_by="repro.py run " + " / ".join(made_by[o])))
        else:
            files.append(dict(path="results/exit-costs/" + o, kind="output", sha256=None,
                              created_by="repro.py run " + " / ".join(made_by[o]), status="not present (not run here)"))
    for o in ("PREREGISTRATION.md",):
        p = HERE / o
        files.append(dict(path="results/exit-costs/" + o, kind="pre-registration", sha256=sha(p), bytes=p.stat().st_size))
    out = dict(recorded_utc=utcnow(), git_commit=git("rev-parse", "HEAD").strip(),
               data_sets="none: no household data and no external data are read",
               shared_library="lib/ is not imported; the scripts are self-contained apart from numpy and scipy",
               files=files)
    with open(HERE / "data_provenance.json", "w", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"{len(files)} files recorded")


def log():
    path = HERE / "run_log.md"
    text = path.read_text() if path.exists() else "# Run log, rerun of exit-cost (the budget with exit costs)\n"
    entries = [json.loads(l) for l in open(HERE / "run_manifest.json") if l.strip()]
    starts = {e["run_id"]: e for e in entries if e["event"] == "start"}
    added = 0
    for e in entries:
        if e["event"] != "end" or f"Run id: {e['run_id']}" in text:
            continue
        s = starts[e["run_id"]]
        lines = ["", f"## {e['start_utc'].replace('T', ' ').replace('Z', ' UTC')}", "", f"Run id: {e['run_id']}", "",
                 "Command (from paper1a/code):", "", "    " + e["command"], "",
                 f"Threads: {s['threads']}; seeds: {s['seeds']}; deterministic given the seeds",
                 f"Wall clock: {e['duration_s']} s", f"Status: {e['exit_status']}",
                 f"Git: {s['git']['commit']} ({'dirty' if s['git']['dirty'] else 'clean'})", "Outputs:"]
        for o, st in e["outputs_after"].items():
            before = s["outputs_before"].get(o)
            lines.append(f"- {o}: " + ("missing" if st is None else f"{st['lines']} lines, SHA-256 {st['sha256']}")
                         + ("" if before is None else f" (before: {before['lines']} lines)"))
        lines.append("Last lines of the output:")
        lines += ["    " + t for t in e["stdout_tail"]]
        if e["stderr_tail"]:
            lines.append("Last lines of the error stream:")
            lines += ["    " + t for t in e["stderr_tail"]]
        text += "\n".join(lines) + "\n"
        added += 1
    with open(path, "w", newline="\n") as f:
        f.write(text)
    print(f"{added} entries added to run_log.md")


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "env", "provenance", "log", "list"):
        print(__doc__)
        sys.exit(2)
    if a[0] == "list":
        for name, (args, outputs, seed, _) in RUNS.items():
            print(f"{name:15s} python {' '.join(args)}   -> {', '.join(outputs)}")
    elif a[0] == "run":
        workers = int(a[a.index("--workers") + 1]) if "--workers" in a else None
        sys.exit(run(a[1], workers))
    elif a[0] == "env":
        env()
    elif a[0] == "provenance":
        provenance()
    else:
        log()


if __name__ == "__main__":
    main()
