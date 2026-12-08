r"""repro.py: reproducibility records of the study, the law of approach at fixed membership.

Version-controlled in paper1a/results/fixed-n-approach/. Run from the repository root.
  python paper1a/results/fixed-n-approach/repro.py run <step> [workers]
        runs one step and appends a `start` and an `end` entry to run_manifest.json (one JSON object per line):
        command, UTC times, duration, exit status, SHA-256 of the script, of the inputs and of the outputs, versions,
        threads, git commit and the list of modified files, and the seeds statement.
        Steps: small_cases, structure, predict, direct_main, direct_tau1, gaps, and direct_long (a desktop computer).
  python paper1a/results/fixed-n-approach/repro.py adopt <step> <exit status>
        records a run that was made by calling the script directly: the times are read from the output's own
        `timing` field, and the entry says so.
  python paper1a/results/fixed-n-approach/repro.py env          -> environment.json (overwritten)
  python paper1a/results/fixed-n-approach/repro.py provenance   -> data_provenance.json (overwritten)
  python paper1a/results/fixed-n-approach/repro.py log          -> run_log.md, rebuilt from the manifest
  python paper1a/results/fixed-n-approach/repro.py compare <step> <git revision>
        compares the current outputs of a step with those of a revision, ignoring the fields that record the time,
        the machine and the commit. It prints whether the numbers are identical (the determinism check).
Every run is deterministic given the master seed 20261116: each random stream is numpy's default_rng with a seed
list written in the scripts' docstrings and in the outputs. Each worker process uses one BLAS thread.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
REPO = PAPER.parent
CHECKS = PAPER / "code" / "checks"
REL = "paper1a/results/fixed-n-approach/"
STORED = ["paper1a/results/verify_tightness_light_pilot.jsonl", "paper1a/results/verify_tightness_light_core.jsonl",
          "paper1a/results/verify_tightness_light_ext.jsonl", "paper1a/results/verify_tightness_light_ext_summary.json",
          "paper1a/results/gn_closed_form.json"]
COMMON = ["paper1a/code/checks/approach_common.py", "lib/game_small.py"]
STEPS = {
    "small_cases": dict(script="approach_small_cases.py", args=[], workers=True, inputs=COMMON,
                        outputs=["small_cases.json", "small_cases.txt"],
                        seeds="[20261116, 1, case, T] ventures; [20261116, 2, case] prediction"),
    "structure": dict(script="approach_structure.py", args=[], workers=False, inputs=COMMON[:1],
                      outputs=["structure.json", "structure.txt"], seeds="[20261116, 3, n] test profiles"),
    "predict": dict(script="approach_predict.py", args=[], workers=False, inputs=COMMON[:1] + STORED,
                    outputs=["predict.json", "predict.txt"],
                    seeds="[20261116, 4, n, 0] s_n by Monte Carlo; [20261116, 4, n, k] sigma_r"),
    "direct_main": dict(script="approach_direct_test.py", args=["--arm", "main"], workers=True, inputs=COMMON,
                        outputs=["direct_test_main.json", "direct_test_main.txt", "direct_test_main_ventures.jsonl"],
                        seeds="[20261116, 5, n, T, chunk] ventures; [20261116, 6, n, k] prediction; "
                              "[20261116, 10, n, k] separation"),
    "direct_tau1": dict(script="approach_direct_test.py", args=["--arm", "tau1"], workers=True, inputs=COMMON,
                        outputs=["direct_test_tau1.json", "direct_test_tau1.txt", "direct_test_tau1_ventures.jsonl"],
                        seeds="[20261116, 8, n, T, chunk] ventures; [20261116, 9, n, k] prediction; "
                              "[20261116, 11, n, k] separation"),
    "direct_long": dict(script="approach_direct_test.py", args=["--arm", "long"], workers=True, inputs=COMMON,
                        outputs=["direct_test_long.json", "direct_test_long.txt", "direct_test_long_ventures.jsonl",
                                 "direct_test_long_chunks.jsonl"],
                        seeds="[20261116, 12, n, T, chunk] ventures; [20261116, 6, n, k] prediction; "
                              "[20261116, 10, n, k] separation"),
    "gaps": dict(script="approach_gaps.py", args=[], workers=False, inputs=COMMON[:1], outputs=["gaps.json", "gaps.txt"],
                 seeds="[20261116, 7, n, k] and the same with a trailing 1, 2 or 3"),
}
VOLATILE = ("timing", "versions", "git_commit")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout


def versions():
    import numpy
    import scipy
    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                highs="the HiGHS bundled with scipy (scipy.optimize.linprog, method highs)",
                os=platform.platform())


def state():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def hashes(paths):
    return {p: (sha(REPO / p) if (REPO / p).exists() else None) for p in paths}


def append(entry):
    with open(HERE / "run_manifest.json", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")


def base(step, workers):
    s = STEPS[step]
    cmd = [sys.executable, str(CHECKS / s["script"])] + s["args"] + ([str(workers)] if s["workers"] else [])
    shown = "python paper1a/code/checks/" + s["script"] + "".join(" " + a for a in s["args"]) + \
            (f" {workers}" if s["workers"] else "")
    return s, cmd, dict(step=step, command=shown, seeds=s["seeds"], master_seed=20261116, deterministic=True,
                        versions=versions(), threads=dict(blas_threads_per_process=1,
                                                          worker_processes=workers if s["workers"] else 1),
                        cpu_count=os.cpu_count(), git=state(), script_sha256=sha(CHECKS / s["script"]),
                        inputs_sha256=hashes(s["inputs"]))


def run(step, workers):
    s, cmd, entry = base(step, workers)
    rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + step
    start = utc()
    append(dict(run_id=rid, event="start", start_utc=start, **entry))
    t0 = time.time()
    with open(HERE / f"console_{step}.txt", "w", encoding="utf-8", newline="\n") as f:
        proc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    dur = round(time.time() - t0, 1)
    append(dict(run_id=rid, event="end", step=step, start_utc=start, end_utc=utc(), seconds=dur,
                exit_status=proc.returncode, outputs_sha256=hashes([REL + o for o in s["outputs"]]),
                console=REL + f"console_{step}.txt"))
    print(f"{step}: exit status {proc.returncode}, {dur} s")
    return proc.returncode


def adopt(step, status):
    s, cmd, entry = base(step, 4)
    out = json.load(open(HERE / s["outputs"][0], encoding="utf-8"))
    tm = out["timing"]
    rid = tm["start_utc"].replace("-", "").replace(":", "") + "-" + step
    note = ("recorded after the run: the script was called directly, the times come from the output's own timing "
            "field, the exit status from the shell, and the git state is that of the recording, not of the run "
            f"(the output names commit {out.get('git_commit')})")
    append(dict(run_id=rid, event="start", start_utc=tm["start_utc"], note=note, **entry))
    append(dict(run_id=rid, event="end", step=step, start_utc=tm["start_utc"], end_utc=tm["end_utc"],
                seconds=tm["seconds"], exit_status=int(status), note=note,
                outputs_sha256=hashes([REL + o for o in s["outputs"]])))
    print(f"{step}: adopted")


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
    out = dict(recorded_utc=utc(), machine="Linux container container (Linux), not a desktop computer", **versions(), cpu=cpu,
               cores=os.cpu_count(), ram=ram, git=state(),
               threads="OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS are set to 1 "
                       "by approach_common.py before numpy loads; parallel steps use 4 worker processes",
               python_environment="a virtual environment outside the repository, with numpy and scipy from pip")
    json.dump(out, open(HERE / "environment.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(out, indent=1))


def provenance():
    files = []
    origin = {p: "stored simulation record of code/sims/verify_tightness_light.py (a separate run, committed earlier), read only"
              for p in STORED[:3]}
    origin[STORED[3]] = "summary of the stored simulations (a separate run), read only: the fitted g and b of model A"
    origin[STORED[4]] = "output of code/checks/check_gn_closed_form.py (a separate run), read only: the exact g(n)"
    origin["lib/game_small.py"] = "shared library, read only: the budget by a linear program, minimal balanced collections"
    for name in sorted(p.name for p in CHECKS.glob("r17_*.py")):
        origin["paper1a/code/checks/" + name] = "script of this rerun"
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.name not in ("data_provenance.json",):
            origin[REL + p.name] = "record or output of this rerun"
    for p, src in origin.items():
        q = REPO / p
        if not q.exists():
            continue
        rec = dict(path=p, sha256=sha(q), bytes=q.stat().st_size, source=src)
        if p.endswith(".jsonl"):
            rec["records"] = sum(1 for l in open(q, encoding="utf-8") if l.strip())
        files.append(rec)
    out = dict(recorded_utc=utc(), git_commit=git("rev-parse", "HEAD").strip(),
               note="No household data and no data from outside the repository are used. run_manifest.json and "
                    "run_log.md change with every run, so their hashes here are those at the time of recording.",
               files=files)
    json.dump(out, open(HERE / "data_provenance.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print(f"{len(files)} files recorded")


def log():
    entries = [json.loads(l) for l in open(HERE / "run_manifest.json", encoding="utf-8") if l.strip()]
    starts = {e["run_id"]: e for e in entries if e["event"] == "start"}
    L = ["# Run log of the study, rebuilt from run_manifest.json by `repro.py log`", ""]
    for e in entries:
        if e["event"] != "end":
            continue
        s = starts[e["run_id"]]
        L += [f"## {e['start_utc']}  {e['step']}", "", f"Run id: {e['run_id']}", "", "Command:", "", "    " + s["command"], "",
              f"Seeds: {s['seeds']} (master seed 20261116, deterministic)",
              f"Threads: one BLAS thread per process, {s['threads']['worker_processes']} worker process(es)",
              f"Start {e['start_utc']}, end {e['end_utc']}, wall clock {e['seconds']} s",
              f"Exit status: {e['exit_status']}",
              f"Git at start: {s['git']['commit']} on {s['git']['branch']}" + (" (with uncommitted files)" if s["git"]["dirty"] else ""),
              "Outputs:"]
        L += [f"- `{p}`: {h}" for p, h in e["outputs_sha256"].items()]
        if e.get("note"):
            L += ["", "Note: " + e["note"] + "."]
        L.append("")
    (HERE / "run_log.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(f"{sum(1 for e in entries if e['event'] == 'end')} runs logged")


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def compare(step, rev):
    name = STEPS[step]["outputs"][0]
    old = json.loads(git("show", f"{rev}:{REL}{name}"))
    new = json.load(open(HERE / name, encoding="utf-8"))
    same = strip(old) == strip(new)
    print(f"{step}: numbers identical to {rev}: {same}")
    return 0 if same else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        sys.exit(run(a[1], int(a[2]) if len(a) > 2 else 4))
    elif a[0] == "adopt":
        adopt(a[1], a[2])
    elif a[0] == "env":
        env()
    elif a[0] == "provenance":
        provenance()
    elif a[0] == "log":
        log()
    elif a[0] == "compare":
        sys.exit(compare(a[1], a[2]))
