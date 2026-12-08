"""Reproducibility record for the tightness light core cell n = 40, theta = 100 (10 reps), and for the two derived steps.

Run from paper1a/code (one command per line):
    python ../results/tightness-light-n40-theta100/repro.py summary      # sims/verify_tightness_light.py --summary --core
    python ../results/tightness-light-n40-theta100/repro.py inventory    # checks/computational_inventory.py
    python ../results/tightness-light-n40-theta100/repro.py env          # rewrites environment.json
    python ../results/tightness-light-n40-theta100/repro.py provenance   # rewrites data_provenance.json
Each of the first two appends a start and an end entry to the "events" list of run_manifest.json. Both are deterministic and read only the
saved records (seed null, not resumable, seconds).

The cell itself is rerun (about 67 hours on 12 workers of a 24-core PC; cases one at a time, each on all workers) with
    cd sims
    python verify_tightness_light.py --core 12 --n 40 --theta 100
It appends to results/verify_tightness_light_core.jsonl and skips the reps already there, so a rerun needs those rows removed
first (or NB output redirected). Instance seeds [20261012, 14, 40, 100, rep], rep = 0..9.
"""
from __future__ import annotations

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
CODE = PAPER / "code"
RES = PAPER / "results"
MANIFEST = HERE / "run_manifest.json"
JSONL = RES / "verify_tightness_light_core.jsonl"
STEPS = {
    "summary": dict(cwd=CODE / "sims", args=["verify_tightness_light.py", "--summary", "--core"],
                    script=CODE / "sims" / "verify_tightness_light.py",
                    inputs=["results/verify_tightness_light_core.jsonl", "results/verify_tightness_light_pilot.jsonl"],
                    outputs=["results/verify_tightness_light_core_summary.json", "results/verify_tightness_light_core_summary.txt"]),
    "inventory": dict(cwd=CODE, args=["checks/computational_inventory.py"],
                      script=CODE / "checks" / "computational_inventory.py",
                      inputs=["results/verify_tightness_light_core.jsonl", "results/INDEX.md"],
                      outputs=["results/computational_inventory.json", "theory/comp-record-data.tex"]),
}


def utc(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def git(*a):
    try:
        return subprocess.run(["git", *a], cwd=PAPER, capture_output=True, text=True, check=True).stdout
    except Exception:
        return None


def git_state():
    lines = [l for l in (git("status", "--porcelain") or "").splitlines() if l.strip()]
    return {"commit": (git("rev-parse", "HEAD") or "").strip() or None,
            "branch": (git("rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None,
            "dirty": bool(lines), "modified_or_untracked": lines}


def versions():
    v = {"python": platform.python_version(), "os": platform.platform()}
    for m in ("numpy", "scipy", "highspy"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    return v


def cell_rows():
    return sum(1 for l in open(JSONL) if l.strip() and (lambda d: d.get("n") == 40 and d.get("theta") == 100)(json.loads(l)))


def step(name):
    s = STEPS[name]
    cmd = [sys.executable, *s["args"]]
    rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    def log(entry):
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        m["events"].append(entry)
        MANIFEST.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    if True:
        t0 = time.time()
        log({"run_id": rid, "event": "start", "step": name, "command": " ".join(cmd),
                            "cwd": str(s["cwd"].relative_to(PAPER.parent)), "start_utc": utc(t0), "seed": None,
                            "deterministic": True, "resumable": False, "solver": None, "threads": 1,
                            "versions": versions(), "git": git_state(), "script_sha256": sha(s["script"]),
                            "inputs_sha256": {i: sha(PAPER / i) for i in s["inputs"]},
                            "outputs_sha256_before": {o: sha(PAPER / o) for o in s["outputs"]},
                            "rows_before": {"cell_n40_theta100": cell_rows()}})
        p = subprocess.run(cmd, cwd=s["cwd"], capture_output=True, text=True)
        t1 = time.time()
        log({"run_id": rid, "event": "end", "step": name, "start_utc": utc(t0), "end_utc": utc(t1),
                            "duration_s": round(t1 - t0, 3), "exit_status": p.returncode,
                            "rows_after": {"cell_n40_theta100": cell_rows()},
                            "outputs_sha256": {o: sha(PAPER / o) for o in s["outputs"]},
                            "stdout_tail": p.stdout[-4000:], "stderr_tail": p.stderr[-4000:]})
    print(p.stdout[-3000:], p.stderr[-2000:], f"\n{name}: exit {p.returncode}, {t1 - t0:.1f} s", sep="")
    return p.returncode


def env():
    e = {"recorded_utc": utc(), "machine": platform.node(), **versions(), "cores": os.cpu_count(), "git": git_state(),
         "note": "Environment of the derived steps (summary, inventory), run on the Linux VM of a desktop computer. The cell "
                 "itself ran on the PC (Windows, 24 cores); its environment was not recorded by the runner. See README."}
    (HERE / "environment.json").write_text(json.dumps(e, indent=1) + "\n")
    return 0


def provenance():
    rel = "results/verify_tightness_light_core.jsonl"
    d = {"recorded_utc": utc(), "git_commit": git_state()["commit"],
         "data": "Simulated only: no household or external data. Equal-type Gaussian model of verify_tightness_light.py "
                 "(z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, 0.25^2), price gap 1, no storage, needs weights "
                 "i.i.d. uniform on {1, 2}), n = 40, T = round(100 * 40^1.5) = 25298.",
         "seeds": {"master": 20261012, "tag": 14, "instance": "[20261012, 14, 40, 100, rep], rep = 0..9"},
         "files": [{"path": rel, "sha256": sha(PAPER / rel), "bytes": (PAPER / rel).stat().st_size,
                    "rows_total": sum(1 for l in open(PAPER / rel) if l.strip()), "rows_cell_n40_theta100": cell_rows(),
                    "written_by": "sims/verify_tightness_light.py --core (append-only; one line per finished rep)"},
                   {"path": "results/verify_tightness_light_core_heartbeat.txt",
                    "sha256": sha(RES / "verify_tightness_light_core_heartbeat.txt"),
                    "note": "progress log of the runner; the source of the cell's start and end times"}]}
    (HERE / "data_provenance.json").write_text(json.dumps(d, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "summary"
    sys.exit({"summary": lambda: step("summary"), "inventory": lambda: step("inventory"), "env": env,
              "provenance": provenance}[c]())
