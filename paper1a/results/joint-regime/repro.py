r"""repro.py: regenerates the record of the study of approach, approach, the joint regime and logs each run in run_manifest.json.

Usage (from the repository root):
    python paper1a/results/joint-regime/repro.py run <step> [workers]      step in: exactness, stored, scaling, variance, all
    python paper1a/results/joint-regime/repro.py env                       writes environment.json

Steps (scripts in paper1a/code/checks):
    exactness   jointregime_exactness.py   -> exactness.txt, exactness.json                    about 2 minutes on 4 cores
    stored      jointregime_stored.py      -> stored_ventures.jsonl, stored.txt, stored.json    about 4 minutes on 4 cores
                (the pre-registered comparison; rows already in stored_ventures.jsonl are skipped)
    scaling     jointregime_scaling.py     -> scaling.txt, scaling.json                         about 6 minutes on 4 cores
    variance    jointregime_variance.py    -> variance.txt                                      about half a minute
Each run appends a start entry and an end entry to run_manifest.json: command, UTC times, duration, exit status,
SHA-256 of the scripts and of the outputs, versions, git commit.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CHECKS = REPO / "paper1a" / "code" / "checks"
sys.path.insert(0, str(CHECKS))
import jointregime_common as c

STEPS = {
    "exactness": ("jointregime_exactness.py", ["exactness.txt", "exactness.json"]),
    "stored": ("jointregime_stored.py", ["stored_ventures.jsonl", "stored.txt", "stored.json"]),
    "scaling": ("jointregime_scaling.py", ["scaling.txt", "scaling.json"]),
    "variance": ("jointregime_variance.py", ["variance.txt"]),
}
INPUTS = ["verify_tightness_light_pilot.jsonl", "verify_tightness_light_core.jsonl", "verify_tightness_light_ext.jsonl"]


def append(entry):
    path = HERE / "run_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    data.append(entry)
    c.write_json(path, data)


def run(step, workers):
    script, outs = STEPS[step]
    cmd = [sys.executable, str(CHECKS / script), str(workers)]
    scripts = {s: c.sha256(CHECKS / s) for s in ("jointregime_common.py", script)}
    inputs = {f: c.sha256(c.RESULTS / f) for f in INPUTS} if step in ("stored", "scaling") else {}
    append(dict(event="start", step=step, command=" ".join(["python", f"paper1a/code/checks/{script}", str(workers)]),
                utc=c.utc_now(), scripts_sha256=scripts, inputs_sha256=inputs, versions=c.versions(),
                git_commit=c.git_commit(), master_seed=c.MASTER, workers=workers))
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(CHECKS), stdout=subprocess.DEVNULL)
    append(dict(event="end", step=step, utc=c.utc_now(), seconds=round(time.perf_counter() - t0, 1),
                exit_status=res.returncode,
                outputs_sha256={o: c.sha256(HERE / o) for o in outs if (HERE / o).exists()}))
    return res.returncode


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "env":
        c.write_json(HERE / "environment.json", dict(written=c.utc_now(), **c.versions(), git_commit=c.git_commit(),
                                                      threads="BLAS threads set to 1; processes as given"))
        return
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        print(__doc__)
        return
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    steps = list(STEPS) if sys.argv[2] == "all" else [sys.argv[2]]
    for s in steps:
        code = run(s, workers)
        print(s, "exit", code, flush=True)


if __name__ == "__main__":
    main()
