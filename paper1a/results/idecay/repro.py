"""Reproduce the double-counting decay record (results/idecay/).

Usage, from Research/paper1a/code:
    python ../results/idecay/repro.py            # rerun checks/make_idecay.py on the pinned commit and compare outputs
The run is deterministic: the instances are regenerated from the seeds stored in the r13 records, the bootstrap seeds
are fixed, and no solver is called. The comparison checks idecay.jsonl and summary.json byte for byte against the
SHA-256 recorded in the last entry of run_manifest.json.
"""
import hashlib, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / "code"
last = json.loads((HERE / "run_manifest.json").read_text())[-1]
before = {k: v for k, v in last["outputs_sha256"].items() if not k.endswith(".tex")}
subprocess.run([sys.executable, "checks/make_idecay.py", "--commit", last["git_commit"]], cwd=CODE, check=True)
repo = HERE.parents[2]
bad = [k for k, v in before.items() if hashlib.sha256((repo / k).read_bytes()).hexdigest() != v]
print("reproduced byte for byte" if not bad else f"differs: {bad}")
sys.exit(1 if bad else 0)
