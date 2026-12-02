"""repro.py: regenerates every output of the record paper1a/results/floored-exit-costs/.

Run from paper1a/code:  python ../results/floored-exit-costs/repro.py
It runs, in order: checks/costfloor_small.py (about 75 s), checks/costfloor_limit.py (about 40 s),
checks/costfloor_model.py --mode table, --mode run (about 7 minutes on 4 cores), --mode analyze.
All seeds derive from the master seed 20261117 (costfloor_lib.MASTER_SEED), so the outputs are reproduced up to the
solver's choice among tied optimal anchors and collections, which changes no reported budget beyond 1e-7.
"""
import os
import subprocess
import sys

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")
STEPS = [["checks/costfloor_small.py"], ["checks/costfloor_limit.py"],
         ["checks/costfloor_model.py", "--mode", "table"], ["checks/costfloor_model.py", "--mode", "run"],
         ["checks/costfloor_model.py", "--mode", "analyze"]]

if __name__ == "__main__":
    for step in STEPS:
        print(">>", " ".join(step), flush=True)
        subprocess.run([sys.executable] + step, cwd=CODE, check=True)
