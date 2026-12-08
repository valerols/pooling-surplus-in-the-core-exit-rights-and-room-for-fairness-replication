"""Reproduce the check record of the independent check of the welfare note.

    python repro.py            runs the three scripts in order (about 80 seconds on 4 cores) and prints the totals

Needs numpy, scipy (HiGHS), cvxpy and clarabel. All random draws are seeded from the master seed 2026111638
(see the docstrings of recheck_limit_game.py and recheck_ventures.py); the seeds are in every record.
"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
rc = 0
for s in ("recheck_limit_game.py", "recheck_ventures.py", "recheck_summary.py"):
    print("==", s)
    rc |= subprocess.call([sys.executable, "-W", "ignore", s], cwd=here)
sys.exit(rc)
