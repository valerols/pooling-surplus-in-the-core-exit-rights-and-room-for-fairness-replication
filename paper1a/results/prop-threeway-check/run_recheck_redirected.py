"""Runs code/checks/recheck_threeway_infimum.py unchanged, but writes its recheck.json into this check record instead of
overwriting results/threeway-infimum-certificate/recheck.json (which this independent check may not write).
Run from this folder: python run_recheck_redirected.py [PROCESSES]. Deterministic, no seed."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code" / "checks"))
import recheck_threeway_infimum as A
A.OUT = HERE / "outputs" / "recheck_rerun.json"
if __name__ == "__main__":
    sys.exit(A.main())
