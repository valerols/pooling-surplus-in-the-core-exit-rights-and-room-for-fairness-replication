"""repro.py: reruns the checks of general-market and compares them with the record.

Usage (from the repository root): python3 paper1a/results/general/repro.py run
Deterministic (master seed 20261123 in the script). About twenty minutes on two cores. No data is read.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parents[1] / "code" / "checks" / "check_general.py"
PARTS = ["identities", "pilimit", "slack", "budget"]


def close(a, b, tol=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return a == b


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "run":
        print(__doc__)
        return 0
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for part in PARTS:
            subprocess.run([sys.executable, str(SCRIPT), part, tmp], check=True)
            new = json.load(open(Path(tmp) / f"general_{part}.json"))["records"]
            old = json.load(open(HERE / f"general_{part}.json"))["records"]
            same = close(new, old, 1e-6)
            print(f"{part}: {'matches the record' if same else 'DIFFERS from the record'}")
            bad += not same
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
