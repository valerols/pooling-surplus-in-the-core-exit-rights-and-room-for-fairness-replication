"""Runs the three independent check scripts in turn, from this folder. Exit code 0 means 0 failed checks in all three."""
import subprocess, sys
codes = [subprocess.call([sys.executable, f]) for f in ("recheck_general.py", "recheck_limit.py", "recheck_transfer.py")]
sys.exit(max(codes))
