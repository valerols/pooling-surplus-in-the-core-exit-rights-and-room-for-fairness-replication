"""run_all.py: the master script of the package, at the top for convenience.

It runs paper1a/replication/run_all.py with the same arguments:
    python run_all.py --mode smoke | quick | full   [--item ID] [--figures] [--resume] [--record]
See README.pdf, Section 6.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "paper1a" / "replication" / "run_all.py"), run_name="__main__")
