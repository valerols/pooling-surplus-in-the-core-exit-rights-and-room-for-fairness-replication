"""Folder layout. The scripts live in Research/paper1a/code; results in Research/paper1a/results; LaTeX tables and
macros go to Research/paper1a/theory; derived data go to Research/Datasets/needs_budget_solution (left out of git)."""
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
RESEARCH = ROOT.parent
IDEAL = RESEARCH / "Datasets" / "Edinburgh DataShare" / "DS_10283_3647"
INPUTS = RESEARCH / "Datasets" / "needs_budget_solution" / "inputs"
OTHER_DATA = INPUTS / "Romania_2026_Bucharest_2025"
OTHER_RESULTS = INPUTS / "earlier_solution"
DATA = RESEARCH / "Datasets" / "needs_budget_solution"
IDEAL_PREPARED = RESEARCH / "Datasets" / "ideal-prepared"


def ideal_prepared(name):
    """The path of a prepared IDEAL file, with a clear error naming the folder when it is missing."""
    f = IDEAL_PREPARED / name
    if not f.exists():
        raise FileNotFoundError(f"{name} is not in {IDEAL_PREPARED}. The prepared IDEAL files are not in git: they live in "
                                f"Datasets/ideal-prepared/ on a desktop computer (paper1a/README.md says how to prepare them).")
    return f


TOWNSEND = RESEARCH / "Datasets" / "Townsend Thai Monthly Survey"
TOWNSEND_OUT = TOWNSEND / "_prepared"
RESULTS = ROOT / "results"
TEX = ROOT / "theory"
for _d in (RESULTS, TEX):
    _d.mkdir(parents=True, exist_ok=True)


def committed_macro(texfile, name):
    """The value of \\name in a generated macro file of theory/ as it stands, for a generator run without the household
    files (a Linux container): the few macros that need them keep their committed value, and the generator says so. Raises KeyError when the macro is not in the file."""
    import re
    m = re.search(r"\\newcommand\{\\" + re.escape(name) + r"\}\{(.*)\}\s*$", (TEX / texfile).read_text(encoding="utf-8"),
                  re.M)
    if not m:
        raise KeyError(f"\\{name} is not in {texfile}")
    return m.group(1)
