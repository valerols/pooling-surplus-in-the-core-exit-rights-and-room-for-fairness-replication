"""index_menu_merge.py: merges the parts of index_menu_axioms.py into one matrix of tests, violations and the first exact
counterexample per (index, property), and checks the cells the note proves against the tests.

Reads paper1a/results/index-menu/menu_axioms_{base3,base4,base5,n5,n7,rep}.json, writes menu_axioms_merged.json
and prints the matrix. A cell marked P (proved holds) in the note must have no violation; a cell marked R (refuted)
must have an exact counterexample in the merged file; the check fails otherwise.
Run from the Research root:  python3 paper1a/code/checks/index_menu_merge.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import NAMES, HERE, check  # noqa

OUT = os.path.join(HERE, "..", "..", "results", "index-menu")
PARTS = ["base3", "base4", "base5", "n5", "n7", "rep"]
PROPS = ["N0", "N3", "SE", "N4", "N5", "N6", "N7", "REP", "T1i", "T1ii", "QC", "T2", "QSA"]

CLAIMS = {
    "F":      "P P P P P P P P P P P P P",
    "U1":     "R R P P P R R R P P P P P",
    "U":      "R P P P P P R R P P P P P",
    "Upart":  "R P P P P P R R P P P P P",
    "Utilde": "P P P P P P P R P P P P P",
    "Anuc":   "T P P R R R R T P R P P R",
    "Acen":   "P P P R R R R P P R P P R",
    "Aworst": "P P P P R P R P P R P P P",
    "Afar":   "P P P R P P P P R R R R R",
    "D1":     "P P P P P R P P T R R R R",
    "Dinf":   "P P P P P R P P T R R R R",
    "Cov":    "P P R P R P R P P R P P P",
    "Lam":    "P P R P R P R P P P P P P",
}


def main():
    merged = {nm: {pr: dict(tests=0, violations=0, example=None, part=None) for pr in PROPS} for nm in NAMES}
    for part in PARTS:
        path = os.path.join(OUT, f"menu_axioms_{part}.json")
        d = json.load(open(path))
        for nm in NAMES:
            for pr in PROPS:
                s = d[nm][pr]
                m = merged[nm][pr]
                m["tests"] += s["tests"]; m["violations"] += s["violations"]
                if m["example"] is None and s["example"] is not None:
                    m["example"] = s["example"]; m["part"] = part
    json.dump(merged, open(os.path.join(OUT, "menu_axioms_merged.json"), "w"), indent=0)
    print("index   " + "".join(pr.rjust(11) for pr in PROPS))
    for nm in NAMES:
        cells = []
        for pr in PROPS:
            m = merged[nm][pr]
            cells.append("-" if m["tests"] == 0 else (f"X {m['violations']}/{m['tests']}" if m["violations"] else f"ok {m['tests']}"))
        print(nm.ljust(8) + "".join(c.rjust(11) for c in cells))
    fails = []
    for nm in NAMES:
        claims = CLAIMS[nm].split()
        for pr, c in zip(PROPS, claims):
            m = merged[nm][pr]
            if c in ("P", "T"):
                check(f"{nm} {pr}: claimed {c}, {m['violations']} violations in {m['tests']} tests", m["violations"] == 0 and m["tests"] > 0, fails)
            else:
                ok = m["example"] is not None
                external = (nm, pr) in {("Utilde", "REP"), ("U1", "REP")}
                check(f"{nm} {pr}: claimed R, counterexample {'found here' if ok else ('external, see the note' if external else 'MISSING')}", ok or external, fails)
    print("\nFIRST COUNTEREXAMPLES")
    for nm in NAMES:
        for pr in PROPS:
            m = merged[nm][pr]
            if m["example"] is not None:
                print(nm, pr, json.dumps(m["example"]))
    print("RESULT", json.dumps({nm: {pr: [merged[nm][pr]["tests"], merged[nm][pr]["violations"]] for pr in PROPS} for nm in NAMES}))
    print("all checks passed" if not fails else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
