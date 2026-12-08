r"""recheck_linear_bound.py: independent floating-point independent check of results/linear_bound_certified.json (independent check of the
linear-bound certificate). Checks, for every certified cell: (1) the cells are binary, ordered, and cover
[2^-14, 1 - 2^-14] without gaps or overlaps; (2) the certified lower bound on R is not above the floating-point value of R at
the same (c(b), lambda) (relative tolerance 1e-9; lambda = 0 uses R = J_Phi / c(b)); the largest relative gap measures how
conservative the certified bound is; (3) the recorded upper bound
on max H over the cell matches H at the end nearer 1/2 (or ln 2); (4) the recorded ratio is at least Hmax/(s0 R) and
the largest ratio is the reported theta_lin. Deterministic, seed null.
  python checks/recheck_linear_bound.py      # reads results/linear_bound_certified.json, writes results/linear_bound_recheck.json
"""
import json, math, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import certify_linear_bound as L
RES = Path(__file__).resolve().parents[2] / "results"


def main():
    d = json.loads((RES / "linear_bound_certified.json").read_text()); cells = d["cell_list"]
    fr = lambda s: Fraction(*map(int, s.split("/")))
    A = [fr(c["a"]) for c in cells]; B = [fr(c["b"]) for c in cells]
    lo, hi = Fraction(1, 2 ** 14), 1 - Fraction(1, 2 ** 14)
    cover = A[0] == lo and B[-1] == hi and all(B[i] == A[i + 1] for i in range(len(cells) - 1)) and all(a < b for a, b in zip(A, B))
    JPhi = float(d["JPhi_lower"].split("+/-")[0].strip("[ "))
    worst_rel, bad = 0.0, []
    for c, a, b in zip(cells, A, B):
        cb = math.sqrt(float(b) / (1 - float(b))); lam = float(c["lam"])
        Rf = JPhi / cb if lam == 0 else L.R_float(cb, lam)
        rel = (Rf - c["R_lower"]) / Rf
        hm = L.H(float(b)) if b <= Fraction(1, 2) else (L.H(float(a)) if a >= Fraction(1, 2) else math.log(2))
        ok = (rel >= -1e-9) and abs(hm - c["Hmax_upper"]) <= 1e-12 and c["ratio_upper"] >= hm / (L.S0 * c["R_lower"]) - 1e-12
        worst_rel = max(worst_rel, rel)
        if not ok: bad.append(dict(cell=[c["a"], c["b"]], rel=rel, hm=hm, rec=c["Hmax_upper"]))
    top = max(c["ratio_upper"] for c in cells)
    out = dict(cells=len(cells), cover=bool(cover), lambda_zero_cells=sum(c["lam"] == "0" for c in cells),
               widths=sorted({str(b - a) for a, b in zip(A, B)}), max_relative_gap_R=worst_rel, failures=bad,
               max_ratio=top, matches_reported=(max(top, 1.0) == d["theta_lin_upper"]))
    (RES / "linear_bound_recheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "failures"}), "failures:", len(bad))


if __name__ == "__main__":
    sys.exit(main())
