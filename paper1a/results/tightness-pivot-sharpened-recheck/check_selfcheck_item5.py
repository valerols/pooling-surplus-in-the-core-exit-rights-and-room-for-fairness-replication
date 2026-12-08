r"""check_selfcheck_item5.py (independent check): Section 10, item 5 of the note says the exact moment lowers T log M at j = 2
from -11.32 to -12.40 at n = 10, T = 8,760, tau = 1/16, gamma = 0.644 (a test run, not in the record). The recheck's own
quadrature (recheck_moments.py), minimised over the Chernoff parameter on a grid, computed in floating point.
Usage: python check_selfcheck_item5.py  (writes check_selfcheck_item5.txt)"""
import math
from pathlib import Path

import numpy as np

import recheck_moments as am

n, T, tau, gam = 10, 8760, 1 / 16, 0.644
L = []
for fac in ("Kt", "K2"):
    best = min((T * math.log1p(am.M2m1(n, tau, lam, gam, fac, P=12, PX=(40, 30))[0]), lam)
               for lam in np.linspace(1.0, 6.0, 51))
    L.append(f"{fac}: min over lam of T log M_2 = {best[0]:.3f} at lam {best[1]:.2f}")
L.append(f"K2 at lam 3.10 (the Kt optimum): T log M_2 = {T * math.log1p(am.M2m1(n, tau, 3.10, gam, 'K2')[0]):.3f}")
print("\n".join(L))
(Path(__file__).resolve().parent / "check_selfcheck_item5.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
