r"""check_rule_cell.py (independent check of a working note): the note says that in the cell n = 10, T = 4,000,
tau = 1/16 of Table 1 the rule chose theta = 1/2 "because q_K at theta = 1 exceeds its share 0.001". The recheck's own
two-dimensional quadrature of Mmem (Lemma 7(a) of the working note, from its definition), minimised over the Chernoff
parameter on a grid, gives q_K = k min_lam Mmem^T at gamma = 0.531 for theta = 1, 3/4, 1/2. Computed, not certified
(floating point); it checks a statement about the search rule, not a certified claim. No random numbers.
Usage: python check_rule_cell.py   (writes check_rule_cell.txt)
"""
import math
from pathlib import Path

import numpy as np

from recheck_moments import gl, logG

HERE = Path(__file__).resolve().parent


def Mmem_m1(n, tau, lam, cs, co, kp, P=60, q=20):
    s = math.sqrt(1 + tau / n)
    se = math.sqrt(tau * (1 - 1 / n))
    sv = math.sqrt(tau * (1 - 1 / (n - 1)))
    t, w = gl(q)
    X = 10 * s
    xe = np.concatenate([np.linspace(0, 0.5, 80), np.linspace(0.5, X, 41)[1:]])
    lo, hi = xe[:-1, None], xe[1:, None]
    h = (hi - lo) / 2
    xn, wx = (lo + h * (t + 1)).ravel(), (h * w).ravel()
    wx = wx * 2 * np.exp(-xn ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    R = 14 * se + 1
    pts = np.sort(np.stack([np.full_like(xn, -R), np.clip(-xn, -R, R), np.clip((n - 1) * xn, -R, R), np.full_like(xn, R)], 1), 1)
    E, WE = [], []
    for a in range(3):
        for p in range(P):
            l = pts[:, a] + (pts[:, a + 1] - pts[:, a]) * p / P
            r = pts[:, a] + (pts[:, a + 1] - pts[:, a]) * (p + 1) / P
            hh = (r - l) / 2
            E.append(l[:, None] + hh[:, None] * (t + 1)); WE.append(hh[:, None] * w)
    E, WE = np.concatenate(E, 1), np.concatenate(WE, 1)
    WE = WE * np.exp(-E ** 2 / (2 * se * se)) / (se * math.sqrt(2 * math.pi))
    x = xn[:, None]
    lf = lam * cs * np.maximum(-E - x, 0) + lam * kp * np.maximum(E - (n - 1) * x, 0) + (n - 1) * logG(E / (n - 1) - x, lam * co, sv)
    return float((np.expm1(lf) * WE).sum(1) @ wx)


n, T, tau, k, gam = 10, 4000, 1 / 16, 5, 0.531
W = n + k
L = []
for th in (1.0, 0.75, 0.5):
    best = min((T * math.log1p(Mmem_m1(n, tau, lam, 1 - 2 / W, -2 / W, th * gam)), lam)
               for lam in np.exp(np.linspace(math.log(0.05), math.log(20), 120)))
    L.append(f"theta {th}: min over lam of T log Mmem = {best[0]:.4f} at lam {best[1]:.3f}; q_K = k exp(.) = "
             f"{k * math.exp(best[0]):.3e} (share 0.001, rule threshold 0.98 x 0.001)")
L.append("Cross-check against the record at theta = 1/2: q_K certified upper bound in fixed.jsonl is read below.")
import json
from fractions import Fraction
for line in (HERE.parent / "tightness-pivot-sharpened" / "fixed.jsonl").read_text().splitlines():
    r = json.loads(line)
    if (r["n"], r["T"], r["tau"]) == (10, 4000, "1/16"):
        L.append(f"record: theta {r['theta']}, q_K <= {float(r['q_K_upper']):.3e} at lam_K {r['lam_K']:.3f}")
print("\n".join(L))
(HERE / "check_rule_cell.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
