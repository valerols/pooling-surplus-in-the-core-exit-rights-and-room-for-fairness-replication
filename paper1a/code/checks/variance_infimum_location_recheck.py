"""Floating-point recheck of where the infimum that defines theta_var sits (Proposition 33(d) (prop:variances-sharp(d))).

What it computes, in double precision with scipy quadrature (computed, not certified):
  * J_1 = J_psi(1), J_2 = lim_{r->0} J_psi(r)/r^2, m_crit = J_1/(2 J_2 ln 2) and K_crit, the root above one of
    (K + 1)^2/(4K) = m_crit;
  * for two-point laws Lambda*_{a,b} with mean one, the minimum over a grid of overlaps r in (0, 1) of
    I(r)/J_psi(r) divided by t* = ln 2/J_1 (a value above one means the infimum sits at r = 1 on that grid):
      - the staircase intervals [l, 5.8 l] for l = 5.8^(-j/40), j = 0..40 (a coarse version of the certificate's 600 steps),
      - the minority law with ratio K for K = 5.80, 5.83, 5.84 and 5.90 (one member in K + 1 with the large variance),
      - equal masses at 1 -+ a for a = 0.80 and 0.81;
  * the portmanteau step of the proof (Step 5): for random relative variances l_i = s_i^2/mean(s^2) with
    s_i^2 in [1, 5.8], the ratio max l / min l is at most 5.8 at every size.

How to run: python code/checks/variance_infimum_location_recheck.py (from paper1a). About two minutes.
Reads nothing. Writes results/variance-infimum-location-recheck/recheck.json. Master seed 20261207 (only the
last check draws random numbers).
"""
import json
import math
import os
import platform
import sys
import time

import numpy as np
import scipy
from scipy import integrate, optimize, special

SEED = 20261207
LN2 = math.log(2.0)


def P(k):
    return special.erf(k / math.sqrt(2.0))


def x_of(k, r):
    """P_2(k, r)/P(k)^2 - 1 through Plackett's identity for the square."""
    if r == 0.0:
        return 0.0
    f = lambda u: math.exp(-k * k / (1 + math.sin(u))) - math.exp(-k * k / (1 - math.sin(u)))
    val, _ = integrate.quad(f, 0.0, math.asin(r), limit=200)
    return (val / math.pi) / P(k) ** 2


def J_psi(r):
    if r >= 1.0:
        g = lambda k: -math.log(P(k))
    else:
        g = lambda k: math.log1p(x_of(k, r))
    a, _ = integrate.quad(g, 0.0, 1.0, limit=200)
    b, _ = integrate.quad(g, 1.0, 12.0, limit=200)
    return 2.0 * (a + b)


def J2():
    vals = []
    for r in (1e-2, 5e-3):
        vals.append(J_psi(r) / r ** 2)
    return vals[1] + (vals[1] - vals[0]) / 3.0


def I_two_point(r, a, b):
    p = (b - 1.0) / (b - a)
    obj = lambda y: -(y * r - p * math.log(math.cosh(y * a)) - (1 - p) * math.log(math.cosh(y * b)))
    hi = 50.0 / min(a, 1.0)
    res = optimize.minimize_scalar(obj, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-12})
    return -res.fun


def main():
    t0 = time.time()
    J1 = J_psi(1.0)
    j2 = J2()
    tstar = LN2 / J1
    mcrit = J1 / (2 * j2 * LN2)
    kcrit = (2 * mcrit - 1) + math.sqrt((2 * mcrit - 1) ** 2 - 1)
    rgrid = np.concatenate([np.linspace(0.01, 0.9, 90), np.linspace(0.905, 0.995, 19)])
    Jgrid = {float(r): J_psi(float(r)) for r in rgrid}

    def min_ratio(a, b):
        best, where = float("inf"), None
        for r, J in Jgrid.items():
            q = I_two_point(r, a, b) / J / tstar
            if q < best:
                best, where = q, r
        m = a + b - a * b
        lim0 = 1.0 / (2 * m * j2 * tstar)
        return min(best, lim0), where if best <= lim0 else 0.0

    out = {"J1": J1, "J2": j2, "m_crit": mcrit, "K_crit": kcrit, "staircase": [], "minority": [], "equal_masses": []}
    K0 = 5.8
    for j in range(41):
        l = K0 ** (-j / 40.0)
        a, b = l, max(K0 * l, 1.0)
        if a >= 1.0 or b <= 1.0:
            a, b = min(a, 1.0 - 1e-9), max(b, 1.0 + 1e-9)
        q, r = min_ratio(a, b)
        out["staircase"].append({"l": l, "min_ratio_over_tstar": q, "at_r": r, "second_moment": a + b - a * b})
    for K in (5.80, 5.83, 5.84, 5.90):
        a, b = (K + 1) / (2 * K), (K + 1) / 2
        q, r = min_ratio(a, b)
        out["minority"].append({"K": K, "min_ratio_over_tstar": q, "at_r": r, "second_moment": (K + 1) ** 2 / (4 * K)})
    for aa in (0.80, 0.81):
        q, r = min_ratio(1 - aa, 1 + aa)
        out["equal_masses"].append({"a": aa, "min_ratio_over_tstar": q, "at_r": r})
    rng = np.random.default_rng(SEED)
    worst = 0.0
    for n in (10, 100, 1000, 10000):
        for _ in range(200):
            s2 = rng.uniform(1.0, K0, size=n)
            l = s2 / s2.mean()
            worst = max(worst, l.max() / l.min())
    out["portmanteau_max_ratio"] = worst
    out["run"] = {"seed": SEED, "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                  "platform": platform.system(), "seconds": round(time.time() - t0, 1)}
    d = os.path.join(os.path.dirname(__file__), "..", "..", "results", "variance-infimum-location-recheck")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "recheck.json"), "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    print(f"J1 {J1:.8f} J2 {j2:.8f} m_crit {mcrit:.6f} K_crit {kcrit:.5f} t* {tstar:.6f}")
    print("staircase: smallest min ratio", min(e["min_ratio_over_tstar"] for e in out["staircase"]),
          "largest second moment", max(e["second_moment"] for e in out["staircase"]))
    for e in out["minority"] + out["equal_masses"]:
        print(e)
    print("portmanteau max ratio", worst)


if __name__ == "__main__":
    main()
