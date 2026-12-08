"""fullcheck_thresholds_A.py: the constants and the threshold on T of Theorem 15 (thm:gen-floor), evaluated (computed, in
floating point) at explicit parameters (recheck part 1 (ii)). No randomness.

Parameter sets:
  "gauss(tau)": the two-sided one-type Gaussian benchmark of 1A (Proposition 60 (prop:tight)): a_t ~ N(0, 1), eps ~ N(0, tau), b = 0,
     K_t = 2, which is Assumption 6 (ass:general) with H_t the whole space; mu_4 = 3, f_1 = phi(0), a_f the least value (G5) allows,
     f_0 = phi(a_f), m = E|a| + sigma >= E|z|, m_2 = 3(1 + tau) >= E z^2 (the bounds of the proof of Theorem 7 (thm:floor)),
     valuations unbounded.
  "three inputs": the models of fullcheck_models.py (K3 with hb = 0 and 0.02, K3low, K2prod), valuations bounded by y_max.
For each: c = f_0 sigma_0^2/8, c_5, c_6, the floor coefficient c/(omega (m+1)) (unbounded) or c/(omega y_max)
(bounded) that Step 7 gives, the least T that Steps 5 and 6 ask for at n = 10, 50, 100, 1000 and delta = 0.05,
and the single constant C of the statement: C >= max{omega (m+1), c, (2.5 + ln 4)/c_6, 4 m_2}.
Usage: python3 fullcheck_thresholds_A.py <output.json>
"""
import json
import sys

import numpy as np
from scipy.stats import norm

from fullcheck_models import C4, T_needed, constants

OMEGA = 2.0
DELTA = 0.05
NS = (10, 50, 100, 1000)


def gauss(tau):
    s = np.sqrt(tau)
    af = 2 * s * np.sqrt(2 * C4)
    f0 = norm.pdf(af)
    f1 = norm.pdf(0)
    c = f0 * tau / 8
    c5 = 3 * f0 ** 2 / (16 * f1 * C4 ** 0.75)
    c6 = c5 * s / 8
    m = np.sqrt(2 / np.pi) + s
    m2 = 3 * (1 + tau)
    rows = []
    for n in NS:
        t5 = n * (2.5 * np.sqrt(n) + np.log(4 * n / DELTA)) / c6
        t6 = 4 * n * m2 / DELTA
        rows.append(dict(n=n, T_step5=t5, T_step6=t6, T_needed=max(t5, t6), T_over_n32=max(t5, t6) / n ** 1.5))
    Cstat = max(OMEGA * (m + 1), c, (2.5 + np.log(4)) / c6, 4 * m2)
    return dict(set=f"gauss(tau={tau})", sigma0=s, a_f=af, f0=f0, f1=f1, c=c, c5=c5, c6=c6, m=m, m2=m2,
                floor_coef_step7=c / (OMEGA * (m + 1)), C_statement=Cstat, floor_coef_statement=c / Cstat, rows=rows)


def three(model, **kw):
    cst = constants(model, omega=OMEGA, **kw)
    rows = []
    for n in NS:
        t = T_needed(cst, n, DELTA, bounded=True)
        rows.append(dict(n=n, T_needed=t, T_over_n32=t / n ** 1.5))
    Cstat = max(OMEGA * cst["ymax"], cst["c"], (2.5 + np.log(4)) / cst["c6"])
    d = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in cst.items()}
    d.update(set=f"{model} {kw}", floor_coef_step7=cst["floor_coef"], C_statement=Cstat,
             floor_coef_statement=cst["c"] / Cstat, rows=rows)
    return d


if __name__ == "__main__":
    out = [gauss(t) for t in (0.01, 0.1, 1.0)]
    out += [three("K3"), three("K3", hb=0.02), three("K3low", shift=0.8), three("K2prod")]
    for d in out:
        print(f"{d['set']:28s} a_f={d['a_f']:.3f} f0={d['f0']:.3g} c={d['c']:.3g} c6={d['c6']:.3g} "
              f"floor(Step7)={d['floor_coef_step7']:.3g} C(statement)={d['C_statement']:.3g} "
              f"floor(statement)={d['floor_coef_statement']:.3g}")
        print("     " + "  ".join(f"n={r['n']}: T>={r['T_needed']:.3g} (T/n^1.5={r['T_over_n32']:.3g})"
                                for r in d["rows"]))
    with open(sys.argv[1], "w") as f:
        json.dump(dict(script="fullcheck_thresholds_A.py", omega=OMEGA, delta=DELTA, sets=out), f, indent=1, default=float)
