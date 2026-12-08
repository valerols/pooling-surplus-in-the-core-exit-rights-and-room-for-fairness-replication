"""Independent check of a working note: an independent floating-point evaluation of the moments.

What it computes. For a sample of cells of results/tightness-pivot-certified/enclosures.jsonl, at the Chernoff
parameters stored there, the DEFINING two-dimensional integrals of
  * Mt_j (Lemma C0 of the note: M_{j,j} of Lemma 5 of a working note with the fixed split Kt),
    and also M_{j,j} itself (with K = min of the two bounds), for comparison;
  * Mmem (Lemma 7(a)) for the members of K and of K';
  * Mtwo (Lemma 7(b)),
directly from their definitions in the working note: an expectation over x = |m|, m ~ N(0, 1 + tau/n), and an
independent normal variable (S or e). It does NOT use the one-dimensional reductions of Lemmas C1 and C2, nor any
code of the note (pivotfloor_certify.py, pivotfloor_certify_check.py, pivotfloor_mgf.py). Method: nested adaptive Gauss-Kronrod
quadrature (scipy.integrate.quad, QUADPACK), the inner integral split at every kink of the integrand, the outer one
over [0, Xmax]; the integrand is written as (factor - 1) times the two densities, so that the result is M - 1
directly. Double precision, no rigorous error control: these numbers are computed, and they test the enclosures.

Output: indep_quadrature.txt (one line per moment: cell, moment, M - 1 by this script, the stored enclosure of M - 1,
the difference from its midpoint, and whether the computed value is inside the enclosure widened by 1e-12).
No random numbers. Usage: python indep_quadrature.py [--quick]
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

from scipy.integrate import quad
from scipy.special import log_ndtr
import numpy as np

P = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "indep_quadrature.txt"
SQ2 = math.sqrt(2.0)
QOPT = dict(epsabs=1e-16, epsrel=1e-12, limit=400)


def Phi(z):
    return 0.5 * math.erfc(-z / SQ2)


def G(c, a, v):
    """E exp(a (Y + c)^+), Y ~ N(0, v), by its definition split at Y = -c (closed form of each piece)."""
    sv = math.sqrt(v)
    return Phi(-c / sv) + math.exp(a * c + a * a * v / 2 + float(log_ndtr(c / sv + a * sv)))


def logG(c, a, v):
    """Log G(c; a), by logaddexp of the logs of the two pieces (no overflow)."""
    sv = math.sqrt(v)
    return float(np.logaddexp(log_ndtr(-c / sv), a * c + a * a * v / 2 + log_ndtr(c / sv + a * sv)))


def dens(y, sd):
    return math.exp(-0.5 * (y / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def nested(factor, sd_inner, inner_kinks, x_sd, inner_shift, x_shift=0.0):
    """int_0^Xmax 2 f_s(x) int (factor(x, y) - 1) f_sd(y) dy dx, the inner integral split at inner_kinks(x)."""
    B = 16 * sd_inner + inner_shift
    Xmax = 16 * x_sd + x_shift

    def inner(x):
        pts = sorted(set([-B] + [p for p in inner_kinks(x) if -B < p < B] + [B]))
        tot = 0.0
        for lo_, hi_ in zip(pts[:-1], pts[1:]):
            tot += quad(lambda y: (factor(x, y) - 1.0) * dens(y, sd_inner), lo_, hi_, **QOPT)[0]
        return 2 * dens(x, x_sd) * tot

    return quad(inner, 0.0, Xmax, **QOPT)[0]


def group(n, tau, j, lam, gam, which="Kt"):
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(j * tau * (1 - j / n))
    v = tau * (1 - 1 / j)
    a = lam * gam

    def factor(x, S):
        c = S / j - (n - 1) * x
        if which == "Kt":
            K = G(c, a, v) ** j if c < 0 else math.exp(a * j * c) * G(-c, a, v) ** j
        else:
            K = math.exp(min(j * logG(c, a, v), a * j * c + j * logG(-c, a, v)))
        return math.exp(-lam * max(S - (n - j) * x, 0.0)) * K

    return nested(factor, sig, lambda x: [(n - j) * x, j * (n - 1) * x], s, a * sig * sig)


def member(n, tau, lam, cs, co, kp):
    s = math.sqrt(1 + tau / n)
    se = math.sqrt(tau * (1 - 1 / n))
    v = tau * (1 - 1 / (n - 1))
    a = lam * co

    def factor(x, e):
        return (math.exp(lam * cs * max(-e - x, 0.0) + lam * kp * max(e - (n - 1) * x, 0.0))
                * G(e / (n - 1) - x, a, v) ** (n - 1))

    shift = (abs(lam * kp) + abs(a) + abs(lam * cs)) * se * se
    return nested(factor, se, lambda x: [-x, (n - 1) * x], s, shift, abs(lam * cs) * s * s)


def two(n, tau, k, lam, cK, b1c, b2c):
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(k * tau * (1 - k / n))
    vk = tau * (1 - 1 / k)
    vp = tau * (1 - 1 / (n - k))
    svp = math.sqrt(vp)
    a, b1, b2 = lam * cK, lam * b1c, lam * b2c

    def Qf(c, b):
        return math.exp(b * c + b * b * vp / 2) * Phi(c / svp + b * svp)

    def factor(x, S):
        u = -S / (n - k)
        p = (Qf(-u - x, b1) + Qf(u - (n - 1) * x, b2) + Phi((-u + (n - 1) * x) / svp)
             - Phi((-u - x) / svp))
        return G(-S / k - x, a, vk) ** k * p ** (n - k)

    return nested(factor, sig, lambda x: [-k * x], s, (a + b2) * sig * sig)


def main(argv):
    enc = {(e["n"], e["T"], e["tau"]): e for e in
           (json.loads(l) for l in (P / "results/tightness-pivot-certified/enclosures.jsonl").read_text().splitlines()
            if l.strip())}
    cells = [(10, 8760, "1/16"), (40, 8760, "1/16"), (15, 2000, "1/16"), (10, 2000, "1"), (40, 4000, "1")]
    if "--quick" in argv:
        cells = cells[:1]
    lines = ["Independent nested Gauss-Kronrod evaluation of the defining 2-d integrals (computed, double precision).",
             "Columns: cell, moment, M - 1 (this script), stored enclosure of M - 1 [lo, hi], (this - midpoint),",
             "inside the enclosure widened by 1e-12 on each side.", ""]
    worst = {"group": 0.0, "member": 0.0, "two": 0.0}
    outside = 0
    t0 = time.time()
    for (n, T, taus) in cells:
        e = enc[(n, T, taus)]
        tau = float(Fraction(taus))
        k = e["k"]
        gam = float(Fraction(e["gamma"]))
        rho = float(Fraction(e["rho"]))
        W = n + k
        aK = 2 * k / W
        sizes = sorted(int(j) for j in e["groups"])
        if n > 15:
            sizes = sorted(set([2, 3, n // 2, n - 2, n - 1]))
        todo = []
        for j in sizes:
            d = e["groups"][str(j)]
            todo.append(("group", f"Mt_{j}", lambda d=d, j=j: group(n, tau, j, d["lam"], gam), d["M_minus_1"]))
        d = e["member_K"]
        todo.append(("member", "Mmem K", lambda d=d: member(n, tau, d["lam"], 1 - 2 / W, -2 / W, gam), d["M_minus_1"]))
        d = e["member_Kc"]
        todo.append(("member", "Mmem K'", lambda d=d: member(n, tau, d["lam"], -(1 - 1 / W), 1 / W, -gam),
                     d["M_minus_1"]))
        d = e["two"]
        todo.append(("two", "Mtwo", lambda d=d: two(n, tau, k, d["lam"], rho * (1 - aK), -rho * aK, 1.0),
                     d["M_minus_1"]))
        for kind, name, fn, (lo, hi) in todo:
            val = fn()
            lo_, hi_ = float(lo), float(hi)
            mid = (lo_ + hi_) / 2
            ins = lo_ - 1e-12 <= val <= hi_ + 1e-12
            outside += not ins
            worst[kind] = max(worst[kind], abs(val - mid))
            lines.append(f"tau={taus:>4} n={n:>2} T={T:>4} {name:>8}: {val:+.15e}  [{lo_:+.15e}, {hi_:+.15e}]"
                         f"  diff {val - mid:+.1e}  inside {ins}")
            print(lines[-1], flush=True)
        j = sizes[len(sizes) // 2]
        d = e["groups"][str(j)]
        vmin = group(n, tau, j, d["lam"], gam, which="min")
        vkt = group(n, tau, j, d["lam"], gam)
        lines.append(f"tau={taus:>4} n={n:>2} T={T:>4}  M_{j},{j} with K = min: {vmin:+.15e}; with Kt: {vkt:+.15e};"
                     f" difference {vkt - vmin:+.1e}")
        print(lines[-1], flush=True)
    lines += ["", f"largest |this - midpoint|: groups {worst['group']:.1e}, members {worst['member']:.1e}, "
                  f"two-sided {worst['two']:.1e}; outside the widened enclosure: {outside}",
              f"seconds {time.time() - t0:.0f}"]
    if "--quick" not in argv:
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(lines[-2])


if __name__ == "__main__":
    main(sys.argv)
