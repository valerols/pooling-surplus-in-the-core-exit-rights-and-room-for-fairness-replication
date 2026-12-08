r"""recheck_certify.py: independent re-enclosure, for the independent check of a working note, of theta_4, J_{4,1}, c_erf, (N1) and
(N2). Written by the independent checker; it imports nothing from the author's scripts.

Independent formula for p_4. For four independent standard normals and c > 0, p_4(c) = Pr(max_j (G_j - Gbar) <= c)
= sqrt(8 pi) f_c^{*4}(0) with f_c = phi 1{y <= c} (the density argument: G - Gbar is independent of sum G). The
two-fold convolution is, by completing the square, f_c^{*2}(x) = e^{-x^2/4} erf(c - x/2)/(2 sqrt pi) for x <= 2c and 0
otherwise, so f_c^{*4}(0) = int f^{*2}(x) f^{*2}(-x) dx and

    p_4(c) = (1/sqrt(2 pi)) int_{-2c}^{2c} e^{-x^2/2} erf(c - x/2) erf(c + x/2) dx,
    p_4'(c) = (4/(sqrt(2 pi) sqrt(pi))) int_{-2c}^{2c} e^{-x^2/2} e^{-(c - x/2)^2} erf(c + x/2) dx

(the boundary terms vanish because erf(0) = 0; the two terms of the derivative are equal by x -> -x). Both integrands are
entire in x, and Arb's rigorous integration (acb.integral) encloses them.

A_4 = 2 int_0^inf L, L = -ln p_4, convex and nonincreasing (Lemma C3(a) of a working note, rechecked in the
recheck). Hermite-Hadamard on each cell. Head [0, delta]: 0 <= int L <= 4 delta (ln(1/delta) + 1 + ln sqrt(2 pi))
+ 4 delta^3/24 (from p_4(c) >= (2 Phi(c/2) - 1)^4 >= (c phi(c/2))^4). Tail [C, inf): 1 - p_4(c) <= 4 (1 - Phi(2c/sqrt 3))
(union bound, G_j - Gbar has variance 3/4), -ln(1 - x) <= 2x for x <= 1/2, int_u^inf (1 - Phi) <= phi(u)/u^2.

(N2): on a cell [a, b] in c, with L'(a) enclosed directly: |L'(c)| <= |L'(a)| for c >= a (convexity),
e^{L(c)} <= e^{L(a)}, c <= b, so A <= (1/2 - 3 r0/2) b^2 L'(a)^2/9 + r0 (e^{L(a)} - 1); B is increasing in kappa, so
B <= B(2b/3) on the cell. The cell bound is h min(supA, supB). Below the first cell only B. Beyond C:
|L'(c)| <= p_4'(c)/p_4(C) <= 4 (2/sqrt 3) phi(2c/sqrt 3)/p_4(C) (density of a maximum <= sum of the densities), and
e^L - 1 <= 4 (1 - Phi(2c/sqrt 3))/p_4(C).

Run: python3 recheck_certify.py [processes]     Out: recheck_certified.json next to this script.
"""
import json, sys, time, math
from multiprocessing import Pool
from pathlib import Path
from flint import arb, acb, ctx

PREC = 96
OUT = Path(__file__).resolve().parent


def P_and_dP(c, deriv):
    ctx.prec = PREC
    c = arb(c)
    ca = acb(c)
    f = lambda x, an: (-(x * x) / 2).exp() * (ca - x / 2).erf() * (ca + x / 2).erf()
    sq = (2 * arb.pi()).sqrt()
    tol = arb(2) ** -80
    p = acb.integral(f, acb(-2 * c), acb(2 * c), rel_tol=tol, abs_tol=arb(0), eval_limit=10 ** 6).real / sq
    if not deriv:
        return p, None
    g = lambda x, an: (-(x * x) / 2).exp() * (-(ca - x / 2) ** 2).exp() * (ca + x / 2).erf()
    dp = acb.integral(g, acb(-2 * c), acb(2 * c), rel_tol=tol, abs_tol=arb(0), eval_limit=10 ** 6).real \
        * 4 / (sq * arb.pi().sqrt())
    return p, dp


def task(args):
    c, deriv = args
    p, dp = P_and_dP(c, deriv)
    return (c, p.str(40, radius=True, more=True), None if dp is None else dp.str(40, radius=True, more=True))


def arbs(s):
    return arb(s)


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ctx.prec = PREC
    t0 = time.time()
    pi = arb.pi()
    ln4 = arb(4).log()
    s0 = 1 / (2 * pi).sqrt()
    out = {"script": "paper1a/results/thresholdproof-c4-recheck/recheck_certify.py", "precision_bits": PREC,
           "status": "certified where marked: Arb ball arithmetic (python-flint), comparisons on balls"}

    delta = 2.0 ** -30
    ends = [delta]
    while ends[-1] < 1:
        y = ends[-1] * 1.01
        y = float(arb(y).mid().str(20, radius=False)) if False else y
        ends.append(min(y, 1.0))
    k = 256
    for i in range(1, 6 * k + 1):
        ends.append(1.0 + i / k)
    C = ends[-1]
    mids = [(a + b) / 2 for a, b in zip(ends[:-1], ends[1:])]
    nc = [0.03]
    for lo, hi, st in [(0.03, 2.0, 4000), (2.0, 4.0, 1000), (4.0, 7.0, 250)]:
        n = round((hi - lo) * st)
        for i in range(1, n + 1):
            nc.append(lo + i / st)
    nc[-1] = 7.0
    jobs = [(x, False) for x in sorted(set(ends) | set(mids))] + [(x, True) for x in nc]
    res = {}
    with Pool(procs) as pool:
        for j, (c, ps, dps) in enumerate(pool.imap(task, jobs, chunksize=16)):
            res[(c, dps is not None)] = (arb(ps), None if dps is None else arb(dps))
    out["evaluations"] = len(jobs)
    print("evaluations: %d, %.0f s" % (len(jobs), time.time() - t0), flush=True)

    L = {c: -res[(c, False)][0].log() for c in set(ends) | set(mids)}
    lo = arb(0); hi = arb(0); bad_conv = 0
    for a, b in zip(ends[:-1], ends[1:]):
        m = (a + b) / 2
        h = arb(b) - arb(a)
        lo += h * L[m]
        hi += h * (L[a] + L[b]) / 2
        if L[a] + L[b] - 2 * L[m] < 0:
            bad_conv += 1
    d = arb(delta)
    head_hi = 4 * d * ((1 / d).log() + 1 + (2 * pi).sqrt().log()) + 4 * d ** 3 / 24
    head_lo = d * L[delta]
    Ca = arb(C)
    u0 = 2 * Ca / arb(3).sqrt()
    phi_u0 = (-(u0 * u0) / 2).exp() / (2 * pi).sqrt()
    assert 4 * phi_u0 / u0 < 0.5
    tail_hi = 2 * 4 * (arb(3).sqrt() / 2) * phi_u0 / (u0 * u0)
    A_lo = 2 * (lo + head_lo)
    A_hi = 2 * (hi + head_hi + tail_hi)
    A_lo = A_lo.lower(); A_hi = A_hi.upper()
    J_lo = (2 * A_lo / 3).lower(); J_hi = (2 * A_hi / 3).upper()
    th_lo = (ln4 / (s0 * J_hi)).lower(); th_hi = (ln4 / (s0 * J_lo)).upper()
    out["A"] = {"cells": len(ends) - 1, "delta": delta, "C": C, "cells_certainly_nonconvex": bad_conv,
                "A4": [A_lo.str(15), A_hi.str(15)], "J41": [J_lo.str(15), J_hi.str(15)],
                "theta4": [th_lo.str(15), th_hi.str(15)],
                "author_A4": [6.565345, 6.565672], "author_J41": [4.376897, 4.377115],
                "author_theta4": [0.793884, 0.793925],
                "mine_inside_author": bool(J_lo >= arb("4.376897") and J_hi <= arb("4.377115")),
                "author_contains_mine_or_overlaps": bool(J_hi >= arb("4.376897") and J_lo <= arb("4.377115"))}
    print("A:", out["A"], flush=True)
    out["L_samples"] = {str(c): L[c].str(20) for c in [ends[100], ends[1000], 1.0, 2.0, 4.0, 6.5] if c in L}

    dl = arb(2) ** -20
    X = arb(10)
    f = lambda t, an: -(t.erf().log())
    midI = acb.integral(f, acb(dl), acb(X), rel_tol=arb(2) ** -70, abs_tol=arb(2) ** -90, eval_limit=10 ** 7).real
    head_lo_e = dl * (1 - (2 * dl / pi.sqrt()).log())
    head_hi_e = dl * (1 - (2 * dl / pi.sqrt()).log()) + dl ** 3 / 3
    tail_hi_e = (-(X * X)).exp() / (X * X * pi.sqrt())
    ce_lo = (head_lo_e + midI).lower()
    ce_hi = (head_hi_e + midI + tail_hi_e).upper()
    out["c_erf"] = [ce_lo.str(15), ce_hi.str(15)]
    print("c_erf in", out["c_erf"], flush=True)

    coef = arb(2) / 3 * (arb(8) / 3).sqrt() * ce_lo * ln4
    e = arb(1).exp()

    def n1(mm):
        m_ = arb(mm) / 100000
        left = coef * (1 - 4 * m_).sqrt()
        right = J_hi * m_.sqrt() * (3 * e / m_).log()
        return bool(left >= right), left, right
    ok, lft, rgt = n1(177)
    ok178, l8, r8 = n1(178)
    m8 = arb(178) / 100000
    best178 = bool(arb(2) / 3 * (arb(8) / 3).sqrt() * ce_hi * ln4 * (1 - 4 * m8).sqrt() < J_lo * m8.sqrt() * (3 * e / m8).log())
    out["N1"] = {"certified_at_0.00177": ok, "left": lft.str(12), "right": rgt.str(12),
                 "certified_at_0.00178": ok178, "N1_false_at_0.00178_for_the_true_constants": best178}
    print("N1:", out["N1"], flush=True)

    def ksup_B(r, kap):
        return 1 / (2 * (1 - r * r)) + 81 * kap ** 4 * (27 * kap * kap).exp() / (2 * (1 - r * r) ** 2)

    pC = res[(7.0, True)][0]

    def n2_integral(r):
        k0 = 2 * arb(nc[0]) / 3
        s = k0 / (2 * (1 - r * r)) + 81 * k0 ** 5 * (27 * k0 * k0).exp() / (10 * (1 - r * r) ** 2)
        for a, b in zip(nc[:-1], nc[1:]):
            p, dp = res[(a, True)]
            Lp = dp / p
            ba = arb(b)
            supA = (arb(1) / 2 - 3 * r / 2) * ba * ba * Lp * Lp / 9 + r * (1 / p - 1)
            supB = ksup_B(r, 2 * ba / 3)
            cell = supA if supA.upper() < supB.upper() else supB
            s += 2 * (arb(b) - arb(a)) / 3 * cell
        tA = (arb(1) / 2) / 9 * (64 / arb(3)) / (2 * pi) / (pC * pC) * (-(Ca * Ca)).exp() / (2 * Ca)
        tB = r * 4 / pC * (arb(3).sqrt() / 2) * phi_u0 / (u0 * u0)
        s += 2 * (tA + tB) / 3
        return (2 * s).upper()
    rows = []
    for r0s in ["0.125", "0.13", "0.135"]:
        r = arb(r0s)
        I = n2_integral(r)
        lhs = (2 * (1 + 4 * r) * ln4 * I).upper()
        rows.append({"r0": r0s, "int_c_upper": I.str(10), "N2_left_upper": lhs.str(10), "J41_lower": J_lo.str(10),
                     "N2_certified": bool(lhs <= J_lo)})
        print("N2:", rows[-1], flush=True)
    out["N2"] = rows
    k0 = 2 * arb(nc[0]) / 3
    s = k0 / 2
    for a, b in zip(nc[:-1], nc[1:]):
        p, dp = res[(a, True)]
        s += 2 * (arb(b) - arb(a)) / 3 * arb(b) ** 2 * (dp / p) ** 2 / 18
    s += 2 * ((arb(1) / 18) * (64 / arb(3)) / (2 * pi) / (pC * pC) * (-(Ca * Ca)).exp() / (2 * Ca)) / 3
    Ja_hi = (2 * s).upper()
    out["J_a4_upper"] = Ja_hi.str(10)
    out["local_constant_lower"] = (1 / (2 * s0 * Ja_hi)).lower().str(10)
    print("J_a4 <=", Ja_hi, " 1/(2 s0 J_a4) >=", out["local_constant_lower"], flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT / "recheck_certified.json", "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
