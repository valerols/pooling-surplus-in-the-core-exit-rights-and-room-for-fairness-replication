r"""fourway_certify.py: the certified constants of a working note (k = 4), in Arb ball arithmetic
(python-flint). Every comparison below is made on balls: a statement is recorded as certified only when the ball
comparison returns True.

Notation of the note and of a working note, Section 3. p_4(c) = Pr(max_j (G_j - Gbar) <= c) for four independent
standard normals, L(c) = ln(1/p_4(c)), A_4 = 2 int_0^inf L. In the margin kappa of Section 4 of that note, c = 3 kappa/2,
so J_{4,1} = 2 int_0^inf ln(1/p_4(kappa)) dkappa = (2/3) A_4 and theta_4 = ln 4/(s0 J_{4,1}), s0 = 1/sqrt(2 pi).

Part A (theta_4). L is enclosed at the ends and midpoints of the cells of grid_c4() by p_enclosure of
certify_covers.py (Lemma C2 of a working note: a contour integral with a rigorous tail bound). Lemma C3 of
that note (L nonincreasing and convex; bounds on [0, delta] and on [C, inf)) gives
    2 [delta L(delta) + sum h L(mid)] <= A_4 <= 2 [sum h (L(a) + L(b))/2 + z_hi + t_hi].

Part B (near a relabelling; note, Proposition L1). c_erf = int_0^inf -ln erf(t) dt is bounded below by
    delta (1 - ln(2 delta/sqrt pi)) + int_delta^X -ln erf(t) dt        (erf(t) <= 2t/sqrt pi on [0, delta]; the tail is >= 0),
the middle integral by the rigorous integration routine of Arb. The script then finds the largest m_max on the grid
of multiples of 1e-5 with
    (N1)   (2/3) sqrt(8/3) c_erf ln 4 sqrt(1 - 4 m_max) >= J_{4,1} sqrt(m_max) ln(3e/m_max),
with the lower end of c_erf and the upper end of J_{4,1}.

Part C (near independence; note, Proposition L2). For r0 on a grid, an upper bound of int_R c_{r0}(|y|) dy, where
c_{r0}(kappa) = min{A(kappa), B(kappa)},
    A = (1/2 - 3 r0/2)(alpha_4/p_4)^2 + r0 (1/p_4 - 1),      (alpha_4/p_4)^2 = (c L'(c))^2/9,
    B = 1/(2(1 - r0^2)) + 81 kappa^4 exp(27 kappa^2)/(2(1 - r0^2)^2).
On [0, kappa_c]: int B <= kappa_c/(2(1 - r0^2)) + 81 kappa_c^5 exp(27 kappa_c^2)/(10 (1 - r0^2)^2).
On a cell [a, b] of the c-grid beyond c_c = 3 kappa_c/2, with a- the grid end before a:
    |L'(c)| <= (L(a-) - L(a))/(a - a-)   (convexity),    1/p_4 - 1 <= exp(L(a)) - 1,
so A <= (1/2 - 3 r0/2) b^2 [(L(a-) - L(a))/(a - a-)]^2/9 + r0 (exp(L(a)) - 1) on the cell.
Beyond C = 6.5: A <= (32/9) c^2 phi(c - 1)^2 + 16 r0 phi(c) (note, proof of Proposition L2), whose integral is at most
    (32/9) e^{-(C-1)^2} (C^2/(C-1) + 2C/(C-1)^2 + 2/(C-1)^3)/(2 pi) + 16 r0 phi(C)/C.
The condition is
    (N2)   2 (1 + 4 r0) ln 4 int_R c_{r0} <= J_{4,1},
with the lower end of J_{4,1}. The script reports the largest r0 on the grid of multiples of 0.005 for which (N2) is
certified, with the best kappa_c among the grid ends.

Run: python checks/fourway_certify.py [processes]      (from paper1a/code)
Out: ../results/thresholdproof-c4/c4_certified.json, ../results/thresholdproof-c4/c4_L4_points.json
"""
import json, math, sys, time, platform
from multiprocessing import Pool
from pathlib import Path

import flint
from flint import arb, acb, ctx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import certify_covers as CC
import runmeta

RES = Path(__file__).resolve().parents[2] / "results"
OUT = RES / "thresholdproof-c4"
DEBUG_FLOAT = "--float-debug" in sys.argv
DEN = CC.DEN
M = 4


def grid_c4():
    """Cell ends (even numerators over DEN): geometric with ratio about 1 + 1/64 from 2^-22 to 1, then steps 1/64 to 2,
    1/32 to 3.5 and 1/16 to 6.5."""
    ends = [DEN >> 22]
    x = ends[0]
    while x < DEN:
        y = int(x * (1 + 1 / 64))
        y += y & 1
        if y <= x:
            y = x + 2
        if y > DEN:
            y = DEN
        ends.append(y)
        x = y
    for lo, hi, h in [(1, 2, 64), (2, 3.5, 32), (3.5, 6.5, 16)]:
        n = round((hi - lo) * h)
        for i in range(1, n + 1):
            ends.append(int(lo * DEN) + i * (DEN // h))
    return ends


def cerf_lower():
    delta = arb(1) / 1024
    X = arb(8)
    f = lambda t, an: -(t.erf().log())
    mid = acb.integral(f, acb(delta), acb(X), rel_tol=arb(2) ** -60, abs_tol=arb(2) ** -70, eval_limit=10 ** 6).real
    head = delta * (1 - (2 * delta / arb.pi().sqrt()).log())
    return head + mid


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4
    ctx.prec = CC.PREC
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    out = {"status": "CERTIFIED where marked: Arb ball arithmetic (python-flint), %d bits" % CC.PREC,
           "script": "paper1a/code/checks/fourway_certify.py",
           "versions": {"python": platform.python_version(), "python-flint": flint.__version__}}
    S0 = 1 / (2 * arb.pi()).sqrt()
    ln4 = arb(4).log()

    ends = grid_c4()
    pts = sorted(set(ends) | {(a + b) // 2 for a, b in zip(ends[:-1], ends[1:])})
    Lv = {}; bad = 0; maxdiff = 0.0; nchk = 0
    if DEBUG_FLOAT:
        import kway_independent as KI
        for n in pts:
            Lv[n] = arb(-KI.ln_p(M, n / DEN))
    else:
        with runmeta.Heartbeat(len(pts), label="L_4 points") as hb, Pool(procs) as pool:
            for (_, n, s, lnp) in pool.imap(CC.L_task, [(M, n, 24, j % 25 == 0) for j, n in enumerate(pts)], chunksize=8):
                hb.tick()
                if s is None:
                    bad += 1; continue
                Lv[n] = arb(s)
                if lnp is not None:
                    nchk += 1
                    maxdiff = max(maxdiff, abs(float(Lv[n].mid()) + lnp) / max(1.0, abs(lnp)))
    print("Part A: %d points, %d failed, largest relative difference from kway_independent.ln_p %.2e at %d points, %.0f s"
          % (len(pts), bad, maxdiff, nchk, time.time() - t0), flush=True)
    assert bad == 0
    lo = arb(0); hi = arb(0); sd_pos = sd_neg = sd_und = 0; mono_bad = 0
    for a, b in zip(ends[:-1], ends[1:]):
        x = (a + b) // 2
        h = arb(b - a) / DEN
        lo += h * Lv[x]; hi += h * (Lv[a] + Lv[b]) / 2
        sd = Lv[a] + Lv[b] - 2 * Lv[x]
        if sd > 0:
            sd_pos += 1
        elif sd < 0:
            sd_neg += 1
        else:
            sd_und += 1
        if Lv[b] > Lv[a]:
            mono_bad += 1
    delta = arb(ends[0]) / DEN
    z_lo = delta * Lv[ends[0]]
    z_hi = M * delta * ((1 / delta).log() + 1 + (2 * arb.pi()).sqrt().log()) + M * delta ** 3 / 24
    C = arb(ends[-1]) / DEN
    Qt = (C / arb(2).sqrt()).erfc() / 2
    assert M * Qt < 0.5
    t_hi = 2 * M * (-(C * C) / 2).exp() / (2 * arb.pi()).sqrt() / (C * C)
    A_lo = (2 * (lo + z_lo)).lower(); A_hi = (2 * (hi + z_hi + t_hi)).upper()
    J_lo = (2 * A_lo / 3).lower(); J_hi = (2 * A_hi / 3).upper()
    th_lo = (ln4 / (S0 * J_hi)).lower(); th_hi = (ln4 / (S0 * J_lo)).upper()
    rec = json.load(open(RES / "kway_independent.json"))["theta"]["4"]
    out["A"] = {"cells": len(ends) - 1, "points": len(pts), "A4_lower": A_lo.str(20), "A4_upper": A_hi.str(20),
                "J41_lower": J_lo.str(20), "J41_upper": J_hi.str(20), "theta4_lower": th_lo.str(20),
                "theta4_upper": th_hi.str(20), "J41_record_float": rec["J_k"], "theta4_record_float": rec["theta_k"],
                "record_inside": bool(J_lo < rec["J_k"] and J_hi > rec["J_k"]),
                "second_differences": {"certainly_positive": sd_pos, "certainly_negative": sd_neg, "undecided": sd_und},
                "cells_with_L_certainly_increasing": mono_bad,
                "check_points": nchk, "largest_rel_diff_from_float": maxdiff}
    print("Part A: A_4 in [%s, %s], J_{4,1} in [%s, %s], theta_4 in [%s, %s]"
          % (A_lo.str(12), A_hi.str(12), J_lo.str(12), J_hi.str(12), th_lo.str(12), th_hi.str(12)), flush=True)
    if not DEBUG_FLOAT:
        json.dump({"den": DEN, "points": {str(n): Lv[n].str(30, more=True) for n in pts}},
                  open(OUT / "c4_L4_points.json", "w"))

    ce = cerf_lower()
    ce_lo = ce.lower()
    coef = arb(2) / 3 * (arb(8) / 3).sqrt() * ce_lo * ln4

    def n1(mm):
        m_ = arb(mm) / 100000
        return bool(coef * (1 - 4 * m_).sqrt() >= J_hi * m_.sqrt() * (3 * arb(1).exp() / m_).log())
    mm = 1
    while n1(mm + 1):
        mm += 1
    ok_all = all(n1(j) for j in range(1, mm + 1))
    out["B"] = {"c_erf_lower": ce_lo.str(20), "c_erf_enclosure_of_lower_bound": ce.str(25, more=True),
                "m_max": mm / 100000, "N1_certified_at_m_max": n1(mm), "N1_certified_at_every_grid_m_below": ok_all,
                "N1_fails_to_certify_at": (mm + 1) / 100000,
                "N1_left": (coef * (1 - 4 * arb(mm) / 100000).sqrt()).str(15),
                "N1_right": (J_hi * (arb(mm) / 100000).sqrt() * (3 * arb(1).exp() / (arb(mm) / 100000)).log()).str(15)}
    print("Part B: c_erf >= %s, m_max = %.5f (N1: %s >= %s)" % (ce_lo.str(12), mm / 100000, out["B"]["N1_left"],
                                                                 out["B"]["N1_right"]), flush=True)

    sl = {}
    for am, a in zip(ends[:-1], ends[1:]):
        sl[a] = (Lv[am] - Lv[a]) * DEN / (a - am)
    Ca = arb(ends[-1]) / DEN
    phiC = (-(Ca * Ca) / 2).exp() / (2 * arb.pi()).sqrt()
    assert Ca - 1 >= 1 and M * ((Ca - 1) / arb(2).sqrt()).erfc() / 2 < 0.5

    def total(r0, ic):
        """Upper bound of int_R c_{r0}(|y|) dy with c_c = ends[ic]."""
        r = arb(r0)
        kc = 2 * arb(ends[ic]) / (3 * DEN)
        small = kc / (2 * (1 - r * r)) + 81 * kc ** 5 * (27 * kc * kc).exp() / (10 * (1 - r * r) ** 2)
        s = arb(0)
        for a, b in zip(ends[ic:-1], ends[ic + 1:]):
            ba = arb(b) / DEN
            supA = (arb(1) / 2 - 3 * r / 2) * ba * ba * sl[a] * sl[a] / 9 + r * (Lv[a].exp() - 1)
            s += arb(b - a) / DEN * supA
        tail = arb(32) / 9 * (-(Ca - 1) ** 2).exp() * (Ca * Ca / (Ca - 1) + 2 * Ca / (Ca - 1) ** 2 + 2 / (Ca - 1) ** 3) \
            / (2 * arb.pi()) + 16 * r * phiC / Ca
        return 2 * (small + 2 * (s + tail) / 3)

    cands = [i for i in range(1, len(ends) - 1) if 0.05 <= ends[i] / DEN <= 0.9][::8]
    rows = []; best_r0 = None
    for j in range(1, 60):
        r0 = arb(j) / 200
        best = None
        for ic in cands:
            tt = total(r0, ic)
            if best is None or tt.upper() < best[0].upper():
                best = (tt, ic)
        lhs = 2 * (1 + 4 * r0) * ln4 * best[0]
        okc = bool(lhs <= J_lo)
        rows.append({"r0": j / 200, "c_c": ends[best[1]] / DEN, "int_c_upper": best[0].upper().str(12),
                     "N2_left_upper": lhs.upper().str(12), "N2_certified": okc})
        if okc:
            best_r0 = j / 200
        else:
            break
    out["C"] = {"rows": rows, "r0_max": best_r0, "J41_lower_used": J_lo.str(20),
                "note": "r0 = 1/200, 2/200, ... are tried in order and the first failure stops the search"}
    print("Part C: largest r0 with (N2) certified: %s" % best_r0, flush=True)
    for r in rows[-3:]:
        print("   ", r, flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    if DEBUG_FLOAT:
        print("float-debug mode: nothing written"); return
    json.dump(out, open(OUT / "c4_certified.json", "w"), indent=1)
    print("done, %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
