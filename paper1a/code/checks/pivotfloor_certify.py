r"""pivotfloor_certify.py: certified upper bounds for the failure probabilities of the pivot floor (Theorem 8 of
a working note), by ball arithmetic (Arb, through python-flint).

What is certified. For a cell (n, T, tau) with a floor in the record results/tightness-pivot-certificate/table_tau*.jsonl,
at the stored gamma and rho (binary floating-point numbers, read as exact rationals) and with k = floor(n/2), the
script encloses rigorously, from above,

    q = sum_{j=2}^{n-1} binom(n, j) M_{j,j}(lam_j, gamma)^T + Mtwo(lam_rho; ...)^T + k Mmem(lam_K; ...)^T
        + (n - k) Mmem(lam_K'; ...)^T,

the failure bound of Theorem 8. If the upper end of the enclosure is at most 0.05, the floor gamma/(1 + gamma rho)
holds with probability at least 0.95, and this is a certified statement (a computer-assisted proof: Theorem 8 is
proved, and its constants are enclosed with rigorous error control). The Chernoff parameters lam are free: any
nonnegative value gives a valid bound, so they are taken from the record (groups) or from a floating-point
minimisation (the three others) and then used as exact rationals. Nothing else of the floating-point computation
is trusted.

How (a working note has the derivations, graded and checked independently):
  * M_{j,j} and Mmem are reduced exactly to one-dimensional integrals over c (Lemmas C1 and C2 of the note): the
    other variable is integrated in closed form. The integrand is entire on each side of c = 0. Each side is
    enclosed by Arb's rigorous integration (acb.integral, Petras's algorithm), on [-C1, 0] and [0, C2], and the two
    tails are bounded in closed form (Lemma C3). For M_{j,j} the factor K(c) of Lemma 5 is replaced by the first
    of its two bounds for c < 0 and the second for c >= 0, which is a valid bound because each holds everywhere.
  * Mtwo stays two-dimensional. Its integrand is entire in both variables, so the integral over [0, X] x [-R, R]
    is enclosed by a rigorous integration in x of a rigorous integration in S (Lemma C4), and the rest of the
    half-plane is bounded in closed form.
  * binomial coefficients are exact integers, powers and sums are taken in ball arithmetic.

Outputs (results/tightness-pivot-certified/): enclosures.jsonl (one line per cell, every moment with its enclosure as
decimal strings of the lower and upper ends), enclosures.jsonl.run.json (runmeta), summary.txt (one line per
cell).

Usage:  python pivotfloor_certify.py [--cells n:T:tau ...] [--procs P] [--out FILE]
        (default: every cell of the record with a floor; about 15 minutes on 4 cores)
No random numbers are drawn. Needs python-flint, numpy, scipy (scipy only to choose the free parameters).
"""
from __future__ import annotations

import json
import math
import sys
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb
from multiprocessing import Pool
from pathlib import Path

from flint import acb, arb, ctx, fmpq

VERSION = 2
PREC = 128
PAPER = Path(__file__).resolve().parents[2]
REC_IN = PAPER / "results" / "tightness-pivot-certificate"
REC_OUT = PAPER / "results" / "tightness-pivot-certified"
DELTA = Fraction(5, 100)
NSD = 14
TAIL_TOL = 1e-30

ctx.prec = PREC


def Q(x):
    """An exact rational from an int, a Fraction or a binary float."""
    return x if isinstance(x, Fraction) else Fraction(x)


def A(x):
    """An arb enclosing the rational x."""
    x = Q(x)
    return arb(fmpq(x.numerator, x.denominator))


def up(x):
    """A decimal string that is an upper bound of the ball x: Arb prints an end without its radius rounded to
    nearest, so the 30-digit string is moved up by one unit in its last digit (exactly, at 40 digits)."""
    d = Decimal(x.upper().str(30, radius=False))
    with localcontext() as c:
        c.prec = 40
        return str(d + Decimal(1).scaleb(d.adjusted() - 29))


def lo(x):
    """A decimal string that is a lower bound of the ball x (moved down by one unit in its last digit)."""
    d = Decimal(x.lower().str(30, radius=False))
    with localcontext() as c:
        c.prec = 40
        return str(d - Decimal(1).scaleb(d.adjusted() - 29))


SQRT2 = arb(2).sqrt()
TWOPI = 2 * arb.pi()


def Phi(z):
    """The standard normal distribution function, for a real (arb) or complex (acb) ball."""
    return (-z / SQRT2).erfc() / 2


def Gfun(c, a, sv):
    """G(c; a) = E exp(a (Y + c)^+), Y ~ N(0, sv^2) = Phi(-c/sv) + exp(a c + a^2 sv^2/2) Phi(c/sv + a sv)."""
    return Phi(-c / sv) + (a * c + a * a * sv * sv / 2).exp() * Phi(c / sv + a * sv)


def integral(f, a, b):
    """A rigorous enclosure of the integral of the entire function f over [a, b] (real part)."""
    val = acb.integral(lambda x, _: f(x), a, b, rel_tol=arb(2) ** (-50), abs_tol=arb(2) ** (-60),
                       eval_limit=10 ** 7, depth_limit=10 ** 4)
    r = val.real
    if not r.is_finite():
        raise ArithmeticError("integration did not return a finite enclosure")
    return r


def tail_exp(alpha, t, sd):
    """E[exp(alpha Y); Y > t] for Y ~ N(0, sd^2) = exp(alpha^2 sd^2/2) Phi(-(t - alpha sd^2)/sd)."""
    return (alpha * alpha * sd * sd / 2).exp() * Phi(-(t - alpha * sd * sd) / sd)


def M_group(n, tau, j, lam, gam, exact2=False):
    """An enclosure of the bound M~_{j,j}(lam, gam) >= M_{j,j}(lam, gam) of Lemma C1.

    With exact2 and j = 2 the factor Kt is replaced by the exact conditional moment of two members, 2 G(c) - 1 for
    c < 0 and exp(2 a c) (2 G(-c) - 1) for c >= 0 (Lemma S4 of a working note), which is smaller."""
    n_, tau, lam, gam = A(n), A(tau), A(lam), A(gam)
    a = lam * gam
    s2 = 1 + tau / n
    sig2 = j * tau * (1 - arb(j) / n)
    sc2 = sig2 / (j * j)
    sv = (tau * (1 - arb(1) / j)).sqrt()
    P = 1 / s2 + (n - 1) ** 2 / sc2
    sP = P.sqrt()
    vc = sc2 + (n - 1) ** 2 * s2
    kap = n * (j - 1)
    norm = 2 / (TWOPI * vc).sqrt()

    e2 = -1 / (2 * vc)
    e1 = lam * (-j + (n - 1) * kap / (sc2 * P))
    e0 = lam * lam * kap * kap / (2 * P)
    g2 = (n - 1) / (sc2 * sP)
    g1 = g2 - j * sP / kap
    g0 = lam * kap / sP

    def Jpos(c):
        return ((e2 * c + e1) * c + e0).exp() * Phi(-g2 * c - g0)

    def Jneg(c):
        return (e2 * c * c).exp() * (Phi(g1 * c) - Phi(g2 * c)) + ((e2 * c + e1) * c + e0).exp() * Phi(-g1 * c - g0)

    if exact2 and j == 2:
        fneg = lambda c: norm * (2 * Gfun(c, a, sv) - 1) * Jneg(c)
        fpos = lambda c: norm * (2 * a * c).exp() * (2 * Gfun(-c, a, sv) - 1) * Jpos(c)
    else:
        fneg = lambda c: norm * Gfun(c, a, sv) ** j * Jneg(c)
        fpos = lambda c: norm * (a * j * c).exp() * Gfun(-c, a, sv) ** j * Jpos(c)
    s, sig = s2.sqrt(), sig2.sqrt()
    G0j = Gfun(arb(0), a, sv) ** j
    f = 1
    while True:
        C1 = arb(math.ceil(float((2 * f * NSD * ((n - 1) * s + sig / j)).upper())))
        C2 = arb(math.ceil(1000 * float((f * NSD * sig / j + a * sig2 / j).upper()))) / 1000
        t_lo = G0j * (2 * Phi(-C1 / (2 * (n - 1) * s)) + Phi(-j * C1 / (2 * sig)))
        t_hi = G0j * tail_exp(a, j * C2, sig)
        if (t_lo + t_hi < TAIL_TOL) is True:
            break
        f *= 2
    c1 = arb(math.ceil(1000 * float((NSD * (sv + sig / j) + a * sv * sv).upper()))) / 1000
    main = integral(fpos, 0, C2)
    if (c1 < C1) is True:
        main += integral(fneg, -c1, 0) + integral(fneg, -C1, -c1)
    else:
        main += integral(fneg, -C1, 0)
    return main.union(main + t_lo + t_hi), dict(main=lo(main) + " .. " + up(main), tails=up(t_lo + t_hi))


def M_member(n, tau, lam, cs, co, kp):
    """An enclosure of Mmem(lam; cs, co, kp) of Lemma 7(a)."""
    tau, lam, cs, co, kp = A(tau), A(lam), A(cs), A(co), A(kp)
    a = lam * co
    s2 = 1 + tau / n
    ve = tau * (1 - arb(1) / n)
    sc2 = ve / (n - 1) ** 2
    sv = (tau * (1 - arb(1) / (n - 1))).sqrt()
    P = 1 / s2 + 1 / sc2
    sP = P.sqrt()
    vc = sc2 + s2
    beta = lam * cs * n
    norm = 2 / (TWOPI * vc).sqrt()

    e2 = -1 / (2 * vc)
    e1 = -lam * cs * (n - 1) + beta / (sc2 * P)
    e0 = beta * beta / (2 * P)
    g2 = 1 / (sc2 * sP)
    g1 = g2 - (n - 1) * sP / n
    g0 = beta / sP

    def Jpos(c):
        return (e2 * c * c).exp() * Phi(-g2 * c)

    def Jneg(c):
        return ((e2 * c + e1) * c + e0).exp() * (Phi(g1 * c + g0) - Phi(g2 * c + g0)) + (e2 * c * c).exp() * Phi(-g1 * c)

    fneg = lambda c: norm * Gfun(c, a, sv) ** (n - 1) * Jneg(c)
    fpos = lambda c: norm * (lam * kp * (n - 1) * c).exp() * Gfun(c, a, sv) ** (n - 1) * Jpos(c)
    s, sc = s2.sqrt(), sc2.sqrt()
    zero = arb(0)
    ap = (n - 1) * (lam * max(Q_(kp), 0) + max(Q_(a), 0))
    am = (n - 1) * lam * max(Q_(cs), 0)
    ap, am = arb(ap), arb(am)
    G0 = Gfun(zero, a, sv)
    G0 = G0.union(arb(1)).upper() if (a > 0) is True else arb(1)
    G0n = G0 ** (n - 1)
    Ex = 2 * (am * am * s2 / 2).exp()
    Ec = 2 * (am * am * sc2 / 2).exp()
    f = 1
    while True:
        C1 = arb(math.ceil(float((2 * f * NSD * (s + sc) + 2 * am * (s2 + sc2)).upper())))
        C2 = arb(math.ceil(1000 * float((f * NSD * sc + ap * sc2).upper()))) / 1000
        t_hi = G0n * tail_exp(ap, C2, sc)
        t_lo = G0n * (Ec * 2 * tail_exp(am, C1 / 2, s) + Ex * 2 * tail_exp(am, C1 / 2, sc))
        if (t_lo + t_hi < TAIL_TOL) is True:
            break
        f *= 2
    c1 = arb(math.ceil(1000 * float((NSD * (sv + sc) + abs(a) * sv * sv + am * sc2).upper()))) / 1000
    main = integral(fpos, 0, C2)
    if (c1 < C1) is True:
        main += integral(fneg, -c1, 0) + integral(fneg, -C1, -c1)
    else:
        main += integral(fneg, -C1, 0)
    return main.union(main + t_lo + t_hi), dict(main=lo(main) + " .. " + up(main), tails=up(t_lo + t_hi))


def Q_(x):
    """The upper end of a ball, for the tail exponents of Lemma C3 (any upper bound of the true value works)."""
    return x.upper()


def M_two(n, tau, k, lam, cK, b1c, b2c, bK=0, m=1):
    """An enclosure of Mtwo(lam; cK, b1c, b2c) of Lemma 7(b) (the statement needs cK >= 0 and b1c <= 0 <= b2c for
    the tail bound used here). The integrand is entire in (x, S), so the integral over [0, X] x [-R, R] is enclosed
    by a rigorous integration in x whose integrand is itself a rigorous integration in S (Lemma C4).

    With bK > 0 the members of K also carry bK times their pivot cost, and the factor of K is the Hoelder bound
    G_k(-S/k - x; lam cK k/m)^m G_k(S/k - (n - 1) x; lam bK k/(k - m))^(k - m) of Lemma S3 of
    a working note, for an integer m with 1 <= m <= k - 1. It is entire as well."""
    tau, lam = A(tau), A(lam)
    a, b1, b2, b = lam * A(cK), lam * A(b1c), lam * A(b2c), lam * A(bK)
    assert (a >= 0) is True and (b1 <= 0) is True and (b2 >= 0) is True and (b >= 0) is True
    hoelder = (b > 0) is True
    assert not hoelder or 1 <= m <= k - 1
    s = (1 + tau / n).sqrt()
    sig = (k * tau * (1 - arb(k) / n)).sqrt()
    svk = (tau * (1 - arb(1) / k)).sqrt()
    svc = (tau * (1 - arb(1) / (n - k))).sqrt()
    vcc = svc * svc
    nS = 1 / (sig * TWOPI.sqrt())
    nx = 2 / (s * TWOPI.sqrt())
    if hoelder:
        a_own, a_piv = a * k / m, b * k / (k - m)

    def Qf(c, bb):
        return (bb * c + bb * bb * vcc / 2).exp() * Phi(c / svc + bb * svc)

    def F(x, S):
        u = -S / (n - k)
        if hoelder:
            g = Gfun(-S / k - x, a_own, svk) ** m * Gfun(S / k - (n - 1) * x, a_piv, svk) ** (k - m)
        else:
            g = Gfun(-S / k - x, a, svk) ** k
        p = Qf(-u - x, b1) + Qf(u - (n - 1) * x, b2) + Phi((-u + (n - 1) * x) / svc) - Phi((-u - x) / svc)
        return g * p ** (n - k) * (-S * S / (2 * sig * sig)).exp() * nS

    al = a + b2
    if hoelder:
        cst = Gfun(arb(0), a_own, svk) ** m * Gfun(arb(0), a_piv, svk) ** (k - m) * Gfun(arb(0), b2, svc) ** (n - k)
    else:
        cst = Gfun(arb(0), a, svk) ** k * Gfun(arb(0), b2, svc) ** (n - k)
    Eal = 2 * (al * al * sig * sig / 2).exp()
    Eb = 2 * (b * b * sig * sig / 2).exp() if hoelder else arb(0)
    f = 1
    while True:
        X = arb(math.ceil(float((f * NSD * s).upper())))
        R = arb(math.ceil(1000 * float((f * NSD * sig + (al + b) * sig * sig).upper()))) / 1000
        tail = cst * (2 * Phi(-X / s) * (Eal + Eb) + 2 * tail_exp(al, R, sig)
                      + (2 * tail_exp(b, R, sig) if hoelder else 0))
        if (tail < TAIL_TOL) is True:
            break
        f *= 2
    count = [0, 0]

    def inner(x):
        r = max(float(x.real.rad()), float(x.imag.rad()), float(abs(x.imag).upper()))
        wide = r > 1e-20
        count[wide] += 1
        tol = arb(max(r * 1e-2, 2.0 ** -60))
        val = acb.integral(lambda S, _: F(x, S), -R, R, rel_tol=tol, abs_tol=tol,
                           eval_limit=(3000 if wide else 10 ** 6))
        return val * (-x * x / (2 * s * s)).exp() * nx

    val = acb.integral(lambda x, _: inner(x), 0, X, rel_tol=arb(2) ** (-40), abs_tol=arb(2) ** (-45),
                       eval_limit=10 ** 5).real
    if not val.is_finite():
        raise ArithmeticError("integration did not return a finite enclosure")
    return val.union(val + tail), dict(main=lo(val) + " .. " + up(val), tails=up(tail),
                                       outer_evaluations=dict(points=count[0], wide_balls=count[1]))


def free_parameters(n, T, tau, k, gam, rho):
    """Chernoff parameters of the three auxiliary moments, by floating-point minimisation (any value is valid)."""
    from pivotfloor_table import _minimize
    from pivotfloor_mgf import logM_member, logM_two
    W = n + k
    aK = 2 * k / W
    c2, c1 = 2 / W, 1 / W
    lr = _minimize(lambda lam: logM_two(n, tau, k, lam, rho * (1 - aK), -rho * aK, 1.0), tau)[1]
    lK = _minimize(lambda lam: logM_member(n, tau, lam, 1 - c2, -c2, gam), tau)[1]
    lKc = _minimize(lambda lam: logM_member(n, tau, lam, -(1 - c1), c1, -gam), tau)[1]
    return lr, lK, lKc


def certify_cell(args):
    rec = args
    ctx.prec = PREC
    t0 = time.time()
    n, T, tauf, k = rec["n"], rec["T"], rec["tau"], rec["k"]
    tau = Fraction(tauf)
    full = rec["full"]
    gam, rho = Fraction(full["gamma"]), Fraction(rec["rho"])
    W = n + k
    aK = Fraction(2 * k, W)
    out = dict(n=n, T=T, tau=str(tau), k=k, gamma=str(gam), gamma_float=full["gamma"], rho=str(rho),
               rho_float=rec["rho"], floor_float=float(gam / (1 + gam * rho)), groups={})
    qg = arb(0)
    for js, d in full["sizes"].items():
        j = int(js)
        lam = Fraction(d["lam"])
        assert lam >= 0
        M, info = M_group(n, tau, j, lam, gam)
        term = comb(n, j) * (T * M.log()).exp()
        qg += term
        out["groups"][js] = dict(lam=d["lam"], M_minus_1=[lo(M - 1), up(M - 1)], T_logM_upper=up(T * M.log()),
                                 term_upper=up(term), record_T_logM=T * d["logM"], **info)
    lr, lK, lKc = free_parameters(n, T, tauf, k, full["gamma"], rec["rho"])
    assert min(lr, lK, lKc) >= 0
    Mt, it = M_two(n, tau, k, Fraction(lr), rho * (1 - aK), -rho * aK, Fraction(1))
    q_rho = (T * Mt.log()).exp()
    MK, iK = M_member(n, tau, Fraction(lK), 1 - Fraction(2, W), -Fraction(2, W), gam)
    MKc, iKc = M_member(n, tau, Fraction(lKc), -(1 - Fraction(1, W)), Fraction(1, W), -gam)
    q_K = k * (T * MK.log()).exp()
    q_Kc = (n - k) * (T * MKc.log()).exp()
    total = qg + q_rho + q_K + q_Kc
    ok = bool((total <= A(DELTA)) is True)
    out.update(two=dict(lam=lr, M_minus_1=[lo(Mt - 1), up(Mt - 1)], T_logM_upper=up(T * Mt.log()), record_rho_expo=rec.get("rho_expo"), **it),
               member_K=dict(lam=lK, M_minus_1=[lo(MK - 1), up(MK - 1)], T_logM_upper=up(T * MK.log()),
                             record_expo=full.get("expo_member_K"), **iK),
               member_Kc=dict(lam=lKc, M_minus_1=[lo(MKc - 1), up(MKc - 1)], T_logM_upper=up(T * MKc.log()),
                              record_expo=full.get("expo_member_Kc"), **iKc),
               q_groups_upper=up(qg), q_rho_upper=up(q_rho), q_members_upper=up(q_K + q_Kc), total_upper=up(total),
               record_total=full.get("fail_total"), certified=ok, seconds=round(time.time() - t0, 1))
    return out


def load_cells():
    cells = []
    for name in ("table_tau0.0625.jsonl", "table_tau1.jsonl"):
        for line in (REC_IN / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                cells.append(json.loads(line))
    cells.sort(key=lambda r: (r["tau"], r["n"], r["T"]))
    return cells


def write_summary(results, path):
    """One line per cell: the parameters, the certified upper bounds, and the comparison with the record."""
    L = ["Certified failure bounds of the pivot floor (Theorem 8 of a working note), k = floor(n/2),",
         "level 0.05. Per cell: tau, n, T, gamma, rho, the floor gamma/(1 + gamma rho) truncated to four decimals,",
         "certified upper bounds of the failure probability (groups, rho, members, total; the total rounded up),",
         "the record's computed total, the largest width of a moment enclosure, and the largest",
         "|T log M (certified upper end) - T log M (record)| over the group sizes.", ""]
    wmax = 0.0
    for r in results:
        moments = list(r["groups"].values()) + [r["two"], r["member_K"], r["member_Kc"]]
        w = max(float(d["M_minus_1"][1]) - float(d["M_minus_1"][0]) for d in moments)
        wmax = max(wmax, w)
        dg = max(abs(float(d["T_logM_upper"]) - d["record_T_logM"]) for d in r["groups"].values())
        gam, rho = Fraction(r["gamma"]), Fraction(r["rho"])
        fl = gam / (1 + gam * rho)
        L.append(f"{r['tau']:>5} {r['n']:>3} {r['T']:>5}  gamma {float(gam):.3f}  rho {r['rho_float']:.6f}  "
                 f"floor {math.floor(fl * 10 ** 4) / 10 ** 4:.4f}  groups {float(r['q_groups_upper']):.3e}  "
                 f"rho {float(r['q_rho_upper']):.3e}  members {float(r['q_members_upper']):.3e}  "
                 f"total <= {math.ceil(float(r['total_upper']) * 1e6) / 1e6:.6f}  (record {r['record_total']:.6f})  "
                 f"certified {r['certified']}  width {w:.1e}  dTlogM {dg:.1e}")
    L += ["", f"{sum(r['certified'] for r in results)} of {len(results)} cells certified; largest certified total "
              f"{max(math.ceil(float(r['total_upper']) * 1e6) / 1e6 for r in results):.6f}; largest enclosure width "
              f"{wmax:.1e}"]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main(argv):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import runmeta
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 4
    want = None
    if "--cells" in argv:
        want = set()
        for a in argv[argv.index("--cells") + 1:]:
            if a.startswith("--"):
                break
            n, T, tau = a.split(":")
            want.add((int(n), int(T), float(Fraction(tau))))
    cells = load_cells()
    with_floor = [r for r in cells if r["full"].get("ok")]
    todo = [r for r in with_floor if want is None or (r["n"], r["T"], r["tau"]) in want]
    out_path = Path(argv[argv.index("--out") + 1]) if "--out" in argv else REC_OUT / "enclosures.jsonl"
    meta = runmeta.start(__file__, VERSION, master_seed=None, seeds="no random numbers are drawn",
                         repetitions=dict(cells_in_record=len(cells), cells_with_floor=len(with_floor),
                                          cells_planned=len(todo)),
                         settings=dict(precision_bits=PREC, truncation_sd=NSD, tail_tolerance=TAIL_TOL, level=str(DELTA),
                                       integration="acb.integral; one-dimensional moments rel_tol 2^-50, abs_tol 2^-60; two-sided moment outer rel_tol 2^-40, abs_tol 2^-45, inner tolerance max(2^-60, radius/100)", processes=procs))
    results = []
    with runmeta.Heartbeat(len(todo)) as hb, Pool(procs) as pool:
        for res in pool.imap_unordered(certify_cell, todo):
            results.append(res)
            hb.tick()
            print(f"n={res['n']} T={res['T']} tau={res['tau']}: total <= {res['total_upper'][:10]} "
                  f"(record {res['record_total']:.4f}) certified={res['certified']} [{res['seconds']} s]", flush=True)
    results.sort(key=lambda r: (Fraction(r["tau"]), r["n"], r["T"]))
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    meta = runmeta.finish(meta, completed=len(results), failed=0,
                          certified=sum(r["certified"] for r in results))
    with open(str(out_path) + ".run.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    write_summary(results, out_path.with_name("summary.txt") if out_path.name == "enclosures.jsonl"
                  else Path(str(out_path) + ".summary.txt"))
    print(f"{sum(r['certified'] for r in results)} of {len(results)} cells certified at level {float(DELTA)}")


if __name__ == "__main__":
    main(sys.argv)
