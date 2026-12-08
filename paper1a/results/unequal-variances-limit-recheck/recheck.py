"""Independent recheck for the independent check of a working note

Written by the independent checker (the assistant 5.5); shares no code with
paper1a/code/checks/unequal_variances_limit_checks.py. Master seed 20261208; every random stream is
numpy.random.default_rng([MASTER, part]) with fixed integers. Writes recheck.json next to this file.

Parts
  A  Lemma 1 and Lemma 2 on random profiles, 50-digit arithmetic (closed forms of the earlier note's Proposition 1).
  B  Fluid program (FP) by a linear program on points of the box
     (cutting planes with exact separation on the box edges, Lemma 4(v)), for named and random designs; Theorem 2(b), 3(c), 4, the floor and
     symmetry tested against it.
  C  Certificates of Proposition 5 (a), (b), (c) and of rho_1 >= 29/30, in ball arithmetic (python-flint arb) with
     an exact zero test (sympy minimal polynomial) when a ball contains zero; Theorem 4's edge algebra symbolically.
  D  The class program of the limit game, directly from Definition 1 (def:budget) after y = (1 - alpha) r, for the designs
     0.2/0.4 and 0.1/0.5, n = 16 to 512 (variance-group reduction with both extreme splits), with the rows that
     carry positive dual values.
  E  Monte Carlo of the moments used in Proposition 9 (design 0.2/0.4, n = 64, B = the two low-variance classes).
  F  Lemma 6 at n = 8 by the program over all 254 coalitions.
"""
import itertools
import json
import math
import os
import sys
import time

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import linprog

MASTER = 20261208
HERE = os.path.dirname(os.path.abspath(__file__))
C0 = 1.0 / math.sqrt(2 * math.pi)
OUT = {"master_seed": MASTER, "script": "paper1a/results/unequal-variances-limit-recheck/recheck.py"}


def rng(part):
    return np.random.default_rng([MASTER, part])


def part_a():
    mp.mp.dps = 50
    r = rng(1)
    c0 = 1 / mp.sqrt(2 * mp.pi)
    worst_id = mp.mpf(0)
    kmin_margin_lo = mp.inf
    kmin_margin_hi = mp.inf
    kmin_margin_hi_sharp = mp.inf
    lem1c_margin = mp.inf
    lem1d_worst = mp.mpf(0)
    lem2_ratio = mp.mpf(0)
    ncoal = 0
    for prof in range(30):
        n = int(r.integers(3, 150))
        tmin, tmax = 0.01, float(r.choice([0.1, 0.5, 2.0]))
        tau = [mp.mpf(float(x)) for x in r.uniform(tmin, tmax, n)]
        w = [mp.mpf(float(x)) for x in r.uniform(1, 3, n)]
        tmin_, tmax_ = min(tau), max(tau)
        s_ = [mp.sqrt(1 + t) for t in tau]
        T = sum(tau)
        Sig = mp.sqrt(n * n + T)
        xbar = [c0 * (s_[i] - (n + tau[i]) / Sig) for i in range(n)]

        def u(idx):
            return c0 * (sum(s_[i] for i in idx) - mp.sqrt(len(idx) ** 2 + sum(tau[i] for i in idx)))

        uN = u(range(n))
        for _ in range(30):
            s = int(r.integers(1, n))
            S = list(r.choice(n, s, replace=False))
            iota = sum(xbar[i] for i in S) - u(S)
            t = sum(tau[i] for i in S)
            A = mp.sqrt(s * s + t)
            B = (s * n + t) / Sig
            NS = (n - s) ** 2 * t + s * s * (T - t) + t * (T - t)
            worst_id = max(worst_id, abs(iota - c0 * NS / ((n * n + T) * (A + B))))
            Phi = ((n - s) ** 2 * t + s * s * (T - t)) / (n * n * s)
            kappa = 2 * iota / (c0 * Phi)
            lo = 1 / ((1 + T / n / n) * mp.sqrt(1 + tmax_ / s))
            hi = 1 + tmax_ ** 2 / (n * tmin_)
            kmin_margin_lo = min(kmin_margin_lo, kappa - lo)
            kmin_margin_hi = min(kmin_margin_hi, hi - kappa)
            kmin_margin_hi_sharp = min(kmin_margin_hi_sharp, 1 + tmax_ / n - kappa)
            c3 = c0 * tmin_ / (2 * (1 + tmax_) ** mp.mpf(1.5))
            lem1c_margin = min(lem1c_margin, iota - c3 * (n - s) / n)
            ncoal += 1
        for i in range(n):
            m_i = sum(xbar) - xbar[i] - u([j for j in range(n) if j != i])
            lem1d_worst = max(lem1d_worst, n * abs(2 * n * m_i / c0 - tau[i]))
        W = sum(w)
        betabar = sum(s_) / n - 1
        for i in range(n):
            d_i = uN * w[i] / W - xbar[i]
            y = w[i] / (W / n)
            delta = betabar * y - (s_[i] - 1)
            bound = tmax_ * (1 + y / 2) / n
            lem2_ratio = max(lem2_ratio, abs(d_i / c0 - delta) / bound)
    OUT["A"] = {
        "profiles": 30, "coalitions": ncoal,
        "lemma1a_identity_max_abs_error": float(worst_id),
        "lemma1b_kappa_minus_lower_bound_min": float(kmin_margin_lo),
        "lemma1b_upper_bound_minus_kappa_min": float(kmin_margin_hi),
        "sharper_upper_bound_1_plus_taumax_over_n_minus_kappa_min": float(kmin_margin_hi_sharp),
        "lemma1c_iota_minus_c3_bound_min": float(lem1c_margin),
        "lemma1d_max_n_times_abs(2n m_i/c0 - tau_i)": float(lem1d_worst),
        "lemma2_max_error_over_bound": float(lem2_ratio),
    }


def phi(nu, q, tau):
    sig = nu.sum(axis=-1)
    t = nu @ tau
    tb = q @ tau
    return ((1 - sig) ** 2 * t + sig ** 2 * (tb - t)) / sig


def box_points(q, m_edge=240, m_grid=8):
    K = len(q)
    pts = []
    xs = np.linspace(0, 1, m_edge + 1)[1:-1]
    for c in range(K):
        others = [o for o in range(K) if o != c]
        for pattern in itertools.product([0, 1], repeat=K - 1):
            for x in xs:
                nu = np.zeros(K)
                for o, b in zip(others, pattern):
                    nu[o] = b * q[o]
                nu[c] = x * q[c]
                pts.append(nu)
    if K <= 4:
        g = np.linspace(0, 1, m_grid + 1)
        for combo in itertools.product(g, repeat=K):
            pts.append(np.array(combo) * q)
    for pattern in itertools.product([0, 1], repeat=K):
        pts.append(np.array(pattern, float) * q)
    P = np.array(pts)
    s = P.sum(axis=1)
    P = P[(s > 1e-12) & (s < 1 - 1e-12)]
    return np.unique(np.round(P, 15), axis=0)


def solve_fp(q, tau, delta, pts=None):
    q, tau, delta = map(np.asarray, (q, tau, delta))
    K = len(q)
    if pts is None:
        pts = box_points(q)
    ph = phi(pts, q, tau)
    dl = pts @ delta
    A1 = np.hstack([-pts, np.zeros((len(pts), 1))])
    A2 = np.hstack([-pts, -2 * dl[:, None]])
    caps1 = np.hstack([np.eye(K), np.zeros((K, 1))])
    caps2 = np.hstack([np.eye(K), 2 * delta[:, None]])
    A = np.vstack([A1, A2, caps1, caps2])
    b = np.concatenate([ph, ph, tau, tau])
    Aeq = np.hstack([q, [0.0]])[None, :]
    res = linprog(np.r_[np.zeros(K), -1.0], A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[0.0],
                  bounds=[(None, None)] * K + [(0, None)], method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    assert res.status == 0, res.message
    return -res.fun, res.x[:K]


def edge_min(q, tau, h):
    """Minimum over the box edges of P_h(nu) = sigma(nu) h(nu) + tau(nu), with a minimising point (Lemma 4(v))."""
    K = len(q)
    best, arg = np.inf, None
    for c in range(K):
        others = [o for o in range(K) if o != c]
        for pattern in itertools.product([0, 1], repeat=K - 1):
            base = np.zeros(K)
            for o, b in zip(others, pattern):
                base[o] = b * q[o]
            s0, hb, tb0 = base.sum(), base @ h, base @ tau
            A2, A1, A0 = h[c], s0 * h[c] + hb + tau[c], s0 * hb + tb0
            xs = [0.0, q[c]]
            if A2 > 0:
                xv = -A1 / (2 * A2)
                if 0 < xv < q[c]:
                    xs.append(xv)
            for x in xs:
                val = A2 * x * x + A1 * x + A0
                if val < best:
                    nu = base.copy(); nu[c] = x
                    best, arg = val, nu
    return best, arg


def solve_fp_cp(q, tau, delta, tol=1e-9, max_iter=3000):
    """(FP) by cutting planes with exact separation on the edges of the box."""
    q, tau, delta = map(np.asarray, (q, tau, delta))
    tb = q @ tau
    pts = list(box_points(q, m_edge=8, m_grid=2))
    for it in range(max_iter):
        a, g = solve_fp(q, tau, delta, np.array(pts))
        viol = False
        for h in (g - 2 * tau + tb, g + 2 * a * delta - 2 * tau + tb):
            val, nu = edge_min(q, tau, h)
            if val < -tol and 1e-12 < nu.sum() < 1 - 1e-12:
                pts.append(nu); viol = True
        if not viol:
            return a, g, it
    raise RuntimeError("no convergence")


def a1_bisect(q, tau, delta):
    """a_1 = inf R by bisection on the edge test of the two quadratics of Theorem 2(b)."""
    tb = q @ tau
    lo, hi = 0.0, tb / (q @ np.abs(delta)) + 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        ok = all(edge_min(q, tau, -tau + tb - 2 * mid * dpm)[0] >= -1e-15
                 for dpm in (np.maximum(delta, 0), np.maximum(-delta, 0)))
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def R_of(nu, q, tau, delta):
    sig = nu.sum(axis=-1)
    t = nu @ tau
    tb = q @ tau
    dp = nu @ np.maximum(delta, 0)
    dm = nu @ np.maximum(-delta, 0)
    return ((1 - sig) * t / sig + sig * tb) / (2 * np.maximum(dp, dm))


def needs_delta(q, tau, w):
    beta = np.sqrt(1 + np.asarray(tau)) - 1
    return (q @ beta) * np.asarray(w) / (q @ np.asarray(w)) - beta


def part_b():
    res = {}
    named = {
        "four classes sd 0.2/0.4 needs 1,2,1,2": ([.25] * 4, [.04, .04, .16, .16], [1, 2, 1, 2]),
        "four classes sd 0.1/0.5 needs 1,2,1,2": ([.25] * 4, [.01, .01, .25, .25], [1, 2, 1, 2]),
        "four classes sd 0.25/0.30 needs 1,2,1,2": ([.25] * 4, [.0625, .0625, .09, .09], [1, 2, 1, 2]),
        "two classes 0.04/0.16 needs 1,2": ([.5, .5], [.04, .16], [1, 2]),
        "two classes 0.04/0.16 needs 2,1": ([.5, .5], [.04, .16], [2, 1]),
        "two classes shares 1/4,3/4 var 0.5/0.1 equal needs": None,
        "three classes 0.05/0.1/0.3 needs 1,1,2": ([1 / 3] * 3, [.05, .1, .3], [1, 1, 2]),
    }
    for name, spec in named.items():
        if spec is None:
            q = np.array([.25, .75]); tau = np.array([.5, .1]); w = np.array([1., 1.])
        else:
            q, tau, w = map(np.array, spec)
        q = q / q.sum()
        delta = needs_delta(q, tau, w)
        a, g, _ = solve_fp_cp(q, tau, delta)
        Lam = q @ np.abs(delta)
        res[name] = {"a_star": a, "rho_star": a * Lam / (q @ tau)}
    pc = {}
    for ratio in [1.5, 2, 3, 5, 7, 7.09, 10, 20]:
        q = np.array([.25] * 4); tau = np.array([1, ratio, 1, ratio], float); delta = np.array([1, 1, -1, -1.])
        a, g, _ = solve_fp_cp(q, tau, delta)
        tb = tau.mean(); D = ratio - 1
        first = 1 - (3 - 2 * math.sqrt(2)) * D / (2 * tb)
        second = 0.5 + 1.5 / tb
        pc[str(ratio)] = {"rho_star": a / tb, "first_term": first, "second_term": second}
    rr = sp.symbols("r", positive=True)
    sol = sp.nsolve(1 - (3 - 2 * sp.sqrt(2)) * (rr - 1) / (rr + 1) - sp.Rational(1, 2) - 3 / (rr + 1), rr, 7)
    pc["crossing_ratio"] = float(sol)
    res["prop5c_family"] = pc
    r = rng(2)
    rows = []
    for k in range(40):
        K = int(r.integers(2, 5))
        q = r.dirichlet(np.ones(K) * 2)
        tau = r.uniform(0.02, 0.5, K)
        if k % 10 == 0:
            tau[:] = tau[0]
        delta = needs_delta(q, tau, r.uniform(1, 3, K)) if k % 2 == 0 else r.normal(size=K)
        delta = delta - (q @ delta)
        a, g, _ = solve_fp_cp(q, tau, delta)
        a_neg, _, _ = solve_fp_cp(q, tau, -delta)
        Lam = q @ np.abs(delta); tb = q @ tau
        rho = a * Lam / tb
        a1 = a1_bisect(q, tau, delta)
        pts = box_points(q, m_edge=60, m_grid=5)
        Rv = R_of(pts, q, tau, delta)
        thm3c = 1 - max(q[c] ** 2 * max(tau[c] - tb, 0) / ((1 - q[c]) * tb) for c in range(K))
        row = {"K": K, "equal_var": bool(k % 10 == 0), "rho": rho, "a": a,
               "a1_minus_a": a1 - a, "min_R_on_points_minus_a": float(np.min(Rv[np.isfinite(Rv)]) - a),
               "thm3c_minus_rho": thm3c - rho,
               "rho_minus_floor": rho - tau.min() / tb, "symmetry_abs": abs(a - a_neg)}
        if K == 2:
            iL, iH = (0, 1) if tau[0] < tau[1] else (1, 0)
            if tau[iL] != tau[iH]:
                row["thm4_closed_form_minus_rho"] = (1 - q[iH] ** 2 * (tau[iH] - tau[iL]) / tb) - rho
        rows.append(row)
    res["random"] = {
        "designs": len(rows),
        "min_a1_minus_a": min(x["a1_minus_a"] for x in rows),
        "count_a1_equal_a_within_1e-6_relative": sum(x["a1_minus_a"] < 1e-6 * x["a"] for x in rows),
        "min_R_on_points_minus_a": min(x["min_R_on_points_minus_a"] for x in rows),
        "min_thm3c_minus_rho": min(x["thm3c_minus_rho"] for x in rows),
        "min_rho_minus_floor_unequal": min(x["rho_minus_floor"] for x in rows if not x["equal_var"]),
        "max_abs_rho_minus_1_equal_var": max(abs(x["rho"] - 1) for x in rows if x["equal_var"]),
        "max_symmetry_abs": max(x["symmetry_abs"] for x in rows),
        "max_abs_thm4": max([abs(x["thm4_closed_form_minus_rho"]) for x in rows if "thm4_closed_form_minus_rho" in x]
                            or [0.0]),
        "n_thm4": sum("thm4_closed_form_minus_rho" in x for x in rows),
    }
    OUT["B"] = res


def to_arb(e):
    """Rigorous ball enclosure of a sympy expression built from rationals, +, *, integer powers and square roots."""
    import flint
    e = sp.sympify(e)
    if e.is_Rational:
        return flint.arb(flint.fmpq(int(e.p), int(e.q)))
    if e.is_Add:
        out = flint.arb(0)
        for t in e.args:
            out += to_arb(t)
        return out
    if e.is_Mul:
        out = flint.arb(1)
        for t in e.args:
            out *= to_arb(t)
        return out
    if e.is_Pow:
        b, x = e.args
        if x == sp.Rational(1, 2):
            return to_arb(b).sqrt()
        if x == sp.Rational(-1, 2):
            return 1 / to_arb(b).sqrt()
        if x.is_Integer:
            return to_arb(b) ** int(x)
    if isinstance(e, sp.Abs):
        return abs(to_arb(e.args[0]))
    raise ValueError("unsupported: %r" % (e,))


def sign_exact(expr):
    """Sign of a real algebraic expression: arb ball at 600 bits, exact zero test if the ball contains zero."""
    import flint
    flint.ctx.prec = 600
    b = to_arb(expr)
    if b > 0:
        return 1
    if b < 0:
        return -1
    x = sp.symbols("x")
    if sp.minimal_polynomial(expr, x) == x:
        return 0
    raise RuntimeError("undecided sign")


def edge_check(q, tau, h, extra=None):
    """Return the smallest sign over the box edges of P(nu) = sigma(nu) h(nu) + tau(nu) (+ extra(nu) if given),
    deciding each min exactly. q, tau, h are lists of sympy numbers."""
    K = len(q)
    x = sp.symbols("x")
    worst = 1
    count = 0
    for c in range(K):
        others = [o for o in range(K) if o != c]
        for pattern in itertools.product([0, 1], repeat=K - 1):
            nu = [sp.Integer(0)] * K
            for o, b in zip(others, pattern):
                nu[o] = q[o] * b
            nu[c] = x
            sig = sum(nu)
            P = sp.expand(sig * sum(n_ * h_ for n_, h_ in zip(nu, h)) + sum(n_ * t_ for n_, t_ in zip(nu, tau)))
            if extra is not None:
                P = sp.expand(P + extra(nu))
            poly = sp.Poly(P, x)
            A2 = poly.coeff_monomial(x ** 2); A1 = poly.coeff_monomial(x); A0 = poly.coeff_monomial(1)
            cands = [sp.Integer(0), q[c]]
            vals = [A0, sp.expand(A2 * q[c] ** 2 + A1 * q[c] + A0)]
            sA2 = sign_exact(A2) if A2 != 0 else 0
            if sA2 > 0:
                xs = -A1 / (2 * A2)
                if sign_exact(xs) > 0 and sign_exact(q[c] - xs) > 0:
                    vals.append(A0 - A1 ** 2 / (4 * A2))
            for v in vals:
                worst = min(worst, sign_exact(v))
                count += 1
    return worst, count


def part_c():
    res = {}
    R = sp.Rational
    q = [R(1, 4)] * 4
    tau = [R(1, 25), R(1, 25), R(4, 25), R(4, 25)]
    w = [1, 2, 1, 2]
    beta = [sp.sqrt(1 + t) - 1 for t in tau]
    betabar = sum(beta) / 4
    wbar = R(3, 2)
    delta = [sp.nsimplify(betabar * wc / wbar - b) for wc, b in zip(w, beta)]
    Lam = sum(qc * sp.Abs(dc) for qc, dc in zip(q, delta))
    taubar = sum(qc * t for qc, t in zip(q, tau))
    a = R(7, 10) * taubar / Lam
    g = [tau[0] - 2 * a * delta[0], tau[1] - 2 * a * delta[1], R(3, 50), R(7, 50)]
    gq = sp.simplify(sum(qc * gc for qc, gc in zip(q, g)))
    h1 = [gc - 2 * t + taubar for gc, t in zip(g, tau)]
    h2 = [gc + 2 * a * dc - 2 * t + taubar for gc, dc, t in zip(g, delta, tau)]
    s1, n1 = edge_check(q, tau, h1)
    s2, n2 = edge_check(q, tau, h2)
    nu = [q[0], q[1], 0, 0]
    sig = sum(nu)
    tnu = sum(n_ * t for n_, t in zip(nu, tau))
    rho_up = sp.nsimplify(((1 - sig) * tnu / sig + sig * taubar) / taubar)
    nuA = [0, q[1], 0, 0]
    rhoA = ((1 - R(1, 4)) * (q[1] * tau[1]) / R(1, 4) + R(1, 4) * taubar) / (2 * q[1] * delta[1]) * Lam / taubar
    res["prop5a"] = {"g_dot_q_is_zero": bool(gq == 0), "delta_signs": [sign_exact(d) for d in delta],
                     "edge_min_sign_row1": s1, "edge_min_sign_row2": s2, "values_decided": n1 + n2,
                     "upper_bound_rho": str(rho_up), "a_star": float(sp.N(a, 20)),
                     "earlier_bound_kappa_A": float(sp.N(rhoA, 20)),
                     "earlier_bound_minus_7/10_sign": sign_exact(rhoA - R(7, 10))}
    tau = [R(1, 100), R(1, 100), R(1, 4), R(1, 4)]
    beta = [sp.sqrt(1 + t) - 1 for t in tau]
    betabar = sum(beta) / 4
    delta = [sp.nsimplify(betabar * wc / wbar - b) for wc, b in zip(w, beta)]
    Lam = sum(qc * sp.Abs(dc) for qc, dc in zip(q, delta))
    taubar = sum(qc * t for qc, t in zip(q, tau))
    a = ((1 - R(1, 4)) * tau[1] + R(1, 4) * taubar) / (2 * q[1] * delta[1])
    g = [R(-9, 100), R(-3, 20), R(21, 100), R(3, 100)]
    gq = sum(qc * gc for qc, gc in zip(q, g))
    h1 = [gc - 2 * t + taubar for gc, t in zip(g, tau)]
    h2 = [gc + 2 * a * dc - 2 * t + taubar for gc, dc, t in zip(g, delta, tau)]
    s1, n1 = edge_check(q, tau, h1)
    s2, n2 = edge_check(q, tau, h2)
    res["prop5b"] = {"g_dot_q_is_zero": bool(gq == 0), "delta_signs": [sign_exact(d) for d in delta],
                     "edge_min_sign_row1": s1, "edge_min_sign_row2": s2, "values_decided": n1 + n2,
                     "rho_star": str(sp.N(a * Lam / taubar, 25)), "a_star": str(sp.N(a, 20))}
    res["prop5c"] = {}
    for D in [1, 4]:
        tau = [sp.Integer(1), 1 + sp.Integer(D), sp.Integer(1), 1 + sp.Integer(D)]
        delta = [1, 1, -1, -1]
        taubar = sum(qc * t for qc, t in zip(q, tau))
        c = 2 * (sp.sqrt(2) - 1)
        a = 1 + (sp.sqrt(2) - 1) * D
        g = [-(1 + c * D), sp.Integer(-1), sp.Integer(1), 1 + c * D]
        gq = sp.simplify(sum(qc * gc for qc, gc in zip(q, g)))
        h1 = [gc - 2 * t + taubar for gc, t in zip(g, tau)]
        h2 = [gc + 2 * a * dc - 2 * t + taubar for gc, dc, t in zip(g, delta, tau)]
        s1, n1 = edge_check(q, tau, h1)
        s2, n2 = edge_check(q, tau, h2)
        res["prop5c"][f"D={D}"] = {"g_dot_q_is_zero": bool(gq == 0), "edge_min_sign_row1": s1,
                                   "edge_min_sign_row2": s2, "values_decided": n1 + n2,
                                   "rho_star": str(sp.nsimplify(sp.simplify(a / taubar))),
                                   "rho_star_float": float(sp.N(a / taubar, 20))}
    tau = [1, 2, 1, 2]
    taubar = R(3, 2)
    ap = R(29, 20)
    worst = 1
    cnt = 0
    for dpos in ([1, 1, 0, 0], [0, 0, 1, 1]):
        h = [-t + taubar - 2 * ap * dp for t, dp in zip(tau, dpos)]
        s, n_ = edge_check(q, [sp.Integer(t) for t in tau], h)
        worst = min(worst, s); cnt += n_
    res["rho1_at_ratio2"] = {"edge_min_sign": worst, "values_decided": cnt,
                             "bound": "R(nu) >= 29/20 for all nu => rho_1 >= 29/30",
                             "a_star_sqrt2_less_than_29/20": bool(sp.sqrt(2) < R(29, 20))}
    p, tL, D, x, y, z = sp.symbols("p tau_L D x y z", positive=True)
    tH = tL + D
    tb = p * tL + (1 - p) * tH
    dL = sp.symbols("delta_L", positive=True)
    Lam = 2 * p * dL
    a = (p * tb + (1 - p) * tL) / Lam
    dH = -p * dL / (1 - p)
    gL = tL - 2 * a * dL
    gH = -p * gL / (1 - p)
    def P(hL, hH, X, Y):
        return (X + Y) * (X * hL + Y * hH) + X * tL + Y * tH
    h1L, h1H = gL - 2 * tL + tb, gH - 2 * tH + tb
    h2L, h2H = gL + 2 * a * dL - 2 * tL + tb, gH + 2 * a * dH - 2 * tH + tb
    chk = {
        "first_row": sp.simplify(P(h1L, h1H, x, y) - (tL * (x + y) * (1 - x / p) + D * y * (1 - x - y))) == 0,
        "edge_y0": sp.simplify(P(h2L, h2H, x, 0) - x * (x * (1 - p) * D + tL)) == 0,
        "edge_x0": sp.simplify(P(h2L, h2H, 0, y) - y * (tL * (1 - y / (1 - p)) + D * (1 - y * (1 + p)))) == 0,
        "edge_xp": sp.simplify(P(h2L, h2H, p, 1 - p - z) - z * (D * (1 - z * (1 + p)) + tL * (1 - z) / (1 - p))) == 0,
        "edge_y1p": sp.simplify(P(h2L, h2H, p - z, 1 - p) - (1 - p) * D * z ** 2) == 0,
        "gH_equals_pD_plus_tauL": sp.simplify(gH - (p * D + tL)) == 0,
        "one_minus_rho": sp.simplify(1 - a * Lam / tb - (1 - p) ** 2 * D / tb) == 0,
    }
    res["thm4_symbolic"] = {k: bool(v) for k, v in chk.items()}
    OUT["C"] = res


def class_program(n, sd_lo, sd_hi, want_duals=False):
    """Four equal classes, sd (lo, lo, hi, hi), needs (1, 2, 1, 2), needs-based split. Returns n * Fbar_n.
    Variables (v_1..v_4, alpha') with y_c = (1 - alpha) xbar_c + v_c/n and alpha' = n alpha."""
    mp.mp.dps = 40
    c0 = 1 / mp.sqrt(2 * mp.pi)
    m = n // 4
    taus = [mp.mpf(sd_lo) ** 2] * 2 + [mp.mpf(sd_hi) ** 2] * 2
    w = [1, 2, 1, 2]
    s_ = [mp.sqrt(1 + t) for t in taus]
    T = m * sum(taus)
    Sig = mp.sqrt(n * n + T)
    xbar = [c0 * (s_[c] - (n + taus[c]) / Sig) for c in range(4)]
    uN = c0 * (m * sum(s_) - Sig)
    W = m * sum(w)
    pbar = [uN * wc / W for wc in w]
    d = [pbar[c] - xbar[c] for c in range(4)]
    rows, rhs, tags = [], [], []
    for mL in range(0, 2 * m + 1):
        for mH in range(0, 2 * m + 1):
            if mL + mH == 0 or mL + mH == n:
                continue
            s = mL + mH
            t = mL * taus[0] + mH * taus[2]
            u = c0 * (mL * s_[0] + mH * s_[2] - mp.sqrt(s * s + t))
            ks1 = sorted({max(0, mL - m), min(m, mL)})
            ks3 = sorted({max(0, mH - m), min(m, mH)})
            for k1 in ks1:
                for k3 in ks3:
                    k = [k1, mL - k1, k3, mH - k3]
                    xk = sum(k[c] * xbar[c] for c in range(4))
                    iota = xk - u
                    dk = sum(k[c] * d[c] for c in range(4))
                    rows.append([-k[c] / n for c in range(4)] + [float(iota / n)])
                    rhs.append(float(iota)); tags.append(("anchor", tuple(k)))
                    rows.append([-k[c] / n for c in range(4)] + [-float(dk / n)])
                    rhs.append(float(iota)); tags.append(("mix", tuple(k)))
    A = np.array(rows)
    b = np.array(rhs)
    Aeq = np.array([[m * n, m * n, m * n, m * n, 0.0]])
    res = linprog([0, 0, 0, 0, -1.0], A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[0.0],
                  bounds=[(None, None)] * 4 + [(0, n)], method="highs")
    assert res.status == 0, res.message
    out = {"n_Fbar": -res.fun, "rows": len(rows)}
    if want_duals:
        lam = -res.ineqlin.marginals
        idx = np.argsort(-lam)[:8]
        out["positive_dual_rows"] = [[tags[i][0], list(tags[i][1]), float(lam[i])] for i in idx if lam[i] > 1e-9]
        Lbar = sum(m * abs(dc) for dc in d)
        Pib = mp.mpf(0)
        for c in range(4):
            mL = 2 * m - (1 if c < 2 else 0)
            mH = 2 * m - (1 if c >= 2 else 0)
            s = n - 1
            t = mL * taus[0] + mH * taus[2]
            u = c0 * (mL * s_[0] + mH * s_[2] - mp.sqrt(s * s + t))
            k = [m] * 4; k[c] -= 1
            Pib += m * (sum(k[j] * xbar[j] for j in range(4)) - u)
        out["rbar_n"] = float(out["n_Fbar"] / n * Lbar / (2 * Pib))
    return out


def part_d():
    res = {}
    t0 = time.time()
    for name, lo, hi, ns in [("sd 0.2/0.4", "0.2", "0.4", [16, 32, 64, 128, 256, 512]),
                             ("sd 0.1/0.5", "0.1", "0.5", [16, 64, 256])]:
        res[name] = {}
        for n in ns:
            res[name][str(n)] = class_program(n, lo, hi, want_duals=True)
    res["seconds"] = time.time() - t0
    OUT["D"] = res


def part_e():
    r = rng(5)
    n = 64
    m = n // 4
    tau = np.repeat([.04, .04, .16, .16], m)
    inB = np.zeros(n, bool); inB[: 2 * m] = True
    k = inB.sum()
    reps, batch = 40, 25000
    iota_B, iota2_B, Pi_t, Pi2_t = [], [], [], []
    for _ in range(reps):
        a = r.standard_normal(batch)
        z = a[:, None] + r.standard_normal((batch, n)) * np.sqrt(tau)[None, :]
        ZN = z.sum(axis=1)
        ZB = z[:, inB].sum(axis=1)
        it = np.abs(ZB) * (ZB * ZN < 0)
        iota_B.append(it.mean()); iota2_B.append((it ** 2).mean())
        Zm = ZN[:, None] - z
        P = (np.abs(Zm) * (Zm * ZN[:, None] < 0)).sum(axis=1)
        Pi_t.append(P.mean()); Pi2_t.append((P ** 2).mean())
    c0 = C0
    s_ = np.sqrt(1 + tau)
    Sig = math.sqrt(n * n + tau.sum())
    xbar = c0 * (s_ - (n + tau) / Sig)
    uB = c0 * (s_[inB].sum() - math.sqrt(k * k + tau[inB].sum()))
    iotabar_B = xbar[inB].sum() - uB
    Pibar = 0.0
    for i in range(n):
        mask = np.ones(n, bool); mask[i] = False
        Pibar += xbar[mask].sum() - c0 * (s_[mask].sum() - math.sqrt((n - 1) ** 2 + tau[mask].sum()))
    se = lambda v: float(np.std(v, ddof=1) / math.sqrt(len(v)))
    res = {
        "n": n, "markets": reps * batch, "blocks": reps,
        "mean_iota_B": float(np.mean(iota_B)), "se_iota_B": se(iota_B), "iotabar_B_closed_form": iotabar_B,
        "mean_square_iota_B": float(np.mean(iota2_B)), "se_mean_square": se(iota2_B),
        "bound_2_over_3pi_taumax^1.5_sqrt_k": 2 / (3 * math.pi) * 0.16 ** 1.5 * math.sqrt(k),
        "mean_Pi_t": float(np.mean(Pi_t)), "se_Pi_t": se(Pi_t), "Pibar_closed_form": Pibar,
        "mean_Pi_t_sq_over_n": float(np.mean(Pi2_t)) / n,
    }
    res["z_iota_B"] = (res["mean_iota_B"] - iotabar_B) / res["se_iota_B"]
    res["z_Pi"] = (res["mean_Pi_t"] - Pibar) / res["se_Pi_t"]
    OUT["E"] = res


def budget_full(tau, w):
    n = len(tau)
    c0 = C0
    s_ = np.sqrt(1 + tau)
    Sig = math.sqrt(n * n + tau.sum())
    xbar = c0 * (s_ - (n + tau) / Sig)
    uN = c0 * (s_.sum() - Sig)
    d = uN * w / w.sum() - xbar
    rows, rhs = [], []
    for mask in range(1, 2 ** n - 1):
        S = np.array([(mask >> i) & 1 for i in range(n)], float)
        s = S.sum()
        u = c0 * (S @ s_ - math.sqrt(s * s + S @ tau))
        iota = S @ xbar - u
        rows.append(np.r_[-S, iota]); rhs.append(iota)
        rows.append(np.r_[-S, -(S @ d)]); rhs.append(iota)
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(rows), b_ub=np.array(rhs),
                  A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[0.0],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    assert res.status == 0
    return -res.fun


def part_f():
    r = rng(6)
    worst = 0.0
    out = []
    for prof in range(4):
        tau = r.uniform(0.05, 0.4, 8)
        w = r.uniform(1, 2, 8)
        F = budget_full(tau, w)
        for eps in [0.002, 0.01]:
            tp = tau + eps * r.uniform(-1, 1, 8)
            wp = w + eps * r.uniform(-1, 1, 8)
            Fp = budget_full(tp, wp)
            ratio = abs(Fp / F - 1) / eps
            worst = max(worst, ratio)
            out.append({"F": F, "F_perturbed": Fp, "eps": eps, "abs_ratio_minus_1_over_eps": ratio})
    OUT["F"] = {"instances": out, "max_abs_ratio_minus_1_over_eps": worst}


if __name__ == "__main__":
    t0 = time.time()
    parts = sys.argv[1:] or ["A", "B", "C", "D", "E", "F"]
    for p_ in parts:
        t = time.time()
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e, "F": part_f}[p_]()
        print(p_, "done", round(time.time() - t, 1), "s", flush=True)
    OUT["seconds_total"] = time.time() - t0
    OUT["parts_run"] = parts
    name = "recheck.json" if len(parts) == 6 else "recheck-" + "".join(parts) + ".json"
    with open(os.path.join(HERE, name), "w") as fh:
        json.dump(OUT, fh, indent=1, default=float)
