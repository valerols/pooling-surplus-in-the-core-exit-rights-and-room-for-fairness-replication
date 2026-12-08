"""Independent recheck for the independent check of a working note

Written by the independent checker without reading the author's script beyond its docstring. Parts:
  A1  random small games (two-sided, two-sided plus additive, random targets with some p_i < v_i): F by the primal
      program of Definition 1 (def:budget) (not by duality), F_s^coll by a Charnes-Cooper program over coalitions of side <= s,
      F_s^part and U, U_1 by enumeration; checks Lemma 1's reading, Proposition 1(a)-(f).
  A3  the exact examples of Proposition 1(d) and (g) in Fraction arithmetic.
  B   the limit game: Proposition 2 (sorted formula) against enumeration of all coalitions (n <= 14); Proposition 3
      with its explicit constants (omega and MAD_min taken as the profile's own max/min and MAD_n), n = 20 to 4000.
  T1  Theorem 1 as a deterministic transfer: limit-game x, y perturbed coalition by coalition at the extremes allowed
      by Lemma 3 (stronger than Lemma 3, which ties the y's through the e_i), bounds checked; and Proposition 4's
      conclusion X(A) >= Gamma_s(1 - zeta - C_4/s) with the note's constant C_4 (including the cases with
      Rbar_A = 1, whose argument the independent check supplies, finding P4-a).
  C   simulated two-sided games of the benchmark (n = 10): Theorem 2(a) chain, Proposition 1 relations.
Master seed 20261203; instance seeds numpy.random.default_rng([20261203, part, i, j]). Floating point (computed),
except A3 (exact rationals). Writes recheck.json next to this file.
"""
from __future__ import annotations

import json
import math
import time
from fractions import Fraction as Fr
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

MASTER = 20261203
TOL = 1e-7
OPTS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)


def rng(*idx):
    return np.random.default_rng([MASTER, *idx])



def masks(n):
    return list(range(1, (1 << n) - 1))


def members(m, n):
    return [i for i in range(n) if m >> i & 1]


def size(m):
    return bin(m).count("1")


def side(m, n):
    k = size(m)
    return min(k, n - k)


def twosided_values(z):
    """z: (n, T) positions. v(S) = sum_t min(Z+, Z-). Returns array over all 2^n masks."""
    n, T = z.shape
    v = np.zeros(1 << n)
    pos = np.maximum(z, 0)
    neg = np.maximum(-z, 0)
    for m in range(1, 1 << n):
        idx = members(m, n)
        v[m] = np.minimum(pos[idx].sum(0), neg[idx].sum(0)).sum()
    return v


def market_split(z):
    """x*_i of Equation 7 (eq:market) with gap one: short market (demand > supply) pays suppliers, long pays demanders."""
    pos = np.maximum(z, 0)
    neg = np.maximum(-z, 0)
    Zp, Zm = pos.sum(0), neg.sum(0)
    short = Zm > Zp
    return (pos * short + neg * (~short)).sum(1)


def primal_F(v, p, n):
    """Max alpha s.t. y = (1-alpha) r with r in core, m = y + alpha p in core. Variables (y_1..y_n, alpha)."""
    V = v[(1 << n) - 1]
    A_ub, b_ub = [], []
    for m in masks(n):
        ind = np.array([1.0 if m >> i & 1 else 0.0 for i in range(n)])
        pS = float(ind @ p)
        A_ub.append(np.r_[-ind, -v[m]]); b_ub.append(-v[m])
        A_ub.append(np.r_[-ind, -pS]); b_ub.append(-v[m])
    A_eq = [np.r_[np.ones(n), V]]
    b_eq = [V]
    c = np.r_[np.zeros(n), -1.0]
    bounds = [(None, None)] * n + [(0, 1)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds,
                  method="highs", options=OPTS)
    assert res.status == 0, res.message
    alpha = res.x[-1]
    if 1 - alpha > 1e-6:
        return alpha, res.x[:n] / (1 - alpha)
    A2 = [-np.array([1.0 if m >> i & 1 else 0.0 for i in range(n)]) for m in masks(n)]
    b2 = [-v[m] for m in masks(n)]
    r2 = linprog(np.zeros(n), A_ub=np.array(A2), b_ub=b2, A_eq=np.ones((1, n)), b_eq=[V],
                 bounds=[(None, None)] * n, method="highs", options=OPTS)
    assert r2.status == 0, r2.message
    return alpha, r2.x


def coll_F(v, p, n, coals):
    """min{1, min E/D over balanced collections supported in coals}; Charnes-Cooper."""
    V = v[(1 << n) - 1]
    k = len(coals)
    d = np.array([max(sum(p[i] for i in members(m, n)) - v[m], 0.0) for m in coals])
    c = np.r_[-np.array([v[m] for m in coals]), V]
    A_eq = np.zeros((n + 1, k + 1))
    for j, m in enumerate(coals):
        for i in members(m, n):
            A_eq[i, j] = 1.0
    A_eq[:n, k] = -1.0
    A_eq[n, :k] = d
    b_eq = np.r_[np.zeros(n), 1.0]
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (k + 1), method="highs", options=OPTS)
    if res.status == 2:
        return 1.0
    assert res.status == 0, res.message
    return min(1.0, res.fun)


def part_F(v, p, n, s):
    V = v[(1 << n) - 1]
    best = 1.0
    for m in masks(n):
        if side(m, n) > s:
            continue
        c = (1 << n) - 1 - m
        pA = sum(p[i] for i in members(m, n))
        E = V - v[m] - v[c]
        D = max(pA - v[m], 0) + max(V - pA - v[c], 0)
        if D > 1e-12:
            best = min(best, E / D)
    return best


def U_bound(v, p, n, only_single=False):
    V = v[(1 << n) - 1]
    best = 1.0
    for m in masks(n):
        if only_single and size(m) != 1:
            continue
        c = (1 << n) - 1 - m
        pQ = sum(p[i] for i in members(m, n))
        MQ = V - v[c]
        if pQ > MQ + 1e-12:
            best = min(best, (MQ - v[m]) / (pQ - v[m]))
    return best


def part_A1():
    out = dict(instances=0, violations={}, games_with_p_below_v=0, F1part_below_U1=0, max_closed_form_gap=0.0)
    viol = out["violations"]

    def flag(name, cond):
        viol.setdefault(name, 0)
        if not cond:
            viol[name] += 1

    j = 0
    for n in range(3, 8):
        for rep in range(24):
            g = rng(1, n, rep)
            kind = rep % 3
            T = int(g.integers(1, 6))
            tau = float(g.choice([1 / 16, 1.0, 4.0]))
            z = g.normal(size=(1, T)) + math.sqrt(tau) * g.normal(size=(n, T))
            v = twosided_values(z)
            V0 = v[-1] if False else v[(1 << n) - 1]
            if kind >= 1:
                a = g.uniform(0, 1, n) * (V0 + 1) / n
                for m in range(1, 1 << n):
                    v[m] += sum(a[i] for i in members(m, n))
            V = v[(1 << n) - 1]
            if V <= 1e-9:
                continue
            if kind == 2:
                p = g.dirichlet(np.ones(n) * 0.5) * V
            else:
                w = g.uniform(1, 3, n)
                p = V * w / w.sum()
            vi = np.array([v[1 << i] for i in range(n)])
            M = np.array([V - v[(1 << n) - 1 - (1 << i)] for i in range(n)])
            Pi = M.sum() - V
            F, r = primal_F(v, p, n)
            half = n // 2
            Fc = [coll_F(v, p, n, [m for m in masks(n) if side(m, n) <= s]) for s in range(1, half + 1)]
            Fp = [part_F(v, p, n, s) for s in range(1, half + 1)]
            U = U_bound(v, p, n)
            U1 = U_bound(v, p, n, only_single=True)
            out["instances"] += 1
            for s in range(half - 1):
                flag("coll monotone", Fc[s] >= Fc[s + 1] - TOL)
                flag("part monotone", Fp[s] >= Fp[s + 1] - TOL)
            for s in range(half):
                flag("F <= coll", F <= Fc[s] + TOL)
                flag("coll <= part", Fc[s] <= Fp[s] + TOL)
            flag("part_{n/2} = U", abs(Fp[-1] - U) < TOL)
            flag("coll_{n/2} = F (primal)", abs(Fc[-1] - F) < TOL)
            f1 = U1
            for i in range(n):
                if p[i] < vi[i] - 1e-12:
                    f1 = min(f1, (M[i] - vi[i]) / (M[i] - p[i]))
            flag("1(d) formula", abs(Fp[0] - f1) < TOL)
            if (p < vi - 1e-12).any():
                out["games_with_p_below_v"] += 1
                if Fp[0] < U1 - TOL:
                    out["F1part_below_U1"] += 1
            else:
                flag("1(d) equality when p >= v", abs(Fp[0] - U1) < TOL)
            terms = [1.0, Fp[0]]
            dsing = np.maximum(p - vi, 0).sum()
            if dsing > 1e-12:
                terms.append((V - vi.sum()) / dsing)
            dm1 = np.maximum(M - p, 0).sum()
            if dm1 > 1e-12:
                terms.append(Pi / dm1)
            cf = min(terms)
            out["max_closed_form_gap"] = max(out["max_closed_form_gap"], abs(cf - Fc[0]))
            flag("1(e) closed form", abs(cf - Fc[0]) < TOL)
            if n == 3:
                flag("n=3: coll_1 = F", abs(Fc[0] - F) < TOL)
            rs = [r]
            if kind == 0:
                rs.append(market_split(z))
            for rr in rs:
                L = np.abs(p - rr).sum()
                if L > 1e-9:
                    flag("1(f) denominator", dm1 >= L / 2 - 1e-9)
                    flag("1(f) R_-1 <= 2Pi/L", Pi / dm1 <= 2 * Pi / L + TOL)
            j += 1
    return out


def part_A3():
    v = {(): Fr(0), (1,): Fr(1), (2,): Fr(0), (3,): Fr(0), (1, 2): Fr(1), (1, 3): Fr(1), (2, 3): Fr(0),
         (1, 2, 3): Fr(2)}
    V = v[(1, 2, 3)]
    x = {1: Fr(4, 3), 2: Fr(1, 3), 3: Fr(1, 3)}
    core = all(sum(x[i] for i in S) >= v[S] for S in v)
    p = {1: Fr(0), 2: Fr(1), 3: Fr(1)}
    M = {i: V - v[tuple(j for j in (1, 2, 3) if j != i)] for i in (1, 2, 3)}
    U1 = min([Fr(1)] + [(M[i] - v[(i,)]) / (p[i] - v[(i,)]) for i in (1, 2, 3) if p[i] > M[i]])
    E = V - v[(1,)] - v[(2, 3)]
    D = max(p[1] - v[(1,)], 0) + max(p[2] + p[3] - v[(2, 3)], 0)
    ex_d = dict(core=core, M=[str(M[i]) for i in (1, 2, 3)], U1=str(U1), ratio=str(E / D))
    n = 4
    N = (1, 2, 3, 4)

    def val(S):
        S = set(S)
        return Fr(1, 2) * ({1, 2} <= S) + Fr(1, 2) * ({3, 4} <= S)

    Vg = val(N)
    pg = {1: Fr(1), 2: Fr(0), 3: Fr(0), 4: Fr(0)}
    subsets = [S for k in range(1, 4) for S in combinations(N, k)]
    core_g = all(Fr(len(S), 4) >= val(S) for S in subsets)
    Mg = {i: Vg - val([j for j in N if j != i]) for i in N}
    Pig = sum(Mg.values()) - Vg
    parts = {}
    for S in subsets:
        C = tuple(j for j in N if j not in S)
        pS = sum(pg[i] for i in S)
        E = Vg - val(S) - val(C)
        D = max(pS - val(S), 0) + max(Vg - pS - val(C), 0)
        if D > 0:
            parts[S] = E / D
    F2 = min([Fr(1)] + list(parts.values()))
    F1p = min([Fr(1)] + [r for S, r in parts.items() if min(len(S), 4 - len(S)) == 1])
    Rsing = (Vg - sum(val([i]) for i in N)) / sum(max(pg[i] - val([i]), 0) for i in N)
    Rm1 = Pig / sum(max(Mg[i] - pg[i], 0) for i in N)
    ex_g = dict(core=core_g, E_pairs=str(Vg - val((1, 2)) - val((3, 4))), F2_part=str(F2), F1_part=str(F1p),
                R_sing=str(Rsing), R_minus1=str(Rm1), F1_coll=str(min(Fr(1), F1p, Rsing, Rm1)), Pi=str(Pig))
    return dict(example_d=ex_d, example_g=ex_g)



def h(s, tau):
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1 + tau) - np.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def limit_sorted(w, tau, smax):
    """Fbar_s for s = 1..smax by Proposition 2 (own implementation)."""
    n = len(w)
    vb = float(h(n, tau)) / n
    g = w / w.mean() - 1
    gs = np.sort(g)[::-1]
    Sp = np.r_[0, np.cumsum(gs)]
    Sm = np.r_[0, np.cumsum(-gs[::-1])]
    t = np.arange(n + 1, dtype=float)
    phi = t * vb - h(t, tau)
    Nt = float(h(n, tau)) - h(t, tau) - h(n - t, tau)
    out, fam = [], []
    cur, cf = 1.0, None
    for s in range(1, smax + 1):
        dh = vb * Sp[s] - phi[n - s]
        if dh > 0:
            r = Nt[s] / (phi[s] + vb * Sp[s])
            if r < cur:
                cur, cf = r, ("hi", s)
        dl = vb * Sm[s] - phi[s]
        if dl > 0:
            r = Nt[s] / (phi[n - s] + vb * Sm[s])
            if r < cur:
                cur, cf = r, ("lo", s)
        out.append(cur)
        fam.append(cf)
    return np.array(out), fam


def limit_enum(w, tau, smax):
    n = len(w)
    H = float(h(n, tau))
    pb = H * w / w.sum()
    hv = h(np.arange(n + 1), tau)
    res = []
    for s in range(1, smax + 1):
        best = 1.0
        for m in masks(n):
            if side(m, n) > s:
                continue
            a = size(m)
            pA = pb[members(m, n)].sum()
            E = H - hv[a] - hv[n - a]
            D = max(pA - hv[a], 0) + max(H - pA - hv[n - a], 0)
            if D > 1e-14:
                best = min(best, E / D)
        res.append(best)
    return np.array(res)


def profile(kind, n, g):
    if kind == "two0.2":
        k = round(0.2 * n); return np.r_[np.full(k, 2.0), np.ones(n - k)]
    if kind == "two0.5":
        k = n // 2; return np.r_[np.full(k, 2.0), np.ones(n - k)]
    if kind == "two0.8":
        k = round(0.8 * n); return np.r_[np.full(k, 2.0), np.ones(n - k)]
    if kind == "unif":
        return 1 + 2 * (np.arange(n) + 0.5) / n
    if kind == "three":
        a, b = round(0.1 * n), round(0.4 * n)
        return np.r_[np.full(a, 3.0), np.full(b, 2.0), np.ones(n - a - b)]
    if kind == "random":
        return g.uniform(1, 4, n)
    raise ValueError(kind)


def prop3_constants(w, tau):
    n = len(w)
    g = w / w.mean() - 1
    omega = w.max() / w.min()
    mad = np.abs(g).mean()
    beta = math.sqrt(1 + tau) - 1
    gamma0 = mad / 2
    a0 = tau / (beta * gamma0)
    C3 = max(2 * math.sqrt(1 + tau) * a0, tau * math.sqrt(1 + tau) * (omega - 1) / gamma0 + a0)
    return dict(omega=omega, mad=mad, beta=beta, gamma0=gamma0, a0=a0, C3=C3, g=g)


def gamma_s(g, s):
    gp = np.sort(np.maximum(g, 0))[::-1]
    gm = np.sort(np.maximum(-g, 0))[::-1]
    return max(gp[:s].sum(), gm[:s].sum())


def part_B():
    out = dict(enum_max_diff=0.0, enum_cases=0, prop3_cases=0, prop3_violations=0, prop3_max_upper_ratio=0.0,
               prop3_max_s_times_gap=0.0, prop3_min_lower_slack=None)
    for i, n in enumerate([4, 5, 6, 8, 9, 11, 12, 14]):
        for j, kind in enumerate(["two0.2", "two0.5", "two0.8", "unif", "three", "random", "random"]):
            for tau in (1 / 16, 1.0, 4.0):
                w = profile(kind, n, rng(2, i, j))
                fs, _ = limit_sorted(w, tau, n // 2)
                fe = limit_enum(w, tau, n // 2)
                out["enum_max_diff"] = max(out["enum_max_diff"], float(np.abs(fs - fe).max()))
                out["enum_cases"] += 1
    for i, n in enumerate([20, 50, 100, 400, 1000, 4000]):
        for j, kind in enumerate(["two0.2", "two0.5", "two0.8", "unif", "three", "random"]):
            for tau in (1 / 16, 1.0, 4.0):
                w = profile(kind, n, rng(3, i, j))
                k = prop3_constants(w, tau)
                if n < tau / k["beta"]:
                    continue
                fs, _ = limit_sorted(w, tau, n // 2)
                vb = float(h(n, tau)) / n
                c0 = tau / (2 * math.sqrt(2 * math.pi))
                for s in range(1, n // 2 + 1):
                    G = gamma_s(k["g"], s)
                    X = c0 / (vb * G)
                    up = min(1.0, X)
                    lo = (1 - k["C3"] / s) * up
                    out["prop3_cases"] += 1
                    ok = (fs[s - 1] <= up * (1 + 1e-12)) and (up <= k["a0"] / s * (1 + 1e-12)) and \
                         (fs[s - 1] >= lo - 1e-12) and (G >= k["gamma0"] * s * (1 - 1e-12))
                    if not ok:
                        out["prop3_violations"] += 1
                    out["prop3_max_upper_ratio"] = max(out["prop3_max_upper_ratio"], fs[s - 1] / up)
                    out["prop3_max_s_times_gap"] = max(out["prop3_max_s_times_gap"], s * (1 - fs[s - 1] / up))
                    if lo > 0:
                        sl = fs[s - 1] - lo
                        m = out["prop3_min_lower_slack"]
                        out["prop3_min_lower_slack"] = sl if m is None else min(m, sl)
    return out



def part_T1():
    out = dict(cases=0, thm1_violations=0, prop4_cases=0, prop4_violations=0, prop4_rbar1_cases=0,
               max_lower_slack_used=0.0)
    for i, n in enumerate([8, 10, 12, 14]):
        for j, kind in enumerate(["two0.2", "two0.5", "two0.8", "unif", "random"]):
            for tau in (1.0, 4.0):
                w = profile(kind, n, rng(4, i, j))
                k = prop3_constants(w, tau)
                if n < tau / k["beta"]:
                    continue
                H = float(h(n, tau)); vb = H / n
                c0 = tau / (2 * math.sqrt(2 * math.pi))
                hv = h(np.arange(n + 1), tau)
                g = k["g"]
                ms = masks(n)
                a = np.array([size(m) for m in ms]); sd = np.minimum(a, n - a)
                gA = np.array([g[members(m, n)].sum() for m in ms])
                phi = np.arange(n + 1) * vb - hv
                xbar = H - hv[a] - hv[n - a]
                ybar = vb * gA - phi[n - a]
                fs, _ = limit_sorted(w, tau, n // 2)
                for e_idx, (eta, delta) in enumerate([(1e-3, 1e-3), (1e-2, 5e-3), (3e-2, 2e-2), (0.0, 0.05)]):
                    for s in range(1, n // 2 + 1):
                        sel = sd <= s
                        eps = s * eta + delta * c0
                        xi = k["a0"] * math.sqrt(1 + tau) * (eta / c0 + delta / s)
                        Fb = fs[s - 1]
                        G = gamma_s(g, s)
                        for mode in range(6):
                            gg = rng(5, i, j, e_idx * 100 + s * 10 + mode)
                            if mode == 0:
                                x = (1 - delta) * xbar; y = ybar + eps
                            elif mode == 1:
                                x = (1 + delta) * xbar; y = ybar - eps
                            else:
                                x = xbar * (1 + delta * gg.uniform(-1, 1, len(ms)))
                                y = ybar + eps * gg.uniform(-1, 1, len(ms))
                            ok = sel & (y > 0)
                            R = np.where(ok, x / np.where(ok, x + y, 1), np.inf)
                            Fs = min(1.0, R.min())
                            out["cases"] += 1
                            lo_b = (1 - delta) * Fb / (1 + xi)
                            hi_b = (1 + delta) * Fb / (1 - xi) if xi < 1 else np.inf
                            if not (lo_b - 1e-12 <= Fs <= hi_b + 1e-12):
                                out["thm1_violations"] += 1
                            zeta = 2 * delta + 2 * xi
                            if Fs < 1 and zeta <= 0.5 and delta < 1:
                                A = int(np.argmin(R))
                                X = gA[A] if a[A] <= s else gA[A]
                                beta = k["beta"]; g0 = k["gamma0"]; a0 = k["a0"]; om = k["omega"]
                                cu = g0 / (4 * math.sqrt(1 + tau) * (om - 1))
                                C4 = max(2 * a0,
                                         4 * math.sqrt(1 + tau) * tau / (beta * g0), tau / (2 * cu) + a0)
                                out["prop4_cases"] += 1
                                if ybar[A] <= 0:
                                    out["prop4_rbar1_cases"] += 1
                                if not (X <= G + 1e-12 and X >= G * (1 - zeta - C4 / s) - 1e-12):
                                    out["prop4_violations"] += 1
    return out



def part_C():
    out = dict(games=0, violations=0, F1coll_equals_Rm1=0, ratios_part_over_limit={})
    n = 10
    for j, (tau, theta) in enumerate([(1.0, 3.0), (1.0, 30.0), (1 / 16, 30.0)]):
        T = int(round(theta * n ** 1.5))
        lst = []
        for rep in range(3):
            g = rng(6, j, rep)
            z = g.normal(size=(1, T)) + math.sqrt(tau) * g.normal(size=(n, T))
            v = twosided_values(z)
            V = v[(1 << n) - 1]
            w = np.r_[np.full(4, 2.0), np.ones(n - 4)]
            p = V * w / w.sum()
            vs = v / T
            ps = p / T
            F, _ = primal_F(vs, ps, n)
            M = np.array([V - v[(1 << n) - 1 - (1 << i)] for i in range(n)])
            Pi = M.sum() - V
            xs = market_split(z)
            L = np.abs(p - xs).sum()
            Fc1 = coll_F(vs, ps, n, [m for m in masks(n) if side(m, n) <= 1])
            Fcs = [coll_F(vs, ps, n, [m for m in masks(n) if side(m, n) <= s]) for s in (2, 3)]
            Rm1 = Pi / np.maximum(M - p, 0).sum()
            ok = F <= Fcs[1] + TOL and Fcs[1] <= Fcs[0] + TOL and Fcs[0] <= Fc1 + TOL and Fc1 <= Rm1 + TOL and \
                Rm1 <= 2 * Pi / L + TOL
            out["games"] += 1
            out["violations"] += 0 if ok else 1
            out["F1coll_equals_Rm1"] += int(abs(Fc1 - Rm1) < TOL)
            fl, _ = limit_sorted(w, tau, n // 2)
            lst += [part_F(vs, ps, n, s) / fl[s - 1] for s in range(1, n // 2 + 1)]
        out["ratios_part_over_limit"][f"tau={tau}, theta={theta}"] = [min(lst), max(lst)]
    return out


def constants():
    tau = 1 / 16
    beta = math.sqrt(1 + tau) - 1
    tb = tau / beta
    fac = tb * (4 / 3) / (1 / 3)
    return dict(tau_over_beta_1_16=tb, one_plus_sqrt=1 + math.sqrt(1 + tau), factor_F_over_U1_times_n=fac,
                at_15=fac / 15, at_50=fac / 50,
                T_n12=[round(t * 12 ** 1.5) for t in (3, 30, 1000)], T_n50=[round(t * 50 ** 1.5) for t in (10, 100)],
                tau_over_beta_MAD_tau1_rho05=1 / (math.sqrt(2) - 1) / (1 / 3),
                tau_over_beta_MAD_tau1_rho08=1 / (math.sqrt(2) - 1) / (2 * 0.8 * 0.2 / 1.8))


if __name__ == "__main__":
    t0 = time.time()
    res = dict(script="paper1a/results/size-restricted-budgets-recheck/recheck.py", master_seed=MASTER)
    res["constants"] = constants()
    res["A3_exact"] = part_A3()
    res["A1_small_games"] = part_A1()
    res["B_limit_game"] = part_B()
    res["T1_transfer"] = part_T1()
    res["C_simulated_n10"] = part_C()
    res["seconds"] = round(time.time() - t0, 1)
    with open(__file__.replace("recheck.py", "recheck.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
