"""Size-restricted claims budgets: numerical checks of their elementary properties and of their limits in the
one-type Gaussian benchmark.

Two restrictions of the duality formula (Theorem 1 (thm:duality)) to coalitions with a small side, side(S) =
min(|S|, n - |S|):
  F_s^part  the minimum of E/D (capped at one) over the two-coalition partitions {Q, N \\ Q} with side(Q) <= s;
  F_s^coll  the minimum of E/D (capped at one) over the balanced collections all of whose coalitions have side <= s.

Part A (exact small games, every coalition enumerated). Two-sided games (positions z_it = a_t + e_it, price gap one)
and games with positive stand-alone values (a two-sided game plus an additive game), n = 3 to 9. For each game: F by
the primal budget program and by the dual program over all coalitions (Charnes-Cooper form); F_s^coll by the dual
program restricted to coalitions with side <= s; F_s^part and the single-coalition bound U (Equation 3 (eq:U)) by enumeration;
the closed form of F_1^coll; the formula of F_1^part against U_1. A four-member game with F = 0 < F_1^coll = 1/2 is
checked in exact rational arithmetic.

Part B (the limit game, exact formulas, no randomness except the drawn weight profiles). For the game that gives a
coalition of size s the value h(s) of Lemma 134(a) (lem:gn(a)), with the needs-based target: F_s^part by enumeration of all
coalitions (n <= 12) against the sorted formula with 2s terms; for n up to 4000, the sorted formula against the closed
form min{1, c_0/(vbar_n Gamma_s)}, and F^part_{floor(n/2)} against F_infinity of Proposition 58(a) (prop:gnw(a)).

Part C (simulated benchmark games, n = 12, every coalition enumerated). F, F_s^part, F_s^coll, U_1, the ratio
R_-1 = Pi/(Pi + sum_i (p_i - M_i)^+) of the n coalitions that each leave out one member and 2 Pi/L, against the
limit-game values. Part D (n = 50, single members and pairs only): F_1^part and F_2^part of simulated games against
the limit game, and n R_-1 against tau/(beta MAD_n).

Run:    python size_restricted_budgets.py            (about about 20 seconds (19 s in the recheck's rerun) on one core)
Writes: paper1a/results/size-restricted-budgets/size_restricted_budgets.json
Reads:  nothing.
Seeds:  master seed 20261202; the instance with indices (part, n, cell, rep) uses
        numpy.random.default_rng([20261202, part, n, cell, rep]), and each record entry carries its seed list.
Solver: scipy.optimize.linprog with HiGHS, primal and dual feasibility tolerance 1e-10; values are divided by the
        number of markets before solving.
"""
from __future__ import annotations

import json
import math
import platform
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog

MASTER = 20261202
VERSION = "1.0"
OUT = Path(__file__).resolve().parents[2] / "results" / "size-restricted-budgets" / "size_restricted_budgets.json"
LP_OPTS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
TOL = 1e-7



def subset_sums(x):
    """x: array (n, T). Returns array (2^n, T) with row m = sum of x[i] over the bits i of m."""
    n = x.shape[0]
    out = np.zeros((1 << n,) + x.shape[1:])
    for i in range(n):
        out[1 << i: 2 << i] = out[: 1 << i] + x[i]
    return out


def two_sided_values(z, chunk=4000):
    """Every coalition's value sum_t min(Z_t^+(S), Z_t^-(S)) (price gap one) and the market split x*."""
    n, T = z.shape
    v = np.zeros(1 << n)
    for a in range(0, T, chunk):
        zc = z[:, a:a + chunk]
        sp, sm = subset_sums(np.maximum(zc, 0.0)), subset_sums(np.maximum(-zc, 0.0))
        v += np.minimum(sp, sm).sum(axis=1)
    zp, zm = np.maximum(z, 0.0), np.maximum(-z, 0.0)
    short = zm.sum(0) > zp.sum(0)
    xstar = (zp * short).sum(1) + (zm * ~short).sum(1)
    return v, xstar


def popcounts(n):
    return np.array([bin(m).count("1") for m in range(1 << n)])


def masks_sum(n, vec):
    return subset_sums(np.asarray(vec, float).reshape(n, 1))[:, 0]



def budget_primal(n, v, p):
    """F = max alpha with r and (1 - alpha) r + alpha p in the core; variables y = (1 - alpha) r and alpha."""
    full = (1 << n) - 1
    V = v[full]
    rows, rhs = [], []
    for m in range(1, full):
        ind = [(m >> i) & 1 for i in range(n)]
        pS = sum(p[i] for i in range(n) if ind[i])
        rows.append([-x for x in ind] + [-v[m]]); rhs.append(-v[m])
        rows.append([-x for x in ind] + [-pS]); rhs.append(-v[m])
    res = linprog(c=[0.0] * n + [-1.0], A_ub=np.array(rows), b_ub=np.array(rhs),
                  A_eq=np.array([[1.0] * n + [V]]), b_eq=[V],
                  bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs", options=LP_OPTS)
    assert res.status == 0, res.message
    return -res.fun


def budget_dual(n, v, p, family):
    """min{1, min E/D over balanced collections supported in `family`} by the Charnes-Cooper program."""
    full = (1 << n) - 1
    V = v[full]
    fam = list(family)
    pS = masks_sum(n, p)
    dpos = np.array([max(pS[m] - v[m], 0.0) for m in fam])
    if dpos.max() <= 0:
        return 1.0
    k = len(fam)
    inc = np.array([[(m >> i) & 1 for m in fam] for i in range(n)], float)
    A_eq = np.zeros((n + 1, k + 1))
    A_eq[:n, :k] = inc
    A_eq[:n, k] = -1.0
    A_eq[n, :k] = dpos
    b_eq = np.zeros(n + 1); b_eq[n] = 1.0
    c = np.concatenate([-np.array([v[m] for m in fam]), [V]])
    res = linprog(c=c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (k + 1), method="highs", options=LP_OPTS)
    if res.status == 2:
        return 1.0
    assert res.status == 0, res.message
    return min(1.0, res.fun)


def side_family(n, s):
    pc = popcounts(n)
    full = (1 << n) - 1
    return [m for m in range(1, full) if min(pc[m], n - pc[m]) <= s]


def part_budget(n, v, p, s):
    """F_s^part = min{1, min over proper A with side(A) <= s and p(A) > M(A) of (M(A) - v(A))/(p(A) - v(A))};
    also returns the minimizing coalition (the side with the excess claim) or None."""
    full = (1 << n) - 1
    V = v[full]
    pS = masks_sum(n, p)
    pc = popcounts(n)
    best, arg = 1.0, None
    for m in range(1, full):
        if min(pc[m], n - pc[m]) > s:
            continue
        M = V - v[full ^ m]
        if pS[m] > M:
            r = (M - v[m]) / (pS[m] - v[m])
            if r < best:
                best, arg = r, m
    return best, arg


def U_bound(n, v, p):
    """Eq:U, written independently of part_budget: the ratio over every Q with p(Q) > M(Q)."""
    full = (1 << n) - 1
    V = v[full]
    best = 1.0
    for m in range(1, full):
        members = [i for i in range(n) if (m >> i) & 1]
        pQ = sum(p[i] for i in members)
        MQ = V - v[full ^ m]
        if pQ > MQ:
            best = min(best, (MQ - v[m]) / (pQ - v[m]))
    return best


def U1_bound(n, v, p):
    full = (1 << n) - 1
    V = v[full]
    best = 1.0
    for i in range(n):
        Mi, vi = V - v[full ^ (1 << i)], v[1 << i]
        if p[i] > Mi:
            best = min(best, (Mi - vi) / (p[i] - vi))
    return best


def F1_part_formula(n, v, p):
    """F_1^part = min{1, U_1 terms, and (M_i - v_i)/(M_i - p_i) over the members with p_i < v_i}."""
    full = (1 << n) - 1
    V = v[full]
    best = U1_bound(n, v, p)
    for i in range(n):
        Mi, vi = V - v[full ^ (1 << i)], v[1 << i]
        if p[i] < vi:
            best = min(best, (Mi - vi) / (Mi - p[i]))
    return best


def F1_coll_formula(n, v, p):
    """Closed form for n >= 3: min{1, F_1^part, singleton partition, Pi / sum_i (M_i - p_i)^+}."""
    full = (1 << n) - 1
    V = v[full]
    M = np.array([V - v[full ^ (1 << i)] for i in range(n)])
    vi = np.array([v[1 << i] for i in range(n)])
    p = np.asarray(p, float)
    terms = [1.0, F1_part_formula(n, v, p)]
    dsing = np.maximum(p - vi, 0).sum()
    if dsing > 0:
        terms.append((V - vi.sum()) / dsing)
    Pi = M.sum() - V
    dm1 = np.maximum(M - p, 0).sum()
    if dm1 > 0:
        terms.append(Pi / dm1)
    return min(terms)


def R_minus1(n, v, p):
    full = (1 << n) - 1
    V = v[full]
    M = np.array([V - v[full ^ (1 << i)] for i in range(n)])
    Pi = M.sum() - V
    return Pi / (Pi + np.maximum(np.asarray(p) - M, 0).sum()), Pi



def h(s, tau):
    s = np.asarray(s, float)
    return (s * math.sqrt(1 + tau) - np.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def limit_quantities(w, tau):
    w = np.asarray(w, float)
    n = len(w)
    hn = float(h(n, tau))
    vbar = hn / n
    g = w / w.mean() - 1.0
    phi = lambda t: t * vbar - h(t, tau)
    return n, hn, vbar, g, phi


def limit_part_sorted(w, tau, s):
    """F_s^part of the limit game by the sorted formula: hi family (the t <= s neediest) and lo family (all but the
    b <= s least needy). Returns (value, family, size)."""
    n, hn, vbar, g, phi = limit_quantities(w, tau)
    gd = np.sort(g)[::-1]
    Sp = np.cumsum(gd)
    Sm = np.cumsum(-gd[::-1])
    best, fam, size = 1.0, None, None
    for t in range(1, s + 1):
        N = float(phi(t) + phi(n - t))
        dhi = vbar * Sp[t - 1] - float(phi(n - t))
        if dhi > 0:
            r = N / (N + dhi)
            if r < best:
                best, fam, size = r, "hi", t
        dlo = vbar * Sm[t - 1] - float(phi(t))
        if dlo > 0:
            r = N / (N + dlo)
            if r < best:
                best, fam, size = r, "lo", t
    return best, fam, size


def Gamma(w, s):
    g = np.asarray(w, float) / np.mean(w) - 1.0
    gp = np.sort(np.maximum(g, 0))[::-1][:s].sum()
    gm = np.sort(np.maximum(-g, 0))[::-1][:s].sum()
    return max(gp, gm), gp, gm


def F_inf_gnw(w, tau):
    """Proposition 58(a) (prop:gnw(a))."""
    w = np.sort(np.asarray(w, float))[::-1]
    n = len(w); W = w.sum(); hn = float(h(n, tau))
    best = 1.0
    Wt = np.cumsum(w)
    for t in range(1, n):
        Pt = hn * Wt[t - 1] / W
        if Pt > hn - float(h(n - t, tau)):
            best = min(best, (hn - float(h(n - t, tau)) - float(h(t, tau))) / (Pt - float(h(t, tau))))
    return best


def limit_game_values(n, tau):
    pc = popcounts(n)
    return h(pc, tau)



def part_A(record):
    """Exact small games."""
    out = dict(instances=0, max_primal_dual_gap=0.0, violations={}, cases=[])
    viol = out["violations"]

    def bump(key, bad):
        viol[key] = viol.get(key, 0) + int(bool(bad))

    for n in range(3, 10):
        cells = [("two-sided", T) for T in (1, 3, 10)] + [("additive", T) for T in (3, 10)]
        reps = 6 if n <= 7 else 3
        for cell, (kind, T) in enumerate(cells):
            for rep in range(reps):
                seed = [MASTER, 1, n, cell, rep]
                rng = np.random.default_rng(seed)
                tau = float(rng.choice([1 / 16, 1.0]))
                z = rng.normal(size=(1, T)) + math.sqrt(tau) * rng.normal(size=(n, T))
                v, xs = two_sided_values(z)
                if kind == "additive":
                    a = rng.uniform(0, 1, n) * v[-1] / n
                    v = v + masks_sum(n, a)
                V = v[-1]
                if V <= 0:
                    continue
                if kind == "two-sided":
                    w = rng.choice([1.0, 2.0], n) if rep % 2 == 0 else rng.uniform(1, 3, n)
                    p = V * w / w.sum()
                else:
                    p = V * rng.dirichlet(np.ones(n) * 0.7)
                v, p = v / T, p / T
                full = (1 << n) - 1
                F_pr = budget_primal(n, v, p)
                F_du = budget_dual(n, v, p, range(1, full))
                out["max_primal_dual_gap"] = max(out["max_primal_dual_gap"], abs(F_pr - F_du))
                F = F_du
                half = n // 2
                Fp = [part_budget(n, v, p, s)[0] for s in range(1, half + 1)]
                Fc = [budget_dual(n, v, p, side_family(n, s)) for s in range(1, half + 1)]
                U = U_bound(n, v, p); U1 = U1_bound(n, v, p)
                F1c = F1_coll_formula(n, v, p); F1p = F1_part_formula(n, v, p)
                vi = np.array([v[1 << i] for i in range(n)])
                bump("F_s^coll not monotone", any(Fc[k + 1] > Fc[k] + TOL for k in range(half - 1)))
                bump("F_s^part not monotone", any(Fp[k + 1] > Fp[k] + TOL for k in range(half - 1)))
                bump("F > F_s^coll", any(F > c + TOL for c in Fc))
                bump("F_s^coll > F_s^part", any(c > q + TOL for c, q in zip(Fc, Fp)))
                bump("F_{n/2}^part != U", abs(Fp[-1] - U) > TOL)
                bump("F_{n/2}^coll != F", abs(Fc[-1] - F) > TOL)
                bump("F_1^part != formula", abs(Fp[0] - F1p) > TOL)
                bump("F_1^coll != closed form", abs(Fc[0] - F1c) > TOL)
                if np.all(p >= vi):
                    bump("F_1^part != U_1 although p >= v_i", abs(Fp[0] - U1) > TOL)
                else:
                    out.setdefault("games with some p_i < v_i", 0)
                    out["games with some p_i < v_i"] += 1
                    if Fp[0] < U1 - TOL:
                        out.setdefault("of which F_1^part < U_1", 0)
                        out["of which F_1^part < U_1"] += 1
                if n == 3:
                    bump("n = 3: F_1^coll != F", abs(Fc[0] - F) > TOL)
                Rm1, Pi = R_minus1(n, v, p)
                L = float(np.abs(p - xs / T).sum())
                if kind == "two-sided" and L > 0:
                    bump("R_-1 > 2 Pi / L", Rm1 > 2 * Pi / L + TOL)
                out["instances"] += 1
                out["cases"].append(dict(seed=seed, kind=kind, n=n, T=T, tau=tau, F=F, F_primal=F_pr,
                                         F_part=Fp, F_coll=Fc, U=U, U1=U1, F1_coll_formula=F1c))
    n = 4
    full = 15
    vq = [Fraction(0)] * 16
    for m in range(16):
        vq[m] = Fraction(1, 2) * (((m & 3) == 3) + ((m & 12) == 12))
    pq = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    V = vq[full]
    E = V - vq[3] - vq[12]
    D = max(pq[0] + pq[1] - vq[3], 0) + max(pq[2] + pq[3] - vq[12], 0)
    M = [V - vq[full ^ (1 << i)] for i in range(4)]
    Pi = sum(M) - V
    t_single = [(M[i] - vq[1 << i]) / (pq[i] - vq[1 << i]) for i in range(4) if pq[i] > M[i]]
    t_sing = (V - sum(vq[1 << i] for i in range(4))) / sum(max(pq[i] - vq[1 << i], 0) for i in range(4))
    t_m1 = Pi / sum(max(M[i] - pq[i], 0) for i in range(4))
    F1c = min([Fraction(1)] + t_single + [t_sing, t_m1])
    core_point = [Fraction(1, 4)] * 4
    core_ok = all(sum(core_point[i] for i in range(4) if (m >> i) & 1) >= vq[m] for m in range(1, 16))
    out["exact_example"] = dict(E_pairs=str(E), D_pairs=str(D), F_upper_from_pairs=str(E / D), M=[str(x) for x in M],
                                Pi=str(Pi), F1_coll=str(F1c), equal_split_in_core=core_ok,
                                F_LP=budget_dual(4, np.array([float(x) for x in vq]), np.array([float(x) for x in pq]),
                                                 range(1, full)),
                                F1_coll_LP=budget_dual(4, np.array([float(x) for x in vq]),
                                                       np.array([float(x) for x in pq]), side_family(4, 1)))
    record["A_exact_small_games"] = out


def weight_profiles(n, rng):
    k = lambda rho: max(1, min(n - 1, int(round(rho * n))))
    prof = {}
    for rho in (0.2, 0.5, 0.8):
        w = np.ones(n); w[: k(rho)] = 2.0
        prof[f"two levels, rho={rho}"] = w
    prof["uniform [1,3]"] = rng.uniform(1, 3, n)
    w = np.ones(n); w[: k(0.1)] = 3.0; w[k(0.1): k(0.1) + k(0.4)] = 2.0
    prof["three levels 3/2/1, shares 0.1/0.4/0.5"] = w
    return prof


def part_B(record):
    """The limit game."""
    out = dict(enumeration=[], asymptotics=[])
    worst_enum = 0.0
    for n in (4, 6, 9, 12):
        rng = np.random.default_rng([MASTER, 2, n, 0, 0])
        for tau in (1 / 16, 1.0):
            vals = limit_game_values(n, tau)
            for name, w in weight_profiles(n, rng).items():
                p = float(h(n, tau)) * w / w.sum()
                for s in range(1, n // 2 + 1):
                    enum, _ = part_budget(n, vals, p, s)
                    srt = limit_part_sorted(w, tau, s)[0]
                    worst_enum = max(worst_enum, abs(enum - srt))
                Fhalf = part_budget(n, vals, p, n // 2)[0]
                Fcoll = budget_dual(n, vals, p, range(1, (1 << n) - 1))
                out["enumeration"].append(dict(n=n, tau=tau, weights=name, F_inf_gnw=F_inf_gnw(w, tau),
                                               F_part_half=Fhalf, F_LP=Fcoll))
    out["max |enumerated - sorted formula|"] = worst_enum
    out["max |F_inf(gnw a) - F_LP| (n <= 12)"] = max(abs(e["F_inf_gnw"] - e["F_LP"]) for e in out["enumeration"])
    out["max |F^part_{n/2} - F_LP| (n <= 12)"] = max(abs(e["F_part_half"] - e["F_LP"]) for e in out["enumeration"])
    for n in (20, 50, 100, 400, 1000, 4000):
        rng = np.random.default_rng([MASTER, 2, n, 1, 0])
        for tau in (1 / 16, 1.0, 4.0):
            beta = math.sqrt(1 + tau) - 1
            c0 = tau / (2 * math.sqrt(2 * math.pi))
            vbar = float(h(n, tau)) / n
            for name, w in weight_profiles(n, rng).items():
                g = w / w.mean() - 1
                MAD = float(np.abs(g).mean())
                n_hi, n_lo = int((g > 0).sum()), int((g < 0).sum())
                ss = sorted(set([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, n // 2]))
                ss = [s for s in ss if s <= n // 2]
                rows = []
                for s in ss:
                    Fs, fam, size = limit_part_sorted(w, tau, s)
                    G, gp, gm = Gamma(w, s)
                    closed = min(1.0, c0 / (vbar * G))
                    rows.append(dict(s=s, F_part=Fs, family=fam, size=size, Gamma=G, Gamma_hi=gp, Gamma_lo=gm,
                                     closed_form=closed, ratio=Fs / closed, s_times_1_minus_ratio=s * (1 - Fs / closed),
                                     F_part_over_Finf=Fs / F_inf_gnw(w, tau) if s == n // 2 or s <= 2 else None,
                                     nMAD_over_2Gamma=n * MAD / (2 * G)))
                Finf = F_inf_gnw(w, tau)
                out["asymptotics"].append(dict(n=n, tau=tau, weights=name, MAD=MAD, n_hi=n_hi, n_lo=n_lo,
                                               F_inf=Finf, n_F_inf=n * Finf, tau_over_beta_MAD=tau / (beta * MAD),
                                               rows=rows))
    allrows = [r for a in out["asymptotics"] for r in a["rows"]]
    out["max ratio F_part/closed form (theorem: <= 1)"] = max(r["ratio"] for r in allrows)
    out["max s(1 - ratio) (theorem: bounded)"] = max(r["s_times_1_minus_ratio"] for r in allrows)
    out["max |F^part_{n/2}/F_inf - 1|"] = max(abs(a["rows"][-1]["F_part"] / a["F_inf"] - 1) for a in out["asymptotics"])
    record["B_limit_game"] = out


def part_C(record):
    """Simulated benchmark games, n = 12, every coalition."""
    out = []
    n = 12
    for cell, (tau, theta) in enumerate([(1.0, 3.0), (1.0, 30.0), (1 / 16, 30.0), (1.0, 1000.0)]):
        T = int(round(theta * n ** 1.5))
        for wname, nhi in (("two levels, 6 of weight 2", 6), ("two levels, 9 of weight 2", 9)):
            for rep in range(3 if theta < 1000 else 2):
                seed = [MASTER, 3, n, cell * 10 + nhi, rep]
                rng = np.random.default_rng(seed)
                z = rng.normal(size=(1, T)) + math.sqrt(tau) * rng.normal(size=(n, T))
                v, xs = two_sided_values(z)
                w = np.ones(n); w[:nhi] = 2.0
                V = v[-1]
                p = V * w / w.sum()
                v, p, xs = v / T, p / T, xs / T
                full = (1 << n) - 1
                F = budget_dual(n, v, p, range(1, full))
                F_pr = budget_primal(n, v, p)
                rows = []
                for s in range(1, n // 2 + 1):
                    Fp, arg = part_budget(n, v, p, s)
                    Fc = budget_dual(n, v, p, side_family(n, s))
                    Fbar, fam, size = limit_part_sorted(w, tau, s)
                    pc = bin(arg).count("1") if arg is not None else None
                    bfam = None if pc is None else ("hi and lo" if (pc <= s and pc >= n - s) else
                                                    ("hi" if pc <= s else "lo"))
                    rows.append(dict(s=s, F_part=Fp, F_coll=Fc, limit_F_part=Fbar, ratio_to_limit=Fp / Fbar,
                                     limit_family=fam, limit_size=size, binding_family=bfam,
                                     binding_size=pc, binding_needy=(None if arg is None else
                                                                     int(sum(((arg >> i) & 1) for i in range(nhi))))))
                Rm1, Pi = R_minus1(n, v, p)
                L = float(np.abs(p - xs).sum())
                out.append(dict(seed=seed, tau=tau, theta=theta, T=T, weights=wname, F=F, F_primal=F_pr,
                                F_inf=F_inf_gnw(w, tau), U1=U1_bound(n, v, p), F1_coll_formula=F1_coll_formula(n, v, p),
                                R_minus1=Rm1, two_Pi_over_L=2 * Pi / L, rows=rows))
    record["C_simulated_n12"] = out
    summary = []
    for key in sorted({(c["tau"], c["theta"], c["weights"]) for c in out}):
        cs = [c for c in out if (c["tau"], c["theta"], c["weights"]) == key]
        rows = [r for c in cs for r in c["rows"]]
        agree = sum(1 for r in rows if r["binding_family"] is not None and r["limit_family"] in r["binding_family"])
        summary.append(dict(tau=key[0], theta=key[1], weights=key[2], T=cs[0]["T"], games=len(cs),
                            F_part_over_limit=[min(r["ratio_to_limit"] for r in rows),
                                               max(r["ratio_to_limit"] for r in rows)],
                            F_over_F_inf=[min(c["F"] / c["F_inf"] for c in cs), max(c["F"] / c["F_inf"] for c in cs)],
                            F1_coll_over_F=[min(c["F1_coll_formula"] / c["F"] for c in cs),
                                            max(c["F1_coll_formula"] / c["F"] for c in cs)],
                            F1_coll_equals_R_minus1=sum(abs(c["F1_coll_formula"] - c["R_minus1"]) < TOL for c in cs),
                            F1_coll_LP_minus_formula=max(abs(c["rows"][0]["F_coll"] - c["F1_coll_formula"]) for c in cs),
                            max_F_coll_over_F=max(r["F_coll"] / c["F"] for c in cs for r in c["rows"]),
                            binding_family_agrees_with_limit=f"{agree}/{len(rows)}",
                            max_primal_dual_gap=max(abs(c["F"] - c["F_primal"]) for c in cs)))
    record["C_summary"] = summary


def part_D(record):
    """Simulated benchmark games, n = 50: single members and pairs only."""
    out = []
    n = 50
    for cell, (tau, theta) in enumerate([(1.0, 10.0), (1.0, 100.0)]):
        T = int(round(theta * n ** 1.5))
        for nhi in (25, 40):
            seed = [MASTER, 4, n, cell * 100 + nhi, 0]
            rng = np.random.default_rng(seed)
            z = rng.normal(size=(1, T)) + math.sqrt(tau) * rng.normal(size=(n, T))
            zp, zm = np.maximum(z, 0), np.maximum(-z, 0)
            ZP, ZM = zp.sum(0), zm.sum(0)
            V = float(np.minimum(ZP, ZM).sum())
            short = ZM > ZP
            xs = (zp * short).sum(1) + (zm * ~short).sum(1)
            w = np.ones(n); w[:nhi] = 2.0
            p = V * w / w.sum()
            vN1 = np.array([np.minimum(ZP - zp[i], ZM - zm[i]).sum() for i in range(n)])
            M1 = V - vN1
            Pi = M1.sum() - V
            Rm1 = Pi / (Pi + np.maximum(p - M1, 0).sum())
            best1 = min([1.0] + [M1[i] / p[i] for i in range(n) if p[i] > M1[i]])
            best2 = best1
            for i, j in combinations(range(n), 2):
                vij = float(np.minimum(zp[i] + zp[j], zm[i] + zm[j]).sum())
                vNij = float(np.minimum(ZP - zp[i] - zp[j], ZM - zm[i] - zm[j]).sum())
                pij = p[i] + p[j]
                Mij = V - vNij
                if pij > Mij:
                    best2 = min(best2, (Mij - vij) / (pij - vij))
                pc = V - pij
                Mc = V - vij
                if pc > Mc:
                    best2 = min(best2, (Mc - vNij) / (pc - vNij))
            g = w / w.mean() - 1
            MAD = float(np.abs(g).mean())
            beta = math.sqrt(1 + tau) - 1
            out.append(dict(seed=seed, tau=tau, theta=theta, T=T, n_hi=nhi, F1_part=best1, F2_part=best2,
                            limit_F1_part=limit_part_sorted(w, tau, 1)[0], limit_F2_part=limit_part_sorted(w, tau, 2)[0],
                            n_R_minus1=n * Rm1, n_two_Pi_over_L=n * 2 * Pi / float(np.abs(p - xs).sum()),
                            tau_over_beta_MAD=tau / (beta * MAD), n_F_inf=n * F_inf_gnw(w, tau)))
    record["D_simulated_n50"] = out


def main():
    t0 = time.time()
    record = dict(script="paper1a/code/checks/size_restricted_budgets.py", version=VERSION, master_seed=MASTER,
                  seeds="numpy.random.default_rng([master, part, n, cell, rep]); each instance lists its seed",
                  solver="scipy linprog (HiGHS), primal and dual feasibility tolerance 1e-10",
                  comparison_tolerance=TOL, python=platform.python_version(),
                  libraries=dict(numpy=np.__version__, scipy=scipy.__version__))
    for part in (part_A, part_B, part_C, part_D):
        t = time.time()
        part(record)
        print(f"{part.__name__}: {time.time() - t:.1f} s", flush=True)
    record["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(json.dumps(record, indent=1, default=float) + "\n")
    A = record["A_exact_small_games"]
    print("A: instances", A["instances"], "max primal-dual gap", A["max_primal_dual_gap"])
    for k, c in A["violations"].items():
        print(f"   {k:45s} {c}")
    print("   games with some p_i < v_i:", A.get("games with some p_i < v_i"), "of which F_1^part < U_1:",
          A.get("of which F_1^part < U_1"))
    print("   exact example:", A["exact_example"])
    B = record["B_limit_game"]
    for k in [k for k in B if k.startswith("max")]:
        print(f"B: {k:50s} {B[k]:.3e}")
    for c in record["C_summary"]:
        print("C summary:", c)
    for c in []:
        print("C:", c["tau"], c["theta"], c["weights"], "F/Finf", round(c["F"] / c["F_inf"], 3), "F", round(c["F"], 4), "F1coll/F", round(c["F1_coll_formula"] / c["F"], 3),
              "R-1/F", round(c["R_minus1"] / c["F"], 3), "Fp/limit", [round(r["ratio_to_limit"], 3) for r in c["rows"]],
              "lim fam", [r["limit_family"] for r in c["rows"]], "needy in binder", [r["binding_needy"] for r in c["rows"]],
              "binder size", [r["binding_size"] for r in c["rows"]])
    for d in record["D_simulated_n50"]:
        print("D:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k != "seed"})
    for a in B["asymptotics"]:
        if a["n"] in (100, 1000) and a["tau"] == 1.0:
            print("B:", a["n"], a["weights"], "nMAD/2", round(a["n"] * a["MAD"] / 2, 2),
                  [(r["s"], r["family"], r["size"], round(r["F_part"], 4), round(r["ratio"], 3), round(r["nMAD_over_2Gamma"], 2))
                   for r in a["rows"]])
    print("seconds", record["seconds"])


if __name__ == "__main__":
    main()
