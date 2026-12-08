"""Which coalition attains the single-coalition bound over blocs of at most s members, U_s.

U_s is the minimum, capped at one, of (M(Q) - v(Q))/(p(Q) - v(Q)) over the proper coalitions Q with at most s members
on their smaller side and p(Q) > M(Q), where M(Q) = V - v(N \\ Q). A coalition is need-sorted when no member outside
it has a larger needs weight than a member inside it. The script checks, in two-sided games with price gap one:

Part A (exact rational arithmetic, every coalition enumerated).
  A1  Three small games with integer positions in which the only coalition that attains U_s is not need-sorted.
  A2  Random small games (integer positions, with and without an added additive game, needs-based and arbitrary
      targets): U_s equals the largest U in [0, 1] with Phi_U(Q) = U p(Q) + (1 - U) v(Q) + v(N \\ Q) - V <= 0 for
      every Q with side(Q) <= s; the coalitions that attain U_s < 1 are those with Phi = 0 and p(Q) > M(Q); the
      exchange inequality at every attaining coalition; the share of games whose attaining coalitions are all unsorted.
  A3  Symmetric games v(S) = f(|S|): every attaining coalition is need-sorted.

Part B (simulated benchmark games z_it = a_t + e_it, a_t ~ N(0, 1), e_it ~ N(0, tau), every coalition enumerated,
floating point). For n = 10 and 12, four weight profiles and several numbers of markets T = theta n^(3/2): how often
the attaining coalition is need-sorted, how often it has the size and side of the limit game's, the ratio of the
bound over need-sorted coalitions to U_s, the largest change of a coalition's value when one member is exchanged for
another against the union bound x_s, and the deterministic consequences of the exchange inequality.

Part C (s = 1, larger n, equally spaced weights between one and two): how often the member with the largest weight
attains U_1, for T proportional to n^2 and to n^(3/2), with the explicit probability bound evaluated beside it.

Part D (constants and moments). The constants of the probability bounds two ways (closed form and quadrature), and
Monte Carlo estimates of the per-market variances and third moments that the bounds use, against their proved bounds.
For the limit game (values h(|S|)): every coalition that attains its bound is need-sorted, by enumeration, and the
bound is at least u_s = 1/(sqrt(1 + tau)(1 + 2 beta (omega - 1) s/tau)).

Run:    python size_restricted_binding.py            (about four minutes on one core)
Writes: paper1a/results/size-restricted-binding/size_restricted_binding.json
Reads:  nothing.
Seeds:  master seed 20261207; the draw with indices (part, i, j, k) uses numpy.random.default_rng([20261207, part,
        i, j, k]) and each record entry names its indices. Part A uses random.Random(20261207 * 1000 + case).
"""
from __future__ import annotations

import json
import math
import platform
import random
import time
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import ndtr

MASTER = 20261207
VERSION = "1.0"
OUT = Path(__file__).resolve().parents[2] / "results" / "size-restricted-binding" / "size_restricted_binding.json"
TOL = 1e-9



def bits(m, n):
    return [i for i in range(n) if m >> i & 1]


def two_sided_exact(z):
    """z[i][t] integers. Returns {mask: value} with value = sum_t min(supply, demand) as a Fraction."""
    n, T = len(z), len(z[0])
    v = {}
    for m in range(1 << n):
        tot = 0
        for t in range(T):
            zp = sum(max(z[i][t], 0) for i in range(n) if m >> i & 1)
            zm = sum(max(-z[i][t], 0) for i in range(n) if m >> i & 1)
            tot += min(zp, zm)
        v[m] = Fr(tot)
    return v


def side(m, n):
    k = bin(m).count("1")
    return min(k, n - k)


def is_sorted(m, w, n):
    """No member outside the coalition has a larger weight than a member inside."""
    return min(w[i] for i in range(n) if m >> i & 1) >= max(w[i] for i in range(n) if not m >> i & 1)


def exact_bound(n, v, p, s, keep=None):
    """U_s and the coalitions that attain it (the side whose claim exceeds its cap). p: list of member claims.
    keep: optional predicate on masks restricting the coalitions."""
    full = (1 << n) - 1
    V = v[full]
    best, arg = Fr(1), []
    for m in range(1, full):
        if side(m, n) > s or (keep is not None and not keep(m)):
            continue
        pm = sum(p[i] for i in range(n) if m >> i & 1)
        M = V - v[full ^ m]
        if pm > M:
            r = (M - v[m]) / (pm - v[m])
            if r < best:
                best, arg = r, [m]
            elif r == best:
                arg.append(m)
    return best, (arg if best < 1 else [])


def phi_exact(n, v, p, U, m):
    full = (1 << n) - 1
    pm = sum(p[i] for i in range(n) if m >> i & 1)
    return U * pm + (1 - U) * v[m] + v[full ^ m] - v[full]


def part_A(record):
    out = {}
    examples = [
        dict(name="distinct weights, s = 1", z=[[-3, 3], [-2, 3], [3, -1], [1, -2]], w=[4, 3, 2, 1], s=1),
        dict(name="two levels, s = 2", z=[[-3, 3], [3, -2], [1, 1], [2, -3]], w=[2, 2, 1, 1], s=2),
        dict(name="a member with no trade, s = 1", z=[[1], [-1], [0]], w=[2, 2, 1], s=1),
    ]
    ex_out = []
    for ex in examples:
        z, w, s = ex["z"], ex["w"], ex["s"]
        n = len(z)
        v = two_sided_exact(z)
        full = (1 << n) - 1
        V, W = v[full], sum(w)
        p = [V * Fr(wi, W) for wi in w]
        U, arg = exact_bound(n, v, p, s)
        Us, args = exact_bound(n, v, p, s, keep=lambda m: is_sorted(m, w, n))
        caps = [V - v[full ^ (1 << i)] for i in range(n)]
        ex_out.append(dict(name=ex["name"], positions=z, weights=w, s=s, V=str(V), target=[str(x) for x in p],
                           member_caps=[str(c) for c in caps], U_s=str(U),
                           attaining=[bits(m, n) for m in arg],
                           attaining_sorted=[is_sorted(m, w, n) for m in arg],
                           U_s_over_sorted=str(Us), sorted_attaining=[bits(m, n) for m in args],
                           ratio_sorted_over_U=(str(Us / U) if U > 0 else "U_s = 0")))
    out["A1_examples"] = ex_out

    counts = dict(cases=0, with_U_below_one=0, parametric_violations=0, attaining_set_violations=0,
                  exchange_violations=0, above_U_not_detected=0, needs_cases_below_one=0,
                  needs_cases_all_attaining_unsorted=0, needs_cases_some_attaining_unsorted=0)
    case = 0
    for n in (3, 4, 5):
        for T in (1, 2, 3):
            for rep in range(40):
                case += 1
                rnd = random.Random(MASTER * 1000 + case)
                z = [[rnd.randint(-3, 3) for _ in range(T)] for _ in range(n)]
                v = two_sided_exact(z)
                full = (1 << n) - 1
                if rep % 2 == 1:
                    add = [Fr(rnd.randint(0, 2)) for _ in range(n)]
                    v = {m: v[m] + sum(add[i] for i in range(n) if m >> i & 1) for m in v}
                V = v[full]
                if V == 0:
                    continue
                for kind in ("needs", "arbitrary"):
                    if kind == "needs":
                        w = [rnd.choice([1, 2, 3, 4]) for _ in range(n)]
                    else:
                        w = [rnd.randint(0, 5) for _ in range(n)]
                        if sum(w) == 0:
                            w[0] = 1
                    W = sum(w)
                    p = [V * Fr(wi, W) for wi in w]
                    for s in range(1, n // 2 + 1):
                        counts["cases"] += 1
                        U, arg = exact_bound(n, v, p, s)
                        fam = [m for m in range(1, full) if side(m, n) <= s]
                        ph = {m: phi_exact(n, v, p, U, m) for m in fam}
                        if max(ph.values()) > 0:
                            counts["parametric_violations"] += 1
                        if U < 1:
                            counts["with_U_below_one"] += 1
                            zero = [m for m in fam if ph[m] == 0
                                    and sum(p[i] for i in range(n) if m >> i & 1) > V - v[full ^ m]]
                            if sorted(zero) != sorted(arg):
                                counts["attaining_set_violations"] += 1
                            U2 = U + (1 - U) / 2
                            if not any(phi_exact(n, v, p, U2, m) > 0 for m in arg):
                                counts["above_U_not_detected"] += 1
                            for A in arg:
                                for i in bits(A, n):
                                    for j in bits(full ^ A, n):
                                        Q = A ^ (1 << i) ^ (1 << j)
                                        lhs = U * (p[j] - p[i])
                                        rhs = (1 - U) * (v[A] - v[Q]) + v[full ^ A] - v[full ^ Q]
                                        if lhs > rhs:
                                            counts["exchange_violations"] += 1
                            if kind == "needs":
                                counts["needs_cases_below_one"] += 1
                                srt = [is_sorted(m, w, n) for m in arg]
                                if not any(srt):
                                    counts["needs_cases_all_attaining_unsorted"] += 1
                                if not all(srt):
                                    counts["needs_cases_some_attaining_unsorted"] += 1
    out["A2_random_games"] = dict(counts, design="n in {3,4,5}, T in {1,2,3}, 40 games each, positions uniform on "
                                  "-3..3, every second game with an added additive game (member values 0..2); "
                                  "targets V w/W with w uniform on 1..4 (needs) or on 0..5 (arbitrary); all s",
                                  seed_rule="random.Random(20261207 * 1000 + case), case counted over (n, T, rep)")

    sym = dict(cases=0, with_U_below_one=0, attaining_coalitions=0, unsorted_attaining=0)
    for case in range(300):
        rnd = random.Random(MASTER * 1000 + 5000 + case)
        n = rnd.choice([4, 5, 6, 7])
        per = [Fr(0)]
        for _ in range(n - 1):
            per.append(per[-1] + Fr(rnd.randint(1, 5), rnd.randint(1, 4)))
        f = [Fr(0)] + [per[k - 1] * k for k in range(1, n + 1)]
        v = {m: f[bin(m).count("1")] for m in range(1 << n)}
        w = [rnd.choice([1, 2, 3, 5, 8]) for _ in range(n)]
        V, W = v[(1 << n) - 1], sum(w)
        p = [V * Fr(wi, W) for wi in w]
        for s in range(1, n // 2 + 1):
            sym["cases"] += 1
            U, arg = exact_bound(n, v, p, s)
            if U < 1:
                sym["with_U_below_one"] += 1
                sym["attaining_coalitions"] += len(arg)
                sym["unsorted_attaining"] += sum(1 for m in arg if not is_sorted(m, w, n))
    out["A3_symmetric_games"] = dict(sym, design="300 games v(S) = f(|S|), n in {4,...,7}, f(k)/k strictly "
                                     "increasing with rational steps, weights from {1,2,3,5,8}; all s",
                                     seed_rule="random.Random(20261207 * 1000 + 5000 + case)")
    record["A_exact"] = out



def subset_sums(x):
    """x: array (n, T). Row m of the result is the sum of x[i] over the bits i of m."""
    n = x.shape[0]
    out = np.zeros((1 << n,) + x.shape[1:])
    for i in range(n):
        out[1 << i: 2 << i] = out[: 1 << i] + x[i]
    return out


def all_values(z, chunk=2000):
    """Every coalition's value sum_t min(supply, demand)."""
    n, T = z.shape
    v = np.zeros(1 << n)
    for a in range(0, T, chunk):
        zc = z[:, a:a + chunk]
        v += np.minimum(subset_sums(np.maximum(zc, 0.0)), subset_sums(np.maximum(-zc, 0.0))).sum(axis=1)
    return v


def h_limit(s, tau):
    """Expected value per market of a coalition of s members (the closed form of the limit game)."""
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1 + tau) - np.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def wilson(k, m, zq=1.959964):
    if m == 0:
        return [None, None]
    ph = k / m
    den = 1 + zq * zq / m
    c = (ph + zq * zq / (2 * m)) / den
    hw = zq * math.sqrt(ph * (1 - ph) / m + zq * zq / (4 * m * m)) / den
    return [round(c - hw, 4), round(c + hw, 4)]


def profile(name, n):
    if name == "two levels, half of weight 2":
        return np.array([2.0] * (n // 2) + [1.0] * (n - n // 2))
    if name == "two levels, three quarters of weight 2":
        return np.array([2.0] * (3 * n // 4) + [1.0] * (n - 3 * n // 4))
    if name == "three levels 3, 2, 1":
        k = n // 3
        return np.array([3.0] * k + [2.0] * k + [1.0] * (n - 2 * k))
    if name == "equally spaced between 1 and 2":
        return 2.0 - np.arange(n) / (n - 1)
    raise ValueError(name)


def log_triples(n, s):
    """Ln of the number N_s of triples (Q, i, j) with side(Q) <= s, i in Q, j outside Q."""
    tot = sum(math.comb(n, q) * q * (n - q) for q in range(1, n) if min(q, n - q) <= s)
    return math.log(tot)


def part_B(record):
    tau = 1.0
    cells = []
    plan = [(10, [1.0, 3.0, 30.0, 300.0], 200), (12, [3.0, 30.0], 100)]
    names = ["two levels, half of weight 2", "two levels, three quarters of weight 2", "three levels 3, 2, 1",
             "equally spaced between 1 and 2"]
    L = math.log(20.0)
    for n, thetas, reps in plan:
        full = (1 << n) - 1
        masks = np.arange(1, full)
        pc = np.array([bin(int(m)).count("1") for m in masks])
        sd = np.minimum(pc, n - pc)
        comp = full ^ masks
        member = np.array([[(int(m) >> i) & 1 for i in range(n)] for m in masks], dtype=bool)
        hn = h_limit(np.arange(0, n + 1), tau)
        for pi, name in enumerate(names):
            w = profile(name, n)
            W = w.sum()
            g = w / w.mean() - 1
            wsum = member @ w
            win = np.where(member, w, np.inf).min(axis=1)
            wout = np.where(~member, w, -np.inf).max(axis=1)
            srt = win >= wout
            Eb = hn[n] - hn[pc] - hn[n - pc]
            Db = hn[n] * wsum / W - hn[pc]
            Deltab = Db - Eb
            Rb = np.where(Deltab > 1e-13, Eb / np.where(Deltab > 1e-13, Db, 1.0), np.inf)
            for ti, theta in enumerate(thetas):
                T = int(round(theta * n ** 1.5))
                S = n // 2
                st = {s: dict(below_one=0, zero=0, sorted=0, same_as_limit=0, small_side_is_claiming_side=0, ratio=[],
                              phi_max=0.0, gap_violations=0, ratio_bound_violations=0, ratio_bound_applicable=0,
                              swap_over_x=0.0, swap_event_holds=0, swaps_to_sorted=[], inversion_gap=[])
                      for s in range(1, S + 1)}
                for rep in range(reps):
                    seed = [MASTER, 2, n, pi * 100 + ti, rep]
                    rng = np.random.default_rng(seed)
                    z = rng.standard_normal(T)[None, :] + math.sqrt(tau) * rng.standard_normal((n, T))
                    v = all_values(z)
                    V = v[full]
                    vm, vc = v[masks], v[comp]
                    p = V * wsum / W
                    E = V - vm - vc
                    Delta = p - (V - vc)
                    over = Delta > 1e-12 * V
                    ratio = np.where(over, E / np.where(over, p - vm, 1.0), np.inf)
                    swapmax = np.zeros(S + 1)
                    for i in range(n):
                        for j in range(i + 1, n):
                            sel = member[:, i] & ~member[:, j]
                            d = np.abs(vm[sel] - v[masks[sel] ^ (1 << i) ^ (1 << j)])
                            np.maximum.at(swapmax, sd[sel], d)
                    swapmax = np.maximum.accumulate(swapmax)
                    for s in range(1, S + 1):
                        ok = sd <= s
                        r = np.where(ok, ratio, np.inf)
                        k = int(np.argmin(r))
                        U = r[k]
                        c = st[s]
                        xs = 2 * math.sqrt(tau * T * (math.log(2.0) + log_triples(n, s) + L))
                        c["swap_over_x"] = max(c["swap_over_x"], swapmax[s] / xs)
                        c["swap_event_holds"] += int(swapmax[s] <= xs)
                        if not U < 1:
                            continue
                        c["below_one"] += 1
                        c["sorted"] += int(srt[k])
                        rs = np.where(ok & srt, ratio, np.inf)
                        Usort = min(1.0, rs.min())
                        if U > TOL:
                            c["ratio"].append(Usort / U)
                        else:
                            c["zero"] += 1
                        Ubar = min(1.0, np.where(ok, Rb, np.inf).min())
                        c["same_as_limit"] += int(Rb[k] <= Ubar * (1 + 1e-12))
                        c["small_side_is_claiming_side"] += int(pc[k] <= s)
                        phi = U * Delta - (1 - U) * E
                        c["phi_max"] = max(c["phi_max"], float(np.where(ok, phi, -np.inf).max()) / V)
                        A = member[k]
                        inv = max(0.0, float((g[~A][None, :] - g[A][:, None]).max()))
                        c["inversion_gap"].append(inv)
                        if U > TOL and inv > (2 - U) * n * swapmax[s] / (U * V) + TOL:
                            c["gap_violations"] += 1
                        order = sorted(range(n), key=lambda i: (-w[i], not A[i], i))
                        As = np.zeros(n, dtype=bool)
                        As[order[:int(pc[k])]] = True
                        kk = int((A & ~As).sum())
                        c["swaps_to_sorted"].append(kk)
                        ms = int(sum(1 << i for i in range(n) if As[i]))
                        Es = V - v[ms] - v[full ^ ms]
                        if 2 * kk * swapmax[s] < Es:
                            c["ratio_bound_applicable"] += 1
                            if Usort > U / (1 - 2 * kk * swapmax[s] / Es) + TOL:
                                c["ratio_bound_violations"] += 1
                for s in range(1, S + 1):
                    c = st[s]
                    m = c["below_one"]
                    rat = np.array(c["ratio"]) if c["ratio"] else np.array([1.0])
                    cells.append(dict(
                        n=n, tau=tau, profile=name, theta=theta, T=T, s=s, games=reps,
                        seed_rule=f"default_rng([{MASTER}, 2, {n}, {pi * 100 + ti}, rep]), rep = 0..{reps - 1}",
                        games_with_U_below_one=m, games_with_U_zero=c["zero"], binder_need_sorted=c["sorted"],
                        share_need_sorted=(round(c["sorted"] / m, 4) if m else None),
                        wilson95_need_sorted=wilson(c["sorted"], m),
                        binder_has_limit_ratio=c["same_as_limit"],
                        binder_small_side_claims=c["small_side_is_claiming_side"],
                        mean_Usorted_over_U=round(float(rat.mean()), 6),
                        se_Usorted_over_U=(float(f"{rat.std(ddof=1) / math.sqrt(len(rat)):.2g}") if len(rat) > 1 else None),
                        max_Usorted_over_U=round(float(rat.max()), 6),
                        mean_exchanges_to_sorted=(round(float(np.mean(c["swaps_to_sorted"])), 4) if m else None),
                        mean_inversion_gap=(round(float(np.mean(c["inversion_gap"])), 6) if m else None),
                        max_phi_over_V=c["phi_max"], gap_bound_violations=c["gap_violations"],
                        ratio_bound_applicable=c["ratio_bound_applicable"],
                        ratio_bound_violations=c["ratio_bound_violations"],
                        max_exchange_change_over_x_s=round(c["swap_over_x"], 4),
                        games_inside_exchange_event=c["swap_event_holds"]))
    record["B_enumerated_benchmark"] = dict(
        design="z_it = a_t + e_it, a_t ~ N(0,1), e_it ~ N(0,tau), tau = 1, price gap one, T = round(theta n^1.5); "
               "every coalition enumerated; x_s = 2 sqrt(tau T (ln(2 N_s) + L)) with L = ln 20",
        cells=cells)


def member_caps(z, chunk=20000):
    """V and the caps M_i = V - v(N \\ i) of a two-sided game, without enumerating coalitions."""
    n, T = z.shape
    V = 0.0
    M = np.zeros(n)
    for a in range(0, T, chunk):
        zc = z[:, a:a + chunk]
        zp, zm = np.maximum(zc, 0.0), np.maximum(-zc, 0.0)
        Zp, Zm = zp.sum(0), zm.sum(0)
        vt = np.minimum(Zp, Zm)
        V += vt.sum()
        M += (vt[None, :] - np.minimum(Zp[None, :] - zp, Zm[None, :] - zm)).sum(1)
    return V, M


def moment_constants(tau):
    """The constants of the probability bounds: closed forms, and kappa_2 also by quadrature."""
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    m0 = float(ndtr(2.0) - ndtr(1.0))
    m1 = phi(1.0) - phi(2.0)
    m2 = m0 + phi(1.0) - 2 * phi(2.0)
    kappa2 = 2 * (m0 * m2 - m1 * m1)
    q0 = quad(phi, 1, 2)[0]
    q1 = quad(lambda x: x * phi(x), 1, 2)[0]
    q2 = quad(lambda x: x * x * phi(x), 1, 2)[0]
    kappa2_quad = 2 * (q0 * q2 - q1 * q1)
    st = math.sqrt(tau)
    qa = float(ndtr(st) - ndtr(st / 2))
    return dict(tau=tau, kappa2=kappa2, kappa2_quadrature=kappa2_quad, q_a=qa,
                sigma_min_sq=tau * kappa2 * qa / 2, sigma_0_sq=tau * kappa2 * qa * float(ndtr(-1.0)) ** 2,
                third_moment_pair=8 * tau ** 1.5 / math.sqrt(math.pi),
                third_moment_weighted=64 * tau ** 1.5 / math.sqrt(math.pi))


def single_member_bound(n, T, tau, omega=2.0):
    """The bound on Pr(the member with the largest weight attains U_1), equally spaced weights between 1 and omega,
    minimised over the number m of members compared. Returns (bound, m)."""
    k = moment_constants(tau)
    smin = math.sqrt(k["sigma_min_sq"])
    best = (1.0, 1)
    for m in range(2, n + 1):
        rho = (omega - 1) * (m - 1) / (n - 1) / (omega - (omega - 1) * (m - 1) / (n - 1))
        per = (2 * rho * math.sqrt(T * (1 + tau)) / (smin * math.sqrt(2 * math.pi))
               + 1.12 * k["third_moment_pair"] / (smin ** 3 * math.sqrt(T)) + 1.0 / T)
        b = 1.0 / m + (m - 1) * per
        if b < best[0]:
            best = (b, m)
        if (m - 1) * per > 1:
            break
    return best


def part_C(record):
    tau = 1.0
    cells = []
    plan = []
    for n in (20, 40, 80, 160):
        for label, T in (("T = 0.05 n^2", 0.05 * n * n), ("T = 0.5 n^2", 0.5 * n * n), ("T = 5 n^2", 5.0 * n * n),
                         ("T = 3 n^1.5", 3.0 * n ** 1.5)):
            plan.append((n, label, int(round(T))))
    for ci, (n, label, T) in enumerate(plan):
        reps = 200 if n <= 80 else 100
        w = profile("equally spaced between 1 and 2", n)
        top = int(np.argmax(w))
        below, zero, hit, rat, rank = 0, 0, 0, [], []
        for rep in range(reps):
            rng = np.random.default_rng([MASTER, 3, n, ci, rep])
            V, M = 0.0, np.zeros(n)
            for a in range(0, T, 20000):
                b = min(T, a + 20000)
                z = rng.standard_normal(b - a)[None, :] + math.sqrt(tau) * rng.standard_normal((n, b - a))
                Vc, Mc = member_caps(z)
                V += Vc
                M += Mc
            p = V * w / w.sum()
            r = np.where(p > M, M / p, np.inf)
            k = int(np.argmin(r))
            if r[k] < 1:
                below += 1
                hit += int(k == top)
                if r[k] > TOL:
                    rat.append(min(1.0, r[top]) / r[k])
                else:
                    zero += 1
                rank.append(k + 1)
        bound, m_best = single_member_bound(n, T, tau)
        rat = np.array(rat) if rat else np.array([1.0])
        cells.append(dict(n=n, tau=tau, markets=label, T=T, games=reps,
                          seed_rule=f"default_rng([{MASTER}, 3, {n}, {ci}, rep]), rep = 0..{reps - 1}",
                          games_with_U1_below_one=below, games_with_U1_zero=zero, neediest_member_attains=hit,
                          share_neediest_attains=(round(hit / below, 4) if below else None),
                          wilson95=wilson(hit, below),
                          mean_need_rank_of_binder=(round(float(np.mean(rank)), 3) if rank else None),
                          mean_Usorted_over_U=round(float(rat.mean()), 6),
                          se_Usorted_over_U=(float(f"{rat.std(ddof=1) / math.sqrt(len(rat)):.2g}") if len(rat) > 1 else None),
                          proved_upper_bound_on_probability=round(min(1.0, bound), 4), bound_m=m_best))
    first = None
    grid = []
    for e in range(3, 16):
        n = 10 ** e
        b, m = single_member_bound(n, n ** 1.5, tau)
        grid.append(dict(n=f"1e{e}", bound=float(f"{min(1.0, b):.4g}"), m=m))
        if first is None and b < 0.5:
            first = f"1e{e}"
    record["C_single_member"] = dict(
        design="s = 1, weights equally spaced between 1 and 2, tau = 1; the binder of U_1 is the member with the "
               "smallest M_i/w_i among those with p_i > M_i",
        cells=cells, bound_along_T_equal_n_to_1p5=grid, first_decade_with_bound_below_half=first)


def part_D(record):
    out = dict(constants=[moment_constants(t) for t in (1.0 / 16, 1.0, 4.0)])
    d1 = []
    for ti, tau in enumerate((1.0 / 16, 1.0, 4.0)):
        k = moment_constants(tau)
        for n in (8, 20, 80):
            rng = np.random.default_rng([MASTER, 4, 1, ti, n])
            Tm = 200000
            z = rng.standard_normal(Tm)[None, :] + math.sqrt(tau) * rng.standard_normal((n, Tm))
            zp, zm = np.maximum(z, 0.0), np.maximum(-z, 0.0)
            Zp, Zm = zp.sum(0), zm.sum(0)
            vt = np.minimum(Zp, Zm)
            M1 = vt - np.minimum(Zp - zp[0], Zm - zm[0])
            M2 = vt - np.minimum(Zp - zp[1], Zm - zm[1])
            Y = M1 - M2
            d1.append(dict(tau=tau, n=n, markets=Tm, seed=[MASTER, 4, 1, ti, n],
                           variance_estimate=float(f"{Y.var():.5g}"), proved_lower_bound=k["sigma_min_sq"],
                           third_moment_estimate=float(f"{np.mean(np.abs(Y) ** 3):.5g}"),
                           proved_upper_bound=k["third_moment_pair"],
                           max_abs_Y_minus_abs_position_difference=float(np.max(np.abs(Y) - np.abs(z[0] - z[1]))),
                           max_cap_minus_abs_position=float(np.max(M1 - np.abs(z[0]))),
                           lower_bound_holds=bool(Y.var() >= k["sigma_min_sq"]),
                           upper_bound_holds=bool(np.mean(np.abs(Y) ** 3) <= k["third_moment_pair"])))
    out["D1_cap_differences"] = d1
    d2 = []
    configs = [(8, 1), (8, 2), (8, 4), (8, 6), (20, 3), (20, 10), (20, 17), (20, 18)]
    for ti, tau in enumerate((1.0 / 16, 1.0)):
        k = moment_constants(tau)
        for ci, (n, a) in enumerate(configs):
            rng = np.random.default_rng([MASTER, 4, 2, ti, ci])
            Tm = 200000
            z = rng.standard_normal(Tm)[None, :] + math.sqrt(tau) * rng.standard_normal((n, Tm))
            zp, zm = np.maximum(z, 0.0), np.maximum(-z, 0.0)
            i, j = a - 1, a
            Ap, Am = zp[:a].sum(0), zm[:a].sum(0)
            Cp, Cm = zp[a:].sum(0), zm[a:].sum(0)
            vA, vC = np.minimum(Ap, Am), np.minimum(Cp, Cm)
            vA2 = np.minimum(Ap - zp[i] + zp[j], Am - zm[i] + zm[j])
            vC2 = np.minimum(Cp - zp[j] + zp[i], Cm - zm[j] + zm[i])
            X = vA - vA2
            dz = np.abs(z[i] - z[j])
            entry = dict(tau=tau, n=n, size_of_A=a, markets=Tm, seed=[MASTER, 4, 2, ti, ci],
                         max_abs_X_minus_abs_position_difference=float(np.max(np.abs(X) - dz)),
                         mean_X=float(f"{X.mean():.3g}"), se_mean_X=float(f"{X.std() / math.sqrt(Tm):.2g}"),
                         cosh_checks=[], weighted=[])
            for lam in (0.5, 1.0, 2.0):
                l = lam / math.sqrt(tau)
                est = float(np.mean(np.cosh(l * X)))
                entry["cosh_checks"].append(dict(lambda_times_sqrt_tau=lam, mean_cosh=float(f"{est:.6g}"),
                                                 bound=float(f"{math.exp(l * l * tau):.6g}"),
                                                 holds=bool(est <= math.exp(l * l * tau))))
            for U in (0.1, 0.5, 1.0):
                Y = (1 - U) * X + (vC - vC2)
                entry["weighted"].append(dict(U=U, variance_estimate=float(f"{Y.var():.5g}"),
                                              proved_lower_bound=U * U * k["sigma_0_sq"],
                                              third_moment_estimate=float(f"{np.mean(np.abs(Y) ** 3):.5g}"),
                                              proved_upper_bound=k["third_moment_weighted"],
                                              lower_bound_holds=bool(Y.var() >= U * U * k["sigma_0_sq"]),
                                              upper_bound_holds=bool(np.mean(np.abs(Y) ** 3) <= k["third_moment_weighted"])))
            d2.append(entry)
    out["D2_exchange_terms"] = d2
    record["D_constants_and_moments"] = out


def limit_sorted_bounds(w, tau):
    """Ubar_s for s = 1..floor(n/2) in the limit game, from the 2s need-sorted ratios, and the lower bound u_s."""
    n = len(w)
    g = np.sort(w / w.mean() - 1)[::-1]
    hn = h_limit(np.arange(0, n + 1), tau)
    vbar = hn[n] / n
    phi = np.arange(0, n + 1) * vbar - hn
    Sp = np.concatenate([[0.0], np.cumsum(g)])
    Sm = np.concatenate([[0.0], np.cumsum(-g[::-1])])
    beta = math.sqrt(1 + tau) - 1
    omega = w.max() / w.min()
    out, lower = [], []
    best = 1.0
    for s in range(1, n // 2 + 1):
        N = hn[n] - hn[s] - hn[n - s]
        if vbar * Sp[s] > phi[n - s]:
            best = min(best, N / (phi[s] + vbar * Sp[s]))
        if vbar * Sm[s] > phi[s]:
            best = min(best, N / (phi[n - s] + vbar * Sm[s]))
        out.append(best)
        lower.append(1.0 / (math.sqrt(1 + tau) * (1 + 2 * beta * (omega - 1) * s / tau)))
    return np.array(out), np.array(lower)


def part_D3(record):
    """The limit game: every attaining coalition is need-sorted (enumeration), and Ubar_s >= u_s."""
    enum = dict(cases=0, with_Ubar_below_one=0, attaining_coalitions=0, unsorted_attaining=0,
                max_abs_difference_sorted_formula=0.0)
    lower = dict(cases=0, violations=0, smallest_Ubar_over_u=float("inf"))
    names = ["two levels, half of weight 2", "two levels, three quarters of weight 2", "three levels 3, 2, 1",
             "equally spaced between 1 and 2"]
    for ti, tau in enumerate((1.0 / 16, 1.0, 4.0)):
        for n in (8, 12):
            full = (1 << n) - 1
            masks = np.arange(1, full)
            pc = np.array([bin(int(m)).count("1") for m in masks])
            sd = np.minimum(pc, n - pc)
            member = np.array([[(int(m) >> i) & 1 for i in range(n)] for m in masks], dtype=bool)
            hn = h_limit(np.arange(0, n + 1), tau)
            profs = [profile(nm, n) for nm in names]
            rng = np.random.default_rng([MASTER, 4, 3, ti, n])
            profs += [rng.uniform(1.0, 3.0, n) for _ in range(3)]
            for w in profs:
                wsum = member @ w
                srt = np.where(member, w, np.inf).min(axis=1) >= np.where(~member, w, -np.inf).max(axis=1)
                Eb = hn[n] - hn[pc] - hn[n - pc]
                Db = hn[n] * wsum / w.sum() - hn[pc]
                ok = Db - Eb > 1e-13
                Rb = np.where(ok, Eb / np.where(ok, Db, 1.0), np.inf)
                Us, _ = limit_sorted_bounds(w, tau)
                for s in range(1, n // 2 + 1):
                    enum["cases"] += 1
                    Ubar = min(1.0, np.where(sd <= s, Rb, np.inf).min())
                    enum["max_abs_difference_sorted_formula"] = max(enum["max_abs_difference_sorted_formula"],
                                                                    abs(Ubar - Us[s - 1]))
                    if Ubar < 1:
                        enum["with_Ubar_below_one"] += 1
                        att = (sd <= s) & (Rb <= Ubar * (1 + 1e-12))
                        enum["attaining_coalitions"] += int(att.sum())
                        enum["unsorted_attaining"] += int((att & ~srt).sum())
        for n in (8, 12, 50, 400, 2000):
            rng = np.random.default_rng([MASTER, 4, 4, ti, n])
            profs = [profile(nm, n) for nm in names] + [rng.uniform(1.0, hi, n) for hi in (1.5, 3.0, 10.0)]
            for w in profs:
                Us, lo = limit_sorted_bounds(w, tau)
                lower["cases"] += len(Us)
                lower["violations"] += int((Us < lo - 1e-12).sum())
                lower["smallest_Ubar_over_u"] = min(lower["smallest_Ubar_over_u"], float((Us / lo).min()))
    lower["smallest_Ubar_over_u"] = round(lower["smallest_Ubar_over_u"], 4)
    record["D_constants_and_moments"]["D3_limit_game"] = dict(
        enumeration=enum, lower_bound_u_s=lower,
        design="tau in {1/16, 1, 4}; enumeration at n = 8 and 12, the four named profiles and three profiles uniform "
               "on [1, 3] (seed [20261207, 4, 3, tau index, n]); lower bound at n = 8, 12, 50, 400, 2000, the four "
               "named profiles and uniform profiles on [1, 1.5], [1, 3], [1, 10] (seed [20261207, 4, 4, tau index, "
               "n]), every s, with omega the profile's own largest over smallest weight")


def main():
    t0 = time.time()
    record = dict(script="size_restricted_binding.py", version=VERSION, master_seed=MASTER,
                  seed_rule="numpy.random.default_rng([20261207, part, i, j, k]); Part A: random.Random(20261207 * "
                            "1000 + case)",
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  tolerance=TOL)
    for name, fn in (("A", part_A), ("B", part_B), ("C", part_C), ("D", part_D), ("D3", part_D3)):
        t1 = time.time()
        fn(record)
        print(f"part {name} done in {time.time() - t1:.1f} s", flush=True)
    record["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")
    print(f"wrote {OUT.name} in {record['seconds']} s")


if __name__ == "__main__":
    main()
