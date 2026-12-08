"""Independent recheck for the independent check of a working note

Written by the independent checker without reading the author's script. Exact rational arithmetic throughout
(fractions.Fraction), including an exact two-phase simplex (Bland's rule) that computes the claims budget F directly
from Definition 1 (def:budget) of 1A:

    F = max alpha  s.t.  y(S) + alpha v(S) >= v(S),  y(S) + alpha p(S) >= v(S)  (every proper S),
                         y(N) + alpha V = V,  0 <= alpha <= 1,  y >= 0,

which is the definition after the substitution y = (1 - alpha) r (for alpha < 1; at alpha = 1 it forces y = 0 and
p in C(v)); y >= 0 cuts nothing because r_i >= v({i}) >= 0. So F here does not rest on Theorem 1 (thm:duality); the duality
minimum over the independent checker's own enumeration of minimal balanced collections is computed separately and compared.

Master seed: MASTER = 20261202 (fixed integer). Part k draws from numpy.random.default_rng([MASTER, k]).
Run: python3 paper1a/results/three-member-budget-recheck/recheck.py  (writes recheck.json next to this file).
"""
import itertools
import json
import os
import sys
import time
from fractions import Fraction as Fr

import numpy as np

MASTER = 20261202
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recheck.json")


def simplex_max(c, A_eq, b_eq):
    """Max c.x s.t. A_eq x = b_eq, x >= 0, exact. Returns (value, x) or (None, None) if infeasible.
    The objective is bounded in every use here (alpha <= 1)."""
    m = len(A_eq)
    nv = len(c)
    A = [list(map(Fr, row)) for row in A_eq]
    b = [Fr(x) for x in b_eq]
    for i in range(m):
        if b[i] < 0:
            A[i] = [-a for a in A[i]]
            b[i] = -b[i]
    T = [A[i] + [Fr(1) if j == i else Fr(0) for j in range(m)] + [b[i]] for i in range(m)]
    basis = [nv + i for i in range(m)]
    ncol = nv + m

    def pivot(r, col):
        pv = T[r][col]
        T[r] = [x / pv for x in T[r]]
        for i in range(m):
            if i != r and T[i][col] != 0:
                f = T[i][col]
                Ti, Tr = T[i], T[r]
                T[i] = [Ti[k] - f * Tr[k] for k in range(ncol + 1)]
        basis[r] = col

    def run(obj, allowed):
        while True:
            cb = [obj[j] for j in basis]
            enter = None
            for j in range(ncol):
                if not allowed[j] or j in basis:
                    continue
                red = obj[j] - sum(cb[i] * T[i][j] for i in range(m))
                if red > 0:
                    enter = j
                    break
            if enter is None:
                return True
            best = None
            for i in range(m):
                if T[i][enter] > 0:
                    ratio = T[i][-1] / T[i][enter]
                    if best is None or ratio < best[0] or (ratio == best[0] and basis[i] < basis[best[1]]):
                        best = (ratio, i)
            if best is None:
                return False
            pivot(best[1], enter)

    obj1 = [Fr(0)] * nv + [Fr(-1)] * m
    run(obj1, [True] * ncol)
    if sum(T[i][-1] for i in range(m) if basis[i] >= nv) != 0:
        return None, None
    for i in range(m):
        if basis[i] >= nv:
            for j in range(nv):
                if T[i][j] != 0:
                    pivot(i, j)
                    break
    obj2 = [Fr(x) for x in c] + [Fr(0)] * m
    allowed = [True] * nv + [False] * m
    ok = run(obj2, allowed)
    assert ok
    x = [Fr(0)] * nv
    for i in range(m):
        if basis[i] < nv:
            x[basis[i]] = T[i][-1]
    return sum(Fr(c[j]) * x[j] for j in range(nv)), x


def budget_lp(n, v, p):
    """Exact F(v, p) from the definition. v: dict frozenset -> Fraction (all nonempty subsets), p list."""
    N = frozenset(range(n))
    V = v[N]
    proper = [S for S in v if 0 < len(S) < n]
    ns = 2 * len(proper)
    nv = n + 1 + ns + 1
    rows, rhs = [], []
    k = 0
    for S in proper:
        pS = sum(p[i] for i in S)
        for coef in (v[S], pS):
            row = [Fr(0)] * nv
            for i in S:
                row[i] = Fr(1)
            row[n] = Fr(coef)
            row[n + 1 + k] = Fr(-1)
            k += 1
            rows.append(row)
            rhs.append(v[S])
    row = [Fr(1)] * n + [Fr(V)] + [Fr(0)] * (ns + 1)
    rows.append(row)
    rhs.append(V)
    row = [Fr(0)] * nv
    row[n] = Fr(1)
    row[-1] = Fr(1)
    rows.append(row)
    rhs.append(Fr(1))
    c = [Fr(0)] * nv
    c[n] = Fr(1)
    val, x = simplex_max(c, rows, rhs)
    return val


def box_budget_lp(l, u, V, p):
    """Exact F(K, p) for K = {l <= x <= u, x(N) = V}, any reals; y = (1 - alpha) r split as y+ - y-."""
    n = len(l)
    nv = 2 * n + 1 + 4 * n + 1
    rows, rhs = [], []
    k = 0

    def mk(i, a_coef, sign_slack, b):
        nonlocal k
        row = [Fr(0)] * nv
        row[i] = Fr(1)
        row[n + i] = Fr(-1)
        row[2 * n] = Fr(a_coef)
        row[2 * n + 1 + k] = Fr(sign_slack)
        k += 1
        rows.append(row)
        rhs.append(Fr(b))

    for i in range(n):
        mk(i, l[i], -1, l[i])
        mk(i, u[i], +1, u[i])
        mk(i, p[i], -1, l[i])
        mk(i, p[i], +1, u[i])
    row = [Fr(0)] * nv
    for i in range(n):
        row[i] = Fr(1)
        row[n + i] = Fr(-1)
    row[2 * n] = Fr(V)
    rows.append(row)
    rhs.append(Fr(V))
    row = [Fr(0)] * nv
    row[2 * n] = Fr(1)
    row[-1] = Fr(1)
    rows.append(row)
    rhs.append(Fr(1))
    c = [Fr(0)] * nv
    c[2 * n] = Fr(1)
    val, _ = simplex_max(c, rows, rhs)
    return val


def min_share_lp(n, l, u, V, S):
    """Exact min x(S) over the box (Lemma 2), x >= 0 assumed (l >= 0)."""
    nv = n + 2 * n
    rows, rhs = [], []
    for i in range(n):
        row = [Fr(0)] * nv
        row[i] = Fr(1); row[n + 2 * i] = Fr(-1); rows.append(row); rhs.append(l[i])
        row = [Fr(0)] * nv
        row[i] = Fr(1); row[n + 2 * i + 1] = Fr(1); rows.append(row); rhs.append(u[i])
    rows.append([Fr(1)] * n + [Fr(0)] * (2 * n)); rhs.append(V)
    c = [Fr(0)] * nv
    for i in S:
        c[i] = Fr(-1)
    val, _ = simplex_max(c, rows, rhs)
    return -val


def solve_exact(cols, n):
    """Solve sum_k w_k 1_{S_k} = 1_N; return (rank_full, unique_solution or None)."""
    k = len(cols)
    M = [[Fr(1) if i in cols[j] else Fr(0) for j in range(k)] + [Fr(1)] for i in range(n)]
    r = 0
    piv = []
    for c in range(k):
        pr = None
        for i in range(r, n):
            if M[i][c] != 0:
                pr = i
                break
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        pv = M[r][c]
        M[r] = [x / pv for x in M[r]]
        for i in range(n):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][t] - f * M[r][t] for t in range(k + 1)]
        piv.append(c)
        r += 1
    for i in range(r, n):
        if M[i][k] != 0:
            return False, None
    if r < k:
        return False, "dependent"
    w = [Fr(0)] * k
    for i, c in enumerate(piv):
        w[c] = M[i][k]
    return True, w


def minimal_balanced(n, include_grand=False):
    members = range(n)
    coal = [frozenset(S) for s in range(1, n + (1 if include_grand else 0)) for S in itertools.combinations(members, s)]
    out = []
    for k in range(1, n + 1):
        for cols in itertools.combinations(coal, k):
            full, w = solve_exact(list(cols), n)
            if full and all(x > 0 for x in w):
                out.append((cols, w))
    return out


def canon(cols, n):
    best = None
    for perm in itertools.permutations(range(n)):
        key = tuple(sorted(tuple(sorted(perm[i] for i in S)) for S in cols))
        if best is None or key < best:
            best = key
    return best


def all_subsets(n):
    return [frozenset(S) for s in range(1, n + 1) for S in itertools.combinations(range(n), s)]


def twosided_game(n, Z, g):
    """Z[i][t] positions, g[t] gaps; Equation 6 (eq:value)."""
    v = {}
    for S in all_subsets(n):
        tot = Fr(0)
        for t in range(len(g)):
            sp = sum(max(Z[i][t], 0) for i in S)
            dm = sum(max(-Z[i][t], 0) for i in S)
            tot += Fr(g[t]) * min(sp, dm)
        v[S] = tot
    return v


def caps(n, v):
    N = frozenset(range(n))
    V = v[N]
    M = [V - v[N - {i}] for i in range(n)]
    return M, sum(M) - V


def in_core(n, v, x):
    N = frozenset(range(n))
    if sum(x) != v[N]:
        return False
    return all(sum(x[i] for i in S) >= v[S] for S in v)


def ED(n, v, p, cols, w):
    N = frozenset(range(n))
    E = v[N] - sum(wk * v[S] for S, wk in zip(cols, w))
    D = sum(wk * max(sum(p[i] for i in S) - v[S], Fr(0)) for S, wk in zip(cols, w))
    return E, D


def duality_min(n, v, p, mbc):
    best = Fr(1)
    for cols, w in mbc:
        E, D = ED(n, v, p, cols, w)
        if D > 0 and E / D < best:
            best = E / D
    return best


def core_nonempty(n, v, mbc):
    V = v[frozenset(range(n))]
    return all(sum(wk * v[S] for S, wk in zip(cols, w)) <= V for cols, w in mbc)


def box_formula(l, u, V, p):
    """B(l, u, p) of Lemma 1, written from the statement."""
    n = len(l)
    terms = [Fr(1)]
    for i in range(n):
        if p[i] > u[i]:
            terms.append((u[i] - l[i]) / (p[i] - l[i]))
        if p[i] < l[i]:
            terms.append((u[i] - l[i]) / (u[i] - p[i]))
    d1 = sum(max(p[i] - l[i], Fr(0)) for i in range(n))
    if d1 > 0:
        terms.append((V - sum(l)) / d1)
    d2 = sum(max(u[i] - p[i], Fr(0)) for i in range(n))
    if d2 > 0:
        terms.append((sum(u) - V) / d2)
    return min(terms)


def B_game(n, v, p):
    N = frozenset(range(n))
    M, Pi = caps(n, v)
    l = [v[frozenset([i])] for i in range(n)]
    return box_formula(l, M, v[N], p)


def random_claims(rng, n, V, allow_zero=True):
    lo = 0 if allow_zero else 1
    while True:
        w = [int(x) for x in rng.integers(lo, 7, size=n)]
        if sum(w) > 0:
            return [Fr(V) * wi / sum(w) for wi in w]


def random_general_game(rng, n, mbc, zero_norm=False, pair_scale=6):
    v = {}
    N = frozenset(range(n))
    for S in all_subsets(n):
        if S == N:
            continue
        if len(S) == 1:
            v[S] = Fr(0) if zero_norm or rng.random() < 0.5 else Fr(int(rng.integers(0, 3)))
        else:
            v[S] = Fr(int(rng.integers(0, pair_scale + 1)))
    need = max([sum(wk * v[S] for S, wk in zip(cols, w)) for cols, w in mbc] + [Fr(1)])
    shift = int(rng.integers(-2, 4))
    v[N] = max(Fr(1), need + shift)
    return v


def random_twosided(rng, n):
    T = int(rng.integers(1, 4))
    Z = [[int(x) for x in rng.integers(-2, 3, size=T)] for _ in range(n)]
    g = [int(x) for x in rng.integers(1, 3, size=T)]
    return twosided_game(n, Z, g)


def fstr(x):
    return str(x)


def main():
    t0 = time.time()
    rec = {"master_seed": MASTER, "rng": "numpy.random.default_rng([MASTER, k]) for part k"}

    mbc = {}
    part1 = {}
    for n in (2, 3, 4):
        L = minimal_balanced(n)
        mbc[n] = L
        classes = {}
        for cols, w in L:
            key = canon(cols, n)
            classes.setdefault(key, []).append(sorted(set(str(x) for x in w)))
        part1[n] = {"count": len(L), "classes": len(classes),
                    "class_sizes": {str(k): len(vv) for k, vv in sorted(classes.items(), key=lambda kv: (len(kv[0]), kv[0]))},
                    "weights": {str(k): vv[0] for k, vv in classes.items()}}
        part1[n]["count_with_grand"] = len(minimal_balanced(n, include_grand=True))
    t5 = time.time()
    L5 = minimal_balanced(5)
    mbc[5] = L5
    part1[5] = {"count": len(L5), "seconds": round(time.time() - t5, 1)}
    rec["part1_minimal_balanced"] = part1
    print("part1", {n: part1[n]["count"] for n in part1}, round(time.time() - t0, 1), flush=True)

    rng = np.random.default_rng([MASTER, 2])
    diffs, done, kinds = 0, 0, {}
    for _ in range(1500):
        n = int(rng.integers(2, 5))
        l = [Fr(int(x), int(rng.integers(1, 4))) for x in rng.integers(-4, 4, size=n)]
        u = [l[i] + Fr(int(rng.integers(0, 6)), int(rng.integers(1, 3))) for i in range(n)]
        lo, hi = sum(l), sum(u)
        V = lo + (hi - lo) * Fr(int(rng.integers(0, 5)), 4)
        q = [Fr(int(x), int(rng.integers(1, 4))) for x in rng.integers(-6, 7, size=n - 1)]
        p = q + [V - sum(q)]
        F = box_budget_lp(l, u, V, p)
        B = box_formula(l, u, V, p)
        done += 1
        if F != B:
            diffs += 1
    rec["part2_lemma1_boxes"] = {"instances": done, "differences_exact": diffs}
    print("part2", rec["part2_lemma1_boxes"], round(time.time() - t0, 1), flush=True)

    rng = np.random.default_rng([MASTER, 3])
    p3 = {"twosided": {"planned": 1500, "V0": 0, "compared": 0, "F_ne_B": 0, "F_ne_dual": 0, "short_ne": 0,
                       "one_over": 0, "one_over_iff_fail": 0, "ties": 0},
          "general": {"planned": 2500, "no_core": 0, "compared": 0, "F_ne_B": 0, "F_ne_dual": 0,
                      "vi0_short_ne": 0, "vi0_cases": 0, "one_over": 0, "one_over_iff_fail": 0}}
    n = 3
    N = frozenset(range(n))
    for kind in ("twosided", "general"):
        R = p3[kind]
        for _ in range(R["planned"]):
            if kind == "twosided":
                v = random_twosided(rng, n)
                if v[N] == 0:
                    R["V0"] += 1
                    continue
            else:
                v = random_general_game(rng, n, mbc[3], zero_norm=rng.random() < 0.4)
                if not core_nonempty(n, v, mbc[3]):
                    R["no_core"] += 1
                    continue
            V = v[N]
            p = random_claims(rng, n, V)
            F = budget_lp(n, v, p)
            assert F is not None
            B = B_game(n, v, p)
            R["compared"] += 1
            R["F_ne_B"] += F != B
            R["F_ne_dual"] += F != duality_min(n, v, p, mbc[3])
            M, Pi = caps(n, v)
            if all(v[frozenset([i])] == 0 for i in range(n)):
                e = [max(p[i] - M[i], Fr(0)) for i in range(n)]
                terms = [Fr(1)] + [M[i] / p[i] for i in range(n) if p[i] > M[i]]
                if Pi + sum(e) > 0:
                    terms.append(Pi / (Pi + sum(e)))
                short = min(terms)
                if kind == "general":
                    R["vi0_cases"] += 1
                    R["vi0_short_ne"] += short != F
                else:
                    R["short_ne"] += short != F
                over = [i for i in range(n) if p[i] > M[i]]
                if len(over) == 1:
                    i = over[0]
                    R["one_over"] += 1
                    binds = F == M[i] / p[i]
                    R["one_over_iff_fail"] += binds != (M[i] <= Pi)
                    if kind == "twosided":
                        R["ties"] += M[i] == Pi
    rec["part3_three_members"] = p3
    print("part3", p3, round(time.time() - t0, 1), flush=True)

    rng = np.random.default_rng([MASTER, 4])
    n = 4
    N = frozenset(range(n))
    pairs = [frozenset(S) for S in itertools.combinations(range(n), 2)]
    P4 = {}
    for kind, planned in (("twosided", 800), ("general", 1500), ("zero_norm_smallpairs", 800)):
        R = {"planned": planned, "skipped_V0_or_no_core": 0, "compared": 0, "F_gt_B": 0, "F_ne_dual": 0,
             "crit_holds": 0, "crit_holds_F_ne_B": 0, "crit_fails": 0, "crit_fails_witness_ok": 0,
             "lemma2_lp_ne": 0, "binds_alone": 0, "prop3_fail": 0, "vi0": 0, "formula4c_ne": 0,
             "lemma3_fail": 0, "one_over_Mle": 0, "one_over_Mle_binds": 0,
             "crit_one_over": 0, "crit_one_over_iff_fail": 0}
        for _ in range(planned):
            if kind == "twosided":
                v = random_twosided(rng, n)
                if v[N] == 0:
                    R["skipped_V0_or_no_core"] += 1
                    continue
            else:
                v = random_general_game(rng, n, mbc[4], zero_norm=(kind != "general") or rng.random() < 0.4,
                                        pair_scale=(2 if kind != "general" else 6))
                if not core_nonempty(n, v, mbc[4]):
                    R["skipped_V0_or_no_core"] += 1
                    continue
            V = v[N]
            p = random_claims(rng, n, V)
            F = budget_lp(n, v, p)
            Fd = duality_min(n, v, p, mbc[4])
            B = B_game(n, v, p)
            R["compared"] += 1
            R["F_ne_dual"] += F != Fd
            R["F_gt_B"] += F > B
            M, Pi = caps(n, v)
            l = [v[frozenset([i])] for i in range(n)]
            crit = True
            viol = None
            for S in pairs:
                low = max(sum(l[i] for i in S), V - sum(M[j] for j in N - S))
                if min_share_lp(n, l, M, V, S) != low:
                    R["lemma2_lp_ne"] += 1
                if v[S] > low:
                    crit = False
                    viol = S
            if crit:
                R["crit_holds"] += 1
                R["crit_holds_F_ne_B"] += F != B
            else:
                R["crit_fails"] += 1
                q = list(l)
                rest = V - sum(l)
                for i in sorted(N - viol) + sorted(viol):
                    add = min(M[i] - l[i], rest)
                    q[i] += add
                    rest -= add
                assert rest == 0
                ok = (not in_core(n, v, q)) and B_game(n, v, q) == 1 and budget_lp(n, v, q) < 1 and min(q) >= 0
                R["crit_fails_witness_ok"] += ok
            for i in range(n):
                if p[i] > M[i] and F == (M[i] - l[i]) / (p[i] - l[i]):
                    R["binds_alone"] += 1
                    R["prop3_fail"] += not (M[i] - l[i] <= Pi)
            if all(x == 0 for x in l):
                R["vi0"] += 1
                d = lambda S: max(sum(p[i] for i in S) - v[S], Fr(0))
                vv = lambda *idx: v[frozenset(idx)]
                terms = [Fr(1)]

                def add(num, den):
                    if den > 0:
                        terms.append(num / den)
                e = [max(p[i] - M[i], Fr(0)) for i in range(n)]
                for perm in itertools.permutations(range(n)):
                    i, j, k, m_ = perm
                    add(M[i], max(p[i], M[i]))
                    add(V - vv(i, j) - vv(k, m_), d(frozenset([i, j])) + d(frozenset([k, m_])))
                    add(M[i] + M[j] - vv(i, j), d(frozenset([i, j])) + max(M[i] - p[i], 0) + max(M[j] - p[j], 0))
                    add(2 * V - vv(j, k) - vv(j, m_) - vv(k, m_),
                        2 * p[i] + d(frozenset([j, k])) + d(frozenset([j, m_])) + d(frozenset([k, m_])))
                    add(V + M[j] - vv(j, k) - vv(j, m_),
                        p[i] + d(frozenset([j, k])) + d(frozenset([j, m_])) + max(M[j] - p[j], 0))
                    add(V + 2 * M[i] - vv(i, j) - vv(i, k) - vv(i, m_),
                        d(frozenset([i, j])) + d(frozenset([i, k])) + d(frozenset([i, m_])) + 2 * max(M[i] - p[i], 0))
                add(Pi, Pi + sum(e))
                R["formula4c_ne"] += min(terms) != F
                for i, j in itertools.combinations(range(n), 2):
                    k, m_ = sorted(N - {i, j})
                    PE = V - vv(k, m_)
                    PD = p[i] + p[j] + d(frozenset([k, m_]))
                    if PD == 0:
                        continue
                    QE = V - vv(i, j) - vv(k, m_)
                    QD = d(frozenset([i, j])) + d(frozenset([k, m_]))
                    good = (PE / PD >= 1) or (QD > 0 and QE / QD <= PE / PD)
                    R["lemma3_fail"] += not good
                over = [i for i in range(n) if p[i] > M[i]]
                if len(over) == 1 and M[over[0]] <= Pi:
                    R["one_over_Mle"] += 1
                    R["one_over_Mle_binds"] += F == M[over[0]] / p[over[0]]
                if len(over) == 1 and crit:
                    i = over[0]
                    R["crit_one_over"] += 1
                    R["crit_one_over_iff_fail"] += (F == M[i] / p[i]) != (M[i] <= Pi)
        P4[kind] = R
        print("part4", kind, R, round(time.time() - t0, 1), flush=True)
    rec["part4_four_members"] = P4

    rng = np.random.default_rng([MASTER, 5])
    n = 5
    N = frozenset(range(n))
    R = {"planned": 300, "skipped": 0, "compared": 0, "F_gt_B": 0, "F_ne_dual": 0, "binds_alone": 0, "prop3_fail": 0}
    for t in range(R["planned"]):
        if t % 2 == 0:
            v = random_twosided(rng, n)
            if v[N] == 0:
                R["skipped"] += 1
                continue
        else:
            v = random_general_game(rng, n, mbc[5], zero_norm=rng.random() < 0.4, pair_scale=4)
            if not core_nonempty(n, v, mbc[5]):
                R["skipped"] += 1
                continue
        V = v[N]
        p = random_claims(rng, n, V)
        F = budget_lp(n, v, p)
        R["compared"] += 1
        R["F_gt_B"] += F > B_game(n, v, p)
        R["F_ne_dual"] += F != duality_min(n, v, p, mbc[5])
        M, Pi = caps(n, v)
        for i in range(n):
            li = v[frozenset([i])]
            if p[i] > M[i] and F == (M[i] - li) / (p[i] - li):
                R["binds_alone"] += 1
                R["prop3_fail"] += not (M[i] - li <= Pi)
    rec["part5_five_members"] = R
    print("part5", R, round(time.time() - t0, 1), flush=True)

    ex = {}

    def game_summary(n, v, p):
        M, Pi = caps(n, v)
        N = frozenset(range(n))
        return {"V": fstr(v[N]), "M": [fstr(x) for x in M], "Pi": fstr(Pi),
                "pairs": {"".join(str(i + 1) for i in sorted(S)): fstr(v[S]) for S in v if len(S) == 2},
                "triples": {"".join(str(i + 1) for i in sorted(S)): fstr(v[S]) for S in v if len(S) == 3},
                "F": fstr(budget_lp(n, v, p)), "B": fstr(B_game(n, v, p)),
                "F_dual": fstr(duality_min(n, v, p, mbc[n]))}

    pA = [Fr(4, 5), Fr(1, 5), Fr(4, 5), Fr(1, 5)]
    A = twosided_game(4, [[1, 0], [-1, 0], [0, 1], [0, -1]], [1, 1])
    A2 = twosided_game(4, [[1, 0], [0, 1], [-1, 0], [0, -1]], [1, 1])
    ex["A"] = game_summary(4, A, pA)
    ex["A_prime"] = game_summary(4, A2, pA)
    ex["A_first_session_claims_(4/5,1/5,1/5,4/5)"] = [fstr(budget_lp(4, A, [Fr(4, 5), Fr(1, 5), Fr(1, 5), Fr(4, 5)])),
                                                     fstr(budget_lp(4, A2, [Fr(4, 5), Fr(1, 5), Fr(1, 5), Fr(4, 5)]))]
    pB = [Fr(3, 2), Fr(1, 2), Fr(1, 2), Fr(1, 2)]
    Bg = twosided_game(4, [[0, -1], [0, -1], [-1, 1], [1, 1]], [1, 1])
    B2 = twosided_game(4, [[-1, 0], [1, 0], [-1, -1], [1, 1]], [1, 1])
    ex["B"] = game_summary(4, Bg, pB)
    ex["B_prime"] = game_summary(4, B2, pB)
    r = [Fr(0), Fr(0), Fr(3, 2), Fr(3, 2)]
    mix = [Fr(1, 3) * r[i] + Fr(2, 3) * pB[i] for i in range(4)]
    ex["B_anchor_and_mix_stable"] = [in_core(4, Bg, r), in_core(4, Bg, mix), [fstr(x) for x in mix]]
    tm = twosided_game(3, [[2, -4], [-1, -4], [0, 4]], [1, 1])
    ex["two_market"] = game_summary(3, tm, [Fr(5, 3)] * 3)
    v2d = {frozenset(S): Fr(0) for S in all_subsets(3)}
    v2d[frozenset([0])] = Fr(1)
    for S in itertools.combinations(range(3), 2):
        v2d[frozenset(S)] = Fr(1)
    v2d[frozenset(range(3))] = Fr(3)
    ex["prop2d"] = game_summary(3, v2d, [Fr(1, 2), Fr(5, 4), Fr(5, 4)])
    ex["prop2d_game_one_over_claimed"] = game_summary(3, v2d, [Fr(0), Fr(5, 2), Fr(1, 2)])
    ex["prop2d_game_one_over_claimed"]["single_member_ratio_2"] = fstr(Fr(2) / Fr(5, 2))
    vr = {frozenset(S): Fr(0) for S in all_subsets(3)}
    for S in itertools.combinations(range(3), 2):
        vr[frozenset(S)] = Fr(1)
    vr[frozenset(range(3))] = Fr(2)
    pr = [Fr(2), Fr(0), Fr(0)]
    rr = [Fr(0), Fr(1), Fr(1)]
    Mr, Pir = caps(3, vr)
    er = [max(pr[i] - Mr[i], Fr(0)) for i in range(3)]
    ex["remark_pivot_equal"] = {"game": "v_i = 0, every pair 1, V = 2", "p": "(2, 0, 0)", "r": "(0, 1, 1)",
                                "r_stable": in_core(3, vr, rr),
                                "pivot_sum": fstr(2 * Pir / sum(abs(pr[i] - rr[i]) for i in range(3))),
                                "pivot_max": fstr(Pir / max(abs(pr[i] - rr[i]) for i in range(3))),
                                "Pi_over_sum_e": fstr(Pir / sum(er)),
                                "Prop1c": fstr(Pir / (Pir + sum(er))), "F": fstr(budget_lp(3, vr, pr))}
    rec["part6_examples"] = ex
    print("part6", json.dumps(ex, indent=1), flush=True)

    rng = np.random.default_rng([MASTER, 7])
    R = {"games": 0, "pivot_sharper_than_Pi_over_sum_e": 0, "prop1c_weaker_than_pivot": 0, "equal_cases": 0}
    for _ in range(400):
        n = int(rng.integers(3, 5))
        N = frozenset(range(n))
        v = random_twosided(rng, n)
        if v[N] == 0:
            continue
        V = v[N]
        p = random_claims(rng, n, V)
        M, Pi = caps(n, v)
        e = [max(p[i] - M[i], Fr(0)) for i in range(n)]
        if sum(e) == 0 or Pi == 0:
            continue
        R["games"] += 1
        best = None
        for s in range(1, n):
            for T in itertools.combinations(range(n), s):
                val = max_share_core(n, v, frozenset(T))
                cand = val - sum(p[i] for i in T)
                if best is None or cand > best:
                    best = cand
        far = 2 * best
        pivot = 2 * Pi / far
        prop1c = Pi / (Pi + sum(e))
        R["pivot_sharper_than_Pi_over_sum_e"] += pivot < Pi / sum(e)
        R["prop1c_weaker_than_pivot"] += prop1c > pivot
        R["equal_cases"] += prop1c == pivot
    rec["part7_remark"] = R
    print("part7", R, round(time.time() - t0, 1), flush=True)

    rng = np.random.default_rng([MASTER, 8])
    n = 4
    N = frozenset(range(n))
    cls = {}
    for cols, w in mbc[4]:
        key = canon(cols, 4)
        cls[cols] = "{" + ", ".join("".join(str(i + 1) for i in S) for S in key) + "}"
    R = {}
    for kind, planned in (("zero_normalized", 1500), ("singletons_0_to_2", 1500), ("twosided", 800)):
        only, comp = {}, 0
        for _ in range(planned):
            if kind == "twosided":
                v = random_twosided(rng, n)
                if v[N] == 0:
                    continue
            else:
                v = random_general_game(rng, n, mbc[4], zero_norm=(kind == "zero_normalized"), pair_scale=6)
                if kind != "zero_normalized" and all(v[frozenset([i])] == 0 for i in range(n)):
                    continue
                if not core_nonempty(n, v, mbc[4]):
                    continue
            p = random_claims(rng, n, v[N])
            F = duality_min(n, v, p, mbc[4])
            if F == 1:
                continue
            comp += 1
            hit = set()
            for cols, w in mbc[4]:
                E, D = ED(n, v, p, cols, w)
                if D > 0 and E / D == F:
                    hit.add(cls[cols])
            if len(hit) == 1:
                (c,) = hit
                only[c] = only.get(c, 0) + 1
        R[kind] = {"games_with_F_below_1": comp, "only_minimizing_class": only}
    rec["part8_only_minimizer_n4"] = R
    print("part8", R, round(time.time() - t0, 1), flush=True)

    rng = np.random.default_rng([MASTER, 9])
    n = 5
    N = frozenset(range(n))
    mid = [S for S in all_subsets(n) if 2 <= len(S) <= n - 2]
    R = {"compared": 0, "crit_holds": 0, "crit_holds_F_ne_B": 0, "crit_fails": 0, "witness_ok": 0}
    for t in range(240):
        if t % 2 == 0:
            v = random_twosided(rng, n)
            if v[N] == 0:
                continue
        else:
            v = random_general_game(rng, n, mbc[5], zero_norm=rng.random() < 0.5, pair_scale=2)
            if not core_nonempty(n, v, mbc[5]):
                continue
        V = v[N]
        M, Pi = caps(n, v)
        l = [v[frozenset([i])] for i in range(n)]
        p = random_claims(rng, n, V)
        R["compared"] += 1
        viol = [S for S in mid if v[S] > max(sum(l[i] for i in S), V - sum(M[j] for j in N - S))]
        if not viol:
            R["crit_holds"] += 1
            R["crit_holds_F_ne_B"] += budget_lp(n, v, p) != B_game(n, v, p)
        else:
            R["crit_fails"] += 1
            S = viol[0]
            q = list(l)
            rest = V - sum(l)
            for i in sorted(N - S) + sorted(S):
                add = min(M[i] - l[i], rest)
                q[i] += add
                rest -= add
            R["witness_ok"] += (not in_core(n, v, q)) and B_game(n, v, q) == 1 and budget_lp(n, v, q) < 1
    rec["part9_prop4b_n5"] = R
    print("part9", R, round(time.time() - t0, 1), flush=True)

    rec["seconds"] = round(time.time() - t0, 1)
    rec["python"] = sys.version.split()[0]
    with open(OUT, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    print("wrote", OUT)


def max_share_core(n, v, T):
    """Exact max x(T) over C(v) (nonempty core)."""
    N = frozenset(range(n))
    proper = [S for S in v if 0 < len(S) < n]
    nv = n + len(proper)
    rows, rhs = [], []
    for k, S in enumerate(proper):
        row = [Fr(0)] * nv
        for i in S:
            row[i] = Fr(1)
        row[n + k] = Fr(-1)
        rows.append(row)
        rhs.append(v[S])
    rows.append([Fr(1)] * n + [Fr(0)] * len(proper))
    rhs.append(v[N])
    c = [Fr(0)] * nv
    for i in T:
        c[i] = Fr(1)
    val, _ = simplex_max(c, rows, rhs)
    return val


if __name__ == "__main__":
    main()
