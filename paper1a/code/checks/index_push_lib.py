"""index_push_lib.py: shared exact tools for the index final push.

Every number is a fractions.Fraction. The claims budget F(v, p) of Definition 1 (def:budget) is computed in one of two exact ways:
  * for n <= 5 by the duality formula of Theorem 2 (thm:duality), F = min{1, min E/D over minimal balanced collections with D > 0},
    with the minimal balanced collections enumerated exactly once per n and cached;
  * for any n by an exact rational linear program (two-phase simplex, Bland's rule), or by a float HiGHS solve whose
    optimal vertex and dual multipliers are re-solved and verified in exact arithmetic (an exact certificate); when the
    certificate fails the exact simplex is used.
The two routes are cross-checked in index_push_route0_selftest.py. No Monte Carlo claim is made anywhere: random
instances are only a search for counterexamples, and every reported number is exact.

Conventions. A venture is (n, v) with v a dict {frozenset -> Fraction} on nonempty proper coalitions, plus V = v(N);
v >= 0, V > 0, nonempty core. A target is a tuple p of Fractions, p >= 0, sum p = V. Coalitions are frozensets of
range(n).
"""
from fractions import Fraction as Fr
from itertools import combinations
import json
import os
import random


def proper_groups(n):
    return [frozenset(c) for k in range(1, n) for c in combinations(range(n), k)]


def vsum(x, S):
    return sum((x[i] for i in S), Fr(0))


class Venture:
    def __init__(self, n, v, V):
        self.n = n
        self.N = frozenset(range(n))
        self.v = dict(v)
        self.V = Fr(V)
        self.groups = proper_groups(n)
        for S in self.groups:
            self.v.setdefault(S, Fr(0))

    def val(self, S):
        if len(S) == 0:
            return Fr(0)
        if len(S) == self.n:
            return self.V
        return self.v[S]

    def in_core(self, x):
        if sum(x) != self.V:
            return False
        return all(vsum(x, S) >= self.v[S] for S in self.groups)

    def key(self):
        return (self.n, tuple(sorted((tuple(sorted(S)), str(self.v[S])) for S in self.groups)), str(self.V))



def solve_square(A, b):
    """Solve A z = b exactly (A square, list of lists of Fractions). Returns None if singular."""
    m = len(A)
    M = [list(map(Fr, A[i])) + [Fr(b[i])] for i in range(m)]
    for c in range(m):
        piv = next((r for r in range(c, m) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [a / pv for a in M[c]]
        for r in range(m):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[c][j] for j in range(m + 1)]
    return [M[i][m] for i in range(m)]


def rank(rows):
    M = [list(map(Fr, r)) for r in rows]
    if not M:
        return 0
    rk, ncol = 0, len(M[0])
    for c in range(ncol):
        piv = next((r for r in range(rk, len(M)) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][c]
        M[rk] = [a / pv for a in M[rk]]
        for r in range(len(M)):
            if r != rk and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(ncol)]
        rk += 1
        if rk == len(M):
            break
    return rk


def nullspace(rows, ncol):
    """Exact basis of {y : rows . y = 0}."""
    M = [list(map(Fr, r)) for r in rows]
    pivcols = []
    rk = 0
    for c in range(ncol):
        piv = next((r for r in range(rk, len(M)) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][c]
        M[rk] = [a / pv for a in M[rk]]
        for r in range(len(M)):
            if r != rk and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(ncol)]
        pivcols.append(c)
        rk += 1
    free = [c for c in range(ncol) if c not in pivcols]
    basis = []
    for fcol in free:
        y = [Fr(0)] * ncol
        y[fcol] = Fr(1)
        for i, pc in enumerate(pivcols):
            y[pc] = -M[i][fcol]
        basis.append(y)
    return basis



def lp_exact(c, A_ub, b_ub, A_eq=(), b_eq=()):
    """Returns (status, value, x). status in {'optimal', 'infeasible', 'unbounded'}."""
    nvar = len(c)
    rows = []
    for a, b in zip(A_ub, b_ub):
        a = list(map(Fr, a)); b = Fr(b)
        if b < 0:
            rows.append(([-t for t in a], -b, 'ge'))
        else:
            rows.append((a, b, 'le'))
    for a, b in zip(A_eq, b_eq):
        a = list(map(Fr, a)); b = Fr(b)
        if b < 0:
            rows.append(([-t for t in a], -b, 'eq'))
        else:
            rows.append((a, b, 'eq'))
    m = len(rows)
    nslack = sum(1 for r in rows if r[2] in ('le', 'ge'))
    nart = sum(1 for r in rows if r[2] in ('ge', 'eq'))
    ncol = nvar + nslack + nart + 1
    T = []
    basis = []
    si, ai = nvar, nvar + nslack
    art_cols = []
    for a, b, kind in rows:
        row = [Fr(0)] * ncol
        row[:nvar] = a
        row[-1] = b
        if kind == 'le':
            row[si] = Fr(1); basis.append(si); si += 1
        elif kind == 'ge':
            row[si] = Fr(-1); si += 1
            row[ai] = Fr(1); basis.append(ai); art_cols.append(ai); ai += 1
        else:
            row[ai] = Fr(1); basis.append(ai); art_cols.append(ai); ai += 1
        T.append(row)

    def pivot(r, cidx):
        pv = T[r][cidx]
        T[r] = [a / pv for a in T[r]]
        for i in range(m):
            if i != r and T[i][cidx] != 0:
                f = T[i][cidx]
                Ti, Tr = T[i], T[r]
                T[i] = [Ti[j] - f * Tr[j] for j in range(ncol)]
        basis[r] = cidx

    def run(obj, allowed):
        while True:
            z = [Fr(0)] * (ncol - 1)
            for i in range(m):
                cb = obj[basis[i]]
                if cb != 0:
                    Ti = T[i]
                    for j in range(ncol - 1):
                        if Ti[j] != 0:
                            z[j] += cb * Ti[j]
            enter = None
            for j in range(ncol - 1):
                if allowed[j] and obj[j] - z[j] > 0:
                    enter = j
                    break
            if enter is None:
                return 'optimal'
            leave, best = None, None
            for i in range(m):
                if T[i][enter] > 0:
                    ratio = T[i][-1] / T[i][enter]
                    if best is None or ratio < best or (ratio == best and basis[i] < basis[leave]):
                        best, leave = ratio, i
            if leave is None:
                return 'unbounded'
            pivot(leave, enter)

    allowed = [True] * (ncol - 1)
    if art_cols:
        obj1 = [Fr(0)] * (ncol - 1)
        for a in art_cols:
            obj1[a] = Fr(-1)
        run(obj1, allowed)
        val1 = sum(obj1[basis[i]] * T[i][-1] for i in range(m))
        if val1 != 0:
            return 'infeasible', None, None
        for i in range(m):
            if basis[i] in art_cols:
                for j in range(nvar + nslack):
                    if T[i][j] != 0:
                        pivot(i, j)
                        break
        for a in art_cols:
            allowed[a] = False
    obj2 = [Fr(0)] * (ncol - 1)
    obj2[:nvar] = list(map(Fr, c))
    st = run(obj2, allowed)
    if st == 'unbounded':
        return 'unbounded', None, None
    x = [Fr(0)] * nvar
    for i in range(m):
        if basis[i] < nvar:
            x[basis[i]] = T[i][-1]
    return 'optimal', sum(Fr(c[j]) * x[j] for j in range(nvar)), x



def budget_lp_rows(ven, p):
    n = ven.n
    A_ub, b_ub = [], []
    for S in ven.groups:
        ind = [Fr(1) if i in S else Fr(0) for i in range(n)]
        A_ub.append([-t for t in ind] + [-ven.v[S]]); b_ub.append(-ven.v[S])
        A_ub.append([-t for t in ind] + [-vsum(p, S)]); b_ub.append(-ven.v[S])
    A_ub.append([Fr(0)] * n + [Fr(1)]); b_ub.append(Fr(1))
    A_eq = [[Fr(1)] * n + [ven.V]]; b_eq = [ven.V]
    return A_ub, b_ub, A_eq, b_eq


def F_lp(ven, p):
    """F by the exact simplex. Returns (F, anchor r) with r an optimal anchor (a vertex when F < 1)."""
    A_ub, b_ub, A_eq, b_eq = budget_lp_rows(ven, p)
    c = [Fr(0)] * ven.n + [Fr(1)]
    st, val, x = lp_exact(c, A_ub, b_ub, A_eq, b_eq)
    assert st == 'optimal', st
    alpha = x[-1]
    if alpha < 1:
        r = tuple(wi / (1 - alpha) for wi in x[:-1])
    else:
        r = tuple(p)
    return alpha, r


def F_lp_certified(ven, p):
    """F by float HiGHS with an exact certificate; falls back to the exact simplex.

    Certificate: the float solution identifies the tight rows (constraints and variable bounds). An exact vertex xe is
    solved from n + 1 independent tight rows and checked for feasibility exactly. Optimality is certified by an exact
    feasibility LP for multipliers lambda >= 0 on the tight rows with sum lambda_j a_j = e_alpha (complementary
    slackness holds because only tight rows carry weight), so xe is optimal and F = alpha(xe) exactly."""
    try:
        import numpy as np
        from scipy.optimize import linprog
    except Exception:
        return F_lp(ven, p)
    A_ub, b_ub, A_eq, b_eq = budget_lp_rows(ven, p)
    n = ven.n
    c = [0.0] * n + [-1.0]
    res = linprog(c, A_ub=np.array(A_ub, dtype=float), b_ub=np.array(b_ub, dtype=float),
                  A_eq=np.array(A_eq, dtype=float), b_eq=np.array(b_eq, dtype=float),
                  bounds=[(0, None)] * (n + 1), method='highs')
    if res.status != 0:
        return F_lp(ven, p)
    x = res.x
    rows_all = [list(a) for a in A_ub] + [[Fr(-1) if i == j else Fr(0) for i in range(n + 1)] for j in range(n + 1)]
    rhs_all = list(b_ub) + [Fr(0)] * (n + 1)
    tight = [i for i in range(len(rows_all))
             if abs(sum(float(rows_all[i][j]) * x[j] for j in range(n + 1)) - float(rhs_all[i])) < 1e-7]
    marg = list(res.ineqlin.marginals) + list(res.lower.marginals)
    order = sorted(tight, key=lambda i: -abs(marg[i]))
    chosen = []
    cand_rows = [A_eq[0]] ; cand_rhs = [b_eq[0]]
    for i in order:
        if rank(cand_rows + [rows_all[i]]) == len(cand_rows) + 1:
            cand_rows.append(rows_all[i]); cand_rhs.append(rhs_all[i]); chosen.append(i)
        if len(cand_rows) == n + 1:
            break
    if len(cand_rows) < n + 1:
        return F_lp(ven, p)
    xe = solve_square(cand_rows, cand_rhs)
    if xe is None:
        return F_lp(ven, p)
    for a, b in zip(rows_all, rhs_all):
        if sum(a[j] * xe[j] for j in range(n + 1)) > b:
            return F_lp(ven, p)
    if sum(A_eq[0][j] * xe[j] for j in range(n + 1)) != b_eq[0]:
        return F_lp(ven, p)
    tight_e = [i for i in range(len(rows_all)) if sum(rows_all[i][j] * xe[j] for j in range(n + 1)) == rhs_all[i]]
    m = len(tight_e)
    A_eqd = []
    for coord in range(n + 1):
        A_eqd.append([rows_all[i][coord] for i in tight_e] + [A_eq[0][coord], -A_eq[0][coord]])
    b_eqd = [Fr(0)] * n + [Fr(1)]
    st, val, lam = lp_exact([Fr(0)] * (m + 2), [], [], A_eqd, b_eqd)
    if st != 'optimal':
        return F_lp(ven, p)
    alpha = xe[-1]
    r = tuple(wi / (1 - alpha) for wi in xe[:-1]) if alpha < 1 else tuple(p)
    return alpha, r



_MB_CACHE = {}


def minimal_balanced(n, cache_dir=None):
    if n in _MB_CACHE:
        return _MB_CACHE[n]
    path = os.path.join(cache_dir, f"minimal_balanced_n{n}.json") if cache_dir else None
    if path and os.path.exists(path):
        data = json.load(open(path))
        out = [[(frozenset(S), Fr(w)) for S, w in coll] for coll in data]
        _MB_CACHE[n] = out
        return out
    groups = proper_groups(n)
    inds = {S: [Fr(1) if i in S else Fr(0) for i in range(n)] for S in groups}
    out = []
    try:
        import numpy as np
        findv = {S: np.array([1.0 if i in S else 0.0 for i in range(n)]) for S in groups}
        ones = np.ones(n)
    except Exception:
        np = None
    for k in range(1, n + 1):
        for comb in combinations(groups, k):
            if np is not None:
                M = np.array([findv[S] for S in comb]).T
                if np.linalg.matrix_rank(M) < k:
                    continue
                sol, *_ = np.linalg.lstsq(M, ones, rcond=None)
                if np.any(sol < 1e-9) or np.max(np.abs(M @ sol - ones)) > 1e-9:
                    continue
            rows = [inds[S] for S in comb]
            if rank(rows) < k:
                continue
            G = [[sum(rows[a][i] * rows[b][i] for i in range(n)) for b in range(k)] for a in range(k)]
            rhs = [sum(rows[a][i] for i in range(n)) for a in range(k)]
            lam = solve_square(G, rhs)
            if lam is None or any(l <= 0 for l in lam):
                continue
            if all(sum(lam[a] * rows[a][i] for a in range(k)) == 1 for i in range(n)):
                out.append([(S, lam[a]) for a, S in enumerate(comb)])
    _MB_CACHE[n] = out
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        json.dump([[[sorted(S), str(w)] for S, w in coll] for coll in out], open(path, "w"))
    return out


def F_dual(ven, p, cache_dir=None):
    colls = minimal_balanced(ven.n, cache_dir)
    best = Fr(1)
    for coll in colls:
        E = ven.V - sum(w * ven.v[S] for S, w in coll)
        D = sum(w * max(vsum(p, S) - ven.v[S], Fr(0)) for S, w in coll)
        if D > 0 and E / D < best:
            best = E / D
    return best


def F(ven, p, cache_dir=None):
    if ven.n <= 5:
        return F_dual(ven, p, cache_dir)
    return F_lp_certified(ven, p)[0]


def optimal_anchor(ven, p):
    """An optimal anchor, exact (vertex of the (w, alpha) polytope when F < 1)."""
    return F_lp(ven, p)



def polytope_vertices(n, ineqs, eqs):
    """Ineqs: list of (a, b) meaning a.x >= b; eqs: list of (a, b) meaning a.x = b. Exact, small n only."""
    verts = set()
    need = n - len(eqs)
    for comb in combinations(range(len(ineqs)), need):
        A = [list(a) for a, b in eqs] + [list(ineqs[i][0]) for i in comb]
        b = [bb for a, bb in eqs] + [ineqs[i][1] for i in comb]
        x = solve_square(A, b)
        if x is None:
            continue
        if all(sum(a[j] * x[j] for j in range(n)) >= bb for a, bb in ineqs):
            verts.add(tuple(x))
    return sorted(verts)


def core_vertices(ven):
    n = ven.n
    ineqs = [([Fr(1) if i in S else Fr(0) for i in range(n)], ven.v[S]) for S in ven.groups]
    eqs = [([Fr(1)] * n, ven.V)]
    return polytope_vertices(n, ineqs, eqs)



def F1(a, b, pi):
    if a <= pi <= b:
        return Fr(1)
    if pi > b:
        return (b - a) / (pi - a)
    return (b - a) / (b - pi)


def tight_interval(ven, Q):
    """[min_C x(Q), max_C x(Q)] by exact LPs."""
    n = ven.n
    ind = [Fr(1) if i in Q else Fr(0) for i in range(n)]
    A_ub = [[-t for t in [Fr(1) if i in S else Fr(0) for i in range(n)]] for S in ven.groups]
    b_ub = [-ven.v[S] for S in ven.groups]
    A_eq = [[Fr(1)] * n]; b_eq = [ven.V]
    st1, lo, _ = lp_exact([-t for t in ind], A_ub, b_ub, A_eq, b_eq)
    st2, hi, _ = lp_exact(ind, A_ub, b_ub, A_eq, b_eq)
    assert st1 == st2 == 'optimal'
    return -lo, hi


def U_tilde(ven, p):
    best = Fr(1)
    for Q in ven.groups:
        lo, hi = tight_interval(ven, Q)
        best = min(best, F1(lo, hi, vsum(p, Q)))
    return best


def exact_game(ven):
    """v-hat(S) = min_C x(S): same core, the exact game of the core."""
    w = {}
    for S in ven.groups:
        lo, _ = tight_interval(ven, S)
        w[S] = lo
    return Venture(ven.n, w, ven.V)



def random_venture(rng, n, denom=20, V=None):
    """A core point x0 is drawn first, then v(S) <= x0(S) with random slack; so the core is nonempty and v >= 0."""
    V = Fr(V if V is not None else rng.randint(2, 6))
    cuts = sorted(rng.randint(0, denom) for _ in range(n - 1))
    parts = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, n - 1)] + [denom - cuts[-1]]
    x0 = [V * Fr(c, denom) for c in parts]
    style = rng.random()
    v = {}
    for S in proper_groups(n):
        xs = vsum(x0, S)
        if style < 0.35:
            slack = Fr(rng.randint(0, denom), denom) * xs
        elif style < 0.7:
            slack = Fr(rng.randint(0, 4), denom) * V
        else:
            slack = Fr(0) if rng.random() < 0.3 else Fr(rng.randint(0, denom), denom) * xs
        val = xs - slack
        v[S] = max(val, Fr(0))
    ven = Venture(n, v, V)
    ven.x0 = tuple(x0)
    return ven


def random_target(rng, ven, denom=20):
    """A target p >= 0 with p(N) = V. With probability 1/2 a uniform random composition; otherwise a point on the ray
    from the stored core point x0 through a random composition q, p = x0 + t (q - x0) with t drawn from a grid in
    (0, 3] and reduced to the largest value keeping p >= 0, so that budgets strictly between 0 and 1 are frequent."""
    n = ven.n
    cuts = sorted(rng.randint(0, denom) for _ in range(n - 1))
    parts = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, n - 1)] + [denom - cuts[-1]]
    q = tuple(ven.V * Fr(c, denom) for c in parts)
    x0 = getattr(ven, "x0", None)
    if x0 is None or rng.random() < 0.5:
        return q
    t = Fr(rng.randint(1, 30), 10)
    tmax = None
    for i in range(n):
        if q[i] < x0[i]:
            bound = x0[i] / (x0[i] - q[i])
            tmax = bound if tmax is None else min(tmax, bound)
    if tmax is not None and t > tmax:
        t = tmax
    return tuple(x0[i] + t * (q[i] - x0[i]) for i in range(n))



def branch_three():
    v = {}
    for S in proper_groups(3):
        v[S] = Fr(3, 5) if len(S) == 2 else Fr(0)
    return Venture(3, v, 1), (Fr(3, 5), Fr(1, 5), Fr(1, 5))


def branch_four():
    v = {}
    for S in proper_groups(4):
        v[S] = Fr(0)
    v[frozenset({0, 1})] = v[frozenset({0, 2})] = v[frozenset({0, 3})] = Fr(3, 5)
    v[frozenset({1, 2, 3})] = Fr(1, 2)
    return Venture(4, v, 1), (Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100))


def branch_onedim():
    v = {S: Fr(0) for S in proper_groups(3)}
    v[frozenset({0})] = Fr(3, 10); v[frozenset({2})] = Fr(1, 5); v[frozenset({0, 1})] = Fr(4, 5)
    return Venture(3, v, 1), (Fr(1, 10), Fr(7, 10), Fr(1, 5))


def check(label, ok, fails):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        fails.append(label)
