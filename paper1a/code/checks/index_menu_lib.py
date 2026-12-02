"""index_menu_lib.py: the menu of candidate indices of room for need, computed exactly.

Every index maps a venture with a nonempty core and a target p >= 0, p(N) = V, to a number in [0, 1]. All values are
fractions.Fraction. Builds on index_push_lib (exact simplex, duality formula, minimal balanced collections).

The menu (names used in a working note):
  F        the claims budget (Definition 1 (def:budget)), by the duality formula (n <= 5) or the exact simplex
  U1       single-member bound from v: min over i of F_1(v({i}), V - v(N-i), p_i)
  U        single-group bound from v (Equation 3 (eq:U), both sides): min over proper Q of F_1(v(Q), V - v(N-Q), p(Q))
  Upart    partition bound: min{1, E/D} over the partitions only (all weights one) of Theorem 2 (thm:duality)
  Utilde   tight single-group bound: U computed on the core's tight intervals [min_C x(Q), max_C x(Q)]
  Anuc     secession threshold (Definition 1 (def:budget)) at the nucleolus as the anchor
  Acen     secession threshold at the vertex centroid of the core as the anchor
  Aworst   smallest secession threshold over all stable anchors (attained at a vertex)
  Afar     secession threshold at the stable split farthest from p in the l1 norm (a vertex; among tied farthest
           vertices the largest threshold)
  D1       1 - dist_1(p, C) / far_1(p, C), the distance ratio of Remark 10 (rem:distance) in the l1 norm
  Dinf     the same ratio in the l-infinity norm
  Cov      claims coverage: max over stable splits of sum_i min(x_i, p_i) / V = 1 - dist_1(p, C) / (2 V)
  Lam      uniform coverage: the largest lam in [0, 1] with x >= lam p for some stable split x
"""
import os
from fractions import Fraction as Fr
from itertools import combinations
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_push_lib import (Venture, proper_groups, vsum, solve_square, rank, lp_exact, F_dual, F_lp, F_lp_certified,  # noqa
                         minimal_balanced, F1, random_venture, random_target, branch_three, branch_four, branch_onedim, check)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "results", "index-final-push", "cache")
NAMES = ["F", "U1", "U", "Upart", "Utilde", "Anuc", "Acen", "Aworst", "Afar", "D1", "Dinf", "Cov", "Lam"]



def core_vertices_fast(ven):
    import numpy as np
    n = ven.n
    groups = ven.groups
    A = np.array([[1.0 if i in S else 0.0 for i in range(n)] for S in groups])
    b = np.array([float(ven.v[S]) for S in groups])
    found = set()
    combs = list(combinations(range(len(groups)), n - 1))
    CH = 20000
    ones = np.ones((1, n))
    for start in range(0, len(combs), CH):
        chunk = combs[start:start + CH]
        M = np.stack([np.vstack([ones, A[list(c)]]) for c in chunk])
        rhs = np.stack([np.concatenate([[float(ven.V)], b[list(c)]]) for c in chunk])
        det = np.linalg.det(M)
        ok = np.abs(det) > 1e-9
        if not ok.any():
            continue
        X = np.linalg.solve(M[ok], rhs[ok][..., None])[..., 0]
        feas = (X @ A.T >= b - 1e-7).all(axis=1)
        idx = np.nonzero(ok)[0][feas]
        for j in idx:
            c = chunk[j]
            rows = [[Fr(1)] * n] + [[Fr(1) if i in groups[k] else Fr(0) for i in range(n)] for k in c]
            rh = [ven.V] + [ven.v[groups[k]] for k in c]
            x = solve_square(rows, rh)
            if x is not None and ven.in_core(x):
                found.add(tuple(x))
    assert found, "no vertex found"
    return sorted(found)



def alpha_bar(ven, r, p):
    """Secession threshold of anchor r in C: max alpha in [0, 1] with r + alpha (p - r) in C (exact ratio test)."""
    a = Fr(1)
    for S in ven.groups:
        rS, pS = vsum(r, S), vsum(p, S)
        if pS < rS:
            bound = (rS - ven.v[S]) / (rS - pS)
            if bound < a:
                a = bound
    return a


def nucleolus(ven):
    """Exact nucleolus by sequential linear programs. At each stage: maximize the smallest slack t of the free
    coalitions; a free coalition is fixed when its slack equals t on the whole optimal face (exact LP test). Stops when
    the fixed coalitions and N span R^n. Coalitions already in the span of the fixed ones are dropped."""
    n = ven.n
    fixed = {}
    ind = {S: [Fr(1) if i in S else Fr(0) for i in range(n)] for S in ven.groups}
    while True:
        span_rows = [[Fr(1)] * n] + [ind[S] for S in fixed]
        rk = rank(span_rows)
        if rk == n:
            break
        free = [S for S in ven.groups if S not in fixed and rank(span_rows + [ind[S]]) > rk]
        A_eq = [[Fr(1)] * n + [Fr(0)]] + [ind[S] + [Fr(0)] for S in fixed]
        b_eq = [ven.V] + [ven.v[S] + e for S, e in fixed.items()]
        A_ub = [[-t for t in ind[S]] + [Fr(1)] for S in free]
        b_ub = [-ven.v[S] for S in free]
        st, tstar, _ = lp_exact([Fr(0)] * n + [Fr(1)], A_ub, b_ub, A_eq, b_eq)
        assert st == 'optimal', st
        A_ub2 = [[-t for t in ind[S]] for S in free]
        b_ub2 = [-(ven.v[S] + tstar) for S in free]
        A_eq2 = [[Fr(1)] * n] + [ind[S] for S in fixed]
        newly = []
        for S in free:
            st2, mx, _ = lp_exact(ind[S], A_ub2, b_ub2, A_eq2, b_eq)
            assert st2 == 'optimal'
            if mx == ven.v[S] + tstar:
                newly.append(S)
        assert newly, "no coalition fixed"
        for S in newly:
            fixed[S] = tstar
    rows = [[Fr(1)] * n] + [ind[S] for S in fixed]
    rhs = [ven.V] + [ven.v[S] + e for S, e in fixed.items()]
    chosen_r, chosen_b = [], []
    for r_, b_ in zip(rows, rhs):
        if rank(chosen_r + [r_]) > len(chosen_r):
            chosen_r.append(r_); chosen_b.append(b_)
        if len(chosen_r) == n:
            break
    x = solve_square(chosen_r, chosen_b)
    assert ven.in_core(x)
    return tuple(x)


def nucleolus_replica_types(ven, k, worth):
    """Nucleolus of the k-fold decomposition replica, returned as its type vector x (the replica's nucleolus is x^k).
    Exact reduction: for k >= 2 the replica's core is {x^k : x in C(v)} (transversal lemma), and every stage of the
    sequential nucleolus programme keeps the smallest slack t >= 0, so every optimal face lies in the core and pays
    copies of a type alike. On such points a coalition acts through its type profile m: slack m.x - v^k(m). The
    sequential programme is therefore run on type vectors with one constraint per profile; worth(m) = v^k(m)."""
    from itertools import product
    n = ven.n
    profiles = [m for m in product(range(k + 1), repeat=n) if any(m) and any(c < k for c in m)]
    w = {m: worth(m) for m in profiles}
    fixed = {}
    rows = {m: [Fr(c) for c in m] for m in profiles}
    while True:
        span_rows = [[Fr(1)] * n] + [rows[m] for m in fixed]
        rk = rank(span_rows)
        if rk == n:
            break
        free = [m for m in profiles if m not in fixed and rank(span_rows + [rows[m]]) > rk]
        A_eq = [[Fr(1)] * n + [Fr(0)]] + [rows[m] + [Fr(0)] for m in fixed]
        b_eq = [ven.V] + [w[m] + e for m, e in fixed.items()]
        A_ub = [[-t for t in rows[m]] + [Fr(1)] for m in free]
        b_ub = [-w[m] for m in free]
        st, tstar, _ = lp_exact([Fr(0)] * n + [Fr(1)], A_ub, b_ub, A_eq, b_eq)
        assert st == 'optimal'
        A_ub2 = [[-t for t in rows[m]] for m in free]
        b_ub2 = [-(w[m] + tstar) for m in free]
        A_eq2 = [[Fr(1)] * n] + [rows[m] for m in fixed]
        newly = [m for m in free if lp_exact(rows[m], A_ub2, b_ub2, A_eq2, b_eq)[1] == w[m] + tstar]
        assert newly
        for m in newly:
            fixed[m] = tstar
    chosen_r, chosen_b = [], []
    for r_, b_ in zip([[Fr(1)] * n] + [rows[m] for m in fixed], [ven.V] + [w[m] + e for m, e in fixed.items()]):
        if rank(chosen_r + [r_]) > len(chosen_r):
            chosen_r.append(r_); chosen_b.append(b_)
        if len(chosen_r) == n:
            break
    return tuple(solve_square(chosen_r, chosen_b))



def dist1(ven, p):
    n = ven.n
    A_ub, b_ub = [], []
    for S in ven.groups:
        A_ub.append([-(Fr(1) if i in S else Fr(0)) for i in range(n)] + [Fr(0)] * n); b_ub.append(-ven.v[S])
    for i in range(n):
        r1 = [Fr(0)] * (2 * n); r1[i] = Fr(1); r1[n + i] = Fr(-1); A_ub.append(r1); b_ub.append(p[i])
        r2 = [Fr(0)] * (2 * n); r2[i] = Fr(-1); r2[n + i] = Fr(-1); A_ub.append(r2); b_ub.append(-p[i])
    A_eq = [[Fr(1)] * n + [Fr(0)] * n]; b_eq = [ven.V]
    st, val, _ = lp_exact([Fr(0)] * n + [Fr(-1)] * n, A_ub, b_ub, A_eq, b_eq)
    assert st == 'optimal'
    return -val


def distinf(ven, p):
    n = ven.n
    A_ub, b_ub = [], []
    for S in ven.groups:
        A_ub.append([-(Fr(1) if i in S else Fr(0)) for i in range(n)] + [Fr(0)]); b_ub.append(-ven.v[S])
    for i in range(n):
        r1 = [Fr(0)] * (n + 1); r1[i] = Fr(1); r1[n] = Fr(-1); A_ub.append(r1); b_ub.append(p[i])
        r2 = [Fr(0)] * (n + 1); r2[i] = Fr(-1); r2[n] = Fr(-1); A_ub.append(r2); b_ub.append(-p[i])
    A_eq = [[Fr(1)] * n + [Fr(0)]]; b_eq = [ven.V]
    st, val, _ = lp_exact([Fr(0)] * n + [Fr(-1)], A_ub, b_ub, A_eq, b_eq)
    assert st == 'optimal'
    return -val


def uniform_coverage(ven, p):
    n = ven.n
    A_ub, b_ub = [], []
    for S in ven.groups:
        A_ub.append([-(Fr(1) if i in S else Fr(0)) for i in range(n)] + [Fr(0)]); b_ub.append(-ven.v[S])
    for i in range(n):
        r = [Fr(0)] * (n + 1); r[i] = Fr(-1); r[n] = p[i]; A_ub.append(r); b_ub.append(Fr(0))
    A_ub.append([Fr(0)] * n + [Fr(1)]); b_ub.append(Fr(1))
    A_eq = [[Fr(1)] * n + [Fr(0)]]; b_eq = [ven.V]
    st, val, _ = lp_exact([Fr(0)] * n + [Fr(1)], A_ub, b_ub, A_eq, b_eq)
    assert st == 'optimal'
    return val


def set_partitions(items):
    """All partitions of a list into nonempty blocks (Bell number many)."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]



def budget(ven, p):
    if ven.n <= 5:
        return F_dual(ven, p, CACHE)
    return F_lp_certified(ven, p)[0]


def bloc_term(lo, hi, pQ):
    return F1(lo, hi, pQ)


def all_indices(ven, p, verts=None, nuc=None, which=None):
    """Returns {name: Fraction}. verts and nuc may be supplied (e.g. for replicas, through the transversal lemma)."""
    which = which or NAMES
    n = ven.n
    out = {}
    need_verts = any(w in which for w in ("Utilde", "Acen", "Aworst", "Afar", "D1", "Dinf"))
    if need_verts and verts is None:
        verts = core_vertices_fast(ven)
    in_core = ven.in_core(p)
    if "F" in which:
        out["F"] = budget(ven, p)
    if "U1" in which:
        out["U1"] = min([Fr(1)] + [bloc_term(ven.v[frozenset({i})], ven.V - ven.v[ven.N - frozenset({i})], p[i])
                                   for i in range(n)])
    if "U" in which:
        out["U"] = min([Fr(1)] + [bloc_term(ven.v[Q], ven.V - ven.v[ven.N - Q], vsum(p, Q)) for Q in ven.groups])
    if "Upart" in which:
        best = Fr(1)
        for blocks in set_partitions(list(range(n))):
            if len(blocks) < 2:
                continue
            coll = [frozenset(b) for b in blocks]
            E = ven.V - sum(ven.v[S] for S in coll)
            D = sum(max(vsum(p, S) - ven.v[S], Fr(0)) for S in coll)
            if D > 0 and E / D < best:
                best = E / D
        out["Upart"] = best
    if "Utilde" in which:
        best = Fr(1)
        for Q in ven.groups:
            vals = [vsum(x, Q) for x in verts]
            best = min(best, bloc_term(min(vals), max(vals), vsum(p, Q)))
        out["Utilde"] = best
    if "Anuc" in which:
        x0 = nuc if nuc is not None else nucleolus(ven)
        out["Anuc"] = alpha_bar(ven, x0, p)
    if "Acen" in which:
        c = tuple(sum(x[i] for x in verts) / len(verts) for i in range(n))
        out["Acen"] = alpha_bar(ven, c, p)
    if "Aworst" in which:
        out["Aworst"] = min(alpha_bar(ven, x, p) for x in verts)
    if "Afar" in which:
        dists = [sum(abs(x[i] - p[i]) for i in range(n)) for x in verts]
        dmax = max(dists)
        out["Afar"] = max(alpha_bar(ven, x, p) for x, d in zip(verts, dists) if d == dmax)
    if "D1" in which:
        if in_core:
            out["D1"] = Fr(1)
        else:
            d = dist1(ven, p); far = max(sum(abs(x[i] - p[i]) for i in range(n)) for x in verts)
            out["D1"] = 1 - d / far
    if "Dinf" in which:
        if in_core:
            out["Dinf"] = Fr(1)
        else:
            d = distinf(ven, p); far = max(max(abs(x[i] - p[i]) for i in range(n)) for x in verts)
            out["Dinf"] = 1 - d / far
    if "Cov" in which:
        out["Cov"] = Fr(1) if in_core else 1 - dist1(ven, p) / (2 * ven.V)
    if "Lam" in which:
        out["Lam"] = uniform_coverage(ven, p)
    return out



def street():
    """apps-street.tex: Ana, Bogdan, Carmen; v(AB) = 6, v(AC) = 3, V = 9, p = 9 w / 4 with w = (1, 1, 2)."""
    v = {S: Fr(0) for S in proper_groups(3)}
    v[frozenset({0, 1})] = Fr(6); v[frozenset({0, 2})] = Fr(3)
    return Venture(3, v, 9), (Fr(9, 4), Fr(9, 4), Fr(9, 2))


def distance_A():
    """Rem:distance(b), venture A: v({1}) = 1/2, p = (1/3, 1/3, 1/3)."""
    v = {S: Fr(0) for S in proper_groups(3)}; v[frozenset({0})] = Fr(1, 2)
    return Venture(3, v, 1), (Fr(1, 3), Fr(1, 3), Fr(1, 3))


def distance_B():
    """Rem:distance(b), venture B: v({1, 2}) = 9/10, p = (2/5, 2/5, 1/5)."""
    v = {S: Fr(0) for S in proper_groups(3)}; v[frozenset({0, 1})] = Fr(9, 10)
    return Venture(3, v, 1), (Fr(2, 5), Fr(2, 5), Fr(1, 5))


EXAMPLES = [("street", street), ("branch three-member", branch_three), ("branch four-member", branch_four),
            ("branch one-dimensional", branch_onedim), ("rem:distance A", distance_A), ("rem:distance B", distance_B)]
