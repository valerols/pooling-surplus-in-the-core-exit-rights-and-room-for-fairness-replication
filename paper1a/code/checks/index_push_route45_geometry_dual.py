"""index_push_route45_geometry_dual.py: routes 4 and 5 of the index final push, exact checks.

Route 4 (core determination and convex geometry):
  (a) F(v, p) = F(v-hat, p) for the exact game v-hat(S) = min_C x(S), on the branch examples and random ventures;
  (b) the reverse-gauge identity  F / (1 - F) = max over m in C of max{t >= 0 : m + t (m - p) in C}, as an exact LP in
      (q, t) with q = m + t (m - p):  q in C, (q + t p)(S) >= (1 + t) v(S);
  (c) the homothety minimum of Remark 11 (rem:homothety), 1 - F = min{beta : C meets p + beta (C - p)}, as an exact LP in (c, z, beta)
      with z = beta c':  c in C, z(S) >= beta v(S), z(N) = beta V, c = (1 - beta) p + z.
Route 5 (dual side):
  (d) F is not continuous: two exact examples, a point core with p -> c, and a segment core in a three-member venture
      with p leaving the line of the core;
  (e) the share of random ventures (n = 3, 4) whose binding minimal balanced collection is unique.
Run from the Research root:  python3 paper1a/code/checks/index_push_route45_geometry_dual.py
Master seed 20261108 (stream 4). Exact arithmetic.
"""
import os, sys, time, random, json
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_push_lib import *  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "results", "index-final-push", "cache")
fails = []


def reverse_gauge(ven, p):
    """Max t s.t. exists q in C with (q + t p)(S) >= (1 + t) v(S) for all proper S. Returns t (Fraction) or None if unbounded."""
    n = ven.n
    A_ub, b_ub = [], []
    for S in ven.groups:
        ind = [Fr(1) if i in S else Fr(0) for i in range(n)]
        A_ub.append([-x for x in ind] + [Fr(0)]); b_ub.append(-ven.v[S])
        A_ub.append([-x for x in ind] + [-(vsum(p, S) - ven.v[S])]); b_ub.append(-ven.v[S])
    A_eq = [[Fr(1)] * n + [Fr(0)]]; b_eq = [ven.V]
    st, val, x = lp_exact([Fr(0)] * n + [Fr(1)], A_ub, b_ub, A_eq, b_eq)
    return None if st == 'unbounded' else val


def homothety_min(ven, p):
    """Min beta in [0,1] s.t. exists c in C, z with z(S) >= beta v(S), z(N) = beta V, c = (1 - beta) p + z."""
    n = ven.n
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for S in ven.groups:
        ind = [Fr(1) if i in S else Fr(0) for i in range(n)]
        A_ub.append([-x for x in ind] + [Fr(0)] * n + [Fr(0)]); b_ub.append(-ven.v[S])
        A_ub.append([Fr(0)] * n + [-x for x in ind] + [ven.v[S]]); b_ub.append(Fr(0))
    A_eq.append([Fr(1)] * n + [Fr(0)] * n + [Fr(0)]); b_eq.append(ven.V)
    A_eq.append([Fr(0)] * n + [Fr(1)] * n + [-ven.V]); b_eq.append(Fr(0))
    for i in range(n):
        row = [Fr(0)] * (2 * n + 1); row[i] = Fr(1); row[n + i] = Fr(-1); row[2 * n] = p[i]
        A_eq.append(row); b_eq.append(p[i])
    A_ub.append([Fr(0)] * (2 * n) + [Fr(1)]); b_ub.append(Fr(1))
    st, val, x = lp_exact([Fr(0)] * (2 * n) + [Fr(-1)], A_ub, b_ub, A_eq, b_eq)
    assert st == 'optimal', st
    return -val


def binding_collections(ven, p):
    colls = minimal_balanced(ven.n, CACHE)
    Fv = F_dual(ven, p, CACHE)
    out = []
    for coll in colls:
        E = ven.V - sum(w * ven.v[S] for S, w in coll)
        D = sum(w * max(vsum(p, S) - ven.v[S], Fr(0)) for S, w in coll)
        if D > 0 and E / D == Fv:
            out.append(coll)
    return Fv, out


def main():
    t0 = time.time()
    exs = [("three-member", *branch_three()), ("four-member", *branch_four()), ("one-dimensional", *branch_onedim())]
    rng = random.Random(20261108 * 1000 + 400)
    inst = list(exs)
    for n, cnt in {3: 150, 4: 120, 5: 30}.items():
        for k in range(cnt):
            v = random_venture(rng, n); inst.append((f"rand n={n} #{k}", v, random_target(rng, v)))
    bad_a = bad_b = bad_c = 0; used = 0; unb = 0
    for label, ven, p in inst:
        Fv = F_dual(ven, p, CACHE)
        used += 1
        if ven.n <= 4:
            vh = exact_game(ven)
            if F_dual(vh, p, CACHE) != Fv:
                bad_a += 1; print("CORE-DETERMINATION FAILURE", label)
        t = reverse_gauge(ven, p)
        if Fv == 1:
            if t is not None:
                bad_b += 1; print("GAUGE: F = 1 but bounded t", label, t)
            else:
                unb += 1
        else:
            if t is None or t != Fv / (1 - Fv):
                bad_b += 1; print("GAUGE FAILURE", label, Fv, t)
        if homothety_min(ven, p) != 1 - Fv:
            bad_c += 1; print("HOMOTHETY FAILURE", label)
    check(f"(a) F depends on v only through its core: F(v) = F(v-hat) on all instances with n <= 4", bad_a == 0, fails)
    check(f"(b) reverse-gauge identity F/(1-F) = max t on {used} instances ({unb} with F = 1 and t unbounded)", bad_b == 0, fails)
    check(f"(c) homothety minimum 1 - F = min beta on {used} instances", bad_c == 0, fails)
    print(f"  ({time.time()-t0:.1f}s)")
    pt = Venture(2, {frozenset({0}): Fr(1, 2), frozenset({1}): Fr(1, 2)}, 1)
    vals = [F_dual(pt, (Fr(1, 2) + e, Fr(1, 2) - e), CACHE) for e in (Fr(0), Fr(1, 1000), Fr(1, 10 ** 6))]
    check(f"(d1) point core: F = {vals[0]} at p = c and F = {vals[1]}, {vals[2]} at p = c + (e, -e), e = 1e-3, 1e-6: not continuous", vals == [1, 0, 0], fails)
    v1, p1 = branch_onedim()
    off = (Fr(1, 10) + Fr(1, 1000), Fr(7, 10), Fr(1, 5) - Fr(1, 1000))
    f_on, f_off = F_dual(v1, p1, CACHE), F_dual(v1, off, CACHE)
    check(f"(d2) segment core, three members: F = {f_on} with p on the core's line and F = {f_off} with p moved 1e-3 off it: not continuous off the core", f_on == Fr(5, 7) and f_off == 0, fails)
    rng = random.Random(20261108 * 1000 + 401)
    gen = {}
    for n, cnt in {3: 400, 4: 300}.items():
        uniq = multi = trivial = 0
        for k in range(cnt):
            v = random_venture(rng, n); p = random_target(rng, v)
            Fv, colls = binding_collections(v, p)
            if Fv == 1:
                trivial += 1
            elif len(colls) == 1:
                uniq += 1
            else:
                multi += 1
        gen[n] = dict(unique=uniq, several=multi, F_is_1=trivial)
        print(n, gen[n])
    check("(e) a unique binding collection is the typical case but ties occur with positive frequency on the rational grid", all(g["unique"] > g["several"] > 0 for g in gen.values()), fails)
    print("RESULT", json.dumps(dict(instances=used, genericity=gen, fails=fails), default=str))
    print("all checks passed" if not fails else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
