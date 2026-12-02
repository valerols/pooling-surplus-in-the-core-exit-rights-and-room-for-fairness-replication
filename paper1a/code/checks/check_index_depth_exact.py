"""Index depth probe (note section 19): exact-arithmetic checks of the specific claims tested there.

Exact rational arithmetic only (fractions.Fraction). No LP or MILP solver, no floating point, no random draws.
F is computed from the duality formula over all minimal balanced collections (Theorem 2 (thm:duality)), for n <= 4 only.
Run from paper1a:  python code/checks/check_index_depth_exact.py
Runtime: a few seconds.

Checks:
B. The anchor-mix venture of the Proposition 6 example: v~(S) = min(r*(S), s*(S)).
   - It is admissible, v~ >= v, and its core contains r* and s*.
   - F(v~, p) = 10/17, and the core is three-dimensional.
C. Reduced games at x = p (Davis-Maschler max reduced game; complement reduced game) for every S with |S| in {2, 3}.
   - Admissibility, nonemptiness of the core, F, U~, and comparison with F(v,p) = 10/17 and U~(v,p) = 2/3.
D. The replica construction.
   - Decomposition worth v^k(m) = max sum c_S v(S) over integer decompositions of the type profile m.
   - Two-member venture: F(v^2, p^2) = F(v, p), with F of the four-member replica from duality.
   - Proposition 6 example, k = 3, T* = one copy each of {1,2} and {1,3}: the bloc venture of (v^3, p^3) at T* has
     F = 10/17.
"""
import os
import sys
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations, product

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_index_exact import F1, F_duality, U_tilde, check, core_vertices, g, in_core, proper_groups, rank  # noqa: E402

n, V = 4, Fr(1)
v = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(1, 4): Fr(3, 5), g(2, 3, 4): Fr(1, 2)}
p = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
r = [Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)]
s = [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)]
val = lambda w, S: w.get(S, Fr(0))
xs = lambda x, S: sum(x[i] for i in S)
F0, _ = F_duality(v, p, n, V)
U0, _ = U_tilde(core_vertices(v, n, V), p, n)
check("baseline: F(v,p) = 10/17, U~(v,p) = 2/3", (F0, U0) == (Fr(10, 17), Fr(2, 3)))


def affine_dim(points):
    if not points:
        return -1
    base = points[0]
    return rank([[a - b for a, b in zip(q, base)] for q in points[1:]]) if len(points) > 1 else 0


vt = {S: min(xs(r, S), xs(s, S)) for S in proper_groups(n)}
check("B: v~(S) = min(r*(S), s*(S)) >= v(S) >= 0 for every nonempty proper S",
      all(vt[S] >= val(v, S) and vt[S] >= 0 for S in vt))
check("B: r*, s* in C(v~)", in_core(r, vt, n, V) and in_core(s, vt, n, V))
Ft, _ = F_duality(vt, p, n, V)
check("B: F(v~, p) = 10/17", Ft == Fr(10, 17))
vtx = core_vertices(vt, n, V)
print("B: C(v~) has", len(vtx), "vertices; affine dimension", affine_dim(vtx))
check("B: C(v~) is three-dimensional (no one-dimensional anchor-mix core here)", affine_dim(vtx) == 3)
check("B: C(v~) is a proper subcore of C(v)", set(vtx) != set(core_vertices(v, n, V)))

N = frozenset(range(n))


def reduce_dm(S):
    S = sorted(S); idx = {i: k for k, i in enumerate(S)}; rest = sorted(N - set(S))
    w = {}
    for k in range(1, len(S)):
        for T in combinations(S, k):
            best = None
            for m in range(len(rest) + 1):
                for Q in combinations(rest, m):
                    val_ = val(v, frozenset(T) | frozenset(Q)) - sum(p[i] for i in Q)
                    best = val_ if best is None else max(best, val_)
            w[frozenset(idx[i] for i in T)] = best
    return w, [p[i] for i in S], sum(p[i] for i in S)


def reduce_compl(S):
    S = sorted(S); idx = {i: k for k, i in enumerate(S)}; rest = frozenset(N - set(S))
    w = {}
    for k in range(1, len(S)):
        for T in combinations(S, k):
            w[frozenset(idx[i] for i in T)] = val(v, frozenset(T) | rest) - sum(p[i] for i in rest)
    return w, [p[i] for i in S], sum(p[i] for i in S)


dm_ge_fail, dm_le_F_ok, dm_le_U_viol, compl_neg, empties = [], True, [], [], []
for k in (2, 3):
    for S in combinations(range(n), k):
        w, q, W = reduce_dm(S)
        vt_ = core_vertices(w, k, W)
        lab = "".join(str(i + 1) for i in S)
        if not vt_:
            empties.append(lab)
            print(f"C: DM reduced game on {lab}: EMPTY core (values {dict((tuple(sorted(i+1 for i in T)), x) for T, x in w.items())})")
            continue
        Fr_, _ = F_duality(w, q, k, W)
        Ur_, _ = U_tilde(vt_, q, k)
        print(f"C: DM reduced game on {lab}: grand {W}, F = {Fr_}, U~ = {Ur_}")
        if Fr_ > F0:
            dm_ge_fail.append((lab, Fr_))
        if F0 > Fr_:
            dm_le_F_ok = False
        if U0 > Ur_:
            dm_le_U_viol.append((lab, Ur_))
        wc, _, _ = reduce_compl(S)
        if any(x < 0 for x in wc.values()):
            compl_neg.append(lab)
print("C: subsets where F(reduced) > F(v,p):", dm_ge_fail)
print("C: subsets where U~(reduced) < U~(v,p) = 2/3:", dm_le_U_viol)
print("C: subsets whose complement reduced game has a negative value:", compl_neg)
check("C: DM at x = p, direction I(v,p) >= I(reduced) fails for F (S = {1,4} gives 12/17 > 10/17)",
      ("14", Fr(12, 17)) in dm_ge_fail)
check("C: DM at x = p, direction I(v,p) <= I(reduced) also fails for F (S = {1,2,4} gives 8/17 < 10/17)", not dm_le_F_ok)
check("C: DM at x = p has an empty reduced core for S = {1,2}, {1,3}, {1,2,3} (closure fails)", empties == ["12", "13", "123"])
check("C: complement reduced game at x = p leaves index's domain (negative values) for some S", len(compl_neg) > 0)



def replica_worth(w, m):
    """Decomposition worth of a type profile m: max sum c_S w(S), sum c_S 1_S = m, c_S nonnegative integers."""
    nn = len(m)
    groups = [S for k in range(1, nn + 1) for S in combinations(range(nn), k)]

    @lru_cache(maxsize=None)
    def f(prof):
        if sum(prof) == 0:
            return Fr(0)
        best = Fr(0)
        for S in groups:
            if all(prof[i] >= 1 for i in S):
                nxt = tuple(prof[i] - (1 if i in S else 0) for i in range(nn))
                best = max(best, w.get(frozenset(S), Fr(0)) + f(nxt))
        return best
    return f(tuple(m))


v2 = {g(1): Fr(3, 10), g(2): Fr(1, 10)}
V2 = Fr(1)
v2full = dict(v2); v2full[frozenset({0, 1})] = V2
p2 = [Fr(1, 5), Fr(4, 5)]
F2, _ = F_duality(v2, p2, 2, V2)
types = [0, 0, 1, 1]
vrep = {}
for k in range(1, 4):
    for T in combinations(range(4), k):
        m = [sum(1 for i in T if types[i] == t) for t in range(2)]
        vrep[frozenset(T)] = replica_worth(v2full, m)
check("D: two-member replica grand worth 2V", replica_worth(v2full, [2, 2]) == 2 * V2)
prep = [p2[t] for t in types]
Frep, _ = F_duality(vrep, prep, 4, 2 * V2)
print("D: two-member venture F =", F2, "; 2-fold replica F =", Frep)
check("D: F(v^2, p^2) = F(v, p) = 6/7 for the two-member venture (target outside the core)", Frep == F2 == Fr(6, 7))

vfull = dict(v); vfull[N] = V
check("D: 3-fold replica grand worth 3V (decomposition worth of profile (3,3,3,3))",
      replica_worth(vfull, [3, 3, 3, 3]) == 3 * V)
mT, mC = [2, 1, 1, 0], [1, 2, 2, 3]
a_, cpl = replica_worth(vfull, mT), replica_worth(vfull, mC)
lo, hi = a_, 3 * V - cpl
piT = 2 * p[0] + p[1] + p[2]
print(f"D: bloc T* (one copy of 12 and of 13): v^3(T*) = {a_}, v^3(complement) = {cpl}, interval [{lo}, {hi}], p^3(T*) = {piT}")
check("D: bloc venture of the 3-fold replica at T* has F = F_1 = 10/17", F1(lo, hi, piT) == Fr(10, 17))
check("D: hence any index satisfying N5, N6 has I(v^3, p^3) <= 10/17 < 2/3 = U~(v, p)", F1(lo, hi, piT) < U0)
print("all checks passed")
