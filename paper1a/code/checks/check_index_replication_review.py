"""Index replication route: exact checks written for the independent review
(a working note).

Exact rational arithmetic only (fractions.Fraction). No LP or MILP solver, no floating point, no random draws
(so no seed). Deterministic. Run from paper1a:  python code/checks/check_index_replication_review.py
Runtime: a few seconds.

Helpers (exact Gaussian elimination, core-vertex enumeration, F_1, minimal balanced collections) are imported from
check_index_exact.py. The decomposition worth is re-implemented here so that this script does not import
check_index_depth_exact.py (which runs its own checks on import). Nothing here uses the duality formula to compute F;
F is certified from the definition by an explicit anchor and mix, or by F_1 on two-member ventures.

Checks:
A. Transversal lemma (review, Section 3): for k >= 2, every core point of the decomposition replica gives equal
   amounts to copies of the same type. Checked in two ways:
   A1. combinatorially, for n in {2,3,4} and k in {2,3}: the equations x(T) = x(T') over all transversals T, T'
       force equal treatment (rank of the difference system is nk - n);
   A2. by full vertex enumeration of C(v^2) for the two-member example (4 members): all vertices are
       equal-treatment, and the affine dimension equals that of C(v).
B. k = 1 is not the identity: v^1 is the superadditive cover. In the Proposition 6 venture v^1(123) = 3/5 > 0 =
   v(123), while C(v^1) = C(v) (vertex enumeration).
C. Replica admissibility and invariance of F in the Proposition 6 venture, duality-free: v^3 >= 0, v^3(N^3) = 3V,
   r*^3 and s*^3 lie in C(v^3) (all 256 type profiles), and s*^3 = (7/17) r*^3 + (10/17) p^3.
D. Proposition 16 for every minimal balanced collection with D > 0 in two ventures (Proposition 6 venture, n = 4;
   three-member example of note Section 3.1): T* and its complement are nonempty, the bloc interval is nonempty and
   inside [k m0, k M0], and F_1(bloc) <= min{1, E/D}. In the Proposition 6 venture the smallest bloc value is 10/17,
   which equals the anchor-certified lower bound, so there the chain closes without duality.
E. U~: U~(v,p) = 2/3 (vertex enumeration), bloc value 10/17 < 2/3. Using A (C(v^3) = {x^3}), U~(v^3,p^3) is
   computed exactly from the four vertices of C(v) over all type profiles.
F. I_low at n = 2: F = 6/7 by F_1 (no duality), p^2 outside C(v^2).
G. The T1 instance that excludes I_low: p = r* + (17/10)(s* - r*), r*, s* in C(v), p not in C(v).
H. G violates N6 in the three-member example (F = 1/2 certified by an anchor and by the bloc bound of D,
   dim C = 2, bloc value 2/3, and 1/sqrt(2) > 2/3 checked by squaring).
"""
import os
import sys
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations, product

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_index_exact import F1, check, core_vertices, g, in_core, minimal_balanced, proper_groups, rank  # noqa: E402


def make_worth(w, n):
    """Decomposition worth of a type profile: max sum c_S w(S) over nonnegative integer c with sum c_S 1_S = m.
    w must include the grand coalition. Requires w >= 0 (empty remainder is worth 0)."""
    groups = [frozenset(S) for k in range(1, n + 1) for S in combinations(range(n), k)]

    @lru_cache(maxsize=None)
    def f(prof):
        if sum(prof) == 0:
            return Fr(0)
        best = None
        for S in groups:
            if all(prof[i] >= 1 for i in S):
                nxt = tuple(prof[i] - (1 if i in S else 0) for i in range(n))
                val = w.get(S, Fr(0)) + f(nxt)
                best = val if best is None else max(best, val)
        return best
    return f


def affine_dim(points):
    if len(points) <= 1:
        return 0 if points else -1
    base = points[0]
    return rank([[a - b for a, b in zip(q, base)] for q in points[1:]])


for n_, k_ in product((2, 3, 4), (2, 3)):
    members = [(i, j) for i in range(n_) for j in range(k_)]
    idx = {a: t for t, a in enumerate(members)}
    trans = list(product(range(k_), repeat=n_))
    rows = []
    t0 = trans[0]
    for t in trans[1:]:
        r = [0] * (n_ * k_)
        for i in range(n_):
            r[idx[(i, t[i])]] += 1
            r[idx[(i, t0[i])]] -= 1
        rows.append(r)
    check(f"A1: n={n_}, k={k_}: x(T) equal on all transversals forces equal treatment (rank {n_ * k_ - n_})",
          rank(rows) == n_ * k_ - n_)

v2 = {g(1): Fr(3, 10), g(2): Fr(1, 10)}
V2 = Fr(1)
p2 = [Fr(1, 5), Fr(4, 5)]
w2 = dict(v2); w2[frozenset({0, 1})] = V2
f2 = make_worth(w2, 2)
types2 = [0, 0, 1, 1]
vrep2 = {}
for S in proper_groups(4):
    m = tuple(sum(1 for a in S if types2[a] == t) for t in range(2))
    vrep2[S] = f2(m)
vert2 = core_vertices(vrep2, 4, 2 * V2)
print("A2: vertices of C(v^2), two-member example:", vert2)
check("A2: every vertex of C(v^2) is equal-treatment", all(x[0] == x[1] and x[2] == x[3] for x in vert2))
check("A2: dim C(v^2) = dim C(v) = 1", affine_dim(vert2) == 1 == affine_dim(core_vertices(v2, 2, V2)))

n, V = 4, Fr(1)
v = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(1, 4): Fr(3, 5), g(2, 3, 4): Fr(1, 2)}
p = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
r = [Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)]
s = [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)]
w = dict(v); w[frozenset(range(n))] = V
f = make_worth(w, n)

v1 = {S: f(tuple(1 if i in S else 0 for i in range(n))) for S in proper_groups(n)}
check("B: v^1(123) = 3/5 > 0 = v(123): the 1-fold replica is not v itself", v1[g(1, 2, 3)] == Fr(3, 5))
check("B: C(v^1) = C(v) (same vertex set)", core_vertices(v1, n, V) == core_vertices(v, n, V))

k = 3
profiles = [m for m in product(range(k + 1), repeat=n) if 0 < sum(m) < n * k]
check("C: v^3 >= 0 on every proper type profile", all(f(m) >= 0 for m in profiles))
check("C: v^3(N^3) = 3V", f((k,) * n) == k * V)


def rep_in_core(x):
    return all(sum(x[i] * m[i] for i in range(n)) >= f(m) for m in profiles) and k * sum(x) == k * V


check("C: r* and s* are in C(v)", in_core(r, v, n, V) and in_core(s, v, n, V))
check("C: r*^3 and s*^3 are in C(v^3) (all type profiles)", rep_in_core(r) and rep_in_core(s))
alpha = Fr(10, 17)
check("C: s* = (7/17) r* + (10/17) p, so F(v^3,p^3) >= 10/17 and F(v,p) >= 10/17 from the definition",
      all(s[i] == (1 - alpha) * r[i] + alpha * p[i] for i in range(n)))
check("C: p is not in C(v)", not in_core(p, v, n, V))


def prop16(vv, pp, nn, VV, label):
    ww = dict(vv); ww[frozenset(range(nn))] = VV
    ff = make_worth(ww, nn)
    vals = []
    for lam in minimal_balanced(nn):
        E = VV - sum(l * vv.get(S, 0) for S, l in lam.items())
        Dp = {S: l for S, l in lam.items() if sum(pp[i] for i in S) > vv.get(S, 0)}
        D = sum(l * (sum(pp[i] for i in S) - vv.get(S, 0)) for S, l in Dp.items())
        if D <= 0:
            continue
        if len(Dp) == len(lam):
            check(f"D[{label}]: D+ = supp lambda gives E = D", E == D)
            continue
        kk = 1
        while not all((kk * l).denominator == 1 for l in lam.values()):
            kk += 1
        mT = tuple(sum(int(kk * l) for S, l in Dp.items() if i in S) for i in range(nn))
        mC = tuple(kk - mT[i] for i in range(nn))
        m0 = sum(l * vv.get(S, 0) for S, l in Dp.items())
        M0 = VV - sum(l * vv.get(S, 0) for S, l in lam.items() if S not in Dp)
        pi = sum(l * sum(pp[i] for i in S) for S, l in Dp.items())
        lo, hi = ff(mT), kk * VV - ff(mC)
        ok = (sum(mT) > 0 and sum(mC) > 0 and all(0 <= x <= kk for x in mT)
              and mC == tuple(sum(int(kk * l) for S, l in lam.items() if S not in Dp and i in S) for i in range(nn))
              and kk * m0 <= lo <= hi <= kk * M0 and E == M0 - m0 and D == pi - m0
              and F1(lo, hi, kk * pi) <= min(Fr(1), E / D)
              and F1(kk * m0, kk * M0, kk * pi) == min(Fr(1), E / D))
        check(f"D[{label}]: k={kk}, T* profile {mT}, complement {mC}: bloc [{lo}, {hi}], "
              f"F_1(bloc) = {F1(lo, hi, kk * pi)} <= min(1, E/D) = {min(Fr(1), E / D)}", ok)
        vals.append(F1(lo, hi, kk * pi))
    return min([Fr(1)] + vals)


best6 = prop16(v, p, n, V, "Prop 6 venture")
check("D: in the Prop 6 venture the smallest bloc bound is 10/17 = the anchor-certified F (duality-free closure)",
      best6 == Fr(10, 17))
v31 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(2, 3): Fr(3, 5)}
p31 = [Fr(3, 5), Fr(1, 5), Fr(1, 5)]
best31 = prop16(v31, p31, 3, Fr(1), "Sec 3.1 example")
print("D: three-member example, smallest bloc bound =", best31)

verts = core_vertices(v, n, V)


def Ut_profiles(kk):
    best = Fr(1)
    for m in product(range(kk + 1), repeat=n):
        if 0 < sum(m) < n * kk:
            xs = [sum(x[i] * m[i] for i in range(n)) for x in verts]
            best = min(best, F1(min(xs), max(xs), sum(p[i] * m[i] for i in range(n))))
    return best


U1 = Ut_profiles(1)
check("E: U~(v,p) = 2/3 (vertex enumeration, profiles in {0,1}^4)", U1 == Fr(2, 3))
U3 = Ut_profiles(3)
print("E: U~(v^3,p^3) computed from C(v^3) = {x^3 : x in C(v)} over all type profiles:", U3)
check("E: U~(v^3,p^3) = 10/17 < 2/3 = U~(v,p): U~ violates REP<= (packet direction)", U3 == Fr(10, 17) < U1)

F2 = F1(Fr(3, 10), V2 - Fr(1, 10), p2[0])
check("F: two-member example: F = F_1(3/10, 9/10, 1/5) = 6/7", F2 == Fr(6, 7))
check("F: p^2 is outside C(v^2), so I_low(v^2,p^2) = 0 < 6/7", not in_core([p2[t] for t in types2], vrep2, 4, 2 * V2))

mu = Fr(17, 10)
check("G: p = r* + (17/10)(s* - r*) with r*, s* in C(v) and p >= 0 not in C(v)",
      all(p[i] == r[i] + mu * (s[i] - r[i]) for i in range(n)) and min(p) >= 0)

r31 = [Fr(1, 5), Fr(2, 5), Fr(2, 5)]
s31 = [(r31[i] + p31[i]) / 2 for i in range(3)]
check("H: anchor (1/5,2/5,2/5) and its 1/2-mix lie in C(v), so F >= 1/2; D gave a bloc bound 1/2, so F = 1/2",
      in_core(r31, v31, 3, Fr(1)) and in_core(s31, v31, 3, Fr(1)) and best31 == Fr(1, 2))
check("H: dim C(v) = 2 for the three-member example", affine_dim(core_vertices(v31, 3, Fr(1))) == 2)
blocF = F1(Fr(0), Fr(1) - Fr(3, 5), p31[0])
check("H: G(v,p)^2 = F = 1/2 > (2/3)^2 = F(bloc at {1})^2 = G(bloc)^2: G violates N6",
      blocF == Fr(2, 3) and Fr(1, 2) > blocF ** 2)
print("all checks passed")
