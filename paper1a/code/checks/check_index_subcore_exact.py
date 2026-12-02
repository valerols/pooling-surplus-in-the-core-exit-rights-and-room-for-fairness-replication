"""Index, Stage 2 (note section 12): can a one-dimensional subcore certify the lower bound in the four-member venture?

Exact rational arithmetic only (fractions.Fraction). No LP solver, no floating point, no random draws.
Run from paper1a:  python code/checks/check_index_subcore_exact.py
Runtime: about a second. It imports the helper functions of check_index_exact.py (its checks do not run on import).

Checks:
1. The set of optimal anchors {r in C : (1 - F) r + F p in C} at F = 10/17 is a single point r*. It is a bounded
   polytope, so it is the convex hull of its vertices, and all vertices are enumerated exactly.
2. No proper coalition S has d(S) = 0 for d = s* - r*.
3. The midpoint of r* and s* satisfies every core constraint strictly.
4. For every one-dimensional direction delta in {y(N) = 0} cut out by two coalition equalities: the exact F of the
   section of C on the line p + t delta, and the maximum over all such delta. This maximum is the best lower bound
   that monotonicity plus calibration on collinear one-dimensional cores can give (note, Proposition 8(d)).
"""
import os
import sys
from fractions import Fraction as Fr
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_index_exact import F1, check, g, ind, in_core, proper_groups, rank, solve  # noqa: E402

n, V = 4, Fr(1)
v = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(1, 4): Fr(3, 5), g(2, 3, 4): Fr(1, 2)}
p = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
F = Fr(10, 17)
groups = proper_groups(n)
val = lambda S: v.get(S, Fr(0))
xs = lambda x, S: sum(x[i] for i in S)

rows, rhs = [], []
for S in groups:
    rows.append(ind(S, n)); rhs.append(val(S))
    rows.append([(1 - F) * c for c in ind(S, n)]); rhs.append(val(S) - F * xs(p, S))
verts = set()
for T in combinations(range(len(rows)), n - 1):
    A = [rows[k] for k in T] + [[1] * n]
    if rank(A) < n:
        continue
    r = solve(A, [rhs[k] for k in T] + [V])
    if all(sum(a * b for a, b in zip(rows[k], r)) >= rhs[k] for k in range(len(rows))) and sum(r) == V:
        verts.add(tuple(r))
print("vertices of the optimal-anchor set:", verts)
rstar = (Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35))
check("optimal anchor set is the single point r* = (3/7, 6/35, 6/35, 8/35)", verts == {rstar})
sstar = [(1 - F) * rstar[i] + F * p[i] for i in range(n)]
check("optimal mix s* = (1/2, 1/5, 1/5, 1/10)", sstar == [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)])

d = [sstar[i] - rstar[i] for i in range(n)]
print("d = s* - r* =", d, " (times 70:", [x * 70 for x in d], ")")
zero = [sorted(i + 1 for i in S) for S in groups if xs(d, S) == 0]
check("no proper coalition S has r*(S) = s*(S)", zero == [])

m = [(rstar[i] + sstar[i]) / 2 for i in range(n)]
check("midpoint of r*, s* satisfies every x(S) >= v(S) strictly", all(xs(m, S) > val(S) for S in groups))

dirs = {}
for S1, S2 in combinations(groups, 2):
    M = [[1] * n, ind(S1, n), ind(S2, n)]
    if rank(M) != 3:
        continue
    for free in range(n):
        cols = [j for j in range(n) if j != free]
        sub = [[M[i][j] for j in cols] for i in range(3)]
        if rank(sub) == 3:
            y = solve(sub, [-M[i][free] for i in range(3)])
            delta = [Fr(0)] * n
            delta[free] = Fr(1)
            for k, j in enumerate(cols):
                delta[j] = y[k]
            break
    piv = next(c for c in delta if c != 0)
    key = tuple(c / piv for c in delta)
    dirs.setdefault(key, []).append((sorted(i + 1 for i in S1), sorted(i + 1 for i in S2)))
print("number of one-dimensional core directions:", len(dirs))
best, arg = Fr(-1), None
for key in dirs:
    lo, hi = None, None
    ok = True
    for S in groups:
        a, b = xs(key, S), val(S) - xs(p, S)
        if a == 0:
            if b > 0:
                ok = False
        elif a > 0:
            lo = b / a if lo is None else max(lo, b / a)
        else:
            hi = b / a if hi is None else min(hi, b / a)
    if not ok or lo is None or hi is None or lo > hi:
        continue
    val1 = F1(lo, hi, Fr(0))
    print(f"  delta={[str(c) for c in key]}: section t in [{lo}, {hi}], F = {val1}")
    if val1 > best:
        best, arg = val1, key
if arg is None:
    print("no line through p in a one-dimensional core direction meets C: every collinear subcore is a point, F = 0")
    best = Fr(0)
print("best lower bound from collinear subcores (dimension <= 1):", best, " vs F =", F)
check("d (the optimal chord direction) is not a one-dimensional core direction",
      tuple(c / next(x for x in d if x != 0) for c in d) not in dirs)
check("no one-dimensional core direction gives a line through p that meets C", arg is None)
check("best collinear-subcore lower bound (0) is strictly below F", best < F)
print("all checks passed")
