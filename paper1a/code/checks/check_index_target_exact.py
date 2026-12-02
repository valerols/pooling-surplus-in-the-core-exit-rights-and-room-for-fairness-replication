"""Index, target-side principles (note section 15): exact-arithmetic checks of the examples, plus spot checks.

Exact rational arithmetic only (fractions.Fraction). No LP solver, no floating point, no random draws.
F is computed from the duality formula over all minimal balanced collections (Theorem 2 (thm:duality)). The tight
single-group bound U~ is computed from exactly enumerated core vertices.
Run from paper1a:  python code/checks/check_index_target_exact.py
Runtime: about 25 seconds (the duality formula over 41 collections at each grid point).

The general claims of section 15 (T1 and T2 for F and for U~, Lemma 11, Proposition 13) rest on the written
proofs. The spot checks on grids below can only fail to find a counterexample.
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_index_exact import F_duality, U_tilde, check, core_vertices, g, in_core  # noqa: E402


def mix(c, p, lam):
    return [c[i] + lam * (p[i] - c[i]) for i in range(len(p))]


n, V = 3, Fr(1)
v = {g(1): Fr(3, 10), g(3): Fr(1, 5), g(1, 2): Fr(4, 5)}
verts = core_vertices(v, n, V)
print("I_low example: core vertices", verts)
check("core is the segment x3 = 1/5, x1 in [3/10, 4/5]",
      set(verts) == {(Fr(3, 10), Fr(1, 2), Fr(1, 5)), (Fr(4, 5), Fr(0), Fr(1, 5))})
p = [Fr(1, 10), Fr(7, 10), Fr(1, 5)]
check("p = (1/10, 7/10, 1/5) is admissible, on the line of the core, and outside it",
      min(p) >= 0 and sum(p) == V and p[2] == Fr(1, 5) and not in_core(p, v, n, V))
F, _ = F_duality(v, p, n, V)
check("F = 5/7 (so I_low = 0 violates N7)", F == Fr(5, 7))
Ut, _ = U_tilde(verts, p, n)
check("U~ = 5/7 = F on this collinear core (N7 for U~)", Ut == F)

v3 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(2, 3): Fr(3, 5)}
p3 = [Fr(3, 5), Fr(1, 5), Fr(1, 5)]
F3, _ = F_duality(v3, p3, 3, V)
Fbloc = (Fr(2, 5) - 0) / (Fr(3, 5) - 0)
check("G fails N6: G^2 = F = 1/2 > (2/3)^2 = F(v^Q,p^Q)^2", F3 == Fr(1, 2) and Fbloc == Fr(2, 3) and F3 > Fbloc ** 2)
vals = {}
for p1 in (Fr(2, 5), Fr(7, 10), Fr(1)):
    q = [p1, (1 - p1) / 2, (1 - p1) / 2]
    vals[p1], _ = F_duality(v3, q, 3, V)
print("F along p = (p1, (1-p1)/2, (1-p1)/2):", vals)
check("F = 1, 2/5, 1/4 at p1 = 2/5, 7/10, 1 (1/F = 5 p1 - 1)",
      [vals[k] for k in (Fr(2, 5), Fr(7, 10), Fr(1))] == [Fr(1), Fr(2, 5), Fr(1, 4)])
check("G fails T2: (1/G(mid))^2 = 5/2 > (3/2)^2", 1 / vals[Fr(7, 10)] > Fr(9, 4))

n, V = 4, Fr(1)
v4 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(1, 4): Fr(3, 5), g(2, 3, 4): Fr(1, 2)}
p4 = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
rstar = [Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)]
sstar = [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)]
check("p = r* + (17/10)(s* - r*), so T1-ii with c = r*, base target s* (in C), lambda = 1, mu = 17/10 demands I(p) >= 10/17",
      mix(rstar, sstar, Fr(17, 10)) == p4 and in_core(sstar, v4, n, V))
verts4 = core_vertices(v4, n, V)

def Fv(q):
    return F_duality(v4, q, n, V)[0]

def Uv(q):
    return U_tilde(verts4, q, n)[0]

lams = [Fr(1), Fr(5, 4), Fr(3, 2), Fr(2), Fr(3)]
ok_T1 = True
for c in verts4 + [tuple(sstar)]:
    for base in (p4, [Fr(1, 4)] * 4, [Fr(7, 10), Fr(1, 10), Fr(1, 10), Fr(1, 10)]):
        pts = [mix(list(c), base, l) for l in lams]
        adm = [q for q in pts if min(q) >= 0]
        for f in (Fv, Uv):
            ys = [f(q) for q in adm]
            ls = lams[:len(adm)]
            if any(ys[k + 1] > ys[k] for k in range(len(ys) - 1)):
                ok_T1 = False
            if any(ls[k + 1] * ys[k + 1] < ls[k] * ys[k] for k in range(len(ys) - 1)):
                ok_T1 = False
check("spot check: T1 holds for F and U~ on rays from the core vertices and s* (grid of lambda)", ok_T1)

targets = [p4, [Fr(1, 4)] * 4, [Fr(7, 10), Fr(1, 10), Fr(1, 10), Fr(1, 10)], [Fr(1, 10), Fr(3, 10), Fr(3, 10), Fr(3, 10)],
           [Fr(0), Fr(1, 2), Fr(1, 4), Fr(1, 4)]]
ok_T2 = True
for i in range(len(targets)):
    for j in range(i + 1, len(targets)):
        for t in (Fr(1, 4), Fr(1, 2), Fr(3, 4)):
            m = [t * targets[i][k] + (1 - t) * targets[j][k] for k in range(n)]
            for f in (Fv, Uv):
                a, b, c_ = f(targets[i]), f(targets[j]), f(m)
                if a > 0 and b > 0 and (c_ == 0 or 1 / c_ > t / a + (1 - t) / b):
                    ok_T2 = False
check("spot check: T2 (1/I convex in p) holds for F and U~ on pairwise mixtures of five targets", ok_T2)
print("all checks passed")
