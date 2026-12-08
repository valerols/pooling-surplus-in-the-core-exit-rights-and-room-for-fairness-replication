"""Independent review of index Section 15 (a working note): exact-arithmetic checks.

Written by the reviewing author, not by the author of Section 15.
Exact rational arithmetic only (fractions.Fraction). No LP or MILP solver, no floating point in any verdict.

Unlike check_index_target_exact.py, F is NOT computed from the duality formula. It is computed from the definition
(Definition 1 (def:budget)) by exact vertex enumeration of the polytope
    { (w, alpha) : w(S) + alpha v(S) >= v(S),  w(S) + alpha p(S) >= v(S)  (S proper),  w(N) + alpha V = V,
      0 <= alpha <= 1 },
where w = (1 - alpha) r. A point with alpha < 1 corresponds to the anchor r = w / (1 - alpha) in C(v) and the mix
w + alpha p in C(v); alpha = 1 forces w = 0 and p in C(v). The polytope is nonempty (r in C, alpha = 0) and bounded
(w_i >= (1 - alpha) v({i}) >= 0 and w(N) <= V), so the maximum of alpha is attained at a vertex.
So the comparison U~ = F at n = 3 below is a duality-free test of Proposition 7 (evidence only, not a proof).

Random draws use the master seed 20261028; each instance k uses random.Random(MASTER * 1000 + k).
Run from paper1a:  python3 code/checks/check_index_review_section15.py
Runtime: about 10 minutes (most of it the four-member vertex enumerations in part 4).
"""
import random
from fractions import Fraction as Fr
from itertools import combinations

MASTER = 20261028
FAILS = []


def check(label, ok):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        FAILS.append(label)


def groups(n):
    return [frozenset(c) for k in range(1, n) for c in combinations(range(n), k)]


def ssum(x, S):
    return sum((x[i] for i in S), Fr(0))


def solve(A, b):
    m = len(A)
    M = [[Fr(a) for a in A[i]] + [Fr(b[i])] for i in range(m)]
    for c in range(m):
        piv = next((r for r in range(c, m) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(m):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [M[r][j] - f * M[c][j] for j in range(m + 1)]
    return [M[i][m] / M[i][i] for i in range(m)]


def val(v, S):
    return v.get(S, Fr(0))


def in_core(x, v, n, V):
    return sum(x) == V and all(ssum(x, S) >= val(v, S) for S in groups(n))


def F1(a, b, pi):
    if a <= pi <= b:
        return Fr(1)
    if pi > b:
        return (b - a) / (pi - a)
    return (b - a) / (b - pi)


def F_direct(v, p, n, V):
    """Max alpha by exact vertex enumeration. Returns (alpha, anchor r or None)."""
    ineq = []
    for S in groups(n):
        ind = [1 if i in S else 0 for i in range(n)]
        ineq.append((ind + [val(v, S)], val(v, S)))
        ineq.append((ind + [ssum(p, S)], val(v, S)))
    ineq.append(([0] * n + [1], 0))
    ineq.append(([0] * n + [-1], -1))
    eq = ([1] * n + [V], V)
    best, best_r = None, None
    for comb in combinations(range(len(ineq)), n):
        A = [eq[0]] + [ineq[k][0] for k in comb]
        b = [eq[1]] + [ineq[k][1] for k in comb]
        z = solve(A, b)
        if z is None:
            continue
        if all(sum(Fr(row[j]) * z[j] for j in range(n + 1)) >= rhs for row, rhs in ineq):
            if best is None or z[n] > best:
                best = z[n]
                best_r = [z[i] / (1 - z[n]) for i in range(n)] if z[n] < 1 else None
    return best, best_r


def core_vertices(v, n, V):
    gs = groups(n)
    out = set()
    for comb in combinations(gs, n - 1):
        A = [[1] * n] + [[1 if i in S else 0 for i in range(n)] for S in comb]
        b = [V] + [val(v, S) for S in comb]
        x = solve(A, b)
        if x is not None and in_core(x, v, n, V):
            out.add(tuple(x))
    return sorted(out)


def U_tilde(verts, p, n):
    u = Fr(1)
    for Q in groups(n):
        vals = [ssum(x, Q) for x in verts]
        u = min(u, F1(min(vals), max(vals), ssum(p, Q)))
    return u


def ray(c, p, t):
    return [c[i] + t * (p[i] - c[i]) for i in range(len(p))]


n, V = 4, Fr(1)
v4 = {frozenset({0, 1}): Fr(3, 5), frozenset({0, 2}): Fr(3, 5), frozenset({0, 3}): Fr(3, 5),
      frozenset({1, 2, 3}): Fr(1, 2)}
p4 = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
F4, r4 = F_direct(v4, p4, n, V)
U4 = U_tilde(core_vertices(v4, n, V), p4, n)
print("Prop 6: F =", F4, " U~ =", U4, " anchor from enumeration =", r4)
check("Prop 6: F = 10/17 by vertex enumeration of the definition (no duality)", F4 == Fr(10, 17))
check("Prop 6: U~ = 2/3 from exact core vertices", U4 == Fr(2, 3))
rstar = [Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)]
sstar = [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)]
check("Prop 6: r* in C, s* = (7/17) r* + (10/17) p in C",
      in_core(rstar, v4, n, V) and in_core(sstar, v4, n, V)
      and [Fr(7, 17) * rstar[i] + Fr(10, 17) * p4[i] for i in range(n)] == sstar)
check("T1 instance for I*: p = r* + (17/10)(s* - r*), p >= 0 (17/10 in A(r*, s*))",
      ray(rstar, sstar, Fr(17, 10)) == p4 and min(p4) >= 0)
check("point subcore {s*}: v'(S) = s*(S) is admissible (s* >= 0, v'(N) = 1) and s* in C(v)",
      min(sstar) >= 0 and sum(sstar) == 1 and in_core(sstar, v4, n, V))

n2, V2 = 2, Fr(3)
v2 = {frozenset({0}): Fr(0), frozenset({1}): Fr(2)}
c = [Fr(0), Fr(3)]
q = [Fr(1), Fr(2)]
p2, p3 = ray(c, q, 2), ray(c, q, 3)
Fp2, Fp3 = F_direct(v2, p2, n2, V2)[0], F_direct(v2, p3, n2, V2)[0]
check("Lemma 14 ex. 1: c, q in C; p_2 = (2,1), p_3 = (3,0); F = 1/2, 1/3",
      in_core(c, v2, n2, V2) and in_core(q, v2, n2, V2) and p2 == [2, 1] and p3 == [3, 0]
      and Fp2 == Fr(1, 2) and Fp3 == Fr(1, 3))
I_p2, I_p3 = Fr(3, 4), Fp3
check("Lemma 14 ex. 1: I = F except I(p_2) = 3/4 has I >= F, I(p_2) < 1, and violates T1-ii (lambda=2, mu=3)",
      I_p2 >= Fp2 and I_p2 < 1 and not (3 * I_p3 >= 2 * I_p2))
base = [Fr(2), Fr(1)]
check("Lemma 14 ex. 2: c + (3/2)((2,1) - c) = (3,0); I((3,0)) = 2/3 > 1/2 = I((2,1)) violates T1-i, I >= F, I < 1",
      ray(c, base, Fr(3, 2)) == [3, 0] and Fr(2, 3) > Fp2 and Fr(2, 3) >= Fp3 and Fr(2, 3) < 1)
check("Lemma 14 ex. 2: the same modified I still satisfies T1-ii on that ray (3/2 * 2/3 >= 1 * 1/2)",
      Fr(3, 2) * Fr(2, 3) >= Fp2)

v3a = {frozenset({0}): Fr(3, 10), frozenset({2}): Fr(1, 5), frozenset({0, 1}): Fr(4, 5)}
pa = [Fr(1, 10), Fr(7, 10), Fr(1, 5)]
verts_a = core_vertices(v3a, 3, Fr(1))
check("I_low example: core is segment x3 = 1/5, x1 in [3/10, 4/5]; p on its line, outside C; F = 5/7 = U~",
      set(verts_a) == {(Fr(3, 10), Fr(1, 2), Fr(1, 5)), (Fr(4, 5), Fr(0), Fr(1, 5))}
      and not in_core(pa, v3a, 3, Fr(1)) and F_direct(v3a, pa, 3, Fr(1))[0] == Fr(5, 7)
      and U_tilde(verts_a, pa, 3) == Fr(5, 7))
v3 = {frozenset({0, 1}): Fr(3, 5), frozenset({0, 2}): Fr(3, 5), frozenset({1, 2}): Fr(3, 5)}
F3 = F_direct(v3, [Fr(3, 5), Fr(1, 5), Fr(1, 5)], 3, Fr(1))[0]
Fbloc = F1(Fr(0), Fr(2, 5), Fr(3, 5))
check("G fails N6: F = 1/2 so G = 1/sqrt2; bloc {1}: F = F1(0, 2/5, 3/5) = 2/3 = G there; G^2 = 1/2 > 4/9",
      F3 == Fr(1, 2) and Fbloc == Fr(2, 3) and F3 > Fbloc ** 2 and len(core_vertices(v3, 3, Fr(1))) >= 3)
Fs = [F_direct(v3, [p1, (1 - p1) / 2, (1 - p1) / 2], 3, Fr(1))[0] for p1 in (Fr(2, 5), Fr(7, 10), Fr(1))]
check("G fails T2: F = 1, 2/5, 1/4 at p1 = 2/5, 7/10, 1; (1/G(mid))^2 = 5/2 > (3/2)^2 (core 2-dim)",
      Fs == [Fr(1), Fr(2, 5), Fr(1, 4)] and 1 / Fs[1] > Fr(9, 4))

def rand_venture(rng, n):
    den = 10
    x0 = [Fr(rng.randint(0, den), 1) for _ in range(n)]
    if sum(x0) == 0:
        x0[0] = Fr(1)
    tot = sum(x0)
    x0 = [xi / tot for xi in x0]
    v = {}
    for S in groups(n):
        r = rng.random()
        if r < 0.3:
            v[S] = ssum(x0, S)
        elif r < 0.5:
            v[S] = Fr(0)
        else:
            v[S] = max(Fr(0), ssum(x0, S) - Fr(rng.randint(0, 5), 20))
    return v


def rand_target(rng, n):
    w = [rng.randint(0, 6) for _ in range(n)]
    if sum(w) == 0:
        w[rng.randrange(n)] = 1
    return [Fr(wi, sum(w)) for wi in w]


bad7, cnt7, deg7, mid7 = [], 0, 0, 0
for k in range(300):
    rng = random.Random(MASTER * 1000 + k)
    v = rand_venture(rng, 3)
    verts = core_vertices(v, 3, Fr(1))
    for _ in range(3):
        p = rand_target(rng, 3)
        F, _ = F_direct(v, p, 3, Fr(1))
        U = U_tilde(verts, p, 3)
        cnt7 += 1
        if 0 < F < 1:
            mid7 += 1
        if len(verts) <= 2:
            deg7 += 1
        if F != U:
            bad7.append((k, p, F, U))
print("n = 3 random pairs:", cnt7, " with core of dim <= 1:", deg7, " with 0 < F < 1:", mid7, " mismatches:", len(bad7))
check("Prop 7 tested without duality: U~ = F on %d random three-member pairs (seeded)" % cnt7, not bad7)

bad12, badT1, cnt4 = [], [], 0
for k in range(40):
    rng = random.Random(MASTER * 1000 + 5000 + k)
    v = rand_venture(rng, 4)
    verts = core_vertices(v, 4, Fr(1))
    p = rand_target(rng, 4)
    F, r = F_direct(v, p, 4, Fr(1))
    U = U_tilde(verts, p, 4)
    cnt4 += 1
    if F > U:
        bad12.append(("F>U", k))
    if r is not None and 0 < F < 1:
        s = [(1 - F) * r[i] + F * p[i] for i in range(4)]
        if not (in_core(r, v, 4, Fr(1)) and in_core(s, v, 4, Fr(1)) and ray(r, s, 1 / F) == p):
            bad12.append(("conv", k))
    c0 = list(verts[rng.randrange(len(verts))])
    ys = []
    for lam in (Fr(1), Fr(5, 4), Fr(3, 2), Fr(2)):
        pt = ray(c0, p, lam)
        if min(pt) < 0:
            break
        ys.append((lam, F_direct(v, pt, 4, Fr(1))[0]))
    for (l1, y1), (l2, y2) in zip(ys, ys[1:]):
        if y2 > y1 or l2 * y2 < l1 * y1:
            badT1.append(k)
check("n = 4 random: F <= U~ and the Prop 12 radial conversion holds exactly on %d pairs" % cnt4, not bad12)
check("n = 4 random: T1 (i) and (ii) hold for F on sampled rays from core vertices", not badT1)

pprime = ray(rstar, p4, Fr(16, 17))
Fpp = F_direct(v4, pprime, 4, Fr(1))[0]
print("reviewer remark: F(p') =", Fpp)
check("remark: p' >= 0, r* + (17/16)(p' - r*) = p4, and F(p') <= 5/8 < 2/3, so T1-i fails for the modified I",
      min(pprime) >= 0 and ray(rstar, pprime, Fr(17, 16)) == p4 and Fpp <= Fr(5, 8) and Fpp < Fr(2, 3)
      and not in_core(pprime, v4, 4, Fr(1)) and pprime != p4)

print("ALL CHECKS PASSED" if not FAILS else "FAILURES: %s" % FAILS)
