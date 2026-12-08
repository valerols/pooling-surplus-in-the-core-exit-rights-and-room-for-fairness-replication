"""Index independent check: exact-arithmetic checks of the finite examples in
a working note

No LP solver and no floating point: every number is a fractions.Fraction.
- Core vertices are enumerated by solving every square system of tight constraints exactly.
- Minimal balanced collections are enumerated by exact rank and solve.
- F is computed from the duality formula (Theorem 1 (thm:duality)) over all minimal balanced collections, and is
  cross-checked by an explicit anchor and mix.

Run from paper1a:  python code/checks/check_index_exact.py
Runtime: about a second. Deterministic (no random draws, so no seed).
"""
from fractions import Fraction as Fr
from itertools import combinations


def proper_groups(n):
    N = frozenset(range(n))
    return [frozenset(c) for k in range(1, n) for c in combinations(sorted(N), k)]


def solve(A, b):
    """Exact Gaussian elimination. Returns the unique solution or None."""
    m = len(A)
    M = [list(map(Fr, A[i])) + [Fr(b[i])] for i in range(m)]
    k = len(A[0])
    if m != k:
        raise ValueError("square systems only")
    for c in range(k):
        piv = next((r for r in range(c, m) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(m):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [M[r][j] - f * M[c][j] for j in range(k + 1)]
    return [M[i][k] / M[i][i] for i in range(k)]


def rank(rows):
    M = [list(map(Fr, r)) for r in rows]
    rk, cols = 0, len(M[0]) if M else 0
    for c in range(cols):
        piv = next((r for r in range(rk, len(M)) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        for r in range(len(M)):
            if r != rk and M[r][c] != 0:
                f = M[r][c] / M[rk][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(cols)]
        rk += 1
    return rk


def ind(S, n):
    return [1 if i in S else 0 for i in range(n)]


def in_core(x, v, n, V):
    return sum(x) == V and all(sum(x[i] for i in S) >= v.get(S, 0) for S in proper_groups(n))


def core_vertices(v, n, V):
    groups = proper_groups(n)
    verts = set()
    for T in combinations(groups, n - 1):
        A = [ind(S, n) for S in T] + [[1] * n]
        b = [v.get(S, 0) for S in T] + [V]
        x = solve(A, b)
        if x is not None and in_core(x, v, n, V):
            verts.add(tuple(x))
    return sorted(verts)


def F1(a, b, pi):
    if a <= pi <= b:
        return Fr(1)
    if pi > b:
        return (b - a) / (pi - a)
    return (b - a) / (b - pi)


def minimal_balanced(n):
    """All minimal balanced collections of proper groups: linearly independent indicators, unique positive weights."""
    groups = proper_groups(n)
    out = []
    for k in range(1, n + 1):
        for T in combinations(groups, k):
            rows = [ind(S, n) for S in T]
            if rank(rows) != k:
                continue
            At = [[rows[s][i] for s in range(k)] for i in range(n)]
            for R in combinations(range(n), k):
                sub = [At[i] for i in R]
                if rank(sub) == k:
                    lam = solve(sub, [1] * k)
                    break
            if all(sum(lam[s] * At[i][s] for s in range(k)) == 1 for i in range(n)) and all(l > 0 for l in lam):
                out.append(dict(zip(T, lam)))
    return out


def F_duality(v, p, n, V):
    best = Fr(1)
    arg = None
    for lam in minimal_balanced(n):
        E = V - sum(l * v.get(S, 0) for S, l in lam.items())
        D = sum(l * max(sum(p[i] for i in S) - v.get(S, 0), 0) for S, l in lam.items())
        if D > 0 and E / D < best:
            best, arg = E / D, lam
    return best, arg


def U_from_v(v, p, n, V):
    best = Fr(1)
    for Q in proper_groups(n):
        pQ = sum(p[i] for i in Q)
        MQ = V - v.get(frozenset(range(n)) - Q, 0)
        if pQ > MQ:
            best = min(best, (MQ - v.get(Q, 0)) / (pQ - v.get(Q, 0)))
    return best


def U_tilde(verts, p, n):
    vals = {}
    for Q in proper_groups(n):
        xs = [sum(x[i] for i in Q) for x in verts]
        vals[Q] = F1(min(xs), max(xs), sum(p[i] for i in Q))
    return min([Fr(1)] + list(vals.values())), vals


def g(*s):
    return frozenset(int(c) - 1 for c in s)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


def main():
    mb3 = minimal_balanced(3)
    shapes = sorted(sorted(tuple(sorted(i + 1 for i in S)) for S in lam) for lam in mb3)
    print("n=3 minimal balanced collections:", shapes)
    check("n=3: exactly 5 minimal balanced collections (3 partitions {i,jk}, singletons, three pairs)", len(mb3) == 5)

    n, V = 3, Fr(1)
    v3 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(2, 3): Fr(3, 5)}
    p3 = [Fr(3, 5), Fr(1, 5), Fr(1, 5)]
    verts3 = core_vertices(v3, n, V)
    print("n=3 core vertices:", verts3)
    check("n=3: core = triangle with vertices the permutations of (2/5,2/5,1/5)",
          set(verts3) == {(Fr(2, 5), Fr(2, 5), Fr(1, 5)), (Fr(2, 5), Fr(1, 5), Fr(2, 5)), (Fr(1, 5), Fr(2, 5), Fr(2, 5))})
    check("n=3: p outside the core", not in_core(p3, v3, n, V))
    F3, arg3 = F_duality(v3, p3, n, V)
    check("n=3: F = 1/2 by the duality formula", F3 == Fr(1, 2))
    r3 = [Fr(1, 5), Fr(2, 5), Fr(2, 5)]
    mix3 = [(1 - F3) * r3[i] + F3 * p3[i] for i in range(n)]
    check("n=3: anchor (1/5,2/5,2/5) and mix (2/5,3/10,3/10) are stable",
          in_core(r3, v3, n, V) and in_core(mix3, v3, n, V) and mix3 == [Fr(2, 5), Fr(3, 10), Fr(3, 10)])
    check("n=3: projection onto x1 gives F1 = 1/2", F1(Fr(1, 5), Fr(2, 5), p3[0]) == Fr(1, 2))
    Ut3, _ = U_tilde(verts3, p3, n)
    check("n=3: tight single-group bound U~ = 1/2 = F", Ut3 == Fr(1, 2))
    check("n=3: single-group bound from v, U = 2/3 (v({1}) = 0 is not tight)", U_from_v(v3, p3, n, V) == Fr(2, 3))
    v3b = dict(v3)
    v3b[g(1)] = Fr(1, 5)
    check("n=3: raising v({1}) to 1/5 leaves the core unchanged", core_vertices(v3b, n, V) == verts3)
    check("n=3: ... but changes U to 1/2 (A0 is not vacuous on cores)", U_from_v(v3b, p3, n, V) == Fr(1, 2))

    n, V = 4, Fr(1)
    v4 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(1, 4): Fr(3, 5), g(2, 3, 4): Fr(1, 2)}
    p4 = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
    check("n=4: p >= 0 and p(N) = V", all(x >= 0 for x in p4) and sum(p4) == V)
    verts4 = core_vertices(v4, n, V)
    print("n=4 core vertices:", verts4)
    check("n=4: core nonempty, contains (1/2,1/5,1/5,1/10)", in_core([Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)], v4, n, V))
    check("n=4: p outside the core", not in_core(p4, v4, n, V))
    Ut4, vals4 = U_tilde(verts4, p4, n)
    for Q in proper_groups(n):
        xs = [sum(x[i] for i in Q) for x in verts4]
        print(f"  Q={sorted(i + 1 for i in Q)}: tight interval [{min(xs)}, {max(xs)}], p(Q)={sum(p4[i] for i in Q)}, F1={vals4[Q]}")
    check("n=4: U~ = 2/3", Ut4 == Fr(2, 3))
    lam = {g(1, 2): Fr(1, 3), g(1, 3): Fr(1, 3), g(1, 4): Fr(1, 3), g(2, 3, 4): Fr(2, 3)}
    check("n=4: certificate collection is balanced",
          all(sum(l for S, l in lam.items() if i in S) == 1 for i in range(n)))
    E = V - sum(l * v4.get(S, 0) for S, l in lam.items())
    D = sum(l * max(sum(p4[i] for i in S) - v4.get(S, 0), 0) for S, l in lam.items())
    check("n=4: E = 1/15, D = 17/150, E/D = 10/17", (E, D, E / D) == (Fr(1, 15), Fr(17, 150), Fr(10, 17)))
    r4 = [Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)]
    a4 = Fr(10, 17)
    mix4 = [(1 - a4) * r4[i] + a4 * p4[i] for i in range(n)]
    check("n=4: anchor (3/7,6/35,6/35,8/35) stable, mix at 10/17 equals (1/2,1/5,1/5,1/10) and is stable",
          in_core(r4, v4, n, V) and in_core(mix4, v4, n, V) and mix4 == [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)])
    F4, arg4 = F_duality(v4, p4, n, V)
    print("n=4: F by duality over", len(minimal_balanced(4)), "minimal balanced collections =", F4)
    check("n=4: F = 10/17 exactly (duality formula and explicit anchor agree)", F4 == Fr(10, 17))
    check("n=4: U~ > F", Ut4 > F4)

    s = (1 - Fr(2, 3)) / Fr(4, 3)
    check("centroid ray exit parameter s = 1/4 (independent of h)", s == Fr(1, 4))
    psi = lambda y: 2 * y / (1 + y)
    check("recalibrated centroid index psi(1/4) = 2/5 < 1/2 = F(segment)", psi(Fr(1, 4)) == Fr(2, 5))
    check("on a segment the centroid gauge is F/(2-F): F=1/2 -> 1/3, psi(1/3) = 1/2",
          Fr(1, 2) / (2 - Fr(1, 2)) == Fr(1, 3) and psi(Fr(1, 3)) == Fr(1, 2))
    print("all checks passed")


if __name__ == "__main__":
    main()
