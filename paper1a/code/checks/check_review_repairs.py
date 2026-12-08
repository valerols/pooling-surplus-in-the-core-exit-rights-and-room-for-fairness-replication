"""Checks behind the Phase 1 repairs (proof review clusters C1, C4 and C5).

  1. Theorem 1(c) (thm:duality(c)): the general three-member formula against Program 3 (prog:budget), on 4,000 random
     three-member games (half with v({i}) > 0), and the printed formula's failures. Seed [20261018, 3].
  2. C4-01: the Nash core rule in a one-hour solar hub moves only alpha(nu) = 603/20503 toward need, while
     F = 201/400 (exact arithmetic).
  3. C4-02: a solar hub with a member-owned battery that is not convex.
  4. C5-F1: the budget as a function of a battery's capacity is not monotone.
  5. The subset-sum reduction in t8-conclusion.tex, by brute force on 600 instances. Seed [20261018, 77].

Every LP here is an independent implementation (scipy/HiGHS), not paper1a/code/nbcore.py.
Run: python check_review_repairs.py     (about a minute)
"""

print("== 1. three-member formula ==")
import itertools, numpy as np
from scipy.optimize import linprog
rng3 = np.random.default_rng([20261018, 3])
groups = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
def F_lp(v, V, p):
    A, b = [], []
    for S in groups:
        m = np.zeros(4); m[0] = v[S]; m[[1 + i for i in S]] = -1; A.append(m); b.append(0.0)
        m = np.zeros(4); m[0] = sum(p[i] for i in S); m[[1 + i for i in S]] = -1; A.append(m); b.append(sum(p[i] for i in S) - v[S])
    res = linprog([1, 0, 0, 0], A_ub=A, b_ub=b, A_eq=[[-V, 1, 1, 1]], b_eq=[0], bounds=[(0, 1)] + [(None, None)] * 3,
                  method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    return None if res.status != 0 else 1 - res.x[0]
def F_formula(v, V, p):
    pos = lambda x: max(x, 0.0)
    vi = [v[(i,)] for i in range(3)]
    M = {S: V - v[tuple(j for j in range(3) if j not in S)] for S in groups}
    terms = [1.0]
    for S in groups:
        pS = sum(p[i] for i in S)
        if pS > M[S] + 1e-12:
            terms.append((M[S] - v[S]) / (pS - v[S]))
    D1 = sum(pos(p[i] - vi[i]) for i in range(3))
    if D1 > 1e-12: terms.append((V - sum(vi)) / D1)
    pairs = [(0, 1), (0, 2), (1, 2)]
    D3 = sum(pos(sum(p[i] for i in S) - v[S]) for S in pairs)
    if D3 > 1e-12: terms.append((2 * V - sum(v[S] for S in pairs)) / D3)
    return min(terms)
def F_old(v, V, p):
    pos = lambda x: max(x, 0.0)
    M = [V - v[tuple(j for j in range(3) if j != i)] for i in range(3)]
    terms = [1.0] + [M[i] / p[i] for i in range(3) if p[i] > M[i]]
    pairs = [(0, 1), (0, 2), (1, 2)]
    D3 = sum(pos(sum(p[i] for i in S) - v[S]) for S in pairs)
    if D3 > 1e-12: terms.append((2 * V - sum(v[S] for S in pairs)) / D3)
    return min(terms)
worst, n_ok, n_old_bad, kinds = 0.0, 0, 0, {"zero-normalized": 0, "general": 0}
for trial in range(4000):
    general = trial % 2 == 0
    x = rng3.uniform(0, 3, 3); V = x.sum()
    v = {S: rng3.uniform(0, 1) * sum(x[i] for i in S) for S in groups}
    if not general:
        for i in range(3): v[(i,)] = 0.0
    if rng3.random() < 0.3:
        S = groups[rng3.integers(6)]; v[S] = sum(x[i] for i in S)
    p = rng3.dirichlet(np.ones(3)) * V
    if general and rng3.random() < 0.3:
        p = p + rng3.normal(0, 1, 3); p -= (p.sum() - V) / 3
    f_lp = F_lp(v, V, p)
    if f_lp is None: continue
    f = F_formula(v, V, p)
    worst = max(worst, abs(f - f_lp)); n_ok += 1
    kinds["general" if general else "zero-normalized"] += 1
    if abs(F_old(v, V, p) - f_lp) > 1e-7: n_old_bad += 1
print(f"{n_ok} games ({kinds}); largest |formula - LP| = {worst:.2e}; printed formula wrong in {n_old_bad}")

print("== 2 to 4. review counterexamples ==")
from fractions import Fraction as Fr
import itertools, numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, hstack, identity, vstack

def cost_battery(z, K, b, s, eta):
    """Program 1 (prog:cost) for one group: z (T,) net position, K battery capacity."""
    T = len(z)
    if K <= 0:
        return float(sum(b[t] * max(-z[t], 0) - s[t] * max(z[t], 0) for t in range(T)))
    I = identity(T, format="csr"); prev = diags([np.ones(T - 1)], [-1], shape=(T, T), format="csr"); O = csr_matrix((T, T))
    A = vstack([hstack([I, -I, -I, I, O]), hstack([O, O, eta * I, -I, prev - I])]).tocsr()
    c = np.r_[np.array(b, float), -np.array(s, float), np.zeros(3 * T)]
    r = linprog(c, A_eq=A, b_eq=np.r_[-np.array(z, float), np.zeros(T)], bounds=[(0, None)] * (4 * T) + [(0, K)] * T, method="highs")
    assert r.status == 0, r.message
    return float(r.fun)

def game(Z, Kvec, b, s, eta):
    n = len(Z); alone = [cost_battery(Z[i], Kvec[i], b, s, eta) for i in range(n)]
    v = {}
    for k in range(1, n + 1):
        for S in itertools.combinations(range(n), k):
            v[S] = sum(alone[i] for i in S) - cost_battery(np.sum([Z[i] for i in S], 0), sum(Kvec[i] for i in S), b, s, eta)
    return v

def F_lp_n(v, n, p):
    """Program 3 (prog:budget): min beta s.t. y(S) >= beta v(S), y(S) + (1-beta) p(S) >= v(S), y(N) = beta V."""
    N = tuple(range(n)); V = v[N]; A, rhs = [], []
    for S, val in v.items():
        if S == N: continue
        m = np.zeros(n + 1); m[0] = val; m[[1 + i for i in S]] = -1; A.append(m); rhs.append(0.0)
        m = np.zeros(n + 1); pS = sum(p[i] for i in S); m[0] = pS; m[[1 + i for i in S]] = -1; A.append(m); rhs.append(pS - val)
    r = linprog(np.r_[1.0, np.zeros(n)], A_ub=A, b_ub=rhs, A_eq=[np.r_[-V, np.ones(n)]], b_eq=[0.0],
                bounds=[(0, 1)] + [(None, None)] * n, method="highs",
                options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    assert r.status == 0, r.message
    return 1 - r.x[0]

v = {(0,): Fr(0), (1,): Fr(0), (2,): Fr(0), (0, 1): Fr(1), (0, 2): Fr(3), (1, 2): Fr(0), (0, 1, 2): Fr(4)}
w = [1, 100, 100]; V = v[(0, 1, 2)]; p = [V * Fr(wi, sum(w)) for wi in w]
nu = [Fr(3, 101), Fr(1), Fr(300, 101)]
alpha_nu = min((sum(nu[i] for i in S) - v[S]) / (sum(p[i] for i in S) - v[S])
               for S in v if S != (0, 1, 2) and sum(p[i] for i in S) > v[S])
print("C4-01  alpha(nu) =", alpha_nu, "=", float(alpha_nu), "  F (LP) =", round(F_lp_n({k: float(x) for k, x in v.items()}, 3, [float(x) for x in p]), 6), " 201/400 =", 201 / 400)
print("       nu stable:", all(sum(nu[i] for i in S) >= v[S] for S in v), " sum:", sum(nu), " w_h/nu_h =", w[0] / nu[0], " w_2/nu_2 =", w[2] / nu[2], "(equal: KKT holds with member 1 capped)")

vb = game([np.array([2., 0]), np.array([-1., -1]), np.array([-1., -1])], [0, 1, 0], [1, 1], [0, 0], 1.0)
print("C4-02  v:", {k: round(x, 6) for k, x in vb.items()})
print("       j adds", vb[(0, 1)] - vb[(0,)], "to {h} but", vb[(0, 1, 2)] - vb[(0, 2)], "to {h,k}: convex?", vb[(0, 1)] - vb[(0,)] <= vb[(0, 1, 2)] - vb[(0, 2)])
print("       M_k = V - v(hj) =", vb[(0, 1, 2)] - vb[(0, 1)])

Z = [np.array([2., -3, 2]), np.array([-3., -3, 0]), np.array([2., 0, 3])]
for K in [0, 0.25, 0.5, 1, 1.5, 2, 3, 5]:
    vk = game(Z, [K, 0, 0], [2, 2, 2], [0, 0, 0], 0.9)
    Vk = vk[(0, 1, 2)]; pk = [Vk * wi / 7 for wi in (2, 2, 3)]
    print(f"C5-F1  K = {K:4}:  V = {Vk:8.4f}   F = {F_lp_n(vk, 3, pk):.6f}")

print("== 5. subset-sum reduction ==")
import itertools, numpy as np
rng5 = np.random.default_rng([20261018, 77])
bad, yes = 0, 0
for trial in range(600):
    m = int(rng5.integers(2, 7)); a = [int(x) for x in rng5.integers(1, 9, m)]; A = sum(a)
    t = int(rng5.integers(1, A))
    pos = a + [-t, -(A - t)]
    x = [ai / 2 for ai in a] + [t / 2 - 0.25, (A - t) / 2 + 0.25]
    n = m + 2
    def vv(S):
        sup = sum(pos[i] for i in S if pos[i] > 0); dem = -sum(pos[i] for i in S if pos[i] < 0)
        return min(sup, dem)
    assert abs(sum(x) - vv(range(n))) < 1e-12 and min(x) >= 0
    blockers = [S for k in range(1, n) for S in itertools.combinations(range(n), k) if vv(S) > sum(x[i] for i in S) + 1e-12]
    subset_t = any(sum(c) == t for k in range(1, m + 1) for c in itertools.combinations(a, k))
    only_b = all(m in S and m + 1 not in S and sum(a[i] for i in S if i < m) == t for S in blockers)
    yes += subset_t
    if (len(blockers) > 0) != subset_t or not only_b: bad += 1
print(f"600 instances ({yes} with a subset summing to t): mismatches {bad}")
