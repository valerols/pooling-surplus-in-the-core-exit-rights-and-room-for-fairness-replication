"""
game_small.py -- exact tools for small energy-community games (n <= 10).

Everything here enumerates all 2^n groups, so it is only for checking theorems
and for validating the large-scale code in calibration_engine.py.

Conventions: retail price b, feed-in price s, gap g = b - s per kWh. Unless
stated otherwise g = 1, so a group's value is the energy it can share (kWh).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import linprog, minimize

TOL = 1e-9


class Setup:
    """Bitmask bookkeeping for n players: member[S, i] = 1 if i in S."""

    def __init__(self, n: int):
        self.n = n
        self.full = (1 << n) - 1
        self.member = np.array([[(m >> i) & 1 for i in range(n)] for m in range(1 << n)], dtype=float)
        self.proper = list(range(1, self.full))

    def sums(self, x):
        return self.member @ np.asarray(x, dtype=float)


def values_no_battery(st: Setup, Z: np.ndarray, g=None) -> np.ndarray:
    """v(S) = sum_t g_t min(sigma_t(S), delta_t(S)) for net positions Z (n x T)."""
    Z = np.asarray(Z, dtype=float)
    pos = np.maximum(Z, 0.0)
    neg = np.maximum(-Z, 0.0)
    sig = st.member @ pos
    dlt = st.member @ neg
    m = np.minimum(sig, dlt)
    if g is None:
        return m.sum(axis=1)
    return m @ np.asarray(g, dtype=float)


def cost_with_battery(z, K, eta=1.0):
    """Minimum grid purchases of one group with net positions z (T,), battery
    capacity K (kWh) and charging efficiency eta; feed-in 0, retail 1, so the
    saving of the group is (stand-alone purchases) - (this cost)."""
    z = np.asarray(z, dtype=float)
    T = len(z)
    if K <= 0:
        return float(np.maximum(-z, 0).sum())
    nv = 5 * T
    c = np.zeros(nv)
    c[0:T] = 1.0
    A_eq, b_eq = [], []
    for t in range(T):
        row = np.zeros(nv)
        row[t] = 1.0
        row[T + t] = -1.0
        row[2 * T + t] = -1.0
        row[3 * T + t] = 1.0
        A_eq.append(row)
        b_eq.append(-z[t])
        row = np.zeros(nv)
        row[4 * T + t] = 1.0
        if t > 0:
            row[4 * T + t - 1] = -1.0
        row[2 * T + t] = -eta
        row[3 * T + t] = 1.0
        A_eq.append(row)
        b_eq.append(0.0)
    bounds = [(0, None)] * (4 * T) + [(0, K)] * T
    res = linprog(c, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return float(res.fun)


def values_battery(st: Setup, Z, Kvec, eta=1.0, alone_with_battery=False):
    """Group values with batteries: v(S) = sum of stand-alone costs of its members - cost of S with its pooled capacity.
    With alone_with_battery=False (the default, versions up to 0.4) each member's stand-alone cost is taken without its
    battery, so an owner alone keeps what its battery saves it. With alone_with_battery=True (version 0.5) each member
    goes alone with its own battery, as in the definition of a group's value with storage (a companion paper, Definition
    def:storage), so v({i}) = 0 for every member. The two games differ by c_0({i}) - c_K({i}) on every group that
    contains owner i."""
    Z = np.asarray(Z, dtype=float)
    n, _ = Z.shape
    if alone_with_battery:
        alone = np.array([cost_with_battery(Z[i], Kvec[i], eta) for i in range(n)])
    else:
        alone = np.array([float(np.maximum(-Z[i], 0).sum()) for i in range(n)])
    v = np.zeros(1 << n)
    for S in range(1, 1 << n):
        idx = [i for i in range(n) if (S >> i) & 1]
        v[S] = alone[idx].sum() - cost_with_battery(Z[idx].sum(axis=0), sum(Kvec[i] for i in idx), eta)
    return v


def in_core(st: Setup, v, x, tol=1e-7) -> bool:
    s = st.sums(x)
    if abs(s[st.full] - v[st.full]) > 1e-6:
        return False
    return bool(np.all(s[1:] >= v[1:] - tol))


def max_shortfall(st: Setup, v, x):
    s = st.sums(x)
    short = v - s
    short[0] = -np.inf
    short[st.full] = -np.inf
    S = int(np.argmax(short))
    return float(short[S]), S


def needs_budget(st: Setup, v, p):
    """F = 1 - min beta s.t. y(S) >= beta v(S), y(S) + (1-beta) p(S) >= v(S), y(N) = beta V."""
    n = st.n
    A_ub, b_ub = [], []
    for S in st.proper:
        mem = st.member[S]
        A_ub.append(np.r_[-mem, v[S]])
        b_ub.append(0.0)
        pS = float(mem @ p)
        A_ub.append(np.r_[-mem, pS])
        b_ub.append(pS - v[S])
    A_eq = [np.r_[np.ones(n), -v[st.full]]]
    res = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=[0.0],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    if res.status != 0:
        return None
    return 1.0 - float(res.x[-1])


def core_coordinate_range(st: Setup, v):
    """(min_i, max_i) of x_i over the core, by LP."""
    n = st.n
    A_ub = np.array([-st.member[S] for S in st.proper])
    b_ub = np.array([-v[S] for S in st.proper])
    lo, hi = np.zeros(n), np.zeros(n)
    for i in range(n):
        c = np.zeros(n)
        c[i] = 1.0
        r1 = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=[np.ones(n)], b_eq=[v[st.full]],
                     bounds=[(None, None)] * n, method="highs")
        r2 = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=[np.ones(n)], b_eq=[v[st.full]],
                     bounds=[(None, None)] * n, method="highs")
        if r1.status != 0:
            return None
        lo[i], hi[i] = r1.fun, -r2.fun
    return lo, hi


def is_convex(st: Setup, v, tol=1e-9) -> bool:
    n = st.n
    for S in range(1 << n):
        for i in range(n):
            if (S >> i) & 1:
                continue
            for j in range(i + 1, n):
                if (S >> j) & 1:
                    continue
                a = v[S | (1 << i) | (1 << j)] - v[S | (1 << j)]
                b = v[S | (1 << i)] - v[S]
                if a < b - tol:
                    return False
    return True


U_FUNCS = {
    "nash": (lambda s: np.log(s), lambda s: 1.0 / s),
    "quad": (lambda s: -s ** 2, lambda s: -2.0 * s),
    "alpha2": (lambda s: -1.0 / s, lambda s: 1.0 / s ** 2),
    "sqrt": (lambda s: np.sqrt(s), lambda s: 0.5 / np.sqrt(s)),
}


def separable_rule(st: Setup, v, w, kind="nash", x0=None):
    """Maximize sum_i w_i u(x_i/w_i) over the core (coordinates in N0 fixed at 0).
    Uses SLSQP with exact gradients; adequate for n <= 6 at tolerance ~1e-9."""
    n = st.n
    w = np.asarray(w, dtype=float)
    rng = core_coordinate_range(st, v)
    if rng is None:
        return None
    lo, hi = rng
    N0 = [i for i in range(n) if hi[i] <= 1e-9]
    free = [i for i in range(n) if i not in N0]
    u, du = U_FUNCS[kind]
    eps = 1e-12

    def full(xf):
        x = np.zeros(n)
        x[free] = xf
        return x

    def obj(xf):
        s = np.maximum(xf / w[free], eps)
        return -float(np.sum(w[free] * u(s)))

    def grad(xf):
        s = np.maximum(xf / w[free], eps)
        return -du(s)

    cons = [{"type": "eq", "fun": lambda xf: np.array([np.sum(xf) - v[st.full]]),
             "jac": lambda xf: np.ones((1, len(free)))}]
    A = np.array([st.member[S][free] for S in st.proper])
    b = np.array([v[S] for S in st.proper])
    cons.append({"type": "ineq", "fun": lambda xf: A @ xf - b, "jac": lambda xf: A})
    if x0 is None:
        pts = []
        for i in free:
            c = np.zeros(n)
            c[i] = -1.0
            r = linprog(c, A_ub=-st.member[st.proper], b_ub=-v[st.proper], A_eq=[np.ones(n)],
                        b_eq=[v[st.full]], bounds=[(None, None)] * n, method="highs")
            pts.append(r.x)
        x0 = np.mean(pts, axis=0)[free] if pts else np.zeros(len(free))
    bounds = [(1e-12, None)] * len(free)
    res = minimize(obj, x0, jac=grad, constraints=cons, bounds=bounds, method="SLSQP",
                   options={"ftol": 1e-15, "maxiter": 2000})
    return full(res.x), N0


def nash_kkt_certificate(st: Setup, v, w, x, tol_bind=1e-7):
    """Find mu and lambda_S >= 0 (only on binding groups) with w_i/x_i = mu - sum_{S ni i} lambda_S
    for every i with x_i > 0. Returns the max residual of the best fit (should be ~0)."""
    n = st.n
    pos = [i for i in range(n) if x[i] > 1e-9]
    s = st.sums(x)
    binding = [S for S in st.proper if abs(s[S] - v[S]) <= tol_bind]
    nb = len(binding)
    nvar = 1 + nb + 2 * len(pos)
    c = np.r_[0.0, np.zeros(nb), np.ones(2 * len(pos))]
    A_eq, b_eq = [], []
    for k, i in enumerate(pos):
        row = np.zeros(nvar)
        row[0] = 1.0
        for j, S in enumerate(binding):
            if (S >> i) & 1:
                row[1 + j] = -1.0
        row[1 + nb + 2 * k] = 1.0
        row[1 + nb + 2 * k + 1] = -1.0
        A_eq.append(row)
        b_eq.append(w[i] / x[i])
    bounds = [(None, None)] + [(0, None)] * nb + [(0, None)] * (2 * len(pos))
    r = linprog(c, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    return float(r.fun) if r.status == 0 else np.inf


def minimal_balanced_collections(n: int):
    """All minimal balanced collections of proper subsets of {0..n-1} (n <= 4 fast)."""
    full = (1 << n) - 1
    proper = list(range(1, full))
    out = []
    M = np.array([[(S >> i) & 1 for S in proper] for i in range(n)], dtype=float)
    for k in range(2, n + 1):
        for combo in itertools.combinations(range(len(proper)), k):
            A = M[:, combo]
            if np.linalg.matrix_rank(A) < k:
                continue
            lam, *_ = np.linalg.lstsq(A, np.ones(n), rcond=None)
            if np.allclose(A @ lam, 1.0, atol=1e-9) and np.all(lam > 1e-9):
                out.append({proper[c]: float(l) for c, l in zip(combo, lam)})
    return out


def duality_budget(st: Setup, v, p, mbc):
    V = v[st.full]
    pS = st.sums(p)
    best = 1.0
    arg = None
    for lam in mbc:
        E = V - sum(l * v[S] for S, l in lam.items())
        D = sum(l * max(pS[S] - v[S], 0.0) for S, l in lam.items())
        if D > 1e-12 and E / D < best:
            best = E / D
            arg = lam
    return max(best, 0.0), arg


def separable_rule_cvx(st: Setup, v, w, kind="nash"):
    """Same rule as separable_rule, solved with cvxpy/Clarabel (interior point, ~1e-10)."""
    import cvxpy as cp
    n = st.n
    w = np.asarray(w, dtype=float)
    rng = core_coordinate_range(st, v)
    if rng is None:
        return None
    lo, hi = rng
    N0 = [i for i in range(n) if hi[i] <= 1e-9]
    free = [i for i in range(n) if i not in N0]
    x = cp.Variable(len(free))
    A = np.array([st.member[S][free] for S in st.proper])
    b = np.array([v[S] for S in st.proper])
    cons = [A @ x >= b, cp.sum(x) == v[st.full]]
    wf = w[free]
    if kind == "nash":
        obj = cp.Maximize(cp.sum(cp.multiply(wf, cp.log(x))))
    elif kind == "quad":
        obj = cp.Minimize(cp.sum(cp.multiply(1.0 / wf, cp.square(x))))
    elif kind == "alpha2":
        obj = cp.Minimize(cp.sum(cp.multiply(wf ** 2, cp.inv_pos(x))))
    elif kind == "sqrt":
        obj = cp.Maximize(cp.sum(cp.multiply(np.sqrt(wf), cp.sqrt(x))))
    else:
        raise ValueError(kind)
    prob = cp.Problem(obj, cons)
    prob.solve(solver="CLARABEL", tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    out = np.zeros(n)
    out[free] = x.value
    return out, N0
