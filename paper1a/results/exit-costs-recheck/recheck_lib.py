"""Shared functions of the independent check of the exit-cost note (exit costs).

Written by the independent check session. It imports nothing from the note's scripts (r20rerun_*.py) and nothing from lib/.

A game on N = {0, ..., n-1} is a numpy array u of length 2**n indexed by the bitmask of the group, with u[0] = 0.
The budget F(u, p) of Definition 1 (def:budget) is computed in two independent ways:

  budget_primal  the linear program in (r', alpha) with r' = (1 - alpha) r: maximise alpha subject to
                 r'(S) >= (1 - alpha) u(S), r'(S) + alpha p(S) >= u(S) for every proper nonempty S,
                 r'(N) = (1 - alpha) u(N), 0 <= alpha <= 1.  It returns alpha and the anchor.
  budget_dual    the duality formula min{1, min E(lambda)/D(lambda)} over balanced collections, as a linear
                 program after the Charnes-Cooper change of variables (mu = lambda / D(lambda)).

Truth source: a solver (HiGHS through scipy.optimize.linprog) over ALL proper groups, no sampling of groups.
Master seed of every random draw: MASTER = 2026111620. Seeds are default_rng([MASTER, tag, ...]) and are written
into every output record.
"""
import itertools
import math
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

MASTER = 2026111620
TOL = 1e-9


def masks(n):
    return np.arange(1 << n)


def membership(n):
    m = masks(n)
    return ((m[:, None] >> np.arange(n)[None, :]) & 1).astype(float)


def sizes(n):
    return membership(n).sum(axis=1).astype(int)


def additive(n, x):
    return membership(n) @ np.asarray(x, dtype=float)


def budget_primal(u, p, n):
    """Largest alpha with an anchor r in C(u) and (1 - alpha) r + alpha p in C(u). Returns (alpha, r) or (None, None)
    if the core is empty."""
    A = membership(n)
    full = (1 << n) - 1
    prop = np.arange(1, full)
    pS = A @ p
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A1 = np.hstack([-A[prop], -u[prop][:, None]])
    b1 = -u[prop]
    A2 = np.hstack([-A[prop], -pS[prop][:, None]])
    b2 = -u[prop]
    Aeq = np.hstack([np.ones((1, n)), np.array([[u[full]]])])
    beq = np.array([u[full]])
    bounds = [(None, None)] * n + [(0.0, 1.0)]
    res = linprog(c, A_ub=np.vstack([A1, A2]), b_ub=np.concatenate([b1, b2]), A_eq=Aeq, b_eq=beq, bounds=bounds,
                  method="highs")
    if res.status != 0:
        return None, None
    alpha = float(res.x[-1])
    r = res.x[:n] / (1 - alpha) if alpha < 1 - 1e-12 else np.array(p, dtype=float)
    return alpha, r


def budget_dual(u, p, n, dtol=1e-11):
    """min{1, min over balanced collections with D > 0 of E/D}. Returns (value, support) with the support of an
    optimal collection as a list of (mask, weight)."""
    A = membership(n)
    full = (1 << n) - 1
    prop = np.arange(1, full)
    pS = A @ p
    scale = max(1.0, abs(u[full]))
    d = np.maximum(pS[prop] - u[prop], 0.0)
    d[d < dtol * scale] = 0.0
    if not np.any(d > 0):
        return 1.0, []
    m = len(prop)
    c = np.concatenate([-u[prop], [u[full]]])
    Aeq = np.zeros((n + 1, m + 1))
    Aeq[:n, :m] = A[prop].T
    Aeq[:n, m] = -1.0
    Aeq[n, :m] = d
    beq = np.zeros(n + 1)
    beq[n] = 1.0
    res = linprog(c, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * (m + 1), method="highs")
    if res.status != 0:
        return None, None
    val = float(res.fun)
    s = res.x[m]
    supp = [(int(prop[j]), float(res.x[j] / s)) for j in range(m) if res.x[j] > 1e-12] if s > 1e-14 else []
    return min(1.0, val), supp


def in_core(u, x, n, tol=1e-8):
    A = membership(n)
    full = (1 << n) - 1
    sl = A @ x - u
    scale = max(1.0, abs(u[full]))
    return abs(sl[full]) <= tol * scale and np.all(sl[1:full] >= -tol * scale)


def single_group_bound(u, p, n):
    """U of Equation 3 (eq:U) evaluated in u: min{1, min over Q with p(Q) > M(Q) of (M(Q) - u(Q)) / (p(Q) - u(Q))}."""
    A = membership(n)
    full = (1 << n) - 1
    pS = A @ p
    best = 1.0
    scale = max(1.0, abs(u[full]))
    for Q in range(1, full):
        M = u[full] - u[full ^ Q]
        if pS[Q] > M + 1e-12 * scale:
            best = min(best, (M - u[Q]) / (pS[Q] - u[Q]))
    return best


def cost_game(u, cost, n):
    """u^c: u(S) - c_S on proper nonempty groups, u(N) unchanged. cost is an array over masks."""
    full = (1 << n) - 1
    w = u.astype(float).copy()
    w[1:full] = u[1:full] - cost[1:full]
    return w


def cost_G(n, k):
    c = np.full(1 << n, float(k)); c[0] = 0.0; c[-1] = 0.0
    return c


def cost_M(n, k):
    c = k * sizes(n).astype(float); c[0] = 0.0; c[-1] = 0.0
    return c


def cost_P(n, k):
    c = np.zeros(1 << n)
    full = (1 << n) - 1
    for i in range(n):
        c[full ^ (1 << i)] = float(k)
    return c


def two_sided_game(z):
    """z: array (n, T) of positions. v(S) = sum_t min{Z+_t(S), Z-_t(S)} with price gap one. Returns (v, xstar)."""
    n, T = z.shape
    A = membership(n)
    zp = np.maximum(z, 0.0)
    zm = np.maximum(-z, 0.0)
    v = np.minimum(A @ zp, A @ zm).sum(axis=1)
    Zp = zp.sum(axis=0)
    Zm = zm.sum(axis=0)
    short = Zp < Zm
    long_ = Zp > Zm
    bal = ~(short | long_)
    xs = (zp * short[None, :]).sum(axis=1) + (zm * long_[None, :]).sum(axis=1) + (zp * bal[None, :]).sum(axis=1)
    return v, xs


def h(s, tau):
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1 + tau) - np.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def limit_game(n, tau, gamma=None):
    """Game with value h(|S|) - gamma(|S|) on proper groups and h(n) on N. gamma: array of length n + 1."""
    sz = sizes(n)
    hv = h(np.arange(n + 1), tau)
    f = hv.copy()
    if gamma is not None:
        g = np.asarray(gamma, dtype=float).copy()
        g[0] = 0.0
        g[n] = 0.0
        f = hv - g
    return f[sz]


def limit_quantities(n, tau, w):
    w = np.asarray(w, dtype=float)
    hv = h(np.arange(n + 1), tau)
    xbar = hv[n] / n
    pbar = hv[n] * w / w.sum()
    d = pbar - xbar
    order = np.argsort(-w, kind="stable")
    ds = d[order]
    phi = np.arange(n + 1) * xbar - hv
    Ebar = np.array([hv[n] - hv[t] - hv[n - t] for t in range(n + 1)])
    P = np.concatenate([[0.0], np.cumsum(pbar[order])])
    Dbar = P - hv
    Pbot = hv[n] - P[::-1]
    c0 = tau / (2 * math.sqrt(2 * math.pi))
    return dict(h=hv, xbar=xbar, pbar=pbar, d=d, order=order, phi=phi, Ebar=Ebar, P=P, Dbar=Dbar, Pbot=Pbot, c0=c0,
                Pibar=(n - 1) * hv[n] - n * hv[n - 1], Lbar=np.abs(d).sum(),
                tstar=int((w > w.mean()).sum()), beta=math.sqrt(1 + tau) - 1)


def theorem5_formula(n, tau, w, gamma):
    """min{1, min_t R(t)} over admissible t, written from the statement of Theorem 5(a) of the note."""
    q = limit_quantities(n, tau, w)
    g = np.asarray(gamma, dtype=float).copy()
    g[0] = 0.0
    g[n] = 0.0
    best, arg = 1.0, None
    for t in range(1, n):
        if q["Dbar"][t] - q["Ebar"][t] > g[n - t] + 1e-15:
            R = (q["Ebar"][t] + g[t] + g[n - t]) / (q["Dbar"][t] + g[t])
            if R < best:
                best, arg = R, t
    return best, arg


def gamma_G(n, kappa):
    g = np.full(n + 1, float(kappa)); g[0] = 0.0; g[n] = 0.0
    return g


def gamma_M(n, kappa):
    g = kappa * np.arange(n + 1, dtype=float); g[n] = 0.0
    return g
