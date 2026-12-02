"""fullcheck_common.py: shared code of the fuller independent check of general-market (Appendix C.5 (app:general) of Paper 1A).

Written for the independent check, independent of the author's script
paper1a/code/checks/check_general.py. The checks look for errors; the mathematics decides.

Master seed of the independent check: MASTER = 20261201. Every draw uses numpy.random.default_rng([MASTER, part, ...]) and every
output record carries its seed list.

A production market is given in valuation coordinates (Lemma gen-form(b)): y[i, k] >= 0, v(S) = min_k y_k(S).
A game of T markets is an array y[t, i, k]; v(S) = sum_t min_k y_tk(S).
"""
import itertools

import numpy as np
from scipy.optimize import linprog

MASTER = 20261201


def coalitions(n):
    """All proper nonempty coalitions as a 0/1 matrix (rows), in a fixed order."""
    rows = [[(m >> i) & 1 for i in range(n)] for m in range(1, 2 ** n - 1)]
    return np.array(rows, dtype=float)


def market_values(y, A):
    """y: (T, n, K) valuations; A: (M, n) incidence of coalitions. Returns yS (M, T, K) = y_k(S) per market."""
    return np.einsum("mi,tik->mtk", A, y)


def game_data(y, A, kstar=None):
    """Values, the dual-price split and slacks of a game of T markets.

    kstar: (T,) chosen optimal system per market (default: the first minimiser). Returns a dict with
    v (M,), V, x (n,), yN (T, K), kstar (T,), iota (M,) and the per-market slacks iota_t (M, T)."""
    T, n, K = y.shape
    yN = y.sum(axis=1)
    if kstar is None:
        kstar = yN.argmin(axis=1)
    yS = market_values(y, A)
    vS_t = yS.min(axis=2)
    xS_t = yS[:, np.arange(T), kstar]
    x = y[np.arange(T), :, kstar].sum(axis=0)
    V = yN[np.arange(T), kstar].sum()
    return dict(v=vS_t.sum(axis=1), V=float(V), x=x, yN=yN, kstar=kstar,
                iota_t=xS_t - vS_t, iota=(xS_t - vS_t).sum(axis=1))


def budget_lp(v, V, A, p):
    """The claims budget F(v, p) by one linear program over all coalitions.

    Variables (u_1..u_n, alpha) with u = (1 - alpha) r: maximise alpha subject to
      u(S) + alpha v(S) >= v(S)     (r stable),
      u(S) + alpha p(S) >= v(S)     (the mix stable),
      u(N) + alpha V = V,  0 <= alpha <= 1.
    Returns (F, anchor r or None, status, objective value)."""
    M, n = A.shape
    pS = A @ p
    A_ub = np.vstack([-np.hstack([A, v[:, None]]), -np.hstack([A, pS[:, None]])])
    b_ub = np.concatenate([-v, -v])
    A_eq = np.hstack([np.ones((1, n)), [[V]]])
    b_eq = [V]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    bounds = [(None, None)] * n + [(0.0, 1.0)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        return None, None, int(res.status), None
    F = float(res.x[-1])
    r = res.x[:n] / (1 - F) if F < 1 - 1e-12 else None
    return F, r, 0, float(-res.fun)


def budget_bisect(v, V, A, p, tol=1e-9):
    """The budget by bisection on alpha with a feasibility LP in r (a second route, used as a cross-check):
    r(S) >= v(S), r(N) = V, (1 - alpha) r(S) + alpha p(S) >= v(S)."""
    M, n = A.shape
    pS = A @ p

    def feasible(al):
        A_ub = np.vstack([-A, -(1 - al) * A])
        b_ub = np.concatenate([-v, -(v - al * pS)])
        res = linprog(np.zeros(n), A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, n)), b_eq=[V],
                      bounds=[(None, None)] * n, method="highs")
        return res.status == 0

    if feasible(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    if not feasible(0.0):
        return None
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def secession_threshold(r, v, V, A, p):
    """alpha-bar(r) of Theorem 5(a) (thm:band(a)), for a stable r != p (inner minimum over proper coalitions)."""
    rS = A @ r
    pS = A @ p
    iota = rS - v
    mask = rS > pS + 1e-12
    if not mask.any():
        return 1.0
    return float(min(1.0, (iota[mask] / (rS[mask] - pS[mask])).min()))


def cut_constant(r, v, A, p):
    """varrho(r) of Equation 13 (eq:cut) (infinite when r pays no coalition more than p)."""
    n = A.shape[1]
    rS = A @ r
    pS = A @ p
    size = A.sum(axis=1)
    side = np.minimum(size, n - size)
    mask = rS > pS + 1e-12
    if not mask.any():
        return np.inf
    return float(((rS - v)[mask] / side[mask]).min())


def pivotal_surplus(y):
    """Pi = sum_i iota(N minus i) summed over markets (Lemma gen-form(c)), at the first optimal system."""
    T, n, K = y.shape
    yN = y.sum(axis=1)
    ks = yN.argmin(axis=1)
    tot = 0.0
    for i in range(n):
        yNi = yN - y[:, i, :]
        tot += (yNi[np.arange(T), ks] - yNi.min(axis=1)).sum()
    return float(tot)


def pair_terms(y, A, j, k, hold=None):
    """Ytilde_t(S) = |Z(S)| 1{Z(S) Z(N) < 0} 1{hold_t} for the pair (j, k) with Z = y_j - y_k. Returns (M, T)."""
    z = y[:, :, j] - y[:, :, k]
    ZS = A @ z.T
    ZN = z.sum(axis=1)
    out = np.abs(ZS) * ((ZS * ZN[None, :]) < 0)
    if hold is not None:
        out = out * hold[None, :]
    return out


def holds_optimum(yN, j, k):
    """The event H_t: the pair {j, k} holds the grand coalition's optimum (min of the pair below every other l)."""
    T, K = yN.shape
    m = np.minimum(yN[:, j], yN[:, k])
    others = [l for l in range(K) if l not in (j, k)]
    if not others:
        return np.ones(T, dtype=bool)
    return np.all(yN[:, others] > m[:, None], axis=1)


def cheapest_pair_event(yN, j, k):
    """O^{jk}: both systems of the pair cheaper than every other system."""
    T, K = yN.shape
    m = np.maximum(yN[:, j], yN[:, k])
    others = [l for l in range(K) if l not in (j, k)]
    if not others:
        return np.ones(T, dtype=bool)
    return np.all(yN[:, others] > m[:, None], axis=1)
