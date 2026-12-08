"""Common tools of the independent check of the welfare note.

Written by the independent check session, independently of paper1a/code/checks/r38rerun_*.py (those were not read).
Truth sources: closed forms (float64), linear programs (HiGHS through scipy.optimize.linprog), a conic solver
(Clarabel through cvxpy) for the maximizer of the logarithmic welfare, enumeration of all 2^n groups.
"""
import itertools
import math

import numpy as np
from scipy.optimize import linprog

SQ2PI = math.sqrt(2.0 * math.pi)
LP_OPTS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def h(s, tau):
    """Value per market of a group of s members in the limit game, Lemma 134(a) (lem:gn(a))."""
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / SQ2PI


def consts(n, tau):
    B = math.sqrt(1.0 + tau)
    beta = B - 1.0
    c0 = tau / (2.0 * SQ2PI)
    a2 = beta / (4.0 * SQ2PI)
    vbar = float(h(n, tau)) / n
    return dict(B=B, beta=beta, c0=c0, a2=a2, vbar=vbar)


def phi(s, n, tau):
    """Expected isolation cost per market, s*vbar - h(s)."""
    return np.asarray(s, dtype=float) * float(h(n, tau)) / n - h(s, tau)


def masks(n):
    """All proper nonempty groups as a 0/1 matrix (2^n - 2 rows) and their sizes."""
    m = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
    size = m.sum(1)
    keep = (size > 0) & (size < n)
    return m[keep], size[keep].astype(int)


def budget_lp(M, v, V, p):
    """F = max alpha such that some stable r has (1-alpha) r + alpha p stable. Variables y = (1-alpha) r, alpha."""
    n = M.shape[1]
    A = np.vstack([np.hstack([-M, -v[:, None]]), np.hstack([-M, -(M @ p)[:, None]])])
    b = np.concatenate([-v, -v])
    Aeq = np.hstack([np.ones((1, n)), [[V]]])
    c = np.zeros(n + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[V], bounds=[(None, None)] * n + [(0, 1)],
                  method="highs", options=LP_OPTS)
    assert res.status == 0, res.message
    return float(res.x[-1])


def anchor_extremes(M, v, V, p, F, objectives, shrink=1e-9, points=False):
    """Minimize and maximize linear functionals c.r over the set of best anchors (alpha fixed at F - shrink).

    The set used is {r stable, (1-a) r + a p stable} with a = F - shrink, which contains every best anchor's
    neighbourhood; it is a slight outer approximation of the set of best anchors.
    Returns a list of (min, max) and the alpha used.
    """
    n = M.shape[1]
    a = max(F - shrink, 0.0)
    A = np.vstack([-M, -M])
    b = np.concatenate([-v, -(v - a * (M @ p)) / (1.0 - a)])
    Aeq = np.ones((1, n))
    out, pts = [], []
    for c in objectives:
        lo = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[V], bounds=[(None, None)] * n, method="highs", options=LP_OPTS)
        hi = linprog(-np.asarray(c), A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[V], bounds=[(None, None)] * n, method="highs",
                     options=LP_OPTS)
        assert lo.status == 0 and hi.status == 0, (lo.message, hi.message)
        out.append((float(lo.fun), float(-hi.fun)))
        pts.append((lo.x.copy(), hi.x.copy()))
    if points:
        return out, a, pts
    return out, a


def welfare_max(M, v, V, w):
    """x_hat = argmax of sum w_i ln x_i over the core, by Clarabel with constraint generation, certified by an LP.

    Solved in the scaled variable u = x/(V/n) with weights w/mean(w). The program starts from the groups of n - 1
    members and adds the most violated groups until none is violated by more than 1e-10 (the full program with all
    2^n - 2 rows made Clarabel fail or stop inaccurate on some instances). Whatever Clarabel reports, the result is
    certified separately: Phi is concave, so for the returned point x (stable up to `slack`) the true maximum
    exceeds Phi(x) by at most gap = max over the core of grad Phi(x).(y - x), which HiGHS computes.
    Returns x, status, gap, least slack.
    """
    import cvxpy as cp
    n = M.shape[1]
    sc = V / n
    vs = v / sc
    ww = w / w.mean()
    active = set(np.where(M.sum(1) == n - 1)[0].tolist())
    x, status = None, "none"
    for rounds in range(200):
        idx = sorted(active)
        u = cp.Variable(n)
        prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(ww, cp.log(u)))), [M[idx] @ u >= vs[idx], cp.sum(u) == n])
        ok = False
        for kw in (dict(tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11), dict(tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9), dict()):
            try:
                prob.solve(solver=cp.CLARABEL, **kw)
            except cp.error.SolverError:
                continue
            if u.value is not None:
                ok = True
                break
        assert ok, "Clarabel returned no point"
        uv = np.asarray(u.value, dtype=float)
        viol = vs - M @ uv
        worst = np.argsort(-viol)[:40]
        new = [int(j) for j in worst if viol[j] > 1e-10 and int(j) not in active]
        x, status = uv * sc, "%s, %d rounds, %d rows" % (prob.status, rounds + 1, len(idx))
        if not new:
            break
        active.update(new)
    g = w / x
    res = linprog(-g, A_ub=-M, b_ub=-v, A_eq=np.ones((1, n)), b_eq=[V], bounds=[(None, None)] * n,
                  method="highs", options=LP_OPTS)
    assert res.status == 0, res.message
    gap = max(float(-res.fun - g @ x), 0.0)
    return x, status, gap, float((M @ x - v).min())


def Phi_diff(w, x, y):
    """Phi(x) - Phi(y) for positive splits."""
    return float(np.sum(w * np.log(x / y)))


def theil(w):
    u = w / w.mean()
    return float(np.mean(u * np.log(u)))


def mad(w):
    return float(np.mean(np.abs(w / w.mean() - 1.0)))


def profile(name, n, rng=None):
    if name == "two-equal":
        k = n // 2
        return np.array([2.0] * k + [1.0] * (n - k))
    if name == "two-skew":
        k = max(1, n // 4)
        return np.array([3.0] * k + [1.0] * (n - k))
    if name == "three":
        a = n // 3
        b = (n - a) // 2
        return np.array([2.0] * a + [1.5] * b + [1.0] * (n - a - b))
    if name == "one-needy":
        return np.array([2.0] + [1.0] * (n - 1))
    if name == "one-low":
        return np.array([2.0] * (n - 1) + [1.0])
    if name == "random":
        return rng.uniform(1.0, 3.0, size=n)
    if name == "near-omega":
        w = rng.choice([1.0, 5.0], size=n)
        w[0], w[1] = 1.0, 5.0
        return w
    raise ValueError(name)
