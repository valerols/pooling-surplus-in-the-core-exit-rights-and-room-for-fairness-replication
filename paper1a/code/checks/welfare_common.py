"""Shared functions of the welfare rerun (the two-sided welfare cost of exit rights).

Used by welfare_limit_game.py and welfare_ventures.py.
Truth sources: closed forms (h, phi_n), linear programs (HiGHS through scipy.optimize.linprog) and one convex
program (the maximizer of Phi over a core, CLARABEL through cvxpy). Nothing here draws random numbers.
"""
from __future__ import annotations

import itertools

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

SQ2PI = np.sqrt(2.0 * np.pi)
SHRINK = 1e-9


def h(s, tau):
    """Value per market of a group of s members in the limit game (Lemma 134(a) (lem:gn(a)))."""
    s = np.asarray(s, dtype=float)
    return (s * np.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / SQ2PI


def profile(name, n):
    """Needs weights of a named profile, in decreasing order. Returns (levels, sizes)."""
    if name == "two-equal":
        k = n // 2
        lv, sz = [2.0, 1.0], [k, n - k]
    elif name == "two-skew":
        k = max(1, n // 4)
        lv, sz = [3.0, 1.0], [k, n - k]
    elif name == "three":
        a = n // 3
        lv, sz = [2.0, 1.5, 1.0], [a, a, n - 2 * a]
    elif name == "one-high":
        lv, sz = [2.0, 1.0], [1, n - 1]
    else:
        raise ValueError(name)
    keep = [j for j, m in enumerate(sz) if m > 0]
    return [lv[j] for j in keep], [sz[j] for j in keep]


def weights_vector(levels, sizes):
    return np.concatenate([np.full(m, a) for a, m in zip(levels, sizes)])


def theil(w):
    u = w / w.mean()
    return float(np.mean(u * np.log(u)))


def mad(w):
    return float(np.mean(np.abs(w / w.mean() - 1.0)))


def gnw_budget(w, tau):
    """Proposition 58(a) (prop:gnw(a)). Returns (F_inf, minimizing t or None)."""
    n = len(w)
    hv = h(np.arange(n + 1), tau)
    Wt = np.cumsum(np.sort(w)[::-1])
    best, arg = 1.0, None
    for t in range(1, n):
        P = hv[n] * Wt[t - 1] / w.sum()
        if P > hv[n] - hv[n - t]:
            r = (hv[n] - hv[n - t] - hv[t]) / (P - hv[t])
            if r < best:
                best, arg = r, t
    return best, arg


def mask_matrix(n):
    """Rows are the proper nonempty groups as 0/1 vectors, in increasing order of the bit mask."""
    masks = np.arange(1, 2 ** n - 1, dtype=np.int64)
    return ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(float), masks


def lp_budget(Mb, vS, V, p):
    """Program 3 (prog:budget) with every group: max a s.t. y(S) >= (1-a) v(S), y(S) + a p(S) >= v(S), y(N) = (1-a) V."""
    n = Mb.shape[1]
    pS = Mb @ p
    A = np.vstack([np.hstack([-Mb, -vS[:, None]]), np.hstack([-Mb, -pS[:, None]])])
    b = np.concatenate([-vS, -vS])
    Aeq = np.concatenate([np.ones(n), [V]])[None, :]
    c = np.zeros(n + 1)
    c[n] = -1.0
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[V], bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs")
    assert res.status == 0, res.message
    a = float(res.x[n])
    return a, (res.x[:n] / (1.0 - a) if a < 1.0 - 1e-12 else None)


def lp_anchor(Mb, vS, V, p, F, c):
    """Minimize c.r over the best anchors at the share F (1 - SHRINK). Returns r or None."""
    n = Mb.shape[1]
    Fm = F * (1.0 - SHRINK)
    A = np.vstack([-Mb, -(1.0 - Fm) * Mb])
    b = np.concatenate([-vS, -vS + Fm * (Mb @ p)])
    res = linprog(c, A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[V], bounds=[(None, None)] * n, method="highs")
    return res.x if res.status == 0 else None


def phi_max_core(Mb, vS, V, w, x0=None):
    """Maximizer of sum_i w_i ln x_i over the core. Returns x and the solver status.

    The core is thin next to V, so the program is written in the deviation from a stable split x0 (the equal split
    when none is given), in units of the largest slack of x0: x = x0 + u d, with M d >= -(M x0 - v)/u."""
    n = Mb.shape[1]
    if x0 is None:
        x0 = np.full(n, V / n)
    slack = Mb @ x0 - vS
    u = max(float(slack.max()), 1e-12 * V)
    d = cp.Variable(n)
    obj = cp.Maximize(cp.sum(cp.multiply(w, cp.log(1.0 + cp.multiply(u / x0, d)))))
    prob = cp.Problem(obj, [Mb @ d >= -slack / u, cp.sum(d) == 0])
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    return x0 + u * np.asarray(d.value), prob.status


def phi(x, w):
    if np.min(x) <= 0:
        return -np.inf
    return float(np.sum(w * np.log(x / w)))


def class_rows(sizes, special=None):
    """All groups of a game that is symmetric within classes, as rows of counts.

    Without `special`: one column per class, entry = number of members taken from the class.
    With `special` = index of a class: the first column is one distinguished member of that class (0 or 1), and the
    class column counts its other members. Returns (counts for the reduced variables, group sizes)."""
    sz = list(sizes)
    if special is not None:
        sz[special] -= 1
    grids = [np.arange(m + 1) for m in sz]
    if special is not None:
        grids = [np.arange(2)] + grids
    G = np.array(list(itertools.product(*grids)), dtype=float)
    tot = G.sum(axis=1)
    ntot = sum(sizes)
    keep = (tot > 0) & (tot < ntot)
    return G[keep], tot[keep].astype(int)


def limit_anchor_lp(levels, sizes, tau, F, special, sense):
    """In the limit game: the least (sense=+1) or the largest (sense=-1) payoff that a best anchor can give a member
    of class `special`. Symmetrizing over the permutations that fix that member keeps a best anchor a best anchor and
    keeps the member's payoff, so the reduced program is exact."""
    n = sum(sizes)
    hv = h(np.arange(n + 1), tau)
    w = np.array(levels)
    W = float(np.dot(levels, sizes))
    pc = hv[n] * w / W
    G, tot = class_rows(sizes, special)
    pvec = np.concatenate([[pc[special]], pc])
    Fm = F * (1.0 - SHRINK)
    A = np.vstack([-G, -(1.0 - Fm) * G])
    b = np.concatenate([-hv[tot], -hv[tot] + Fm * (G @ pvec)])
    mult = np.array(sizes, dtype=float)
    mult[special] -= 1
    Aeq = np.concatenate([[1.0], mult])[None, :]
    c = np.zeros(len(levels) + 1)
    c[0] = float(sense)
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[hv[n]], bounds=[(None, None)] * (len(levels) + 1), method="highs")
    return float(res.x[0]) if res.status == 0 else None


def limit_class_anchor(levels, sizes, tau, F):
    """A best anchor of the limit game that is constant on classes and maximizes the smallest payoff."""
    n = sum(sizes)
    hv = h(np.arange(n + 1), tau)
    w = np.array(levels)
    pc = hv[n] * w / float(np.dot(levels, sizes))
    G, tot = class_rows(sizes)
    K = len(levels)
    Fm = F * (1.0 - SHRINK)
    A = np.vstack([np.hstack([-G, np.zeros((len(G), 1))]), np.hstack([-(1.0 - Fm) * G, np.zeros((len(G), 1))]),
                   np.hstack([-np.eye(K), np.ones((K, 1))])])
    b = np.concatenate([-hv[tot], -hv[tot] + Fm * (G @ pc), np.zeros(K)])
    Aeq = np.concatenate([np.array(sizes, dtype=float), [0.0]])[None, :]
    c = np.zeros(K + 1)
    c[K] = -1.0
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[hv[n]], bounds=[(None, None)] * (K + 1), method="highs")
    return res.x[:K] if res.status == 0 else None


def limit_phi_max(levels, sizes, tau):
    """Maximizer of Phi over the core of the limit game, constant on classes (exact by symmetry and concavity)."""
    n = sum(sizes)
    hv = h(np.arange(n + 1), tau)
    G, tot = class_rows(sizes)
    sc = hv[n] / n
    K = len(levels)
    x = cp.Variable(K)
    wt = np.array(levels) * np.array(sizes)
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(wt, cp.log(x)))),
                      [G @ x >= hv[tot] / sc, cp.sum(cp.multiply(np.array(sizes, dtype=float), x)) == n])
    prob.solve(solver=cp.CLARABEL)
    return np.asarray(x.value) * sc, prob.status


def limit_summary(name, n, tau):
    """Every limit-game statistic of the note for one profile and size."""
    levels, sizes = profile(name, n)
    w = weights_vector(levels, sizes)
    hv = h(np.arange(n + 1), tau)
    vbar = hv[n] / n
    beta = np.sqrt(1 + tau) - 1
    c0 = tau / (2 * SQ2PI)
    F, targ = gnw_budget(w, tau)
    K = theil(w)
    out = dict(profile=name, n=n, tau=tau, levels=levels, sizes=sizes, F=F, t_min=targ, nF=n * F, vbar=float(vbar),
               mad=mad(w), theil=K)
    pvec = hv[n] * w / w.sum()
    gap = float(np.sum(w * np.log(w / w.mean())))
    xh, status = limit_phi_max(levels, sizes, tau)
    xfull = weights_vector(list(xh), sizes)
    gain = float(np.sum(w * np.log(xfull / vbar)))
    out.update(phi_status=status, gap=gap, gain_market=gain, share_market=gain / gap, n_share_market=n * gain / gap)
    ws = np.sort(w)
    phin = np.arange(n + 1) * vbar - hv
    out["upper_L4"] = float(np.sum((ws[1:] - ws[:-1]) * phin[1:n]) / vbar)
    out["limit_const_market"] = float(tau / (2 * beta) * (1 - ws[0] / w.mean()) / K)
    if len(levels) == 2 and pvec[0] > (hv[n] - hv[n - sizes[0]]) / sizes[0]:
        k = sizes[0]
        psi = (hv[n] - hv[n - k]) / k
        out["gain_market_L5"] = float(k * levels[0] * np.log(psi / vbar)
                                      + (n - k) * levels[1] * np.log(hv[n - k] / ((n - k) * vbar)))
        out["limit_const_anchor"] = float(tau / (2 * beta) * (levels[0] - levels[1]) / (w.mean() * K))
    if F < 1 - 1e-9:
        lo = [limit_anchor_lp(levels, sizes, tau, F, c, +1) for c in range(len(levels))]
        hi = [limit_anchor_lp(levels, sizes, tau, F, c, -1) for c in range(len(levels))]
        out["anchor_min_by_class_over_vbar"] = [None if v is None else v / vbar for v in lo]
        out["anchor_max_by_class_over_vbar"] = [None if v is None else v / vbar for v in hi]
        ok = [v for v in lo if v is not None]
        out["anchor_min_over_vbar"] = min(ok) / vbar if ok else None
        rc = limit_class_anchor(levels, sizes, tau, F)
        if rc is not None:
            r = weights_vector(list(rc), sizes)
            out["class_anchor_over_vbar"] = [float(v / vbar) for v in rc]
            if r.min() > 1e-6 * vbar:
                num = phi(xfull, w) - phi(r, w)
                den = phi(pvec, w) - phi(r, w)
                out.update(share_anchor=num / den, n_share_anchor=n * num / den)
            else:
                out.update(share_anchor=1.0, n_share_anchor=float(n), share_anchor_convention=True)
        if targ is not None:
            t = targ
            order = np.argsort(-w, kind="stable")
            inS = np.zeros(n, bool)
            inS[order[:t]] = True
            lb = np.where(inS, (hv[n - t + 1] - hv[n - t] - F * pvec) / (1 - F), hv[t + 1] - hv[t])
            out["L3_bound_min_over_vbar"] = float(lb.min() / vbar)
    else:
        out["anchor_min_over_vbar"] = 0.0
    return out
