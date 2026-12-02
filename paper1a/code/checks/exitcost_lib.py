"""exitcost_lib.py: shared functions for the second study of exit-cost (the exact budget with exit costs).

Record: paper1a/results/exit-costs/.

Games are stored as arrays over bitmasks: val[mask] is the value of the group whose members are the set bits of
mask, val[0] = 0 and val[2**n - 1] = V. A cost game is val - c with c[0] = c[full] = 0.

Truth sources. Group values of a two-sided venture: exact enumeration of all 2**n groups in floating point. The
budget: a linear program (HiGHS through scipy.optimize.linprog) over all groups, either with every constraint
(budget_full, n <= 10) or by constraint generation with exact separation by enumeration (budget_cg). Every budget
comes with two certificates that the callers check: the primal one (largest violation of the anchor and of the mix
over all groups) and the dual one (the balanced collection read from the multipliers, with its ratio E/D recomputed
from the group values).

The limit game of the one-type Gaussian model: h(s) = (s sqrt(1 + tau) - sqrt(s^2 + s tau)) / sqrt(2 pi)
(Lemma 77(a) (lem:gn(a)) of the paper).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog

SQ2PI = math.sqrt(2.0 * math.pi)


def subset_sums(x) -> np.ndarray:
    """s[mask] = sum of x_i over the set bits i of mask, by doubling."""
    s = np.zeros(1)
    for xi in np.asarray(x, dtype=float):
        s = np.concatenate([s, s + xi])
    return s


def popcounts(n: int) -> np.ndarray:
    return subset_sums(np.ones(n)).astype(np.int64)


def members(mask: int, n: int) -> list[int]:
    return [i for i in range(n) if (mask >> i) & 1]


def values_twosided(Z, chunk: int = 16) -> np.ndarray:
    """val[mask] = sum_t min(supply_t(S), demand_t(S)) for positions Z (n x T), all 2**n groups.

    Uses min(a, b) = (a + b - |a - b|) / 2: the gross position is additive over members and markets, and the net
    position of every group in a block of markets is built by doubling.
    """
    Z = np.asarray(Z, dtype=float)
    n, T = Z.shape
    gross = subset_sums(np.abs(Z).sum(axis=1))
    absnet = np.zeros(1 << n)
    for a in range(0, T, chunk):
        blk = Z[:, a:a + chunk]
        net = np.zeros((1, blk.shape[1]))
        for i in range(n):
            net = np.concatenate([net, net + blk[i][None, :]], axis=0)
        absnet += np.abs(net).sum(axis=1)
    val = 0.5 * (gross - absnet)
    val[0] = 0.0
    return np.maximum(val, 0.0)


def market_split(Z) -> np.ndarray:
    """The market split x*: in each market the short side keeps the whole price gap (halves when balanced)."""
    Z = np.asarray(Z, dtype=float)
    pos, neg = np.maximum(Z, 0.0), np.maximum(-Z, 0.0)
    s, d = pos.sum(0), neg.sum(0)
    q = np.where(s > d, 0.0, np.where(d > s, 1.0, 0.5))
    return (pos * q).sum(1) + (neg * (1.0 - q)).sum(1)


def gaussian_positions(rng, n: int, T: int, tau: float) -> np.ndarray:
    """One-type Gaussian model of Proposition 43 (prop:tight): z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau)."""
    return rng.normal(size=(1, T)) + math.sqrt(tau) * rng.normal(size=(n, T))


def cost_vector(n: int, form: str, k: float) -> np.ndarray:
    """c[mask] for the cost forms of the note.

    'G': a cost k on every proper nonempty group (per departing group).
    'M': a fee k per departing member, c_S = k |S|.
    'P': a cost k on the n groups N minus one member only (the hypothesis of Corollary 4 (cor:exit-uniform), other groups free).
    """
    full = (1 << n) - 1
    c = np.zeros(1 << n)
    if form == "G":
        c[1:full] = k
    elif form == "M":
        c[:] = k * popcounts(n)
        c[full] = 0.0
    elif form == "P":
        for i in range(n):
            c[full ^ (1 << i)] = k
    else:
        raise ValueError(form)
    return c


def _collection_from_duals(n, masks_a, masks_m, mu_a, mu_m, thresh=1e-9):
    """Balanced collection read from the multipliers: lambda_S proportional to mu_a(S) + mu_m(S)."""
    w = {}
    for m, mu in list(zip(masks_a, mu_a)) + list(zip(masks_m, mu_m)):
        if mu > thresh:
            w[int(m)] = w.get(int(m), 0.0) + float(mu)
    if not w:
        return {}
    cover = np.zeros(n)
    for m, x in w.items():
        for i in members(m, n):
            cover[i] += x
    scale = cover.mean()
    return {m: x / scale for m, x in w.items()} if scale > 0 else {}


def collection_ratio(n, val, p, lam):
    """(E, D, largest deviation from balancedness) of a collection lam = {mask: weight} in the game val."""
    full = (1 << n) - 1
    pS = subset_sums(p)
    E = val[full] - sum(l * val[m] for m, l in lam.items())
    D = sum(l * max(pS[m] - val[m], 0.0) for m, l in lam.items())
    cover = np.zeros(n)
    for m, l in lam.items():
        for i in members(m, n):
            cover[i] += l
    return E, D, float(np.abs(cover - 1.0).max()) if lam else float("nan")


def classify_collection(n, lam, tol=1e-6):
    """A label for the binding collection.

    'cap' (none, F = 1), 'two-bloc' (a partition {Q, N - Q}; 'two-bloc-single' when one side is one member),
    'N-minus-one' (the n groups N - {i}, weights 1/(n-1)), 'partition-k' (a partition into k >= 3 blocks),
    'other-overlapping'.
    """
    if not lam:
        return "cap"
    full = (1 << n) - 1
    masks = sorted(lam)
    wts = np.array([lam[m] for m in masks])
    if np.all(np.abs(wts - 1.0) < tol):
        union, disjoint = 0, True
        for m in masks:
            if union & m:
                disjoint = False
            union |= m
        if disjoint and union == full:
            if len(masks) == 2:
                side = min(bin(masks[0]).count("1"), bin(masks[1]).count("1"))
                return "two-bloc-single" if side == 1 else "two-bloc"
            return f"partition-{len(masks)}"
    if n >= 3 and len(masks) == n and set(masks) == {full ^ (1 << i) for i in range(n)} \
            and np.all(np.abs(wts - 1.0 / (n - 1)) < tol):
        return "N-minus-one"
    return "other-overlapping"


def _solve_master(n, val, pS, V, masks_a, masks_m):
    """Max alpha s.t. y(S) + alpha v(S) >= v(S) (S in masks_a), y(S) + alpha p(S) >= v(S) (S in masks_m),
    y(N) + alpha V = V, 0 <= alpha <= 1. Units are divided by the scale sc for conditioning."""
    sc = max(abs(V), np.abs(val).max(), 1e-300)
    bits = np.arange(n)
    Ma = ((np.asarray(masks_a)[:, None] >> bits) & 1).astype(float)
    Mm = ((np.asarray(masks_m)[:, None] >> bits) & 1).astype(float)
    A = np.vstack([np.hstack([-Ma, -(val[masks_a] / sc)[:, None]]),
                   np.hstack([-Mm, -(pS[masks_m] / sc)[:, None]])])
    b = np.r_[-val[masks_a] / sc, -val[masks_m] / sc]
    Aeq = np.r_[np.ones(n), V / sc][None, :]
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[V / sc],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise RuntimeError(f"master LP status {res.status}: {res.message}")
    y, alpha = res.x[:n] * sc, float(res.x[n])
    mu = -np.asarray(res.ineqlin.marginals)
    return y, alpha, mu[:len(masks_a)], mu[len(masks_a):]


def budget_full(n, val, p):
    """Budget by one linear program with both constraints of every proper group. Returns a dict."""
    full = (1 << n) - 1
    masks = np.arange(1, full)
    pS = subset_sums(p)
    y, alpha, mu_a, mu_m = _solve_master(n, val, pS, val[full], masks, masks)
    return _finish(n, val, p, pS, y, alpha, masks, masks, mu_a, mu_m, iters=1)


def budget_cg(n, val, p, tol=1e-9, add=40, max_iter=2000):
    """Budget by constraint generation. Separation is exact: every group is checked by enumeration."""
    full = (1 << n) - 1
    V = val[full]
    pS = subset_sums(p)
    sc = max(abs(V), np.abs(val).max(), 1e-300)
    start = sorted({1 << i for i in range(n)} | {full ^ (1 << i) for i in range(n)})
    in_a, in_m = set(start), set(start)
    for it in range(1, max_iter + 1):
        ma, mm = np.array(sorted(in_a)), np.array(sorted(in_m))
        y, alpha, mu_a, mu_m = _solve_master(n, val, pS, V, ma, mm)
        yS = subset_sums(y)
        va = val * (1.0 - alpha) - yS
        vm = val - alpha * pS - yS
        va[0] = va[full] = vm[0] = vm[full] = -np.inf
        worst = max(va.max(), vm.max())
        if worst <= tol * sc:
            return _finish(n, val, p, pS, y, alpha, ma, mm, mu_a, mu_m, iters=it)
        for viol, pool in ((va, in_a), (vm, in_m)):
            kk = min(add, len(viol) - 1)
            idx = np.argpartition(viol, -kk)[-kk:]
            for m in idx:
                if viol[m] > tol * sc:
                    pool.add(int(m))
    raise RuntimeError("constraint generation did not converge")


def _finish(n, val, p, pS, y, alpha, ma, mm, mu_a, mu_m, iters):
    full = (1 << n) - 1
    V = val[full]
    sc = max(abs(V), np.abs(val).max(), 1e-300)
    yS = subset_sums(y)
    va = val * (1.0 - alpha) - yS
    vm = val - alpha * pS - yS
    va[0] = va[full] = vm[0] = vm[full] = -np.inf
    lam = _collection_from_duals(n, ma, mm, mu_a, mu_m) if alpha < 1.0 - 1e-9 else {}
    out = {"F": alpha, "y": y, "primal_violation": float(max(va.max(), vm.max()) / sc), "iters": iters,
           "collection": lam, "label": classify_collection(n, lam)}
    if lam:
        E, D, dev = collection_ratio(n, val, p, lam)
        out.update(dual_ratio=(E / D if D > 0 else float("inf")), dual_balance_dev=dev)
    else:
        out.update(dual_ratio=1.0, dual_balance_dev=0.0)
    return out


def single_group_bound(n, val, p):
    """U = min{1, min over two-bloc partitions {Q, N - Q} of E / D} (Theorem 2(a) (thm:duality(a))); returns (U, argmin mask)."""
    full = (1 << n) - 1
    pS = subset_sums(p)
    masks = np.arange(1, full)
    comp = full ^ masks
    E = val[full] - val[masks] - val[comp]
    D = np.maximum(pS[masks] - val[masks], 0.0) + np.maximum(pS[comp] - val[comp], 0.0)
    ok = D > 1e-12 * max(abs(val[full]), 1e-300)
    if not ok.any():
        return 1.0, 0
    r = np.where(ok, E / np.where(ok, D, 1.0), np.inf)
    j = int(np.argmin(r))
    return (float(r[j]), int(masks[j])) if r[j] < 1.0 else (1.0, 0)


def h_limit(s, tau: float):
    """h(s) = E min(Z+, Z-) of a group of s members per market (Lemma 77(a) (lem:gn(a))); h(0) = h(1) = 0."""
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / SQ2PI


def gamma_cost(n: int, form: str, kappa: float) -> np.ndarray:
    """Per-market cost gamma(s) by group size, s = 0..n, with gamma(0) = gamma(n) = 0."""
    g = np.zeros(n + 1)
    s = np.arange(1, n)
    if form == "G":
        g[1:n] = kappa
    elif form == "M":
        g[1:n] = kappa * s
    elif form == "P":
        g[n - 1] = kappa
    else:
        raise ValueError(form)
    return g


def limit_values(n: int, tau: float, gamma=None) -> np.ndarray:
    """val[mask] = h(|S|) - gamma(|S|) for all groups, with val[full] = h(n)."""
    pc = popcounts(n)
    hs = h_limit(np.arange(n + 1), tau)
    if gamma is not None:
        hs = hs - np.asarray(gamma, dtype=float)
    return hs[pc]


def limit_budget_formula(n: int, w, tau: float, gamma):
    """The limit budget with costs by the two-bloc formula (Theorem 5 of the note).

    F = min{1, min_t (E(t) + gamma(t) + gamma(n - t)) / (D(t) + gamma(t))} over the sizes 1 <= t <= n - 1 with
    D(t) - E(t) > gamma(n - t), where the upper bloc holds the t largest weights, E(t) = h(n) - h(t) - h(n - t)
    and D(t) = P_t - h(t), P_t = h(n) W_t / W. Valid when h - gamma is convex on 0..n. Returns (F, binding t or 0).
    """
    w = np.sort(np.asarray(w, dtype=float))[::-1]
    hs = h_limit(np.arange(n + 1), tau)
    g = np.asarray(gamma, dtype=float)
    P = hs[n] * np.cumsum(w) / w.sum()
    best, arg = 1.0, 0
    for t in range(1, n):
        E = hs[n] - hs[t] - hs[n - t]
        D = P[t - 1] - hs[t]
        if D - E > g[n - t]:
            r = (E + g[t] + g[n - t]) / (D + g[t])
            if r < best:
                best, arg = r, t
    return best, arg


def is_convex_sizes(f, tol=1e-12) -> bool:
    """Whether the increments of f(0..n) are nondecreasing."""
    d = np.diff(np.asarray(f, dtype=float))
    return bool(np.all(np.diff(d) >= -tol))


def compact(obj):
    """Round every float to 10 significant digits for the saved records (the checks run before this rounding)."""
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [compact(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if x != x or x in (float("inf"), float("-inf")) else float(f"{x:.10g}")
    if isinstance(obj, np.integer):
        return int(obj)
    return obj
