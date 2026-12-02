"""Numerical falsification of Lemma 79 (lem:compare) (independent check, 7 Nov 2026).

Draws random reference games (u_bar, x_bar, p_bar) and ventures (v, x*, p) that satisfy
(H1)-(H3) by construction, often with equality (adversarial), computes F(u_bar, p_bar) and
F(v, p) exactly as linear programs, and checks F(v, p) >= (1 - delta - eps) F_bar whenever
delta + eps <= 1. It also checks the proof's own witness: r = x* + gamma T Delta_bar is stable
and r + gamma F_bar (p - r) is stable. Deterministic: master seed 20261107.
Run: python3 paper1a/code/checks/check_lem_compare.py
"""
import itertools, sys
import numpy as np
from scipy.optimize import linprog

SEED = 20261107
TOL = 1e-7

def groups(n):
    return [S for k in range(1, n) for S in itertools.combinations(range(n), k)]

def budget(n, val, V, p):
    """F(u, p) = max alpha s.t. exists q: q(S) >= (1-a)u(S), q(N) = (1-a)V,
    q(S) + a p(S) >= u(S). Variables (q_1..q_n, a)."""
    A, b = [], []
    for S in groups(n):
        row = np.zeros(n + 1); row[list(S)] = -1; row[n] = -val[S]
        A.append(row); b.append(-val[S])
        row = np.zeros(n + 1); row[list(S)] = -1; row[n] = -sum(p[i] for i in S)
        A.append(row); b.append(-val[S])
    Aeq = np.zeros((1, n + 1)); Aeq[0, :n] = 1; Aeq[0, n] = V
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(A), b_ub=b, A_eq=Aeq, b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    if res.status != 0:
        return None
    return res.x[n]

def stable(n, val, V, x):
    return abs(x.sum() - V) < 1e-6 and all(x[list(S)].sum() >= val[S] - TOL * (1 + abs(val[S])) for S in groups(n))

def main(trials=4000):
    rng = np.random.default_rng(SEED)
    stats = dict(tested=0, skipped=0, fail_claim=0, fail_witness=0, min_margin=np.inf)
    for t in range(trials):
        n = int(rng.integers(3, 7))
        G = groups(n)
        side = {S: min(len(S), n - len(S)) for S in G}
        adv = rng.random() < 0.5
        c = rng.uniform(0.05, 2.0)
        xb = rng.uniform(0, 3, n)
        phib = {S: c * side[S] / n * (1 if adv else 1 + rng.exponential(0.5)) for S in G}
        ub = {S: xb[list(S)].sum() - phib[S] for S in G}
        Ub = xb.sum()
        pb = rng.dirichlet(np.ones(n) * rng.uniform(0.2, 3)) * Ub
        Fb = budget(n, ub, Ub, pb)
        if Fb is None or not (TOL < Fb < 1 - TOL):
            stats["skipped"] += 1; continue
        T = rng.uniform(0.5, 50)
        delta = rng.uniform(0, 0.6) * (rng.random() < 0.8)
        eta = rng.uniform(0, 0.05) * (rng.random() < 0.8)
        eps = Fb * (delta + eta * n / c) / (1 - Fb)
        if delta + eps > 1:
            stats["skipped"] += 1; continue
        e = rng.uniform(-1, 1, n); e -= e.mean()
        if np.abs(e).max() > 0: e *= eta * T / np.abs(e).max()
        if adv and n > 1: e = eta * T * np.r_[np.ones(n // 2), -np.ones(n // 2), np.zeros(n % 2)]
        xs = rng.uniform(0, 5, n) + T * xb + 2 * eta * T
        p = xs - T * (xb - pb) - e
        if p.min() < 0:
            stats["skipped"] += 1; continue
        V = xs.sum()
        v = {S: xs[list(S)].sum() - (1 - delta) * T * phib[S] - (0 if adv else rng.exponential(0.3)) for S in G}
        for S in G:
            assert xs[list(S)].sum() - v[S] >= (1 - delta) * T * phib[S] - 1e-9
            d = (xs[list(S)].sum() - p[list(S)].sum()) - T * (xb[list(S)].sum() - pb[list(S)].sum())
            assert abs(d) <= eta * T * side[S] + 1e-9
            assert phib[S] >= c * side[S] / n - 1e-12
        F = budget(n, v, V, p)
        gamma = 1 - delta - eps
        stats["tested"] += 1
        margin = F - gamma * Fb
        stats["min_margin"] = min(stats["min_margin"], margin)
        if margin < -1e-7:
            stats["fail_claim"] += 1
            print("CLAIM FAILS", t, n, F, gamma * Fb)
        A, b = [], []
        for S in G:
            row = np.zeros(n); row[list(S)] = -1; A.append(row); b.append(-ub[S])
            A.append(row * (1 - Fb)); b.append(-ub[S] + Fb * pb[list(S)].sum())
        res = linprog(np.zeros(n), A_ub=np.array(A), b_ub=np.array(b) + 1e-9, A_eq=np.ones((1, n)), b_eq=[Ub],
                      bounds=[(None, None)] * n, method="highs")
        rc = res.x
        r = xs + gamma * T * (rc - xb)
        y = r + gamma * Fb * (p - r)
        if not (stable(n, v, V, r) and stable(n, v, V, y)):
            stats["fail_witness"] += 1
            print("WITNESS FAILS", t, n)
    print(stats)
    return stats["fail_claim"] + stats["fail_witness"]

if __name__ == "__main__":
    sys.exit(1 if main() else 0)
