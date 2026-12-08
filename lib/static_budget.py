"""The fairness budget of a game given by the values of all its groups, by one linear program (shared library, v0.2).

static_F(M, v, V, p) is the largest alpha in [0, 1] such that some split r of V is in the core and the mix
(1 - alpha) r + alpha p is in the core too. M holds the groups as rows of 0/1 masks, v their values, V the value of the
grand coalition and p the needs-based split. It is exact (brute force over the groups given), so it suits small games.
budget_lp is the linear program behind it, written for K games at once, so that a companion paper's dynamic and altruistic variants
use the same program.

Moved here (the author's task, step 5) from paper1a/code/effects/: static_F from
explore_dynamic_altruism.py and budget_lp from common.py, with their code unchanged. Those files import both names
from here, so every existing import keeps working.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def budget_lp(G_y, g_a, h, Vs, n):
    """Max alpha in [0, 1] s.t. G_y @ y + g_a * alpha >= h and y_k(N) = (1 - alpha) V_k for k = 1..K.

    y stacks the scaled anchors y_k = (1 - alpha) r_k, so the anchor r_k and the mix y_k + alpha p_k are both described
    by linear rows. Returns alpha (None if even alpha = 0 is infeasible) and y."""
    K = len(Vs)
    scale = max(1.0, float(np.max(np.abs(h))))
    A_ub = -np.hstack([g_a[:, None], G_y]) / scale
    b_ub = -h / scale
    A_eq = np.zeros((K, 1 + K * n))
    for k, V in enumerate(Vs):
        A_eq[k, 0] = V
        A_eq[k, 1 + k * n: 1 + (k + 1) * n] = 1.0
    b_eq = np.array(Vs, float)
    res = linprog(np.r_[-1.0, np.zeros(K * n)], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq / scale, b_eq=b_eq / scale,
                  bounds=[(0, 1)] + [(None, None)] * (K * n), method="highs")
    if res.status != 0:
        return None, None
    return float(res.x[0]), res.x[1:].reshape(K, n)


def static_F(M, v, V, p):
    n = M.shape[1]
    G = np.vstack([M, M])
    ga = np.r_[v, M @ p]
    h = np.r_[v, v]
    a, _ = budget_lp(G, ga, h, [V], n)
    return a
