"""welfare_frontier_checks.py: numerical checks of the claims on the frontier between the share divided by claims
and welfare (note a working note).

Run from paper1a:   python code/checks/welfare_frontier_checks.py
Reads nothing. Writes results/welfare-frontier/checks.json. Master seed 20261203; generator
numpy.random.default_rng([20261203, k]) with k = 1 for the random games. Takes under a minute.

For random games with a nonempty core and a random claims-based split p, the set D of pairs (alpha, x) with x a
stable mix of share alpha is the polytope  x(N) = V, x(S) >= v(S), x(S) >= alpha p(S) + (1 - alpha) v(S).  The script
computes the budget F = max alpha over D (a linear program), the frontier W(alpha) = max{Phi(x) : (alpha, x) in D}
on a grid for two welfare functions, Phi_1(x) = -max_i |x_i - p_i| (a linear program) and Phi_2(x) = -|x - p|^2 (a
quadratic program solved by SLSQP), and tests: W nonincreasing, W concave (second differences on the grid), the
definition of D against the direct definition through an anchor, and how often W(F) < W(0).
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog, minimize

SEED = 20261203
OUT = Path(__file__).resolve().parents[2] / "results" / "welfare-frontier" / "checks.json"


def coalitions(n):
    return [S for r in range(1, n) for S in itertools.combinations(range(n), r)]


def random_game(rng, n):
    """A game with a nonempty core: v(S) = min over a few additive measures (a convex-like market game)."""
    k = 3
    A = rng.uniform(0.0, 1.0, (k, n))
    S_all = coalitions(n)
    v = {S: float(min(A[j, list(S)].sum() for j in range(k))) for S in S_all}
    V = float(min(A[j].sum() for j in range(k)))
    w = rng.uniform(0.2, 1.0, n)
    p = V * w / w.sum()
    return S_all, v, V, p


def D_constraints(n, S_all, v, p, alpha=None):
    """Rows A_ub z <= b_ub for z = (x, alpha) when alpha is None, or z = x at a fixed alpha."""
    rows, rhs = [], []
    for S in S_all:
        ind = np.zeros(n)
        ind[list(S)] = 1
        pS = p[list(S)].sum()
        if alpha is None:
            rows.append(np.append(-ind, 0.0)); rhs.append(-v[S])
            rows.append(np.append(-ind, pS - v[S])); rhs.append(-v[S])
        else:
            rows.append(-ind); rhs.append(-max(v[S], alpha * pS + (1 - alpha) * v[S]))
    return np.array(rows), np.array(rhs)


def budget(n, S_all, v, V, p):
    A, b = D_constraints(n, S_all, v, p)
    c = np.zeros(n + 1); c[-1] = -1
    res = linprog(c, A_ub=A, b_ub=b, A_eq=[np.append(np.ones(n), 0.0)], b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    return float(-res.fun) if res.status == 0 else None


def W_linf(n, S_all, v, V, p, alpha):
    A, b = D_constraints(n, S_all, v, p, alpha)
    rows = [np.append(r, 0.0) for r in A]
    rhs = list(b)
    for i in range(n):
        e = np.zeros(n + 1); e[i] = 1; e[-1] = -1; rows.append(e.copy()); rhs.append(p[i])
        e = np.zeros(n + 1); e[i] = -1; e[-1] = -1; rows.append(e.copy()); rhs.append(-p[i])
    c = np.zeros(n + 1); c[-1] = 1
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=[np.append(np.ones(n), 0.0)], b_eq=[V],
                  bounds=[(None, None)] * n + [(0, None)], method="highs")
    return (-float(res.fun), res.x[:n]) if res.status == 0 else (None, None)


def W_quad(n, S_all, v, V, p, alpha, x0):
    A, b = D_constraints(n, S_all, v, p, alpha)
    cons = [dict(type="ineq", fun=lambda x, A=A, b=b: b - A @ x + 1e-12, jac=lambda x, A=A: -A),
            dict(type="eq", fun=lambda x: x.sum() - V, jac=lambda x: np.ones(n))]
    res = minimize(lambda x: ((x - p) ** 2).sum(), x0, jac=lambda x: 2 * (x - p), constraints=cons, method="SLSQP",
                   options=dict(ftol=1e-14, maxiter=500))
    return -float(res.fun)


def anchor_check(n, S_all, v, V, p, alpha, x):
    """x in D_alpha by the direct definition: r = (x - alpha p)/(1 - alpha) is in the core."""
    if alpha >= 1:
        return True
    r = (x - alpha * p) / (1 - alpha)
    return all(r[list(S)].sum() >= v[S] - 1e-8 for S in S_all) and abs(r.sum() - V) < 1e-8


def main():
    t0 = time.time()
    rng = np.random.default_rng([SEED, 1])
    games, grid = 300, 21
    out = dict(script="code/checks/welfare_frontier_checks.py", master_seed=SEED, python=platform.python_version(),
               numpy=np.__version__, scipy=scipy.__version__, games=0, grid_points=grid)
    worst_incr = {"linf": 0.0, "quad": 0.0}
    worst_conc = {"linf": 0.0, "quad": 0.0}
    strict = {"linf": 0, "quad": 0}
    anchors_bad, with_room, example = 0, 0, None
    for g in range(games):
        n = int(rng.integers(3, 6))
        S_all, v, V, p = random_game(rng, n)
        F = budget(n, S_all, v, V, p)
        if F is None:
            continue
        out["games"] += 1
        if F < 1e-6 or F > 1 - 1e-9:
            continue
        with_room += 1
        alphas = np.linspace(0, F, grid)
        W1, W2 = [], []
        for a in alphas:
            w1, x1 = W_linf(n, S_all, v, V, p, min(a, F * (1 - 1e-9)))
            anchors_bad += not anchor_check(n, S_all, v, V, p, min(a, F * (1 - 1e-9)), x1)
            W1.append(w1)
            W2.append(W_quad(n, S_all, v, V, p, min(a, F * (1 - 1e-9)), x1))
        for name, W, tol in (("linf", np.array(W1), 1e-9), ("quad", np.array(W2), 1e-7)):
            worst_incr[name] = max(worst_incr[name], float(np.max(np.diff(W))))
            worst_conc[name] = max(worst_conc[name], float(np.max(W[:-2] - 2 * W[1:-1] + W[2:])))
            if W[-1] < W[0] - 1e-6:
                strict[name] += 1
                if name == "quad" and n == 3 and example is None:
                    example = dict(n=n, v={"".join(str(i + 1) for i in S): round(v[S], 6) for S in S_all}, V=V,
                                   p=[float(t) for t in p], F=F, alphas=[float(a) for a in alphas[::5]],
                                   W_quad=[float(t) for t in np.array(W2)[::5]])
    out.update(games_with_budget_strictly_between_0_and_1=with_room,
               max_increase_of_W_between_grid_points=worst_incr, max_second_difference_of_W=worst_conc,
               games_with_W_at_F_below_W_at_0=strict, mixes_failing_the_direct_definition=int(anchors_bad),
               example_three_members=example, seconds=round(time.time() - t0, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
