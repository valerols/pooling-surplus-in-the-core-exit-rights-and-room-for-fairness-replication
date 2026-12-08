"""Brute-force checks of Theorem A (the band), the affine-hull criterion for F > 0 and the core cube.

Independent of nbcore.py except for one comparison column. For every random small game:

  F_bisect  largest alpha with some stable r and (1 - alpha) r + alpha p stable (bisection on feasibility LPs)
  F_lp      the one-shot LP: min beta s.t. y(S) >= beta v(S), y(S) - beta p(S) >= v(S) - p(S), y(N) = beta V
  F_nbcore  needs_budget_bruteforce from nbcore.py (second opinion)

and checks, for several stable anchors r (the market split, core vertices, the core centre of a random direction):
  A(a)  alpha_bar(r) from the closed form equals the largest alpha with r + alpha (p - r) stable, and <= F
  A(b)  rho(r)/g(r) <= alpha_bar(r)
  pivot F * sum|p - r| <= 2 Pi and F * max|p - r| <= Pi
  aff   F > 0 exactly when p(S) = v(S) for every group held to its value on the whole core
  cube  if rho*(r) = min_S slack/k(S) > 0, every r + y with y(N) = 0 and |y_i| <= rho* is stable
  slack in two-sided markets, the slack at the market split is the trade across the boundary (Lemma slack)

Run: python checks/check_band_affhull.py [n_games]   (about a minute for the default)
Prints counts and the worst violation of each check. Integer positions keep group values exact.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TOL = 1e-7


def masks(n):
    return np.array([[(m >> i) & 1 for i in range(n)] for m in range(1, 2 ** n - 1)], dtype=float)


def market_values(Z, M):
    pos, neg = np.maximum(Z, 0), np.maximum(-Z, 0)
    return np.minimum(M @ pos, M @ neg).sum(1)


def core_lp(M, v, V, n, c):
    """Maximize c.x over the core. Returns (x, value) or (None, None) if the core is empty."""
    res = linprog(-c, A_ub=-M, b_ub=-v, A_eq=np.ones((1, n)), b_eq=[V], bounds=[(None, None)] * n, method="highs")
    if res.status != 0:
        return None, None
    return res.x, -res.fun


def in_core(x, M, v, V):
    return abs(x.sum() - V) <= TOL * max(1, V) and np.all(M @ x >= v - TOL * max(1, V))


def F_bisect(M, v, V, p, n):
    def feasible(a):
        A = np.vstack([-M, -(1 - a) * M])
        b = np.concatenate([-v, -(v - a * (M @ p))])
        res = linprog(np.zeros(n), A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[V], bounds=[(None, None)] * n,
                      method="highs", options={"primal_feasibility_tolerance": 1e-10,
                                               "dual_feasibility_tolerance": 1e-10})
        return res.status == 0
    if not feasible(0.0):
        return None
    if feasible(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    return lo


def F_lp(M, v, V, p, n):
    k = M.shape[0]
    c = np.r_[np.zeros(n), 1.0]
    A1 = np.hstack([-M, v[:, None]])
    A2 = np.hstack([-M, (M @ p)[:, None]])
    A = np.vstack([A1, A2])
    b = np.r_[np.zeros(k), M @ p - v]
    Aeq = np.r_[np.ones(n), -V][None, :]
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[0.0], bounds=[(None, None)] * n + [(0, 1)], method="highs")
    return None if res.status != 0 else 1 - res.x[-1]


def alpha_bar_formula(r, M, v, p):
    rS, pS = M @ r, M @ p
    slack = rS - v
    sel = rS > pS + 1e-12
    if not sel.any():
        return 1.0
    return min(1.0, float(np.min(slack[sel] / (rS[sel] - pS[sel]))))


def alpha_bar_direct(r, M, v, V, p):
    """Largest alpha with r + alpha (p - r) stable, by bisection with a tight tolerance (1e-11 of V)."""
    def stable(x):
        return np.all(M @ x >= v - 1e-11 * max(1, V))
    lo, hi = 0.0, 1.0
    if stable(r + (p - r)):
        return 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stable(r + mid * (p - r)) else (lo, mid)
    return lo


def deepest_point(M, v, V, n):
    """Stable split maximizing the cut constant min_S (x(S) - v(S)) / k(S): an interior anchor when the core is full."""
    k = np.minimum(M.sum(1), n - M.sum(1))
    c = np.r_[np.zeros(n), -1.0]
    A = np.hstack([-M, k[:, None]])
    res = linprog(c, A_ub=A, b_ub=-v, A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[V],
                  bounds=[(None, None)] * n + [(None, None)], method="highs")
    return (res.x[:n], res.x[-1]) if res.status == 0 else (None, None)


def implicit_equalities(M, v, V, n):
    """Groups S with max_{x in core} x(S) = v(S): the core holds them to their stand-alone value."""
    out = []
    for j in range(M.shape[0]):
        _, val = core_lp(M, v, V, n, M[j])
        if val is not None and val <= v[j] + 1e-7 * max(1, V):
            out.append(j)
    return out


def random_game(rng, kind, n):
    if kind == "smooth":
        T = int(rng.integers(1, 7))
        Z = rng.integers(-4, 5, size=(n, T)).astype(float)
    elif kind == "glove":
        T = int(rng.integers(1, 9))
        Z = rng.choice([-1.0, 1.0], size=(n, T))
    elif kind == "mirror":
        T = int(rng.integers(1, 5))
        h = n // 2
        sgn = rng.choice([-1.0, 1.0], size=T)
        Z = rng.integers(-3, 4, size=(n, T)).astype(float)
        for t in range(T):
            for part in (range(h), range(h, n)):
                s = sum(Z[i, t] for i in part)
                if s * sgn[t] <= 0:
                    i0 = list(part)[0]
                    Z[i0, t] += sgn[t] * (abs(s) + 1)
    else:
        raise ValueError(kind)
    return Z


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    rng = np.random.default_rng(20261018)
    try:
        import nbcore
    except Exception:
        nbcore = None
    worst = {k: 0.0 for k in ["F_bisect-F_lp", "F_lp-F_nbcore", "A(a) formula-direct", "A(a) alpha>F",
                              "A(b) rho/g>alpha", "pivot sum", "pivot max", "cube", "slack identity"]}
    counts = {"games": 0, "aff agree": 0, "aff disagree": 0, "flat cores": 0, "p in aff (flat)": 0, "cube tests": 0}
    disagreements = []
    for gi in range(n_games):
        kind = ["smooth", "glove", "mirror"][gi % 3]
        n = int(rng.integers(3, 7))
        Z = random_game(rng, kind, n)
        M = masks(n)
        v = market_values(Z, M)
        V = float(market_values(Z, np.ones((1, n)))[0])
        if V <= 0:
            continue
        x0, _ = core_lp(M, v, V, n, np.zeros(n))
        if x0 is None:
            raise AssertionError("market games have nonempty cores")
        imp = implicit_equalities(M, v, V, n)
        flat = len(imp) > 0
        counts["flat cores"] += flat
        targets = [V * (w := rng.uniform(0.5, 2.0, n)) / w.sum()]
        if flat:
            a1, _ = core_lp(M, v, V, n, rng.normal(size=n))
            a2, _ = core_lp(M, v, V, n, rng.normal(size=n))
            if np.abs(a1 - a2).sum() > 1e-6:
                targets.append(a1 + 1.7 * (a2 - a1))
        pos, neg = np.maximum(Z, 0), np.maximum(-Z, 0)
        DN = Z.sum(0)
        xstar = np.where(DN[None, :] < 0, pos, np.where(DN[None, :] > 0, neg, 0)).sum(1)
        for p in targets:
            counts["games"] += 1
            fb, fl = F_bisect(M, v, V, p, n), F_lp(M, v, V, p, n)
            worst["F_bisect-F_lp"] = max(worst["F_bisect-F_lp"], abs(fb - fl))
            if nbcore is not None and np.all(p >= 0):
                g = nbcore.Game(Z)
                if g.n == n:
                    fn = nbcore.needs_budget_bruteforce(g, p / V, p=p)
                    worst["F_lp-F_nbcore"] = max(worst["F_lp-F_nbcore"], abs(fl - fn))
            F = fl
            in_aff = all(abs((M[j] @ p) - v[j]) <= 1e-6 * max(1, V) for j in imp)
            if flat and in_aff:
                counts["p in aff (flat)"] += 1
            if (F > 1e-6) == in_aff:
                counts["aff agree"] += 1
            else:
                counts["aff disagree"] += 1
                disagreements.append((kind, n, F, in_aff))
            Mi = V - market_values(Z, 1 - np.eye(n))
            Pi = float(Mi.sum() - V)
            anchors = []
            if DN.all() and in_core(xstar, M, v, V):
                anchors.append(xstar)
            for _ in range(3):
                x, _ = core_lp(M, v, V, n, rng.normal(size=n))
                anchors.append(x)
            xd, td = deepest_point(M, v, V, n)
            if xd is not None:
                anchors.append(xd)
                worst.setdefault("deepest>0 vs not flat", 0.0)
                if (td > 1e-9) == flat:
                    worst["deepest>0 vs not flat"] = 1.0
            for r in anchors:
                if np.abs(p - r).sum() < 1e-9:
                    continue
                af, ad = alpha_bar_formula(r, M, v, p), alpha_bar_direct(r, M, v, V, p)
                worst["A(a) formula-direct"] = max(worst["A(a) formula-direct"], abs(af - ad))
                worst["A(a) alpha>F"] = max(worst["A(a) alpha>F"], af - F)
                slack = M @ r - v
                k = np.minimum(M.sum(1), n - M.sum(1))
                sel = (M @ r) > (M @ p) + 1e-12
                rho = float(np.min(slack[sel] / k[sel])) if sel.any() else np.inf
                gr = float(np.abs(p - r).max())
                worst["A(b) rho/g>alpha"] = max(worst["A(b) rho/g>alpha"], min(1.0, rho / gr) - af)
                worst["pivot sum"] = max(worst["pivot sum"], F * np.abs(p - r).sum() - 2 * Pi)
                worst["pivot max"] = max(worst["pivot max"], F * gr - Pi)
                rho_all = float(np.min(slack / k))
                if rho_all > 1e-9:
                    counts["cube tests"] += 1
                    for corner in itertools.product([-1.0, 1.0], repeat=n):
                        y = np.array(corner) * rho_all
                        y -= y.mean()
                        if np.abs(y).max() > rho_all + 1e-12:
                            y *= rho_all / np.abs(y).max()
                        worst["cube"] = max(worst["cube"], float(np.max(v - M @ (r + y))))
        if DN.all():
            ident = np.where((M @ Z) * DN[None, :] < 0, np.abs(M @ Z), 0).sum(1)
            worst["slack identity"] = max(worst["slack identity"], float(np.abs((M @ xstar - v) - ident).max()))
    print("counts:", counts)
    for k, val in worst.items():
        print(f"  worst {k:22s} {val: .3e}   ({'ok' if val <= 1e-6 else 'VIOLATION'})")
    if disagreements:
        print("affine-hull disagreements (kind, n, F, p in aff):", disagreements[:10])


if __name__ == "__main__":
    main()
