"""Numerical checks for the slack floor of glove games (Theorem 14 (thm:glovefloor), Appendix C.4 (app:threshold)), in the
scan's glove model: a member owns one unit of supply in market t with probability clip(a_t + het q_i, 0, 1),
a_t ~ U(0, 1), and one unit of demand otherwise, het = 0.6, types q_i ~ U(-1/2, 1/2).

1. Exact mean slack per market, n E iota_t(S) / side(S), for n = 20, 80, 320 and groups of five sizes. Given the shock,
   the group's and the others' net positions X and Y are independent, and
     E[iota | a] = sum_{x>0} x [P(Y < -x) + P(Y = -x)/2] P(X = x) + sum_{x<0} |x| [P(Y > -x) + P(Y = -x)/2] P(X = x),
   with the pmfs computed exactly (Poisson binomial recursion) and the shock integrated by 8-point Gauss-Legendre
   quadrature on the pieces between the kinks of the clipped probabilities. For each size the worst of several groups
   is kept: the members of lowest type, of highest type, of middle type, half lowest and half highest, and 20 random
   groups (4 for n = 320).
2. The count at the grand coalition's balance (Lemma 34 (lem:glovecount)): Z = 2 k_D - d, where D is the smaller side, d = |D| and
   k_D the number of its members among the n/2 smallest thresholds. Monte Carlo in the threshold representation
   (tau_i uniform on (-het q_i, 1 - het q_i)): Var Z / d stays above a constant and E|Z - EZ|^3 / d^{3/2} below one.
3. The derivative identity (Lemma 33 (lem:glovelocal)): d/da P(K >= r) = sum_i pi_i'(a) P(K_{-i} = r - 1), and
   P(K = r) >= (pi0 / (m Lambda)) d/da P(K >= r), by finite differences.
4. The slack collected by the construction of Lemma 35 (lem:gloveslack), Y_t, for random groups (the hard case), by Monte
   Carlo over thresholds with the shock integrated exactly: n E Y_t / side and the ratio n mu1^2 / (sqrt(side) mu2),
   which the count of cuts needs, stay bounded below as n grows.

Seeds: types default_rng([20261019, n, 60, 1]); random groups default_rng([20261019, n, 60, 2]); Monte Carlo
default_rng([20261019, n, d, 3]) and default_rng([20261019, n, d, 4]).
Run: python checks/check_glove_floor.py   (about three minutes)
Out: ../results/glove_floor.json and ../theory/glove-floor-data.tex (macros, do not edit by hand)
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MASTER, HET = 20261019, 0.6
GL_X, GL_W = np.polynomial.legendre.leggauss(8)


def pb_pmf(p):
    """Pmf of a sum of independent Bernoulli(p_i)."""
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for k, pi in enumerate(p, start=1):
        pmf[1:k + 1] = pmf[1:k + 1] * (1 - pi) + pmf[0:k] * pi
        pmf[0] *= (1 - pi)
    return pmf


def slack_given_a(pS, pQ):
    """E[iota | a] and E[iota^2 | a] for the group with seller probabilities pS against the others pQ."""
    s, j = len(pS), len(pQ)
    fX, fY = pb_pmf(pS), pb_pmf(pQ)
    x = 2 * np.arange(s + 1) - s
    cY = np.concatenate([[0.0], np.cumsum(fY)])
    kq = (j - x) / 2
    integer = (kq == np.floor(kq)) & (kq >= 0) & (kq <= j)
    p_eq = np.where(integer, fY[np.clip(kq, 0, j).astype(int)], 0.0)
    p_lt = cY[np.clip(np.ceil(kq), 0, j + 1).astype(int)]
    p_gt = 1 - cY[np.clip(np.floor(kq) + 1, 0, j + 1).astype(int)]
    pos, neg = x > 0, x < 0
    m1 = (np.sum(fX[pos] * x[pos] * (p_lt[pos] + p_eq[pos] / 2))
          + np.sum(fX[neg] * -x[neg] * (p_gt[neg] + p_eq[neg] / 2)))
    m2 = (np.sum(fX[pos] * x[pos] ** 2 * (p_lt[pos] + p_eq[pos] / 4))
          + np.sum(fX[neg] * x[neg] ** 2 * (p_gt[neg] + p_eq[neg] / 4)))
    return float(m1), float(m2)


def exact_slack(q, S):
    n = len(q)
    b = HET * q
    mask = np.zeros(n, bool)
    mask[S] = True
    kinks = sorted({0.0, 1.0} | {float(v) for v in np.concatenate([-b, 1 - b]) if 0 < v < 1})
    m1 = m2 = 0.0
    for lo, hi in zip(kinks[:-1], kinks[1:]):
        for xg, wg in zip(GL_X, GL_W):
            a = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo)
            p = np.clip(a + b, 0, 1)
            e1, e2 = slack_given_a(p[mask], p[~mask])
            m1 += 0.5 * (hi - lo) * wg * e1
            m2 += 0.5 * (hi - lo) * wg * e2
    return m1, m2


def groups(q, s, rng):
    order = np.argsort(q)
    n = len(q)
    out = [order[:s], order[-s:], order[(n - s) // 2:(n - s) // 2 + s],
           np.concatenate([order[:s // 2], order[n - (s - s // 2):]])]
    out += [rng.choice(n, s, replace=False) for _ in range(20 if n <= 80 else 4)]
    return out


def floor_curves():
    res = {}
    for n in (20, 80, 320):
        q = np.random.default_rng([MASTER, n, 60, 1]).uniform(-0.5, 0.5, n)
        rg = np.random.default_rng([MASTER, n, 60, 2])
        pts = []
        for s in (1, n // 4, n // 2, 3 * n // 4, n - 1):
            side = min(s, n - s)
            vals = [exact_slack(q, S)[0] * n / side for S in groups(q, s, rg)]
            pts.append((s / n, min(vals)))
            print(f"  n = {n:3d}, |S| = {s:3d}: worst n E iota / side = {min(vals):.3f} (best {max(vals):.3f})",
                  flush=True)
        res[n] = pts
    return res


def thresholds(q, rng, reps):
    b = HET * q
    return rng.uniform(0, 1, (reps, len(q))) - b


def count_moments(n, d, reps=20000):
    q = np.random.default_rng([MASTER, n, 60, 1]).uniform(-0.5, 0.5, n)
    out = {}
    for name, D in (("lowest", np.argsort(q)[:d]), ("highest", np.argsort(q)[-d:])):
        tau = thresholds(q, np.random.default_rng([MASTER, n, d, 3]), reps)
        lower = np.argsort(tau, axis=1)[:, : n // 2]
        inD = np.isin(lower, D).sum(1)
        Z = 2 * inD - d
        out[name] = (float(Z.var() / d), float(np.mean(np.abs(Z - Z.mean()) ** 3) / d ** 1.5))
    return out


def derivative_identity():
    rng = np.random.default_rng([MASTER, 0, 0, 5])
    worst_id, worst_ratio = 0.0, np.inf
    for _ in range(200):
        m = int(rng.integers(5, 60))
        b = HET * rng.uniform(-0.5, 0.5, m)
        a, h = rng.uniform(0.35, 0.65), 1e-6
        p = lambda aa: np.clip(aa + b, 0, 1)
        r = int(rng.integers(1, m + 1))
        tail = lambda aa: pb_pmf(p(aa))[r:].sum()
        deriv = (tail(a + h) - tail(a - h)) / (2 * h)
        dp = ((p(a + h) - p(a - h)) / (2 * h))
        ident = sum(dp[i] * pb_pmf(np.delete(p(a), i))[r - 1] for i in range(m))
        worst_id = max(worst_id, abs(deriv - ident))
        pi0 = min(p(a).min(), 1 - p(a).max())
        if ident > 1e-12:
            worst_ratio = min(worst_ratio, pb_pmf(p(a))[r] / (pi0 / (m * 1.0) * ident))
    return worst_id, worst_ratio


def construction(n, d, reps=20000, large=False):
    """E Y_t and E Y_t^2 for the construction of Lemma 35 (lem:gloveslack), with D a random group of d members (D = S, or
    D = Q when large), the hard case in which D's net position at balance is of order sqrt(d). Given the thresholds, Y_t = iota(a_t) on R = [a1, a1 + h1] or [a0 - h0, a0), so
    E[Y_t | tau] and E[Y_t^2 | tau] are integrals of a step function over R (the shock is uniform on [0, 1])."""
    q = np.random.default_rng([MASTER, n, 60, 1]).uniform(-0.5, 0.5, n)
    rng = np.random.default_rng([MASTER, n, d, 4])
    D = rng.choice(n, d, replace=False)
    S = np.setdiff1d(np.arange(n), D) if large else D
    s = len(S)
    eta = 0.05 / 8
    inS = np.zeros(n, bool)
    inS[S] = True
    m1 = m2 = 0.0
    for _ in range(reps):
        tau = rng.uniform(0, 1, n) - HET * q
        order = np.sort(tau)
        a0, a1 = order[n // 2 - 1], order[n // 2]
        tS = np.sort(tau[inS])
        x1 = 2 * int(np.sum(tS <= a1)) - s
        if x1 <= -2:
            h = eta * abs(x1) / s
            pts = [a1] + [t for t in tS if a1 < t < a1 + h] + [a1 + h]
            for k in range(len(pts) - 1):
                xv = x1 + 2 * k
                if xv < 0:
                    w = min(pts[k + 1], 1) - max(pts[k], 0)
                    if w > 0:
                        m1 += w * (-xv)
                        m2 += w * xv * xv
        x0 = 2 * int(np.sum(tS < a0)) - s
        if x0 >= 2:
            h = eta * x0 / s
            pts = [a0] + [t for t in tS[::-1] if a0 - h < t < a0] + [a0 - h]
            for k in range(len(pts) - 1):
                xv = x0 - 2 * k
                if xv > 0:
                    w = min(pts[k], 1) - max(pts[k + 1], 0)
                    if w > 0:
                        m1 += w * xv
                        m2 += w * xv * xv
    mu1, mu2 = m1 / reps, m2 / reps
    side = min(s, n - s)
    return mu1 * n / side, (mu1 ** 2 / mu2 * n / math.sqrt(side)) if mu2 > 0 else float("nan")


def main():
    print("1. exact mean slack per market, glove model of the scan, het = 0.6")
    curves = floor_curves()
    gmin = min(y for pts in curves.values() for _, y in pts)
    print(f"   smallest n E iota / side: {gmin:.3f}")
    print("2. the count at the grand coalition's balance: Var Z / d and E|Z - EZ|^3 / d^1.5")
    cm = {}
    for n in (40, 160, 640):
        for d in sorted({4, n // 8, n // 4, n // 2}):
            r = count_moments(n, d)
            cm[f"{n},{d}"] = r
            print(f"   n = {n:3d}, d = {d:3d}: " + ", ".join(f"{k}: {v[0]:.3f}, {v[1]:.3f}" for k, v in r.items()))
    vmin = min(v[0] for r in cm.values() for v in r.values())
    tmax = max(v[1] for r in cm.values() for v in r.values())
    print(f"   smallest Var Z / d = {vmin:.3f}, largest third moment ratio = {tmax:.3f}")
    wid, wrat = derivative_identity()
    print(f"3. derivative identity: largest error {wid:.2e}; smallest P(K = r) / ((pi0/m) d/da P(K >= r)) = {wrat:.3f}"
          f" (must be >= 1)")
    print("4. the construction Y_t: n E Y / side and n mu1^2 / (sqrt(side) mu2)")
    con = {}
    for n in (40, 160, 640):
        for d, large in ((n // 8, False), (n // 2, False), (n // 8, True), (4, True)):
            v = construction(n, d, reps=20000, large=large)
            con[f"{n},{d},{large}"] = v
            print(f"   n = {n:3d}, side = {d:3d}, {'large group' if large else 'small group'}: "
                  f"{v[0]:.3f}, {v[1]:.3f}", flush=True)
    out = dict(curves={str(k): v for k, v in curves.items()}, count_moments=cm, derivative=(wid, wrat),
               construction=con, floor_min=gmin)
    (ROOT / "results" / "glove_floor.json").write_text(json.dumps(out, indent=1))
    coords = lambda pts: " ".join(f"({x:.4g},{y:.4g})" for x, y in pts)
    mac = {"glovefloortwenty": coords(curves[20]), "gloveflooreighty": coords(curves[80]),
           "glovefloorthreetwenty": coords(curves[320]), "glovefloormin": "%.2f" % gmin,
           "glovevarmin": "%.2f" % vmin, "glovethirdmax": "%.2f" % tmax}
    with open(ROOT / "theory" / "glove-floor-data.tex", "w") as fh:
        fh.write("% generated by code/checks/check_glove_floor.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print("macros:", {k: v for k, v in mac.items() if "floor" not in k or k == "glovefloormin"})


if __name__ == "__main__":
    main()
