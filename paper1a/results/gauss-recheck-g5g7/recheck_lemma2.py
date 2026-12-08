"""Independent check g5g7: a falsification test of Lemma 2 of a working note (the convex reference game), general weights.

Master seed 20261124 (numpy default_rng([20261124, i]) for instance i, written into the output for each failure).
Inputs are drawn so that every hypothesis of Lemma 2(c) holds (no instance is skipped):
n in [3, 400] (or [3, 9] for the exact part), weights of four kinds (uniform, two-point, U-shaped, a small block of high weights) with
ratio omega = max/min, mu = MAD_n > 0, kappa in (0, 1], eps in [0, 1/2], c0 > 0, a >= kappa c0 / 2, and
1 <= s0 <= min(n/2, kappa mu n/(8 omega)) (n is raised until this range is nonempty). Adversarial corners
(kappa = 1, eps = 1/2, s0 at its largest, a at its least) are mixed in.
For each instance: U from Equation 3 (eq:U), by size t (the ratio falls as G(Q) rises, so the t largest weights attain the
minimum of each size), and the checks of (c) and (d). For n <= 9 (where the condition of (c) cannot hold, since it needs n >= 16) the budget is computed by a linear program over all
2^n - 2 coalitions with no symmetry assumed and compared with U (Lemma 143 (lem:convexU)) and with the bounds.
Output: recheck_lemma2.txt
"""
import itertools, math, sys
import numpy as np
from scipy.optimize import linprog

MASTER = 20261124

def draw(rng, nmax):
    kind = rng.integers(4)
    for _try in range(100000):
        n = int(rng.integers(3, nmax + 1))
        omega_t = 1 + rng.random() * 5
        if kind == 0: w = 1 + (omega_t - 1) * rng.random(n)
        elif kind == 1: w = np.where(rng.random(n) < rng.random(), omega_t, 1.0)
        elif kind == 2: w = 1 + (omega_t - 1) * rng.beta(0.3, 0.3, n)
        else: w = np.ones(n); w[: max(1, int(n * rng.random() * 0.2))] = omega_t
        if w.max() == w.min(): continue
        omega = w.max() / w.min(); wbar = w.mean(); mu = float(np.abs(w / wbar - 1).mean())
        corner = rng.random() < 0.25
        kappa = 1.0 if corner else float(rng.random() * 0.999 + 0.001)
        smax = min(n / 2, kappa * mu * n / (8 * omega))
        if nmax <= 9:
            smax = 1.0
        if smax < 1:
            continue
        s0 = int(math.floor(smax)) if corner else int(rng.integers(1, int(math.floor(smax)) + 1))
        eps = 0.5 if corner else float(rng.random() * 0.5)
        c0 = float(np.exp(rng.normal()))
        a = kappa * c0 / 2 * (1.0 if corner else float(1 + np.exp(rng.normal())))
        return n, w, omega, mu, kappa, s0, eps, c0, a

def phibar(n, kappa, s0, eps, c0):
    s = np.arange(n + 1); b = kappa / (2 * s0)
    return c0 * np.minimum(b * s, (1 - eps) * (1 - s / n))

def U_by_size(n, w, a, ph):
    W = w.sum(); dev = np.sort(w / W - 1 / n)[::-1]; G = np.cumsum(dev)
    U = 1.0
    for t in range(1, n):
        num = ph[t] + ph[n - t]; z = n * a * G[t - 1]
        if z > ph[n - t]:
            U = min(U, num / (z + ph[t]))
    return U

def lp_budget(n, w, a, ph):
    W = w.sum(); p = a * n * w / W
    subs = [S for r in range(1, n) for S in itertools.combinations(range(n), r)]
    A, b = [], []
    for S in subs:
        row = np.zeros(n); row[list(S)] = 1; u = a * len(S) - ph[len(S)]; pS = p[list(S)].sum()
        A.append(np.r_[-row, -u]); b.append(-u)
        A.append(np.r_[-row, -pS]); b.append(-u)
    V = a * n
    res = linprog(np.r_[np.zeros(n), -1], A_ub=np.array(A), b_ub=np.array(b), A_eq=[np.r_[np.ones(n), V]], b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    assert res.status == 0
    return float(res.x[-1])

def main():
    out, fails = [], []
    worst_lo, worst_hi, worst_d = np.inf, 0.0, np.inf
    N1, N2 = int(sys.argv[2]) if len(sys.argv) > 2 else 20000, int(sys.argv[3]) if len(sys.argv) > 3 else 600
    for i in range(N1 + N2):
        rng = np.random.default_rng([MASTER, i])
        n, w, omega, mu, kappa, s0, eps, c0, a = draw(rng, 400 if i < N1 else 9)
        ph = phibar(n, kappa, s0, eps, c0)
        U = U_by_size(n, w, a, ph)
        if i >= N1:
            F = lp_budget(n, w, a, ph)
            if abs(F - U) > 1e-7: fails.append(("lp", i, F, U))
            continue
        lo = 2 * c0 * (1 - eps) / (n * a * mu + 2 * c0)
        if U < lo * (1 - 1e-12): fails.append(("lower", i))
        worst_lo = min(worst_lo, U / lo)
        if n * a * mu >= 2 * c0:
            hi = 2 * c0 * (1 - eps) / (n * a * mu)
            if U > hi * (1 + 1e-12): fails.append(("upper", i))
            worst_hi = max(worst_hi, U / hi)
        s = np.arange(1, n)
        dmin = float((ph[1:n] / (c0 * (1 - eps) * np.minimum(s, n - s) / n)).min())
        if dmin < 1 - 1e-12: fails.append(("d", i))
        worst_d = min(worst_d, dmin)
    out.append("instances: %d with n <= 400 and %d with n <= 9 (exact LP of the budget over all coalitions against U, which tests lem:convexU as applied, i.e. the convexity of the reference game; the condition of (c) needs n >= 16, so (c) and (d) are tested on the first set only); none skipped" % (N1, N2))
    out.append("least U / lower bound of (c): %.6f" % worst_lo)
    out.append("largest U / upper bound of (c) (where n a mu >= 2 c0): %.6f" % worst_hi)
    out.append("least phibar / (c0 (1-eps) side/n), part (d): %.6f" % worst_d)
    out.append("failures: %d %s" % (len(fails), fails[:10]))
    open(sys.argv[1] if len(sys.argv) > 1 else "recheck_lemma2.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))

if __name__ == "__main__":
    main()
