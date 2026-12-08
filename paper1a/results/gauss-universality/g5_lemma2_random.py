"""G5 check 3: Lemma 2 of a working note on random inputs with general needs weights.

Master seed 20261123; instance i of part 1 uses default_rng([20261123, 51, i]), of part 2 default_rng([20261123, 52, i]).

Part 1 (20000 instances). Random n in [3, 400], weights with ratio at most omega (omega random in (1, 6]), random
a, c0, kappa, eps, and s0 the largest integer allowed by Lemma 2(c) (or a smaller random one). phibar and ubar as in
the lemma. The single-coalition bound U of ubar is computed exactly (for each size, the coalition of the largest
weights is the binding one because the game is symmetric) and compared with
  lower = 2 c0 (1 - eps) / (n a mu + 2 c0),   upper = 2 c0 (1 - eps) / (n a mu)  (when n a mu >= 2 c0),
and (d): phibar(s) >= c0 (1 - eps) min(s, n - s) / n.  Instances whose random draw violates a hypothesis of the lemma
(s0 >= 1, s0 <= n/2, s0 <= kappa mu n / (8 omega)) are skipped and counted.
Part 2 (300 instances, n in [4, 9]). The budget of ubar for the same kind of random weights is computed by a linear
program over all 2^n - 2 coalitions (no symmetry assumed) and compared with U (Lemma 143 (lem:convexU)).
A failure of part 1 would detect an error in the case analysis of Lemma 2(c) for weights that are not two-level.
A failure of part 2 would detect that ubar is not convex or that U was computed wrongly.
Output: g5_lemma2_random.txt.
"""
import math, os
import numpy as np
from scipy.optimize import linprog
MASTER = 20261123

def make(rng, n):
    omega = 1 + 5 * rng.random()
    kind = rng.integers(0, 3)
    if kind == 0:
        w = 1 + (omega - 1) * rng.random(n)
    elif kind == 1:
        w = np.where(rng.random(n) < rng.uniform(0.05, 0.95), omega, 1.0)
    else:
        w = 1 + (omega - 1) * rng.beta(0.3, 0.3, n)
    w[0] = 1.0; w[1] = max(w[1], 1.0 + 0.5 * (omega - 1))
    wbar = w.mean(); mu = float(np.abs(w / wbar - 1).mean())
    om = float(w.max() / w.min())
    c0 = math.exp(rng.uniform(-3, 2)); kappa = rng.uniform(0.02, 1.0); eps = rng.uniform(0, 0.5)
    a = kappa * c0 / 2 * math.exp(rng.uniform(0, 4))
    smax = int(math.floor(kappa * mu * n / (8 * om)))
    return w, mu, om, c0, kappa, eps, a, smax

def U_general(n, a, phib, w):
    ws = np.sort(w)[::-1]; W = w.sum(); cw = np.cumsum(ws)
    best = 1.0
    for t in range(1, n):
        G = cw[t - 1] / W - t / n
        if n * a * G > phib[n - t]:
            best = min(best, (phib[t] + phib[n - t]) / (n * a * G + phib[t]))
    return best

lines = []
skipped = done = bad = 0; worst_lo = 1e9; worst_hi = 0.0
for i in range(20000):
    rng = np.random.default_rng([MASTER, 51, i])
    n = int(rng.integers(3, 401))
    w, mu, om, c0, kappa, eps, a, smax = make(rng, n)
    if smax < 1 or mu <= 0:
        skipped += 1; continue
    s0 = smax if rng.random() < 0.5 else int(rng.integers(1, smax + 1))
    if s0 > n / 2:
        skipped += 1; continue
    b = kappa / (2 * s0)
    sa = np.arange(n + 1)
    phib = c0 * np.minimum(b * sa, (1 - eps) * (1 - sa / n))
    U = U_general(n, a, phib, w)
    lower = 2 * c0 * (1 - eps) / (n * a * mu + 2 * c0)
    ok = U >= lower * (1 - 1e-12)
    worst_lo = min(worst_lo, U / lower)
    if n * a * mu >= 2 * c0:
        upper = 2 * c0 * (1 - eps) / (n * a * mu)
        ok = ok and U <= upper * (1 + 1e-12)
        worst_hi = max(worst_hi, U / upper)
    side = np.minimum(sa, n - sa)[1:n]
    ok = ok and bool((phib[1:n] >= c0 * (1 - eps) * side / n * (1 - 1e-12)).all())
    done += 1; bad += (not ok)
lines.append("part 1: instances 20000, skipped (hypotheses not met) %d, checked %d, failures %d" % (skipped, done, bad))
lines.append("part 1: least U/lower %.6f (must be at least 1), largest U/upper %.6f (must be at most 1)" % (worst_lo, worst_hi))

bad2 = done2 = 0; maxdiff = 0.0
for i in range(300):
    rng = np.random.default_rng([MASTER, 52, i])
    n = int(rng.integers(4, 10))
    w, mu, om, c0, kappa, eps, a, smax = make(rng, n)
    s0 = max(1, min(smax, n // 2))
    b = kappa / (2 * s0)
    sa = np.arange(n + 1)
    phib = c0 * np.minimum(b * sa, (1 - eps) * (1 - sa / n))
    ub = sa * a - phib
    U = U_general(n, a, phib, w)
    idx = np.arange(1, (1 << n) - 1)
    B = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    sz = B.sum(axis=1).astype(int); vS = ub[sz]; p = n * a * w / w.sum(); pS = B @ p
    A_ub = np.vstack([np.column_stack([-B, -vS]), np.column_stack([-B, -pS])]); b_ub = np.concatenate([-vS, -vS])
    res = linprog(c=np.r_[np.zeros(n), -1.0], A_ub=A_ub, b_ub=b_ub, A_eq=np.r_[np.ones(n), n * a][None, :], b_eq=[n * a],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    F = res.x[-1]
    done2 += 1; maxdiff = max(maxdiff, abs(F - U)); bad2 += (abs(F - U) > 1e-7)
lines.append("part 2: instances %d, failures %d, largest |F - U| %.2e" % (done2, bad2, maxdiff))
print("\n".join(lines))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "g5_lemma2_random.txt"), "w").write("\n".join(lines) + "\n")
