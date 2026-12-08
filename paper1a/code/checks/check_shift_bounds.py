"""Checks of the inequalities that extend Proposition 30 (prop:mirror) to arbitrary types (Appendix D.2.1 (app:mirror), Step 2).

With pairs of neighbouring types, a cut's sum has mean d = delta_u/(sigma sqrt n), |d| <= 2 beta/(sigma sqrt n).
  (1) tilt bound:      P(|X + d| <= k) >= exp(-d^2/2) P(|X| <= k)                       for all k > 0, all d
  (2) second order:    P(|X + d| <= k) >= P(|X| <= k) - d^2 (k + 1) phi(k - 1)          for k >= 1, |d| <= 1
  (3) the constant:    max over k >= 1 of (k + 1) phi(k - 1) <= 0.9
  (4) Anderson:        P(|X1 + d| <= k, |X2 + e| <= k) <= P(|X1| <= k, |X2| <= k)       bivariate normal, corr r
  (5) J4 = 1 + (4 / P(1)) (phi(0) + 1), the integral of omega used in Step 4.
Grids are deterministic; (4) also uses random points from numpy.random.default_rng([20261019, 11]).
Run: python checks/check_shift_bounds.py   (seconds)
"""
import math

import numpy as np
from scipy import special, stats

P = lambda k, d=0.0: special.ndtr(k - d) - special.ndtr(-k - d)
phi = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def main():
    ks = np.concatenate([np.geomspace(1e-4, 1, 200), np.linspace(1, 9, 400)])
    ds = np.linspace(-1, 1, 201)
    K, D = np.meshgrid(ks, ds)
    v1 = (P(K, D) - np.exp(-D ** 2 / 2) * P(K)).min()
    K1, D1 = np.meshgrid(ks[ks >= 1], ds)
    v2 = (P(K1, D1) - (P(K1) - D1 ** 2 * (K1 + 1) * phi(K1 - 1))).min()
    kk = np.linspace(1, 10, 100001)
    m3 = ((kk + 1) * phi(kk - 1)).max()
    rng = np.random.default_rng([20261019, 11])
    worst4 = -1.0
    for _ in range(3000):
        k = rng.uniform(0.05, 4); r = rng.uniform(-0.98, 0.98); d, e = rng.uniform(-1, 1, 2)
        cov = [[1, r], [r, 1]]
        def sq(cx, cy):
            mvn = stats.multivariate_normal(mean=[-cx, -cy], cov=cov)
            return (mvn.cdf([k, k]) - mvn.cdf([-k, k]) - mvn.cdf([k, -k]) + mvn.cdf([-k, -k]))
        worst4 = max(worst4, sq(d, e) - sq(0, 0))
    J4 = 1 + 4 / P(1.0) * (phi(0.0) + 1)
    print(f"(1) min of P(k;d) - exp(-d^2/2) P(k): {v1:.2e}  (must be >= 0)")
    print(f"(2) min of P(k;d) - [P(k) - d^2 (k+1) phi(k-1)] for k >= 1: {v2:.2e}  (must be >= 0)")
    print(f"(3) max (k+1) phi(k-1) over k >= 1: {m3:.4f}  (must be <= 0.9)")
    print(f"(4) largest P2(shifted) - P2(centred) over 3000 random points: {worst4:.2e}  (must be <= ~0)")
    print(f"(5) J4 = {J4:.4f}")


if __name__ == "__main__":
    main()
