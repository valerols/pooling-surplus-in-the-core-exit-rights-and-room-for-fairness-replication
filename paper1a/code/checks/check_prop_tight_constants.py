"""Checks of the identities and constants used in the proof of Proposition 60 (prop:tight) (independent check, 7 Nov 2026).
Exact-formula checks in mpmath (50 digits) plus a small Monte Carlo of the per-market moments (seed 20261107).
Run: python3 paper1a/code/checks/check_prop_tight_constants.py"""
import sys
import numpy as np
from mpmath import mp, mpf, sqrt, pi
mp.dps = 50
bad = 0
def h(s, tau): return (s * sqrt(1 + tau) - sqrt(s * s + s * tau)) / sqrt(2 * pi)
def kappa(s, n, tau): return 2 / (sqrt(1 + tau / s) + sqrt(1 + tau / n))
for tau in [mpf(1) / 16, mpf(1) / 4, mpf(1), mpf(4)]:
    c0 = tau / (2 * sqrt(2 * pi)); beta = sqrt(1 + tau) - 1
    for n in list(range(2, 60)) + [100, 1000, 10**5]:
        for s in range(1, min(n, 60)):
            lhs = s * h(n, tau) / n - h(s, tau); rhs = c0 * (1 - mpf(s) / n) * kappa(s, n, tau)
            bad += abs(lhs - rhs) > mpf(10) ** -40
            bad += kappa(s, n, tau) < 1 / sqrt(1 + tau) - mpf(10) ** -40
            bad += rhs < c0 / sqrt(1 + tau) * min(s, n - s) / n - mpf(10) ** -40
        bad += abs((n - 1) * h(n, tau) - n * h(n - 1, tau) - c0 * kappa(n - 1, n, tau)) > mpf(10) ** -40
        bad += not ((beta - tau / (2 * n)) / sqrt(2 * pi) - mpf(10) ** -40 <= h(n, tau) / n <= beta / sqrt(2 * pi))
        ok = h(n, tau) >= beta * n / (2 * sqrt(2 * pi))
        if n >= tau / beta and not ok: bad += 1
print("exact checks: failures =", bad)
rng = np.random.default_rng(20261107)
for tau in [1 / 16, 1.0]:
    for n in [3, 10, 40]:
        a = rng.standard_normal((200000, 1)); z = a + np.sqrt(tau) * rng.standard_normal((200000, n))
        sup = np.clip(z, 0, None).sum(1); dem = np.clip(-z, 0, None).sum(1)
        short = dem > sup
        xi = np.where(short[:, None], np.clip(z, 0, None), np.clip(-z, 0, None))
        V = np.minimum(sup, dem)
        se = xi[:, 0].std() / np.sqrt(len(xi))
        print(f"tau={tau} n={n}: E xi={xi[:,0].mean():.5f} vs h(n)/n={float(h(n, mpf(tau))/n):.5f} (se {se:.5f}); "
              f"E xi^2={np.mean(xi[:,0]**2):.4f} <= {1+tau}; E V^2/n^2={np.mean(V**2)/n**2:.4f} <= {1+tau}; "
              f"sum xi = V: {np.allclose(xi.sum(1), V)}")
sys.exit(1 if bad else 0)
