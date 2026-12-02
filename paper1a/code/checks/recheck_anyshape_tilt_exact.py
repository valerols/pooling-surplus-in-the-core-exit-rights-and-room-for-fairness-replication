"""Independent check of any-shape: the linear part of Lemma Z by exact quadrature.

What is checked. For a halving of n members with noise eps = (G - k_0)/sqrt(k_0), G ~ Gamma(k_0, 1) (skewed, mean 0,
variance 1, mu_3 = 2/sqrt(k_0)), E = S_+ + S_- and W_u = S_+ - S_-, the conditional mean
  e_n(kappa) = E[E | |W_u| <= sqrt(n) kappa]
is computed exactly (one-dimensional quadrature against Gamma laws; S_+ and S_- are rescaled Gamma(h k_0) variables).
Lemma Z(iv) bounds |E[E 1_Omega]| by C P_Omega (1/(1 + kappa^2) + 1/n), so e_n must stay of order one, not grow like
sqrt(n), and the leading term of its proof, 2 h mu_3 f_zeta'(|r|)/P_Omega, tends to the independent checker's closed form
  e_infinity(kappa) = -mu_3 kappa phi(kappa)/P(kappa),
which is -mu_3/2 at kappa -> 0. The author estimated e_n by simulation (anyshape_kernel_check.py, check Z, k_0 = 1); this
is a deterministic computation by a different method. A second output checks the Berry-Esseen step (i) of Theorem B
for the tilted test function: for V the standardized sum and phi_{a,b}(y) = 1{y >= -a} e^(-b y),
|E phi_{a,b}(V) - e^(b^2/2) Phi(a - b)| <= 2 d_K e^(ab), with d_K the Kolmogorov distance of V to the normal law.
Deterministic quadrature in floating point (no randomness, no seed); computed, not certified.
"""
import json
import sys

import numpy as np
from scipy import integrate, special, stats

OUT = sys.argv[1] if len(sys.argv) > 1 else None


def cond_mean_E(n, kappa, k0=1.0):
    """E[E | |S_+ - S_-| <= sqrt(n) kappa] for halvings, noise (Gamma(k0) - k0)/sqrt(k0)."""
    h = n // 2
    K = h * k0
    sc = np.sqrt(k0)
    w = np.sqrt(n) * kappa * sc
    g = stats.gamma(K)
    g1 = stats.gamma(K + 1)
    fP = lambda s: g.pdf(s) * (g.cdf(s + w) - g.cdf(s - w))
    fM = lambda s: g.pdf(s) * ((s - K) * (g.cdf(s + w) - g.cdf(s - w)) + K * (g1.cdf(s + w) - g1.cdf(s - w)) - K * (g.cdf(s + w) - g.cdf(s - w)))
    lo, hi = g.ppf(1e-16), g.isf(1e-16)
    pts = np.unique(np.clip([lo, K - 4 * np.sqrt(K), K - np.sqrt(K), K, K + np.sqrt(K), K + 4 * np.sqrt(K), hi], lo, hi))
    P = sum(integrate.quad(fP, a, b, epsabs=0, epsrel=1e-12, limit=500)[0] for a, b in zip(pts[:-1], pts[1:]))
    M = sum(integrate.quad(fM, a, b, epsabs=0, epsrel=1e-11, limit=500)[0] for a, b in zip(pts[:-1], pts[1:]))
    return M / sc / P, P


def e_inf(kappa, mu3):
    P = 2 * special.ndtr(kappa) - 1
    return -mu3 * kappa * np.exp(-kappa ** 2 / 2) / np.sqrt(2 * np.pi) / P


def berry_check(N, k0, a, b):
    """V = (Gamma(N k0) - N k0)/sqrt(N k0): E phi_{a,b}(V), e^{b^2/2} Phi(a - b), Kolmogorov distance."""
    K = N * k0
    g = stats.gamma(K)
    sd = np.sqrt(K)
    f = lambda v: g.pdf(K + sd * v) * sd * np.exp(-b * v)
    Ephi = integrate.quad(f, -a, np.inf, epsabs=0, epsrel=1e-11, limit=500)[0]
    Q = np.exp(b * b / 2) * special.ndtr(a - b)
    vs = np.linspace(-8, 8, 40001)
    dK = np.max(np.abs(g.cdf(K + sd * vs) - special.ndtr(vs)))
    return Ephi, Q, dK


def main():
    rows = []
    print("Recheckor's check E2: e_n(kappa) = E[E | |W_u| <= sqrt(n) kappa], exact quadrature")
    for k0, label in ((1.0, "centred exponential, mu_3 = 2"), (4.0, "Gamma(4) standardized, mu_3 = 1")):
        mu3 = 2 / np.sqrt(k0)
        print(f"  {label}; recheckor's limit e_inf = -mu_3 kappa phi(kappa)/P(kappa)")
        for kappa in (0.01, 0.1, 0.5, 1.0, 2.0, 3.0):
            vals = []
            for n in (50, 200, 800, 3200):
                e, P = cond_mean_E(n, kappa, k0)
                vals.append(e)
                rows.append(dict(k0=k0, kappa=kappa, n=n, cond_mean=e, P_window=P))
            print(f"    kappa={kappa:4.2f}  n=50,200,800,3200: " + "  ".join(f"{v:8.4f}" for v in vals) + f"   e_inf {e_inf(kappa, mu3):8.4f}")
            rows.append(dict(k0=k0, kappa=kappa, e_inf=e_inf(kappa, mu3)))
    print("Recheckor's check B1: Theorem B step (i), |E phi_{a,b}(V) - Q| <= 2 d_K e^(ab), V a standardized Gamma sum")
    for N, k0 in ((10, 1.0), (100, 1.0), (1000, 1.0)):
        for a, b in ((0.0, 1.0), (0.5, 2.0), (2.0, 0.5), (3.0, 3.0)):
            Ephi, Q, dK = berry_check(N, k0, a, b)
            ok = abs(Ephi - Q) <= 2 * dK * np.exp(a * b) + 1e-9
            print(f"    N={N:5d} a={a:3.1f} b={b:3.1f}: E phi = {Ephi:.6f}, Q = {Q:.6f}, |diff| = {abs(Ephi - Q):.2e}, bound 2 d_K e^ab = {2 * dK * np.exp(a * b):.2e}, holds: {ok}")
            rows.append(dict(N=N, a=a, b=b, Ephi=Ephi, Q=Q, dK=dK, holds=bool(ok)))
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(dict(script="recheck_anyshape_tilt_exact.py", rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
