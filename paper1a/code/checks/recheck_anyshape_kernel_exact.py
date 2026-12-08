"""Independent check of any-shape: the pair kernel of Theorem C by an independent method.

What is checked. For halvings u, u' with overlap rho (m = n(1+rho)/4 members in the class A of the note), the
untilted kernels P^n(kappa) = Pr(|W_u| <= sqrt(n) kappa) and P_2^n(kappa, m) = Pr(|U_1| + |U_2| <= sqrt(n) kappa),
for centred exponential noise (eps = G - 1, G ~ Exp(1); mu_3 = 2, mu_4 = 9), where U_1 = S_A - S_D and U_2 = S_B - S_C
are differences of Gamma sums. The author computed them by characteristic-function inversion
(anyshape_kernel_check.py, check K). Here they are computed by direct quadrature against Gamma laws:
  Pr(|G_1 - G_2| <= a) = E[F_k(G_2 + a) - F_k(G_2 - a)] for independent Gamma(k, 1) variables, and
  Pr(|U_1| + |U_2| <= r) = int f_{U_2}(y) Pr(|U_1| <= r - |y|) dy, with f_{U_2}(y) = int g(s + y) g(s) ds.
Two independent outputs:
  (1) n (psi_n - psi) at finite n, against the author's printed column (anyshape_kernel_check.py, check K);
  (2) the limit of n (psi_n - psi) predicted by the leading Edgeworth terms of Lemma K0, written out by the independent checker:
      P^n/P - 1 ~ -(lambda_h/12) He_3(kappa) phi(kappa)/P(kappa), lambda_h = (mu_4 - 3)/n,
      P_2^n/P_2 - 1 ~ [lambda_m I_x + lambda_{h-m} I_y]/(24 P_2), lambda_m = 2(mu_4 - 3)/(n(1 + rho)),
      I_x = int_D He_4(x) phi(x) phi(y), D = {sqrt(a_1)|x| + sqrt(a_2)|y| <= kappa}, a_1 = (1+rho)/2, a_2 = (1-rho)/2.
Deterministic quadrature in floating point (no randomness, no seed); computed, not certified.
"""
import json
import sys

import numpy as np
from scipy import integrate, special, stats

MU4 = 9.0
OUT = sys.argv[1] if len(sys.argv) > 1 else None


def p_absdiff(k, a):
    """Pr(|G_1 - G_2| <= a), G_i iid Gamma(k, 1)."""
    if a <= 0:
        return 0.0
    g = stats.gamma(k)
    lo, hi = g.ppf(1e-15), g.isf(1e-15)
    f = lambda s: g.pdf(s) * (g.cdf(s + a) - g.cdf(s - a))
    pts = sorted({lo, max(lo, k - 3 * np.sqrt(k)), k, k + 3 * np.sqrt(k), hi})
    return sum(integrate.quad(f, x0, x1, epsabs=0, epsrel=1e-12, limit=400)[0] for x0, x1 in zip(pts[:-1], pts[1:]))


def dens_absdiff(k, y):
    """Density of G_1 - G_2 at y (even), G_i iid Gamma(k, 1)."""
    y = abs(y)
    lg = lambda s: (k - 1) * np.log(s) - s - special.gammaln(k)
    f = lambda s: np.exp(lg(s + y) + lg(s)) if s > 0 else 0.0
    hi = k + 40 * np.sqrt(k) + 60
    pts = sorted({0.0, max(0.0, k - y / 2 - 3 * np.sqrt(k)), max(0.0, k - y / 2), k - y / 2 + 3 * np.sqrt(k) if k > y / 2 else 3 * np.sqrt(k), hi})
    return sum(integrate.quad(f, x0, x1, epsabs=0, epsrel=1e-12, limit=400)[0] for x0, x1 in zip(pts[:-1], pts[1:]) if x1 > x0)


def p2_exact(m, k2, r, nodes=160):
    """Pr(|U_1| + |U_2| <= r), U_1 = difference of Gamma(m) sums, U_2 = difference of Gamma(k2) sums."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    y = 0.5 * r * (x + 1)
    w = 0.5 * r * w
    vals = np.array([dens_absdiff(k2, yy) * p_absdiff(m, r - yy) for yy in y])
    return 2.0 * float(np.dot(w, vals))


def P(k):
    return 2 * special.ndtr(k) - 1


def phi(x):
    return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def P2_gauss(kappa, rho):
    a1, a2 = (1 + rho) / 2, (1 - rho) / 2
    f = lambda y: 2 * phi(y) * P((kappa - np.sqrt(a2) * y) / np.sqrt(a1))
    return integrate.quad(f, 0, kappa / np.sqrt(a2), epsabs=0, epsrel=1e-13)[0]


def He3(x):
    return x ** 3 - 3 * x


def limit_pred(kappa, rho, mu4=MU4):
    """Lim n (psi_n - psi) from the leading Edgeworth terms (recheckor's formula)."""
    a1, a2 = (1 + rho) / 2, (1 - rho) / 2
    bx = lambda y: (kappa - np.sqrt(a2) * abs(y)) / np.sqrt(a1)
    Ix = integrate.quad(lambda y: phi(y) * (-2 * He3(bx(y)) * phi(bx(y))), -kappa / np.sqrt(a2), kappa / np.sqrt(a2), epsrel=1e-12)[0]
    by = lambda x: (kappa - np.sqrt(a1) * abs(x)) / np.sqrt(a2)
    Iy = integrate.quad(lambda x: phi(x) * (-2 * He3(by(x)) * phi(by(x))), -kappa / np.sqrt(a1), kappa / np.sqrt(a1), epsrel=1e-12)[0]
    P2 = P2_gauss(kappa, rho)
    pair = (2 / (1 + rho) * Ix + 2 / (1 - rho) * Iy) / (24 * P2)
    single = -(1 / 12) * He3(kappa) * phi(kappa) / P(kappa)
    return (mu4 - 3) * (pair - 2 * single)


def main():
    rows = []
    print("Recheckor's check E1: n (psi_n - psi), centred exponential noise, exact Gamma quadrature")
    print("  and the predicted limit (mu_4 - 3) L(kappa, rho) from the leading Edgeworth terms of Lemma K0")
    for rho in (0.0, 0.5):
        for kappa in (0.05, 0.5, 1.5, 3.0):
            lim = limit_pred(kappa, rho)
            out = []
            for n in (32, 128, 512):
                h = n // 2
                m = int(round(n * (1 + rho) / 4))
                r_eff = 4 * m / n - 1
                r = np.sqrt(n) * kappa
                p1 = p_absdiff(h, r)
                p2 = p2_exact(m, h - m, r)
                psin = np.log(p2) - 2 * np.log(p1)
                psig = np.log(P2_gauss(kappa, r_eff)) - 2 * np.log(P(kappa))
                out.append(n * (psin - psig))
                rows.append(dict(rho=rho, kappa=kappa, n=n, m=m, n_psi_diff=n * (psin - psig), P1=p1, P2=p2))
            rows.append(dict(rho=rho, kappa=kappa, predicted_limit=lim))
            print(f"  rho={rho:3.1f} kappa={kappa:4.2f}  n=32,128,512: " + "  ".join(f"{v:8.4f}" for v in out) + f"   predicted limit {lim:8.4f}")
    print("  predicted limits at kappa = 0.05 for mu_4 - 3 = -1.2, 3, 6 (uniform, Laplace, centred exponential):")
    for rho in (0.0, 0.5):
        L = limit_pred(0.05, rho, mu4=4.0) / 1.0
        print(f"    rho={rho}: " + ", ".join(f"{L * d:.3f}" for d in (-1.2, 3.0, 6.0)))
        rows.append(dict(rho=rho, kappa=0.05, limit_per_unit_mu4m3=L))
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(dict(script="recheck_anyshape_kernel_exact.py", law="centred exponential", rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
