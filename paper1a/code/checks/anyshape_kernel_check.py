"""Any-shape, Theorem C: numerical checks of the two estimates its proof rests on (1.4).

K. The unconditional pair kernel. For halvings u, u' with overlap rho, |W_u| <= r and |W_u'| <= r hold together exactly
   when |U1| + |U2| <= r, with U1, U2 independent symmetric sums of n(1+rho)/4 and n(1-rho)/4 differences of noises.
   psi_n(kappa, rho) = ln Pr(|U1| + |U2| <= sqrt(n) kappa) - 2 ln Pr(|U1 + U2| <= sqrt(n) kappa) is computed by
   characteristic-function inversion (deterministic quadrature) and compared with the Gaussian psi(kappa, rho).
   The proof claims |psi_n - psi| <= C c(kappa)/n with c bounded and integrable. Printed: n (psi_n - psi), which must
   stay bounded as n grows and must not grow with kappa. What it would detect: an error of order 1/sqrt(n) (a
   missed third-order term), or one that does not decay in kappa.

Z. The tilt. E[E | |W_u| <= r] for skewed (centred exponential) noise, by simulation (master seed 20261124, 400,000
   draws per cell). The proof (Lemma Z) claims it is O(1), bounded by C/(1 + kappa^2), not of order sqrt(n).
   What it would detect: growth like sqrt(n), which would make the tilt cost of order n^(-1/2) per market.

Floating point throughout; not a certificate. Runtime about a minute.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

MASTER = 20261124

def phi_abs2(law):
    if law == "uniform":
        def f(t):
            s = np.sqrt(3.0) * np.asarray(t, float)
            out = np.where(np.abs(s) > 1e-8, np.sin(s) / np.where(s == 0, 1, s), 1 - s * s / 6)
            return out * out
        return f
    if law == "laplace":
        return lambda t: 1.0 / (1.0 + 0.5 * np.asarray(t, float) ** 2) ** 2
    if law == "cexp":
        return lambda t: 1.0 / (1.0 + np.asarray(t, float) ** 2)
    return lambda t: np.exp(-np.asarray(t, float) ** 2)

T_GRID = np.linspace(0.0, 60.0, 24001)

def make_dist(law, k):
    """Density and two-sided cdf of zeta_k / sqrt(2k), zeta_k = sum of k iid (eps - eps')."""
    ab2 = phi_abs2(law)
    cf = ab2(T_GRID / np.sqrt(2.0 * k)) ** k
    dt = T_GRID[1] - T_GRID[0]
    w = np.full_like(T_GRID, dt); w[0] = w[-1] = dt / 2
    def dens(x):
        x = np.atleast_1d(x)
        return (np.cos(np.outer(x, T_GRID)) * cf * w).sum(axis=1) / np.pi
    tt = T_GRID.copy(); tt[0] = 1.0
    def F2(a):
        a = np.atleast_1d(a)
        kern = np.sin(np.outer(a, T_GRID)) / tt
        kern[:, 0] = a
        return 2.0 / np.pi * (kern * cf * w).sum(axis=1)
    return dens, F2

def psi_n(law, n, kappa, rho):
    h = n // 2
    m = int(round(n * (1 + rho) / 4))
    a1, a2 = 2 * m / n, 2 * (h - m) / n
    _, F2W = make_dist(law, h)
    p1 = F2W(kappa)[0]
    d2, _ = make_dist(law, h - m)
    _, F21 = make_dist(law, m)
    ymax = kappa / np.sqrt(a2)
    ys = np.linspace(0, ymax, 801)
    vals = d2(ys) * F21((kappa - np.sqrt(a2) * ys) / np.sqrt(a1))
    p2 = 2 * np.trapezoid(vals, ys)
    return np.log(p2) - 2 * np.log(p1), (4 * m / n - 1)

def psi_gauss(kappa, rho):
    a1, a2 = (1 + rho) / 2, (1 - rho) / 2
    P = 2 * ndtr(kappa) - 1
    f = lambda y: 2 * np.exp(-y * y / 2) / np.sqrt(2 * np.pi) * (2 * ndtr((kappa - np.sqrt(a2) * y) / np.sqrt(a1)) - 1)
    P2, _ = quad(f, 0, kappa / np.sqrt(a2))
    return np.log(P2) - 2 * np.log(P)

def check_K():
    print("K. n (psi_n - psi) for the unconditional pair kernel (bounded in n and in kappa if the claim holds)")
    kappas = [0.05, 0.5, 1.5, 3.0]
    for law in ("uniform", "laplace", "cexp"):
        for rho in (0.0, 0.5):
            for n in (32, 128, 512):
                row = []
                for k in kappas:
                    pn, r_eff = psi_n(law, n, k, rho)
                    pg = psi_gauss(k, r_eff)
                    row.append(n * (pn - pg))
                print(f"  {law:8s} rho={rho:3.1f} n={n:4d}  " + "  ".join(f"{v:9.4f}" for v in row))
    print("  (columns: kappa = " + ", ".join(map(str, kappas)) + ")")

def check_Z():
    print("Z. E[E | |W_u| <= sqrt(n) kappa], centred exponential noise (estimated; 400,000 draws per n)")
    kappas = [0.1, 0.5, 1.0, 2.0]
    for n in (50, 200, 800):
        rng = np.random.default_rng([MASTER, n])
        h = n // 2
        Sp = rng.gamma(h, 1.0, 400_000) - h
        Sm = rng.gamma(h, 1.0, 400_000) - h
        E, W = Sp + Sm, Sp - Sm
        row = []
        for k in kappas:
            sel = np.abs(W) <= np.sqrt(n) * k
            mu = E[sel].mean(); se = E[sel].std() / np.sqrt(sel.sum())
            row.append(f"{mu:7.3f} ({se:.3f})")
        print(f"  n={n:4d}  " + "  ".join(row) + f"   [sd(E) = sqrt(n) = {np.sqrt(n):.1f}]")
    print("  (columns: kappa = " + ", ".join(map(str, kappas)) + "; Monte Carlo standard errors in brackets)")

if __name__ == "__main__":
    check_K()
    check_Z()
