"""fullcheck_thresholds_D.py: the thresholds n_0 and theta_0 of Theorem 16 (thm:gen-exact) (and, for comparison, of 1A's
Theorem 12 (thm:beyond)), computed in floating point at explicit parameters (recheck part 4 (ii)). No randomness.

Parameter sets (needs weights one and two in equal shares: omega = 2, MAD_min = 1/3):
  "General-market check model": K = 3, levels A_k = base + G_k with G_k i.i.d. uniform on [-1, 1], member parts e_ik i.i.d.
     uniform on [-h, h], h = 0.5 (the model of the paper's numerical checks, check_general.py). Lemma gen-state gives
     u_1 = infinity and f_jk = 1/4; f_1 = 1/2 (peak density of G_j - G_k); f_2 = 1/4 (the joint density of
     (alpha^{jk}, alpha^{jl}) is at most 1/4, so a square of side 2r has probability at most r^2 = 4 f_2 r^2);
     sigma_jk^2 = 2h^2/3; mu_4 = 2.4 (difference of two uniforms), so mutilde_4 = 3. w(u) of (S2c) is computed as the
     largest |phi(a, c) - f_jk| over a grid of (a, c_j - c_k, c_j - c_l) with |a| <= u and all pairwise differences of c
     at most u (b° = 0), phi by quadrature (a grid maximum: an estimate from below of the supremum).
  "Gaussian K = 2": a ~ N(0, 1), eps ~ N(0, tau): f_12 = phi(0), f_1 = phi(0), f_2 = 0, u_1 = infinity,
     w(u) = phi(0) - phi(2u) (the shift c moves the argument by at most u, a by at most u), sigma^2 = tau.
For each: u_0 = the largest u with w(u) <= c_0/(2 S_2) (bisection), kappa-hat, n-hat_kappa, c-hat_iso, eps_1, C_F,
n_0 = the least n >= max{3, n-hat_kappa, 1/eps_1, 2 C_F} with eps-hat^+(floor(eps_1 n)) <= 1/2, and theta_0 = the least
theta with the four conditions of Step 5 of the proof; T = theta_0 n_0^{3/2}. For Theorem 12 (thm:beyond) (Gaussian only) the same
with its own constants (kappa'', n_kappa, c''_iso, epsilon-tilde; w the modulus of f at 0, u_0 with w(u_0) <= f(0)/2).
Usage: python3 fullcheck_thresholds_D.py <output.json>
"""
import json
import sys

import numpy as np
from scipy.stats import norm

OMEGA = 2.0
MADMIN = 1.0 / 3.0
MU4T = 3.0


def phi_uniform(a, d, e, m=4001):
    """phi(a, c) for K = 3 i.i.d. uniform levels on [-1, 1] (density 1/2), pair (j, k) and third system l:
    int g_j(a - d, r) 1{r < min(0, a) - e} dr with g_j(x, r) = (1/8) max(0, 2 - (max(0, x, r) - min(0, x, r))),
    d = c_j - c_k, e = c_j - c_l."""
    x = a - d
    top = min(0.0, a) - e
    r = np.linspace(-2.5, top, m)
    spread = np.maximum.reduce([np.zeros_like(r), np.full_like(r, x), r]) - np.minimum.reduce(
        [np.zeros_like(r), np.full_like(r, x), r])
    return float(np.trapezoid(np.maximum(0.0, 2 - spread) / 8, r))


def w_uniform(u, f=0.25, k=7):
    grid = np.linspace(-u, u, k)
    best = 0.0
    for a in grid:
        for d in grid:
            for e in grid:
                if abs(e - d) > u + 1e-12:
                    continue
                best = max(best, abs(phi_uniform(a, d, e) - f))
    return best


def largest_u(wfun, level, hi=2.0):
    lo = 0.0
    if wfun(hi) <= level:
        return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        if wfun(mid) <= level:
            lo = mid
        else:
            hi = mid
    return lo


def eps_hat(s, S2, c0, f1, wfun, us):
    vals = [wfun(u) + f1 * 2 * np.sqrt(MU4T * S2) / (u * np.sqrt(s)) for u in us]
    return S2 / c0 * min(vals)


def gen_exact(name, K, fjk, sig2, f1, f2, u1, wfun, us):
    pairs = K * (K - 1) // 2
    c0 = 0.5 * pairs * fjk * sig2
    S2 = 0.5 * pairs * sig2
    S3 = pairs * sig2 ** 1.5
    smax = np.sqrt(sig2)
    u0 = largest_u(wfun, c0 / (2 * S2))
    kap = 0.25 * min(1.0, u0 / (2 * np.sqrt(MU4T) * smax))
    nkap = int(np.ceil(32 * MU4T * S2 / u0 ** 2))
    ciso = 3 * kap ** 2 * c0 ** 2 / (2 * MU4T ** 0.75 * f1 * S3)
    eps1 = kap * MADMIN / (8 * OMEGA)
    CF = 4 / (kap * MADMIN)

    def chi(s):
        g = 0.0 if np.isinf(u1) else 2 * np.sqrt(MU4T * S2) / ((u1 / 2) * np.sqrt(s))
        return (2 * (K - 2) * f2 * MU4T ** 0.75 * S3 / np.sqrt(s) + f1 * S2 * g) / c0

    def epsplus(s):
        return eps_hat(s, S2, c0, f1, wfun, us) + chi(s)
    s_hi = 1
    while epsplus(s_hi) > 0.5:
        s_hi *= 2
    s_lo = s_hi // 2
    while s_hi - s_lo > 1:
        mid = (s_lo + s_hi) // 2
        if epsplus(mid) <= 0.5:
            s_hi = mid
        else:
            s_lo = mid
    s_star = s_hi
    n0 = int(max(3, nkap, np.ceil(1 / eps1), np.ceil(2 * CF), np.ceil(s_star / eps1)))
    while np.floor(eps1 * n0) < s_star:
        n0 += 1
    a = 2 * CF * np.sqrt(3 / ciso) + 4 * CF / c0
    theta0 = max(12 / ciso, 4.0, (4 * a) ** 2, (4 / (kap * c0 * MADMIN)) ** 2)
    return dict(set=name, theorem="thm:gen-exact", c0=c0, S2=S2, S3=S3, u0=u0, w_u0=wfun(u0), kappa_hat=kap,
                n_kappa=nkap, c_iso=ciso, eps1=eps1, C_F=CF, s_star=s_star, n0=n0, theta0=theta0,
                T_at_n0=theta0 * n0 ** 1.5)


def beyond_gauss(tau, us):
    """1A's Theorem 12 (thm:beyond) at a ~ N(0, 1), eps ~ N(0, tau)."""
    f0 = norm.pdf(0)
    f1 = f0
    sig = np.sqrt(tau)
    c0 = f0 * tau / 2
    w = lambda u: f0 - norm.pdf(u)
    u0 = largest_u(w, f0 / 2, hi=10.0)
    kap = 0.25 * min(1.0, u0 / (4 * np.sqrt(MU4T) * sig))
    nkap = int(np.ceil(64 * MU4T * tau / u0 ** 2))
    ciso = 3 * kap ** 2 * f0 ** 2 * sig / (8 * MU4T ** 0.75 * f1)
    eps1 = kap * MADMIN / (8 * OMEGA)
    CF = 4 / (kap * MADMIN)

    def et(s):
        return min((w(u) + np.sqrt(2) * MU4T * f1 * tau / (s * u ** 2)) / f0 for u in us)
    s_hi = 1
    while et(s_hi) > 0.5:
        s_hi *= 2
    s_lo = s_hi // 2
    while s_hi - s_lo > 1:
        mid = (s_lo + s_hi) // 2
        if et(mid) <= 0.5:
            s_hi = mid
        else:
            s_lo = mid
    n0 = int(max(3, nkap, np.ceil(1 / eps1), np.ceil(2 * CF), np.ceil(s_hi / eps1)))
    while np.floor(eps1 * n0) < s_hi:
        n0 += 1
    a = 2 * CF * np.sqrt(3 / ciso) + 4 * CF / c0
    theta0 = max(12 / ciso, 4.0, (4 * a) ** 2, (4 / (kap * c0 * MADMIN)) ** 2)
    return dict(set=f"Gaussian K = 2, tau = {tau}", theorem="thm:beyond (1A)", c0=c0, u0=u0, kappa=kap,
                n_kappa=nkap, c_iso=ciso, eps1=eps1, C_F=CF, s_star=s_hi, n0=n0, theta0=theta0,
                T_at_n0=theta0 * n0 ** 1.5)


if __name__ == "__main__":
    us = np.geomspace(1e-4, 10, 400)
    out = []
    h = 0.5
    wu_cache = {}

    def wu(u):
        key = round(float(u), 10)
        if key not in wu_cache:
            wu_cache[key] = w_uniform(u)
        return wu_cache[key]
    ugrid = np.concatenate([[0.0], np.geomspace(1e-3, 2.0, 40)])
    wvals = np.maximum.accumulate([0.0] + [wu(u) for u in ugrid[1:]])
    wint = lambda u: float(np.interp(u, ugrid, wvals, right=wvals[-1]))
    out.append(gen_exact("General-market check model (K = 3, uniform levels, h = 0.5)", 3, 0.25, 2 * h * h / 3, 0.5, 0.25,
                         np.inf, wint, us))
    out[-1]["w_grid"] = {f"{u:.4g}": float(v) for u, v in zip(ugrid, wvals)}
    for tau in (0.25, 1.0):
        f0 = norm.pdf(0)
        out.append(gen_exact(f"Gaussian K = 2, tau = {tau}", 2, f0, tau, f0, 0.0, np.inf,
                             lambda u: f0 - norm.pdf(2 * u), us))
        out.append(beyond_gauss(tau, us))
    for d in out:
        print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in d.items() if k != "w_grid"})
    with open(sys.argv[1], "w") as f:
        json.dump(dict(script="fullcheck_thresholds_D.py", omega=OMEGA, MAD_min=MADMIN, sets=out), f, indent=1,
                  default=float)
