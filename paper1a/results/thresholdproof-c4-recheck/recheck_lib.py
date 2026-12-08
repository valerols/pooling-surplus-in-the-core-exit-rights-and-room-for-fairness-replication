r"""recheck_lib.py: the independent checker's own floating-point estimator of J_4(K) for the independent check of a working note. It imports
nothing from the author's scripts. Numerical evidence only (computed / estimated, no rigorous error control).

k = 4. Sign matrix S (rows s_a), T(kappa) = {x in R^3 : s_a . x <= 3 kappa}, gauge g(x) = max_a s_a . x/3, so
x in T(kappa) iff g(x) <= kappa. For an overlap mu, K = S^T mu S. For a 3 x 3 contraction K = U diag(sig) V^T,
d standard normal in R^3 and d' = K^T d + V diag(c) z2, c = sqrt(1 - sig^2): (d, d') has cross covariance K.
p_2(kappa) = Pr(max(g(d), g(d')) <= kappa) is the distribution function of the maximum of the two gauges, so one sample
gives p_2 on a whole range of kappa.

Estimator. Plain Monte Carlo with a fixed pseudo-random sample (common random numbers, so that J is a deterministic
function of K). kappa >= 1/2: psi = ln P(A B) - ln P(A) - ln P(B), the marginals on the same sample. Bands
kappa in [2^-(j+2), 2^-(j+1)), j = 0..19: importance sample with d = s z1, noise V diag(tau) z2, s = 2^-j,
tau_i = min(c_i, s), weight s^3 exp((1 - s^2)|z1|^2/2) prod_i (tau_i/c_i) exp((1 - tau_i^2/c_i^2) z2_i^2/2), and
psi = ln mean(w 1_{AB}) - 2 ln p_4 with p_4 exact from the one-dimensional formula of recheck_certify.py. Below 2^-21
psi is held constant. J = 2 int psi dkappa by the trapezoid rule on the union of the band grids.
Master seed 20261124 (the independent checker's; the author's is 20261123): sample = default_rng([20261124, 1, m]).
"""
import math
import numpy as np
from scipy import integrate, special

S = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
S0 = 1 / math.sqrt(2 * math.pi)
LN4 = math.log(4)
THETA4 = 0.79391
J41 = 4.376968
MASTER = 20261124
NB = 20


def p4(c):
    f = lambda x: math.exp(-x * x / 2) * special.erf(c - x / 2) * special.erf(c + x / 2)
    return integrate.quad(f, -2 * c, 2 * c, epsabs=0, epsrel=1e-12, limit=200)[0] / math.sqrt(2 * math.pi)


def kgrid():
    ks = []
    for j in range(NB):
        hi = 2.0 ** -(j + 1); lo = hi / 2
        ks.append(np.linspace(lo, hi, 6, endpoint=False))
    top = np.concatenate([np.linspace(0.5, 2.0, 61), np.linspace(2.0, 6.0, 41)[1:]])
    return np.sort(np.concatenate(ks + [top]))


KG = kgrid()
LNP4 = np.array([math.log(p4(1.5 * k)) for k in KG])
_Z = {}


def sample(m):
    if m not in _Z:
        rng = np.random.default_rng([MASTER, 1, m])
        _Z[m] = rng.standard_normal((2 ** m, 6))
    return _Z[m]


def gauge(x):
    return (x @ S.T).max(axis=1) / 3


def K_of_mu(mu):
    return S.T @ np.asarray(mu, float) @ S


def mu_of_K(K):
    return 1 / 16 + S @ np.asarray(K, float) @ S.T / 16


def I_of_mu(mu):
    m = np.asarray(mu, float).ravel()
    m = m[m > 1e-300]
    return float((m * np.log(16 * m)).sum())


def psi_curve(K, m=17):
    z = sample(m)
    z1, z2 = z[:, :3], z[:, 3:]
    U, sig, Vt = np.linalg.svd(np.asarray(K, float))
    sig = np.clip(sig, 0, 1)
    c = np.sqrt(np.clip(1 - sig ** 2, 0, None))
    c[c < 1e-9] = 0.0
    n1 = (z1 ** 2).sum(1)
    out = np.full(len(KG), np.nan)
    d = z1; dp = d @ K + (z2 * c) @ Vt
    ga, gb = gauge(d), gauge(dp)
    gm = np.maximum(ga, gb)
    sel = KG >= 0.5
    ks = KG[sel]
    pa = np.searchsorted(np.sort(ga), ks, side="right") / len(ga)
    pb = np.searchsorted(np.sort(gb), ks, side="right") / len(gb)
    pab = np.searchsorted(np.sort(gm), ks, side="right") / len(gm)
    with np.errstate(divide="ignore"):
        out[sel] = np.log(pab) - np.log(pa) - np.log(pb)
    for j in range(NB):
        hi = 2.0 ** -(j + 1); lo = hi / 2
        s = 2.0 ** -j
        tau = np.minimum(c, s)
        lw = 3 * math.log(s) + (1 - s * s) * n1 / 2
        for i in range(3):
            if c[i] > 0 and tau[i] < c[i]:
                lw = lw + math.log(tau[i] / c[i]) + (1 - (tau[i] / c[i]) ** 2) * z2[:, i] ** 2 / 2
        d = s * z1
        dp = d @ K + (z2 * tau) @ Vt
        gm = np.maximum(gauge(d), gauge(dp))
        keep = gm < hi
        g = gm[keep]; w = np.exp(lw[keep])
        o = np.argsort(g); g = g[o]; cw = np.concatenate([[0.0], np.cumsum(w[o])])
        sel = (KG >= lo) & (KG < hi)
        idx = np.searchsorted(g, KG[sel], side="right")
        pw = cw[idx] / len(z1)
        with np.errstate(divide="ignore"):
            out[sel] = np.log(pw) - 2 * LNP4[sel]
    return out


def J_of_K(K, m=17):
    psi = psi_curve(K, m)
    if not np.all(np.isfinite(psi)):
        good = np.isfinite(psi)
        if not good.any():
            return float("nan")
        first = np.argmax(good)
        psi[:first] = psi[first]
        psi = np.where(np.isfinite(psi), psi, np.interp(KG, KG[np.isfinite(psi)], psi[np.isfinite(psi)]))
    return float(2 * (np.trapezoid(psi, KG) + psi[0] * KG[0]))


def offmass(mu):
    import itertools
    mu = np.asarray(mu)
    return 1 - max(sum(mu[a, p[a]] for a in range(4)) for p in itertools.permutations(range(4)))


def absm(K):
    w, V = np.linalg.eigh(K.T @ K)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T
