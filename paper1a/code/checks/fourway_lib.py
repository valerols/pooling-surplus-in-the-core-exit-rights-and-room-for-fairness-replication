r"""fourway_lib.py: floating-point tools for the inequality (C_4) of a working note
Numerical evidence only, no rigorous error control ("computed" / "estimated" in the note's vocabulary).

Setting (note, Section 1). k = 4. Coordinates: the three halving directions. S is the 4 x 3 sign matrix with rows
s_a = (chi_1(a), chi_2(a), chi_3(a)), Q = S/2 (orthonormal columns, orthogonal to the constants). The simplex is
    T(kappa) = {x in R^3 : s_a . x <= 3 kappa for a = 1..4},
a regular tetrahedron with inradius sqrt(3) kappa. Its gauge is M(x) = max_a s_a . x / 3, so x in T(kappa) iff
M(x) <= kappa. An overlap mu (4 x 4, nonnegative, row and column sums 1/4) and K = 4 Q^T mu Q = S^T mu S correspond by
mu = 1/16 + S K S^T / 16. For standard normal d, d' in R^3 with cross covariance K,
    p_4(kappa) = P(d in T),   p_2(kappa, K) = P(d in T, d' in T),   psi = ln(p_2 / p_4^2),
    J(K) = 2 int_0^inf psi dkappa,   J_{4,1} = 2 int_0^inf ln(1/p_4),   I(mu) = sum mu ln(16 mu).

Estimator of psi (function psi_curve). One fixed scrambled Sobol sample z in R^6 (seed below), used for every K
(common random numbers, so that J is a deterministic function of K). With K = U diag(sig) V^T,
    d = s0 z_1,   d' = K^T d + V diag(tau) z_2,   s0 = min(1, kappa/KAPPA0),   tau_i = min(c_i, kappa/KAPPA0),
    c_i = sqrt(1 - sig_i^2),
an importance sample of the pair (the exact law has s0 = 1, tau = c), with weight
    w = s0^3 exp((1 - s0^2)|z_1|^2/2) prod_i (tau_i/c_i) exp((1 - tau_i^2/c_i^2) z_{2,i}^2/2)      (factor 1 if c_i = 0).
With A = {M(d) <= kappa}, B = {M(d') <= kappa}: for kappa >= KAPPA0 (no reweighting)
psi_hat = ln mean(1_A 1_B) - ln mean(1_A) - ln mean(1_B), the two marginal factors estimated on the same sample, which
cancels most of the sampling error at large kappa. For kappa < KAPPA0, psi_hat = ln mean(w 1_A 1_B) - 2 ln p_4(kappa)
with the exact p_4 (kway_independent.ln_p): the weights are bounded on A and B together, but not on A or B alone.
Master seed 20261123 (numpy/scipy Sobol scramble seed [20261123, 4, 0]).
"""
import math
import os
import sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.stats import qmc, norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kway_independent as KI

MASTER_SEED = 20261123
S = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
Q = S / 2
S0 = 1 / math.sqrt(2 * math.pi)
J41 = 4.376967876377628
THETA4 = 0.7939113881321146
LN4 = math.log(4.0)
KAPPA0 = 0.45
KGRID = np.concatenate([np.geomspace(1e-5, 0.05, 25), np.linspace(0.05, 1.6, 63)[1:], np.linspace(1.6, 6.0, 45)[1:]])

_Z = {}
_LNP = {}


def lnp4(kgrid):
    """Exact ln p_4 on the grid (deterministic contour quadrature of kway_independent)."""
    key = (len(kgrid), float(kgrid[0]), float(kgrid[-1]))
    if key not in _LNP:
        _LNP[key] = np.array([KI.ln_p(4, 1.5 * float(x)) for x in kgrid])
    return _LNP[key]


def sample(m=16):
    """Scrambled Sobol standard normal sample in R^6, 2^m points, fixed seed."""
    if m not in _Z:
        eng = qmc.Sobol(6, scramble=True, seed=np.random.default_rng([MASTER_SEED, 4, 0]))
        u = eng.random_base2(m)
        _Z[m] = norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))
    return _Z[m]


def gauge(x):
    return (x @ S.T).max(axis=1) / 3


def K_of_mu(mu):
    return S.T @ np.asarray(mu, float) @ S


def mu_of_K(K):
    return 1 / 16 + S @ np.asarray(K, float) @ S.T / 16


def I_of_mu(mu):
    mu = np.asarray(mu, float)
    m = mu[mu > 1e-300]
    return float((m * np.log(16 * m)).sum())


def psi_curve(K, m=16, kgrid=KGRID):
    """psi_hat on kgrid for a 3 x 3 contraction K."""
    z = sample(m)
    z1, z2 = z[:, :3], z[:, 3:]
    U, sig, Vt = np.linalg.svd(np.asarray(K, float))
    sig = np.clip(sig, 0, 1)
    c = np.sqrt(np.clip(1 - sig ** 2, 0, None))
    c[c < 1e-7] = 0.0
    KT = (U * sig) @ Vt
    n1 = (z1 ** 2).sum(1)
    out = np.empty(len(kgrid))
    lp = lnp4(kgrid)
    dK = z1 @ KT
    for j, kap in enumerate(kgrid):
        s = min(1.0, kap / KAPPA0)
        tau = np.minimum(c, kap / KAPPA0)
        lw = 3 * math.log(s) + (1 - s * s) * n1 / 2
        for i in range(3):
            if c[i] > 0 and tau[i] < c[i]:
                lw = lw + math.log(tau[i] / c[i]) + (1 - (tau[i] / c[i]) ** 2) * z2[:, i] ** 2 / 2
        w = np.exp(lw)
        d = s * z1
        dp = s * dK + (z2 * tau) @ Vt
        A = gauge(d) <= kap
        B = gauge(dp) <= kap
        if s < 1.0:
            wab = (w * (A & B)).mean()
            out[j] = math.log(wab) - 2 * lp[j] if wab > 0 else -np.inf
        else:
            wa, wb, wab = A.mean(), B.mean(), (A & B).mean()
            out[j] = math.log(wab) - math.log(wa) - math.log(wb) if wab > 0 else -np.inf
    return out


def J_of_K(K, m=16, kgrid=KGRID, return_curve=False):
    """J(K) = 2 int psi. Below kgrid[0] psi is taken constant (nonsingular K) -- the interval has length 1e-5."""
    psi = psi_curve(K, m, kgrid)
    val = 2 * (np.trapezoid(psi, kgrid) + psi[0] * kgrid[0])
    return (val, psi) if return_curve else val


def rot(v):
    """Rotation matrix from a rotation vector (Rodrigues)."""
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-14:
        return np.eye(3)
    a = v / th
    A = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * A + (1 - math.cos(th)) * A @ A
