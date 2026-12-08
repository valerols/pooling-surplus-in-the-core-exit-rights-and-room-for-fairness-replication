"""Shared floating-point helpers for the falsification checks of Proposition 40 (prop:threeway) (independent check).
Master seed MASTER = 20261113; every random draw uses numpy default_rng([MASTER, check_id, part]).
Geometry as in code/checks/threeway_cert_lib.py: rows q_a of Q, triangle T(kappa) = {q_a . d <= 2 kappa/sqrt3},
inradius sqrt2 kappa, apex (0, 2 sqrt2 kappa), base d2 = -sqrt2 kappa."""
import itertools, math
import numpy as np
from scipy.special import erf, ndtr

MASTER = 20261113
S2, S3, S6 = math.sqrt(2), math.sqrt(3), math.sqrt(6)
Q = np.array([[1 / S2, 1 / S6], [-1 / S2, 1 / S6], [0.0, -2 / S6]])
U = np.full((3, 3), 1 / 9)
PERMS = [np.eye(3)[list(p)] for p in itertools.permutations(range(3))]


def rng(check_id, part=0):
    return np.random.default_rng([MASTER, check_id, part])


def K_of(mu):
    return Q.T @ (3 * mu) @ Q


def svals(mu):
    return np.linalg.svd(K_of(mu), compute_uv=False)


def offmass(mu):
    return 1 - max(np.sum(mu * P) for P in PERMS)


def I3(mu):
    m = mu[mu > 0]
    return float(np.sum(m * np.log(9 * m)))


def random_overlap(g, kind):
    """Kind 0: Dirichlet mixture of the six relabellings; 1: a point of a facet (one entry zero); 2: near a
    relabelling (off-mass small); 3: on an edge joining relabellings that share one part."""
    if kind == 0:
        w = g.dirichlet(np.full(6, g.choice([0.05, 0.3, 1.0, 5.0])))
        return sum(wi * P for wi, P in zip(w, PERMS)) / 3
    if kind == 1:
        w = g.dirichlet(np.ones(6)); w[g.integers(6)] = 0; w /= w.sum()
        mu = sum(wi * P for wi, P in zip(w, PERMS)) / 3
        return mu
    if kind == 2:
        j = g.integers(6); eps = 10 ** g.uniform(-6, -0.3)
        w = g.dirichlet(np.ones(6)); mix = sum(wi * P for wi, P in zip(w, PERMS))
        return ((1 - eps) * PERMS[j] + eps * mix) / 3
    t = g.uniform()
    a, b = PERMS[0], PERMS[1]
    return ((1 - t) * a + t * b) / 3


def chord(y, cvec, A):
    """For constraints A[i] . (x, y) <= cvec[i] (three of them), the interval of x at height y (vectorized in y)."""
    lo = np.full_like(y, -np.inf); hi = np.full_like(y, np.inf)
    for i in range(3):
        a, b = A[i]
        if abs(a) < 1e-14:
            bad = b * y > cvec[i]
            lo = np.where(bad, np.inf, lo)
            continue
        v = (cvec[i] - b * y) / a
        if a > 0:
            hi = np.minimum(hi, v)
        else:
            lo = np.maximum(lo, v)
    return lo, hi


def p3(kap, n=400):
    r = S2 * kap
    y, w = np.polynomial.legendre.leggauss(n)
    y = r * (0.5 + 1.5 * y); w = w * 1.5 * r
    h = (2 * r - y) / S3
    return float(np.sum(w * np.exp(-y * y / 2) / math.sqrt(2 * math.pi) * erf(h / S2)))


_XG, _WG = np.polynomial.legendre.leggauss(120)


def moments(kap):
    """p3, alpha, M3, M4, M5 at kappa by 2D Gauss-Legendre over T (120 x 120 points)."""
    r = S2 * kap
    y = r * (0.5 + 1.5 * _XG); wy = 1.5 * r * _WG
    out = np.zeros(5)
    for yi, wi in zip(y, wy):
        h = (2 * r - yi) / S3
        x = h * _XG; wx = h * _WG
        dens = np.exp(-(x * x + yi * yi) / 2) / (2 * math.pi)
        z2 = x * x + yi * yi; im3 = 3 * x * x * yi - yi ** 3
        f = [np.ones_like(x), x * x - 1, im3, z2 * z2 - 8 * z2 + 8, im3 * (z2 - 8)]
        out += [wi * np.sum(wx * dens * fi) for fi in f]
    return out


