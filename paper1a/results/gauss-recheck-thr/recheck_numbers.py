"""Independent check of a working note, Section 5.1: independent rechecks of parts A, B and C.

Part A': the conditional zero-slack probability given R, computed EXACTLY (finite sums, floating point, no sampling)
for Rademacher noise, which is a lattice law, the hardest case for Lemma T2. Positions z_i = a + eps_i, eps_i = +-sigma,
R = n a + E. Given R = r, the noise count m (number of +sigma) has weights C(n,m) 2^-n f((r - E_m)/n); within S
(k members) the count j has a hypergeometric law given m. p(r) = sum over (m, j) of weight * 1{(k a + Z_S) r >= 0}.
The bin averages over kappa = |r|/(sigma sqrt n) in [0, 3] (12 bins, both signs of r, weighted by the density of R,
as the author's importance-sampling estimator does) are compared with the averages of Phi(c(x) kappa).
Part B': pi_n(s) for Rademacher noise, s = 1 and s = n - 1, computed exactly (finite sums over binomial counts).
Part C': a rerun of two rows of part C (n = 12, normal and Rademacher noise) with a fresh master seed.
Master seed 7311 (recheck), cell seed default_rng([7311, noise index, n, theta index]). Computed (A', B') and estimated
(C'), none certified.
"""
import math, time
import numpy as np
from scipy import stats
from scipy.special import comb

SIG = 0.25
def f_normal(a): return stats.norm.pdf(a)
def F_normal(a): return stats.norm.cdf(a)
def f_skew(a): return 0.7 * stats.norm.pdf(a, -0.5, 1.0) + 0.3 * stats.norm.pdf(a, 1.5, 0.5)
def F_skew(a): return 0.7 * stats.norm.cdf(a, -0.5, 1.0) + 0.3 * stats.norm.cdf(a, 1.5, 0.5)

def partA_exact(n, k, f, nv=6001):
    x = k / n; c = math.sqrt(x / (1 - x))
    m = np.arange(n + 1); pm = comb(n, m) / 2.0 ** n; E = SIG * (2 * m - n)
    j = np.arange(k + 1)
    hyp = np.zeros((n + 1, k + 1))
    for mi in m:
        hyp[mi] = stats.hypergeom.pmf(j, n, mi, k)
    ZSnoise = SIG * (2 * j - k)
    vs = np.linspace(-3, 3, nv); vs = vs[vs != 0]
    p = np.empty(len(vs)); dens = np.empty(len(vs))
    for i, v in enumerate(vs):
        r = SIG * math.sqrt(n) * v
        a = (r - E) / n
        w = pm * f(a)
        ZS = k * a[:, None] + ZSnoise[None, :]
        zero = (ZS * r >= 0)
        p[i] = (w[:, None] * hyp * zero).sum() / w.sum()
        dens[i] = w.sum()
    kap = np.abs(vs); phi = stats.norm.cdf(c * kap)
    b = np.minimum((kap / 0.25).astype(int), 11)
    devs = []
    for bi in range(12):
        sel = b == bi
        pb = (p[sel] * dens[sel]).sum() / dens[sel].sum(); qb = (phi[sel] * dens[sel]).sum() / dens[sel].sum()
        devs.append(pb - qb)
    pointwise = np.max(p - phi)
    return np.array(devs), pointwise

def partB_exact(n, s, F, f0):
    j = np.arange(s + 1); l = np.arange(n - s + 1)
    pj = comb(s, j) / 2.0 ** s; pl = comb(n - s, l) / 2.0 ** (n - s)
    sumS = SIG * (2 * j - s); sumR = SIG * (2 * l - (n - s))
    aS = -sumS / s; aN = -(sumS[:, None] + sumR[None, :]) / n
    val = (pj[:, None] * pl[None, :] * np.abs(F(aN) - F(aS[:, None]))).sum()
    return val / (SIG * f0 * math.sqrt((n - s) / (n * s)))

def partC(nm, samp, n, ei, thetas=(2.0, 4.0, 6.0, 8.0, 12.0), G=200):
    idx = np.arange(1, (1 << n) - 1)
    B = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    res = []
    for ti, th in enumerate(thetas):
        rng = np.random.default_rng([7311, ei, n, ti])
        T = int(round(th * n ** 1.5)); good = 0
        for g in range(G):
            z = rng.standard_normal(T)[None, :] + samp(rng, (n, T))
            R = z.sum(axis=0)
            ok = ((B @ z) * R[None, :] >= 0).all(axis=1)
            good += int(not ok.any())
        p = good / G
        res.append((th, p, math.sqrt(max(p * (1 - p), 1e-12) / G)))
    return res

if __name__ == "__main__":
    t0 = time.time()
    print("Part A' (exact, Rademacher noise): largest |bin deviation| over 12 bins, and largest pointwise p - Phi")
    for name, f in (("normal shock", f_normal), ("skewed shock", f_skew)):
        for n, k in ((25, 12), (25, 5), (25, 21), (100, 20), (100, 50), (100, 84), (400, 336), (400, 200)):
            d, pw = partA_exact(n, k, f)
            print("  %-13s n=%3d k=%3d x=%.2f  max|bin dev| = %.4f   max pointwise (p - Phi) = %+.4f   BE term = %.4f"
                  % (name, n, k, k / n, np.abs(d).max(), pw, 0.56 / math.sqrt(n * (k / n) * (1 - k / n))))
    print("Part B' (exact, Rademacher noise): ratio pi_n(s) / (s0 sqrt((n-s)/(ns)))")
    for name, F, f0 in (("normal shock", F_normal, f_normal(0.0)), ("skewed shock", F_skew, f_skew(0.0))):
        for n in (10, 100):
            print("  %-13s n=%3d  s=1: %.4f   s=n/2: %.4f   s=n-1: %.4f" % (name, n, partB_exact(n, 1, F, f0),
                  partB_exact(n, n // 2, F, f0), partB_exact(n, n - 1, F, f0)))
    print("Part C' (estimated, 200 games a cell, binomial s.e.), n = 12, normal shock, sigma^2 = 1/16")
    lawz = (("normal", lambda r, sh: SIG * r.standard_normal(sh)), ("Rademacher", lambda r, sh: SIG * r.choice([-1.0, 1.0], sh)))
    for ei, (nm, samp) in enumerate(lawz):
        print("  %-10s" % nm, "  ".join("theta=%g: %.3f (%.3f)" % c for c in partC(nm, samp, 12, ei)))
    print("runtime %.0f s" % (time.time() - t0))
