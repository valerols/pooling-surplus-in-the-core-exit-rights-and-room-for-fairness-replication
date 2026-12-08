"""Floating-point J3(mu) = 2 int_0^inf psi3(kappa, K(mu)) dkappa by direct quadrature (independent of the certificate
code). p2 = E[1_T(d) P(d' in T | d)], d' | d normal with mean K^T d and covariance I - K^T K. In the singular bases
e = U1^T d, e' = V1^T d': e'_i = s_i e_i + sqrt(1 - s_i^2) Z_i. The inner probability is integrated over e'_1 by piecewise
Gauss-Legendre on the chord (or is exact when s1 = 1) and is a difference of normal distribution functions in e'_2; the outer
integral over d in T uses Gauss-Legendre in (d2, d1)."""
import math
import numpy as np
from scipy.special import ndtr
from common import Q, S2, S3, chord, p3

XL, WL = np.polynomial.legendre.leggauss(40)


def p2(kap, K, n=64):
    U1, s, V1t = np.linalg.svd(K); V1 = V1t.T
    s1, s2 = min(s[0], 1.0), min(s[1], 1.0)
    c = 2 * kap / S3; r = S2 * kap
    A = Q @ V1
    xg, wg = np.polynomial.legendre.leggauss(n)
    y = r * (0.5 + 1.5 * xg); wy = 1.5 * r * wg
    tot = 0.0
    for yi, wyi in zip(y, wy):
        h = (2 * r - yi) / S3
        x = h * xg; wx = h * wg
        d = np.stack([x, np.full_like(x, yi)], 1)
        e = d @ U1
        dens = np.exp(-(x * x + yi * yi) / 2) / (2 * math.pi)
        corners = np.array([[0, 2 * r], [S2 * S3 * kap, -r], [-S2 * S3 * kap, -r]]) @ V1
        zc = np.sort(corners[:, 0])
        mean1 = s1 * e[:, 0]
        if s1 >= 1 - 1e-13:
            z = mean1[:, None] + 0 * XL[None, :1]; wz = np.ones((len(x), 1))
        else:
            sd1 = math.sqrt(1 - s1 * s1)
            zl = np.maximum(zc[0], mean1 - 9 * sd1); zr = np.minimum(zc[2], mean1 + 9 * sd1)
            zs, ws = [], []
            for pa, pb in ((zc[0], zc[1]), (zc[1], zc[2])):
                a_ = np.clip(pa, zl, zr); b_ = np.clip(pb, zl, zr)
                zz = 0.5 * (a_ + b_)[:, None] + 0.5 * (b_ - a_)[:, None] * XL[None, :]
                ww = 0.5 * (b_ - a_)[:, None] * WL[None, :] * np.exp(-((zz - mean1[:, None]) / sd1) ** 2 / 2) / (sd1 * math.sqrt(2 * math.pi))
                zs.append(zz); ws.append(ww)
            z = np.concatenate(zs, 1); wz = np.concatenate(ws, 1)
        lo = np.full(z.shape, -np.inf); hi = np.full(z.shape, np.inf)
        for a in range(3):
            b = A[a, 1]; rhs = c - A[a, 0] * z
            if abs(b) < 1e-14:
                lo = np.where(rhs < 0, np.inf, lo); continue
            v = rhs / b
            if b > 0: hi = np.minimum(hi, v)
            else: lo = np.maximum(lo, v)
        hi = np.maximum(hi, lo)
        m = s2 * e[:, 1][:, None]
        if s2 >= 1 - 1e-13:
            pr = ((m >= lo) & (m <= hi)).astype(float)
        else:
            sd = math.sqrt(1 - s2 * s2)
            pr = ndtr((hi - m) / sd) - ndtr((lo - m) / sd)
        inner = np.sum(pr * wz, 1)
        tot += wyi * np.sum(wx * dens * inner)
    return tot


def J3(K, n=64, pieces=None):
    if pieces is None:
        pieces = np.r_[0, np.geomspace(1e-5, 0.1, 9), np.linspace(0.2, 1.6, 8), 2.0, 2.5, 3.2, 4.0, 5.0, 6.0]
    xg, wg = np.polynomial.legendre.leggauss(10)
    tot = 0.0; vals = []
    for a, b in zip(pieces[:-1], pieces[1:]):
        for k, w in zip(0.5 * (a + b) + 0.5 * (b - a) * xg, 0.5 * (b - a) * wg):
            pp = p3(k); q2 = p2(k, K, n)
            ps = math.log(max(q2, 1e-300) / (pp * pp))
            tot += w * ps; vals.append((float(k), ps))
    return 2 * tot, vals
