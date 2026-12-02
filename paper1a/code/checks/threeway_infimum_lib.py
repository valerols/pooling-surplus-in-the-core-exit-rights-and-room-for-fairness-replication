r"""threeway_infimum_lib.py: floating-point tools for the infimum in Proposition 36 (prop:threeway) (Paper 1A).
Plan: results/certificate-families/PREREG-threeway-infimum.md. Not a certificate.

 * bvnu(h, k, r): Pr(X > h, Y > k) for a standard bivariate normal with correlation r (Genz 2004, the algorithm of
   bvnu.m, vectorised over h and k for a scalar r).
 * p2_direct(kappa, K, n): Pr(d in T, d' in T) by quadrature in the singular basis of K = U diag(s1, s2) V^T. With
   t = u1.d, x = u2.d, t' = v1.d', x' = v2.d', the pairs (t, t') and (x, x') are independent with correlations s1 and
   s2. So p2 = int phi(t) int phi(z) R(t, s1 t + sqrt(1 - s1^2) z) dz dt, with R the bivariate normal probability
   (correlation s2) of the rectangle chord_u(t) x chord_v(t'). The t range is cut at the projections of the triangle's
   corners and at the pulled-back corners of the second triangle, the z range at the corners of the second triangle,
   so that every piece is smooth. n Gauss-Legendre nodes per piece. Exact in the limit also when s1 = 1.
 * tables(kappas, nth): p3, alpha, s_T^2 and the angle suprema A0, B1, B2, B3 of the Hermite majorant (Lemma 3 of the
   PREREG), as in threeway_majorant_scan.py but at the given kappas and with nth angles.
 * majorants(tab, s1, s2): the three majorants H, W, L of psi3 on the kappas of the table.
"""
import itertools, math
import numpy as np
from scipy import special

PHI0 = 1 / math.sqrt(2 * math.pi)
Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0, -2 / math.sqrt(6)]])
PERMS = [np.eye(3)[list(p)] / 3 for p in itertools.permutations(range(3))]
PARITY = [(-1) ** sum(1 for i in range(3) for j in range(i) if p[j] > p[i]) for p in itertools.permutations(range(3))]
U = np.full((3, 3), 1 / 9)
_X10, _W10 = np.polynomial.legendre.leggauss(20)


def Phi(x):
    return special.ndtr(x)


def bvnu(h, k, r):
    h = np.asarray(h, float); k = np.asarray(k, float)
    if r == 0:
        return Phi(-h) * Phi(-k)
    tp = 2 * math.pi; hk = h * k
    x = _X10; w = _W10
    if abs(r) < 0.925:
        hs = (h * h + k * k) / 2; asr = math.asin(r) / 2
        sn = np.sin(asr * (x + 1))
        bvn = np.zeros_like(hk)
        for s, ww in zip(sn, w):
            bvn += ww * np.exp((s * hk - hs) / (1 - s * s))
        return np.clip(bvn * asr / tp + Phi(-h) * Phi(-k), 0, 1)
    if r < 0:
        k = -k; hk = -hk
    bvn = np.zeros_like(hk)
    if abs(r) < 1:
        as_ = 1 - r * r; a = math.sqrt(as_); bs = (h - k) ** 2
        asr = -(bs / as_ + hk) / 2; c = (4 - hk) / 8; d = (12 - hk) / 80
        bvn = np.where(asr > -100, a * np.exp(np.maximum(asr, -100)) * (1 - c * (bs - as_) * (1 - d * bs) / 3 + c * d * as_ ** 2), 0.0)
        b = np.sqrt(bs); sp = math.sqrt(tp) * Phi(-b / a)
        bvn = bvn - np.where(hk > -100, np.exp(-np.maximum(hk, -100) / 2) * sp * b * (1 - c * bs * (1 - d * bs) / 3), 0.0)
        a = a / 2
        acc = np.zeros_like(hk)
        for xx, ww in zip(x, w):
            xs = (a * (xx + 1)) ** 2
            asr = -(bs / xs + hk) / 2
            sp2 = 1 + c * xs * (1 + 5 * d * xs)
            rs = math.sqrt(1 - xs); ep = np.exp(-(hk / 2) * xs / (1 + rs) ** 2) / rs
            acc += np.where(asr > -100, ww * np.exp(np.maximum(asr, -100)) * (sp2 - ep), 0.0)
        bvn = (a * acc - bvn) / tp
    if r > 0:
        bvn = bvn + Phi(-np.maximum(h, k))
    else:
        L = np.where(h < 0, Phi(k) - Phi(h), Phi(-h) - Phi(-k))
        bvn = np.where(h >= k, -bvn, L - bvn)
    return np.clip(bvn, 0, 1)


def rect(l, h, l2, h2, r):
    """Pr(l < X < h, l2 < Y < h2), correlation r."""
    return np.maximum(bvnu(l, l2, r) - bvnu(h, l2, r) - bvnu(l, h2, r) + bvnu(h, h2, r), 0.0)


def corners(c):
    """The three corners of T = {d : q_a.d <= c}."""
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        out.append(np.linalg.solve(np.array([Q[a], Q[b]]), np.array([c, c])))
    return np.array(out)


def chord(u1, u2, t, c):
    """The interval of x with t u1 + x u2 in T (lo > hi when empty), vectorised over t."""
    lo = np.full(np.shape(t), -np.inf); hi = np.full(np.shape(t), np.inf)
    for q in Q:
        a, b = q @ u1, q @ u2
        if abs(b) < 1e-13:
            bad = a * t > c
            lo = np.where(bad, np.inf, lo)
            continue
        bd = (c - a * t) / b
        if b > 0:
            hi = np.minimum(hi, bd)
        else:
            lo = np.maximum(lo, bd)
    return lo, hi


def p3_direct(kappa, n=48):
    c = 2 * kappa / math.sqrt(3); X, W = np.polynomial.legendre.leggauss(n)
    u1 = np.array([1.0, 0.0]); u2 = np.array([0.0, 1.0])
    tu = np.clip(np.sort(corners(c) @ u1), -10, 10); tot = 0.0
    for a, b in zip(tu[:-1], tu[1:]):
        if b - a < 1e-15:
            continue
        t = 0.5 * (b - a) * (X + 1) + a; lo, hi = chord(u1, u2, t, c)
        tot += np.sum(0.5 * (b - a) * W * np.exp(-t * t / 2) * PHI0 * np.maximum(Phi(hi) - Phi(lo), 0))
    return float(tot)


def p2_direct(kappa, K, n=24):
    c = 2 * kappa / math.sqrt(3)
    Um, s, Vt = np.linalg.svd(K)
    s1, s2 = min(float(s[0]), 1.0), min(float(s[1]), 1.0)
    u1, u2 = Um[:, 0], Um[:, 1]; v1, v2 = Vt[0], Vt[1]
    cs = corners(c); tu = np.sort(cs @ u1); tv = np.sort(cs @ v1)
    sa = math.sqrt(max(1 - s1 * s1, 0.0))
    X, W = np.polynomial.legendre.leggauss(n)
    br = list(tu)
    if s1 > 1e-9:
        br += [float(np.clip(x / s1, tu[0], tu[2])) for x in tv]
        if 1e-9 <= sa < 0.3:
            br += [float(np.clip((x + sg * 6 * sa) / s1, tu[0], tu[2])) for x in tv for sg in (-1, 1)]
    br = np.clip(np.sort(np.array(br)), -10, 10)
    tot = 0.0
    for a, b in zip(br[:-1], br[1:]):
        if b - a < 1e-14:
            continue
        t = 0.5 * (b - a) * (X + 1) + a; wt = 0.5 * (b - a) * W * np.exp(-t * t / 2) * PHI0
        lo, hi = chord(u1, u2, t, c)
        if sa < 1e-9:
            tp_ = s1 * t; lo2, hi2 = chord(v1, v2, tp_, c)
            ok = (hi2 > lo2) & (hi > lo)
            val = np.where(ok, rect(np.where(ok, lo, 0), np.where(ok, hi, 0), np.where(ok, lo2, 0), np.where(ok, hi2, 0), s2), 0.0)
            tot += np.sum(wt * val)
            continue
        inner = np.zeros_like(t)
        zb = np.clip((tv[None, :] - s1 * t[:, None]) / sa, -10, 10)
        for j in range(2):
            za, zc = zb[:, j], zb[:, j + 1]
            z = 0.5 * (zc - za)[:, None] * (X[None, :] + 1) + za[:, None]
            wz = 0.5 * (zc - za)[:, None] * W[None, :] * np.exp(-z * z / 2) * PHI0
            tp_ = s1 * t[:, None] + sa * z
            lo2, hi2 = chord(v1, v2, tp_, c)
            L = np.broadcast_to(lo[:, None], z.shape); H = np.broadcast_to(hi[:, None], z.shape)
            ok = (hi2 > lo2) & (H > L)
            val = np.where(ok, rect(np.where(ok, L, 0), np.where(ok, H, 0), np.where(ok, lo2, 0), np.where(ok, hi2, 0), s2), 0.0)
            inner += np.sum(wz * val, axis=1)
        tot += np.sum(wt * inner)
    return float(tot)


def phi(x):
    xf = np.where(np.isfinite(x), x, 0.0)
    return np.where(np.isfinite(x), np.exp(-xf * xf / 2) * PHI0, 0.0)


def angle_stats(kappa, theta, n=200):
    """(G0, G1, G2) of Lemma 3 at one angle, and p3, E[t^2 1_T], E[x^2 1_T] as a by-product."""
    c = 2 * kappa / math.sqrt(3); X, W = np.polynomial.legendre.leggauss(n)
    u1 = np.array([math.cos(theta), math.sin(theta)]); u2 = np.array([-math.sin(theta), math.cos(theta)])
    tu = np.clip(np.sort(corners(c) @ u1), -12, 12); out = np.zeros(5)
    for a, b in zip(tu[:-1], tu[1:]):
        if b - a < 1e-15:
            continue
        t = 0.5 * (b - a) * (X + 1) + a; w = 0.5 * (b - a) * W * np.exp(-t * t / 2) * PHI0
        lo, hi = chord(u1, u2, t, c)
        ok = hi > lo; lo = np.where(ok, lo, 0.0); hi = np.where(ok, hi, 0.0)
        g0 = Phi(hi) - Phi(lo); g1 = phi(lo) - phi(hi); g2 = lo * phi(lo) - hi * phi(hi)
        out += np.array([np.sum(w * g0 * g0), np.sum(w * g1 * g1), np.sum(w * g2 * g2) / 2, np.sum(w * g0), np.sum(w * g2)])
    return out


def tables(kappas, nth=61, n=200):
    """p3, alpha, sT2 and A0, B1, B2, B3 at the given kappas (angles on [0, pi/3], nth of them)."""
    kappas = np.asarray(kappas, float); m = len(kappas)
    P3 = np.zeros(m); AL = np.zeros(m); hi = np.zeros((m, 3)); lo = np.zeros((m, 3)); smin = np.zeros(m)
    for i, k in enumerate(kappas):
        v = np.array([angle_stats(k, th, n) for th in np.linspace(0, math.pi / 3, nth)])
        P3[i] = v[:, 3].mean(); AL[i] = v[:, 4].mean()
        hi[i] = v[:, :3].max(0); lo[i] = v[:, :3].min(0); smin[i] = v[:, :3].sum(1).min()
    rho = P3 - P3 ** 2 - AL ** 2
    A0 = np.clip(hi[:, 0] - P3 ** 2 - AL ** 2 / 2, 0, rho); B1 = np.clip(hi[:, 1], 0, rho)
    B2 = np.clip(hi[:, 2] - AL ** 2 / 2, 0, rho); B3 = np.clip(P3 - lo.sum(1), 0, rho)
    return dict(kappa=kappas, p3=P3, alpha=AL, sT2=1 + AL / P3, rho=rho, A0=A0, B1=B1, B2=B2, B3=B3)


def majorants(tab, s1, s2):
    """H, W, L of psi3 on the kappas of the table (L = +inf when s1 = 1)."""
    k = tab["kappa"]; p = tab["p3"]; al = tab["alpha"]
    H = np.log1p((0.5 * al ** 2 * (s1 * s1 + s2 * s2) + s1 ** 3 * tab["A0"] + s1 ** 2 * s2 * tab["B1"]
                  + s1 * s2 ** 2 * tab["B2"] + s2 ** 3 * tab["B3"]) / p ** 2)
    W = -np.log(p) + np.log(special.erf(math.sqrt(3) * k / math.sqrt(max(1 - s2 * s2, 1e-300))))
    if s1 < 1 - 1e-12:
        M2 = s1 ** 2 / (1 - s1 ** 2) ** 2 + s2 ** 2 / (1 - s2 ** 2) ** 2; Mop = s1 / (1 - s1 ** 2)
        L = -0.5 * math.log((1 - s1 ** 2) * (1 - s2 ** 2)) + np.log1p(
            0.5 * tab["sT2"] ** 2 * M2 * np.exp(np.minimum(8 * k ** 2 * Mop, 700)))
    else:
        L = np.full(len(k), np.inf)
    return H, W, L


def moments(kappa, n=120):
    """E[f 1_T] for f = 1, (|z|^2 - 2)/2 (alpha), Im z^3 = 3 x^2 y - y^3, |z|^4 - 8|z|^2 + 8, Im z^3 (|z|^2 - 8)."""
    c = 2 * kappa / math.sqrt(3); X, W = np.polynomial.legendre.leggauss(n)
    rho = c * math.sqrt(1.5); ylo, yhi = -min(rho, 12.0), min(2 * rho, 12.0)
    y = 0.5 * (yhi - ylo) * (X + 1) + ylo; wy = 0.5 * (yhi - ylo) * W
    half = np.minimum(math.sqrt(2) * (c - y / math.sqrt(6)), 12.0)
    x = half[:, None] * X[None, :]
    w = (wy * half)[:, None] * W[None, :] * np.exp(-(x * x + (y * y)[:, None]) / 2) / (2 * math.pi)
    yy = np.broadcast_to(y[:, None], x.shape); r2 = x * x + yy * yy; im3 = 3 * x * x * yy - yy ** 3
    return np.array([np.sum(w), np.sum(w * (r2 - 2)) / 2, np.sum(w * im3), np.sum(w * (r2 * r2 - 8 * r2 + 8)),
                     np.sum(w * im3 * (r2 - 8))])


def add_moments(tab):
    mo = np.array([moments(k) for k in tab["kappa"]])
    tab["m3"] = mo[:, 2] ** 2 / 24; tab["m4"] = mo[:, 3] ** 2 / 64; tab["m5"] = mo[:, 4] ** 2 / 384
    tab["p3b"] = mo[:, 0]; tab["alphab"] = mo[:, 1]
    return tab


def lam(s1, s2):
    """The factors of K on the Hermite components of degree 2..5 of the triangle's indicator."""
    a = (s1 + s2) / 2; b = (s1 - s2) / 2
    return ((s1 * s1 + s2 * s2) / 2, a ** 3 + b ** 3, a ** 4 + 4 * a * a * b * b + b ** 4,
            a ** 3 * (a * a + 4 * b * b) + b ** 3 * (4 * a * a + b * b))


def majorant_Hc(tab, s1, s2):
    """Hermite majorant without angles: the components of degree 2..5 exactly, the rest by s1^6."""
    p = tab["p3"]; l2, l3, l4, l5 = lam(s1, s2)
    m2 = tab["alpha"] ** 2; rest = np.maximum(p - p * p - m2 - tab["m3"] - tab["m4"] - tab["m5"], 0)
    return np.log1p((m2 * l2 + tab["m3"] * l3 + tab["m4"] * l4 + tab["m5"] * l5 + s1 ** 6 * rest) / (p * p))


def I_of(mu):
    m = mu[mu > 0]
    return float(np.sum(m * np.log(9 * m)))


def K_of(mu):
    return Q.T @ (3 * mu) @ Q


def offmass(mu):
    return min(1 - 3 * float(np.sum(mu * P)) for P in PERMS)
