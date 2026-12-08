r"""pivotfloor_fast.py: floating-point evaluation of the one-market moments of the pivot floor, for parameter searches.

Nothing here is certified. The functions choose the free parameters (gamma, rho, theta and the Chernoff
parameters) that pivotfloor_sharpen.py then certifies with ball arithmetic (pivotfloor_certify.py).

  logM_group_1d(n, tau, j, lam, gam, j1=None, gam1=None)
        log of the bound of Lemma C1 of a working note (the one-dimensional form of the group
        moment). With j1 and gam1 the group has j1 members whose pivot costs are counted with gam1 and j - j1 with
        gam, and the factor is G(c; lam gam1)^j1 G(c; lam gam)^(j - j1) for every c. With exact2 (the default)
        and j = 2 the factor is the exact moment of two members (Lemma S4 of a working note).
  logM_member_1d(n, tau, lam, cs, co, kp)        log of Mmem, by Lemma C2.
  logM_two(n, tau, k, lam, cK, b1, b2, bK=0, m=1)  log of the two-sided moment of Lemma 7(b) of the working note;
        with bK > 0 the members of K also carry bK times their pivot cost, bounded by Hoelder's inequality with
        exponents k/m and k/(k - m) (Lemma S3 of a working note).
  min_lam(f, tau)                                 minimise f over the Chernoff parameter.
"""
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtr

np.seterr(over="ignore", under="ignore", invalid="ignore", divide="ignore")
_GL = {}


def _gl(m):
    if m not in _GL:
        _GL[m] = np.polynomial.legendre.leggauss(m)
    return _GL[m]


def _panels(breaks, m=16):
    t, w = _gl(m)
    lo = np.asarray(breaks[:-1])[:, None]
    hi = np.asarray(breaks[1:])[:, None]
    half = (hi - lo) / 2
    return (lo + half * (t[None, :] + 1)).ravel(), (half * w[None, :]).ravel()


def _logG(c, a, sv):
    """Log E exp(a (Y + c)^+), Y ~ N(0, sv^2), computed without overflow."""
    t1 = log_ndtr(-c / sv)
    t2 = a * c + a * a * sv * sv / 2 + log_ndtr(c / sv + a * sv)
    return np.logaddexp(t1, t2)


def _grid(C1, c1, C2, n1=40, n2=120, n3=60):
    parts = []
    if c1 < C1:
        parts.append(np.linspace(-C1, -c1, n1 + 1)[:-1])
        parts.append(np.linspace(-c1, 0.0, n2 + 1))
    else:
        parts.append(np.linspace(-C1, 0.0, n1 + n2 + 1))
    neg = np.concatenate(parts)
    pos = np.linspace(0.0, C2, n3 + 1)
    return _panels(neg), _panels(pos)


def logM_group_1d(n, tau, j, lam, gam, j1=None, gam1=None, exact2=True):
    a = lam * gam
    s2 = 1 + tau / n
    sig2 = j * tau * (1 - j / n)
    sc2 = sig2 / (j * j)
    sv = math.sqrt(tau * (1 - 1 / j))
    P = 1 / s2 + (n - 1) ** 2 / sc2
    sP = math.sqrt(P)
    vc = sc2 + (n - 1) ** 2 * s2
    kap = n * (j - 1)
    e2 = -1 / (2 * vc)
    e1 = lam * (-j + (n - 1) * kap / (sc2 * P))
    e0 = lam * lam * kap * kap / (2 * P)
    g2 = (n - 1) / (sc2 * sP)
    g1 = g2 - j * sP / kap
    g0 = lam * kap / sP
    lognorm = math.log(2 / math.sqrt(2 * math.pi * vc))
    s, sig = math.sqrt(s2), math.sqrt(sig2)
    C1 = 12 * ((n - 1) * s + sig / j)
    C2 = 12 * sig / j + a * sig2 / j
    c1 = 12 * (sv + sig / j) + a * sv * sv
    (cn, wn), (cp, wp) = _grid(C1, c1, C2)
    mixed = j1 is not None and gam1 is not None and gam1 != gam

    def logK(c, positive):
        if mixed:
            return j1 * _logG(c, lam * gam1, sv) + (j - j1) * _logG(c, a, sv)
        if exact2 and j == 2:
            if positive:
                return 2 * a * c + np.log(2 * np.exp(_logG(-c, a, sv)) - 1)
            return np.log(2 * np.exp(_logG(c, a, sv)) - 1)
        if positive:
            return a * j * c + j * _logG(-c, a, sv)
        return j * _logG(c, a, sv)

    def J(c, lam_on):
        E1, E0, G0 = (e1, e0, g0) if lam_on else (0.0, 0.0, 0.0)
        pos = np.exp(lognorm + (e2 * c + E1) * c + E0 + log_ndtr(-g2 * c - G0))
        neg = np.exp(lognorm + e2 * c * c) * (ndtr(g1 * c) - ndtr(g2 * c)) \
            + np.exp(lognorm + (e2 * c + E1) * c + E0 + log_ndtr(-g1 * c - G0))
        return np.where(c >= 0, pos, neg)

    tot = 0.0
    for c, w, positive in ((cn, wn, False), (cp, wp, True)):
        Jl = J(c, True)
        tot += float((np.expm1(logK(c, positive)) * Jl * w).sum()) + float(((Jl - J(c, False)) * w).sum())
    return math.log1p(tot)


def logM_member_1d(n, tau, lam, cs, co, kp):
    a = lam * co
    s2 = 1 + tau / n
    ve = tau * (1 - 1 / n)
    sc2 = ve / (n - 1) ** 2
    sv = math.sqrt(tau * (1 - 1 / (n - 1)))
    P = 1 / s2 + 1 / sc2
    sP = math.sqrt(P)
    vc = sc2 + s2
    beta = lam * cs * n
    e2 = -1 / (2 * vc)
    e1 = -lam * cs * (n - 1) + beta / (sc2 * P)
    e0 = beta * beta / (2 * P)
    g2 = 1 / (sc2 * sP)
    g1 = g2 - (n - 1) * sP / n
    g0 = beta / sP
    lognorm = math.log(2 / math.sqrt(2 * math.pi * vc))
    s, sc = math.sqrt(s2), math.sqrt(sc2)
    am = (n - 1) * lam * max(cs, 0.0)
    ap = (n - 1) * (lam * max(kp, 0.0) + max(a, 0.0))
    C1 = 24 * (s + sc) + 2 * am * (s2 + sc2)
    C2 = 12 * sc + ap * sc2
    c1 = 12 * (sv + sc) + abs(a) * sv * sv + am * sc2
    (cn, wn), (cp, wp) = _grid(C1, c1, C2, n1=80)

    def J(c, on):
        E1, E0, G0 = (e1, e0, g0) if on else (0.0, 0.0, 0.0)
        pos = np.exp(lognorm + e2 * c * c + log_ndtr(-g2 * c))
        neg = np.exp(lognorm + (e2 * c + E1) * c + E0) * (ndtr(g1 * c + G0) - ndtr(g2 * c + G0)) \
            + np.exp(lognorm + e2 * c * c + log_ndtr(-g1 * c))
        return np.where(c >= 0, pos, neg)

    tot = 0.0
    for c, w in ((cn, wn), (cp, wp)):
        Jl = J(c, True)
        logK = lam * kp * (n - 1) * np.maximum(c, 0) + (n - 1) * _logG(c, a, sv)
        tot += float((np.expm1(logK) * Jl * w).sum()) + float(((Jl - J(c, False)) * w).sum())
    return math.log1p(tot)


def logM_two(n, tau, k, lam, cK, b1, b2, bK=0.0, m=1, nx=40, ns=10):
    a, B1, B2, b = lam * cK, lam * b1, lam * b2, lam * bK
    svk = math.sqrt(tau * (1 - 1 / k))
    svc = math.sqrt(tau * (1 - 1 / (n - k)))
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(k * tau * (1 - k / n))
    ext = (abs(a) * (k if bK > 0 else 1) + abs(B1) + abs(B2) + 2 * b) * tau
    Xmax = min(9 * s, 11 * math.sqrt(tau) + ext)
    X2 = min((11 * math.sqrt(tau) + ext) / (n - 1), 0.5 * Xmax)
    x, wx = _panels(np.concatenate([np.linspace(0, X2, nx + 1), np.linspace(X2, Xmax, nx + 1)[1:]]), 12)
    wx = wx * 2 * np.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    S, wS = _panels(np.linspace(-9 * sig - (a + B2) * sig * sig, 9 * sig + b * sig * sig, ns + 1), 20)
    wS = wS * np.exp(-S * S / (2 * sig * sig)) / (sig * math.sqrt(2 * math.pi))
    X = x[:, None]
    U = (-S / (n - k))[None, :]
    if bK > 0:
        logK = m * _logG(-S[None, :] / k - X, a * k / m, svk) + (k - m) * _logG(S[None, :] / k - (n - 1) * X, b * k / (k - m), svk)
    else:
        logK = k * _logG(-S[None, :] / k - X, a, svk)
    vcc = svc * svc
    q1 = np.exp(B1 * (-U - X) + B1 * B1 * vcc / 2 + log_ndtr((-U - X) / svc + B1 * svc))
    q2 = np.exp(B2 * (U - (n - 1) * X) + B2 * B2 * vcc / 2 + log_ndtr((U - (n - 1) * X) / svc + B2 * svc))
    Pm1 = (q1 - ndtr((-U - X) / svc)) + (q2 - ndtr((U - (n - 1) * X) / svc))
    val = np.expm1(logK + (n - k) * np.log1p(Pm1))
    return math.log1p(float((val * wS[None, :]).sum(axis=1) @ wx))


def min_lam(f, tau, lo=1e-3, hi=60.0, xatol=2e-3):
    sq = math.sqrt(tau)
    r = minimize_scalar(lambda L: f(math.exp(L)), bounds=(math.log(lo / sq), math.log(hi / sq)), method="bounded",
                        options={"xatol": xatol})
    return r.fun, math.exp(r.x)
