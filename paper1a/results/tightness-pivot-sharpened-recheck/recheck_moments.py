r"""recheck_moments.py (independent check of a working note): the recheck's own floating-point evaluation of the
two moments that are new in the note, written from their definitions and not from the note's code.

  M2(n, tau, lam, gam, factor)  = E[ exp(-lam (S - (n - 2) x)^+) K(S/2 - (n - 1) x) ],  S ~ N(0, 2 tau (1 - 2/n)),
                                  x = |N(0, 1 + tau/n)| independent; factor "K2" (Lemma S4: 2G(c) - 1 for c < 0,
                                  exp(2ac)(2G(-c) - 1) for c >= 0) or "Kt" (Lemma C0: G(c)^2, exp(2ac) G(-c)^2).
  MtwoH(n, tau, k, lam, cK, b1, b2, bK, m)
                                = E[ G_k(-S/k - x; lam cK k/m)^m G_k(S/k - (n-1)x; lam bK k/(k-m))^(k-m) P(x, S)^(n-k) ],
                                  S ~ N(0, k tau (1 - k/n)); for bK = 0 the factor of K is G_k(-S/k - x; lam cK)^k.
  P(x, S) = E psi(Y), Y ~ N(0, v'), psi(y) = exp(lam b1 (-y - u - x)^+ + lam b2 (y + u - (n - 1) x)^+), u = -S/(n - k),
  evaluated in closed form by splitting the line at the two kinks (derived here; `P_quad` checks it by quadrature).

Both are two-dimensional integrals over (x, S), done by Gauss-Legendre panels with the panels of S split at every kink
or transition point of the integrand (moving with x), in double precision, returning M - 1 without cancellation
(the integrand minus one is formed in log space with expm1). Accuracy is judged by doubling the panels.
"""
import math

import numpy as np
from scipy.special import log_ndtr, ndtr

_GL = {}


def gl(q):
    if q not in _GL:
        _GL[q] = np.polynomial.legendre.leggauss(q)
    return _GL[q]


def logG(c, a, sv):
    """Log E exp(a (Y + c)^+), Y ~ N(0, sv^2)  (a >= 0 or any real)."""
    return np.logaddexp(log_ndtr(-c / sv), a * c + a * a * sv * sv / 2 + log_ndtr(c / sv + a * sv))


def Gm1(c, a, sv):
    """G - 1 = exp(a c + a^2 sv^2/2) Phi(c/sv + a sv) - Phi(c/sv)."""
    return np.exp(a * c + a * a * sv * sv / 2 + log_ndtr(c / sv + a * sv)) - ndtr(c / sv)


def P_closed(x, S, n, k, tau, B1, B2):
    """P(x, S) - 1 (B1 = lam b1 <= 0 <= B2 = lam b2)."""
    sv = math.sqrt(tau * (1 - 1 / (n - k)))
    u = -S / (n - k)
    c1 = -u - x
    c2 = u - (n - 1) * x
    t1 = np.exp(B1 * c1 + B1 * B1 * sv * sv / 2 + log_ndtr(c1 / sv + B1 * sv)) - ndtr(c1 / sv)
    t2 = np.exp(B2 * c2 + B2 * B2 * sv * sv / 2 + log_ndtr(c2 / sv + B2 * sv)) - ndtr(c2 / sv)
    return t1 + t2


def P_quad(x, S, n, k, tau, B1, B2, q=4000):
    sv = math.sqrt(tau * (1 - 1 / (n - k)))
    u = -S / (n - k)
    y = np.linspace(-12 * sv, 12 * sv, q)
    psi = np.exp(B1 * np.maximum(-y - u - x, 0) + B2 * np.maximum(y + u - (n - 1) * x, 0))
    dens = np.exp(-y * y / (2 * sv * sv)) / (sv * math.sqrt(2 * math.pi))
    return np.trapezoid(psi * dens, y) - 1


def _xgrid(s, xs, P1, P2, q):
    t, w = gl(q)
    X = 10 * s
    X2 = min(xs, X / 2)
    e = np.concatenate([np.linspace(0, X2, P1 + 1), np.linspace(X2, X, P2 + 1)[1:]])
    lo, hi = e[:-1, None], e[1:, None]
    h = (hi - lo) / 2
    return (lo + h * (t[None, :] + 1)).ravel(), (h * w[None, :]).ravel()


def _sgrid(xn, brk, R, P, q):
    """For each x node, Gauss-Legendre nodes on [-R, R] split at the breakpoints brk (list of arrays over x)."""
    t, w = gl(q)
    pts = [np.full_like(xn, -R)] + [np.clip(b, -R, R) for b in brk] + [np.full_like(xn, R)]
    pts = np.sort(np.stack(pts, axis=1), axis=1)
    nodes, wts = [], []
    for a in range(pts.shape[1] - 1):
        lo, hi = pts[:, a], pts[:, a + 1]
        for pnl in range(P):
            l = lo + (hi - lo) * pnl / P
            r = lo + (hi - lo) * (pnl + 1) / P
            h = (r - l) / 2
            nodes.append(l[:, None] + h[:, None] * (t[None, :] + 1))
            wts.append(h[:, None] * w[None, :])
    return np.concatenate(nodes, axis=1), np.concatenate(wts, axis=1)


def M2m1(n, tau, lam, gam, factor="K2", P=24, q=16, PX=(60, 40)):
    """M2 - 1 (or Mt_2 - 1 with factor 'Kt') for j = 2."""
    a = lam * gam
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(2 * tau * (1 - 2 / n))
    sv = math.sqrt(tau / 2)
    R = 16 * sig + 2 * a * sig * sig + 1.0
    xn, wx = _xgrid(s, 3 * R / (n - 2), PX[0], PX[1], q)
    wx = wx * 2 * np.exp(-xn * xn / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    S, wS = _sgrid(xn, [(n - 2) * xn, 2 * (n - 1) * xn], R, P, q)
    wS = wS * np.exp(-S * S / (2 * sig * sig)) / (sig * math.sqrt(2 * math.pi))
    X = xn[:, None]
    c = S / 2 - (n - 1) * X
    pos = c >= 0
    if factor == "K2":
        lk = np.where(pos, 2 * a * c + np.log1p(2 * Gm1(-c, a, sv)), np.log1p(2 * Gm1(c, a, sv)))
    else:
        lk = np.where(pos, 2 * a * c + 2 * logG(-c, a, sv), 2 * logG(c, a, sv))
    f = np.expm1(-lam * np.maximum(S - (n - 2) * X, 0) + lk)
    mass = (wS.sum(axis=1) @ wx)
    return float((f * wS).sum(axis=1) @ wx), mass


def MtwoHm1(n, tau, k, lam, cK, b1, b2, bK=0.0, m=1, P=16, q=16, PX=(60, 40)):
    a, B1, B2, b = lam * cK, lam * b1, lam * b2, lam * bK
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(k * tau * (1 - k / n))
    svk = math.sqrt(tau * (1 - 1 / k))
    R = 16 * sig + (a * k + B2 + b * k) * sig * sig + 1.0
    xn, wx = _xgrid(s, 3 * R / (n - 1), PX[0], PX[1], q)
    wx = wx * 2 * np.exp(-xn * xn / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    brk = [-k * xn, k * (n - 1) * xn, (n - k) * xn, -(n - k) * (n - 1) * xn]
    S, wS = _sgrid(xn, brk, R, P, q)
    wS = wS * np.exp(-S * S / (2 * sig * sig)) / (sig * math.sqrt(2 * math.pi))
    X = xn[:, None]
    if bK > 0:
        lk = m * logG(-S / k - X, a * k / m, svk) + (k - m) * logG(S / k - (n - 1) * X, b * k / (k - m), svk)
    else:
        lk = k * logG(-S / k - X, a, svk)
    lp = (n - k) * np.log1p(P_closed(X, S, n, k, tau, B1, B2))
    f = np.expm1(lk + lp)
    mass = (wS.sum(axis=1) @ wx)
    return float((f * wS).sum(axis=1) @ wx), mass
