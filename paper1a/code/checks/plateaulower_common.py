r"""plateaulower_common.py: shared functions of the task "a finite-market lower bound for the plateau" (note
a working note, prompt a working note).

The model and the law of one market are those of plateau_common.py (the checked independently note a working note): x = |m|,
eta centred normal and independent of x, and the pivot cost of a group A of a members is f_1(A) = (eta(A) - (n - a) x)^+.

The reduction of the note (Lemma G1). Let Q = {1, ..., 2a}, pair its members as (2j - 1, 2j), and for a word
w in {-1, +1}^a let A_w take member 2j - 1 of pair j if w_j = +1 and member 2j otherwise. With

    S = eta(Q),   s = S - 2 (n - a) x,   b = |s|/sqrt(2 tau),   h_j = (eta_{2j-1} - eta_{2j})/sqrt(2 tau),

the vector h is standard normal in R^a and independent of (S, x), and

    f_1(A_w) + f_1(Q minus A_w) = s^+ + sqrt(tau/2) (|<w, h>| - b)^+ .

Objects (no computation runs at import):
  iota0, iota2             the closed forms of int_0^inf J db / sqrt(a) and int_0^inf b^2 J db / a^(3/2) (Lemma G3);
  J_closed, J_direct       J(b) = E[c^2 | b], c = Psi'_{b, m2}(P), P ~ N(0, m1): as 2 int_{-lam}^{lam} p_r(beta, beta) dr
                           and by quadrature over P of the squared difference of normal distribution functions;
  dens_abs_s               the exact density of |s| (quadrature over S);
  mu1_exact, mu1_lower     mu_1 = E c^2 for one market: by double quadrature, and the closed-form lower bound;
  rho_factor               the factor 1 - (tau q/(4 u^2 v)) (1 - q/n + iota2/iota0) of the lower bound;
  scheme_bound             the right side of Theorem G for given mu_1;
  theorem_G                Theorem G evaluated with the closed-form lower bound of mu_1 (best split if m1 is None);
  sample_reduced           (x, eta restricted to Q) for T markets, from the positions of the model;
  two_stage                the two-stage choice of the word w* and the quantities of the proof, for one venture.

Seeds: every random stream is numpy.random.default_rng([MASTER, tag, ...]) with MASTER = 20261123.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RECORD = REPO / "paper1a" / "results" / "plateau-finite-lower"
for _p in (str(REPO), str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MASTER = 20261123
SQPI = math.sqrt(math.pi)
C_THR = 11.6


def iota0(lam):
    """int_0^inf J(b) db = sqrt(a) iota0(lam), lam = m1/a."""
    return (math.sqrt(1.0 + lam) - math.sqrt(1.0 - lam)) / SQPI


def iota2(lam):
    """int_0^inf b^2 J(b) db = a^(3/2) iota2(lam)."""
    return (4.0 * (math.sqrt(1.0 + lam) - math.sqrt(1.0 - lam))
            - (2.0 / 3.0) * ((1.0 + lam) ** 1.5 - (1.0 - lam) ** 1.5)) / (4.0 * SQPI)


def J_closed(b, m1, m2):
    """J(b) = 2 [L_lam(beta) - L_{-lam}(beta)] = 2 int_{-lam}^{lam} p_r(beta, beta) dr, beta = b/sqrt(a), with
    p_r(beta, beta) = exp(-beta^2/(1 + r))/(2 pi sqrt(1 - r^2)) the standard bivariate normal density on the diagonal."""
    a = m1 + m2
    lam = m1 / a
    be2 = b * b / a
    f = lambda r: math.exp(-be2 / (1.0 + r)) / (2.0 * math.pi * math.sqrt(1.0 - r * r))
    return 2.0 * quad(f, -lam, lam, epsabs=1e-13, epsrel=1e-12)[0]


def J_direct(b, m1, m2):
    """E_P [ (Phi((P - b)/sqrt(m2)) - Phi((-P - b)/sqrt(m2)))^2 ], P ~ N(0, m1), by quadrature over P."""
    s1, s2 = math.sqrt(m1), math.sqrt(m2)
    f = lambda g: (ndtr((s1 * g - b) / s2) - ndtr((-s1 * g - b) / s2)) ** 2 * math.exp(-g * g / 2.0) / math.sqrt(2 * math.pi)
    return 2.0 * quad(f, 0.0, 12.0, epsabs=1e-13, epsrel=1e-12)[0]


def _pars(n, tau, q):
    a = q // 2
    u = n - a
    v = 1.0 + tau / n
    sS = math.sqrt(tau * q * (1.0 - q / n))
    return a, u, v, sS


def dens_abs_s(y, n, tau, q):
    """Exact density at y >= 0 of |s|, s = S - 2 u x: (1/u) E_S[p_m((S - y)/(2u)) 1{S > y} + p_m((S + y)/(2u)) 1{S > -y}]."""
    a, u, v, sS = _pars(n, tau, q)
    f0 = 1.0 / (u * math.sqrt(2.0 * math.pi * v))
    k = 1.0 / (8.0 * u * u * v)
    dS = lambda S: math.exp(-S * S / (2.0 * sS * sS)) / (sS * math.sqrt(2.0 * math.pi))
    t1 = quad(lambda S: math.exp(-k * (S - y) ** 2) * dS(S), y, max(y, 0.0) + 12.0 * sS, epsabs=1e-14, epsrel=1e-12)[0] \
        if y < 12.0 * sS else 0.0
    t2 = quad(lambda S: math.exp(-k * (S + y) ** 2) * dS(S), -min(y, 12.0 * sS), 12.0 * sS, epsabs=1e-14, epsrel=1e-12)[0]
    return f0 * (t1 + t2)


def mu1_exact(n, tau, q, m1, m2):
    """mu_1 = E[c^2] = int_0^inf dens_abs_s(y) J(y/sqrt(2 tau)) dy, by quadrature (J is negligible beyond
    b = 9 sqrt(a))."""
    a = m1 + m2
    top = 9.0 * math.sqrt(a) * math.sqrt(2.0 * tau)
    f = lambda y: dens_abs_s(y, n, tau, q) * J_closed(y / math.sqrt(2.0 * tau), m1, m2)
    return quad(f, 0.0, top, epsabs=1e-13, epsrel=1e-9, limit=200)[0]


def rho_factor(n, tau, q, lam):
    a, u, v, sS = _pars(n, tau, q)
    return 1.0 - (tau * q / (4.0 * u * u * v)) * (1.0 - q / n + iota2(lam) / iota0(lam))


def mu1_lower(n, tau, q, m1, m2):
    """Closed-form lower bound of mu_1 (Lemma G3): (1/u) sqrt(tau a/(pi v)) iota0(lam) rho."""
    a, u, v, sS = _pars(n, tau, q)
    lam = m1 / a
    return math.sqrt(tau * a / (math.pi * v)) / u * iota0(lam) * rho_factor(n, tau, q, lam)


def scheme_gain_bound(mu, m2):
    """Lower bound on the mean of sum_t [psi(<w0, h_t>) - psi(<w*, h_t>)] for E|c|^2 = mu (proof of Theorem G)."""
    if mu <= 0.0:
        return -math.inf
    c1 = math.sqrt(2.0 / math.pi)
    return c1 * m2 * (math.sqrt(mu) - 0.5 / math.sqrt(mu)) \
        - ((2.0 / math.pi) * m2 ** 2 + (1.0 - 2.0 / math.pi) * m2) / math.sqrt(2.0 * math.pi * m2)


def scheme_bound(tau, T, m2, mu1):
    """Right side of Theorem G: sqrt(tau/(2T)) times scheme_gain_bound(T mu1, m2)."""
    return math.sqrt(tau / (2.0 * T)) * scheme_gain_bound(T * mu1, m2)


def theorem_G(n, tau, q, T, m1=None, exact=False):
    """Theorem G evaluated for a class of even size q: the largest value over the splits a = m1 + m2 (or the given
    m1), with the closed-form lower bound of mu_1 (or mu_1 by quadrature if exact). Returns (value, m1)."""
    a = q // 2
    best = (-math.inf, None)
    for mm in (range(1, a) if m1 is None else [m1]):
        m2 = a - mm
        mu1 = mu1_exact(n, tau, q, mm, m2) if exact else mu1_lower(n, tau, q, mm, m2)
        val = scheme_bound(tau, T, m2, mu1) if mu1 > 0 else -math.inf
        if val > best[0]:
            best = (val, mm)
    return best


def unit(n, tau, q):
    """tau^(3/4) n^(-1/2) q^(5/4)."""
    return tau ** 0.75 * n ** -0.5 * q ** 1.25


def T_D(n, tau, q):
    """(1 + tau/n)^(1/2) tau^(-1/2) n q^(1/2): Theorem D holds for T >= 11.6 T_D."""
    return math.sqrt(1.0 + tau / n) * n * math.sqrt(q) / math.sqrt(tau)


def sample_reduced(rng, n, tau, q, T, chunk=200000):
    """T markets from the positions z_i = a + eps_i of the model: returns x (T) and eta restricted to the first q
    members (q x T). The other members enter only through the mean of the noises."""
    xs, etas = [], []
    done = 0
    while done < T:
        M = min(chunk, T - done)
        a0 = rng.standard_normal(M)
        eps = rng.standard_normal((n, M)) * math.sqrt(tau)
        eb = eps.mean(0)
        m = a0 + eb
        xs.append(np.abs(m))
        etas.append((eps[:q] - eb[None, :]) * np.sign(m)[None, :])
        done += M
    return np.concatenate(xs), np.concatenate(etas, axis=1)


def halfset(w):
    """Members (0-based) of A_w: member 2j of pair j if w_j = +1, member 2j + 1 otherwise."""
    return np.array([2 * j + (0 if w[j] > 0 else 1) for j in range(len(w))])


def pair_gain_sum(x, eta, n, A, q):
    """Sum over the markets of f(Q) - f(A) - f(Q minus A), from the pivot costs themselves."""
    mask = np.zeros(q, dtype=bool)
    mask[A] = True
    a = int(mask.sum())
    eA = eta[mask].sum(0)
    eQ = eta.sum(0)
    fQ = np.maximum(eQ - (n - q) * x, 0.0)
    fA = np.maximum(eA - (n - a) * x, 0.0)
    fB = np.maximum(eQ - eA - (n - q + a) * x, 0.0)
    return float((fQ - fA - fB).sum())


def two_stage(x, eta, n, tau, q, m1):
    """The two-stage choice of the note for one venture. Returns a dict with the word w*, |c|^2, R, the sum over
    markets of psi(<w0, h>) - psi(<w*, h>) (gain), and the second-order lower bound R |c| - R^2/sqrt(2 pi m2)."""
    a = q // 2
    m2 = a - m1
    u = n - a
    S = eta.sum(0)
    s = S - 2.0 * u * x
    b = np.abs(s) / math.sqrt(2.0 * tau)
    h = (eta[0:q:2] - eta[1:q:2]) / math.sqrt(2.0 * tau)
    P = h[:m1].sum(0)
    c = ndtr((P - b) / math.sqrt(m2)) - ndtr((-P - b) / math.sqrt(m2))
    proj = h[m1:] @ c
    w = np.ones(a)
    w[m1:] = np.where(proj > 0.0, -1.0, 1.0)
    fin = w @ h
    base = h.sum(0)
    gain = float((np.maximum(np.abs(base) - b, 0.0) - np.maximum(np.abs(fin) - b, 0.0)).sum())
    nc = float(np.linalg.norm(c))
    R = float(np.abs(proj).sum() / nc) if nc > 0 else 0.0
    return dict(w=w, c2=nc * nc, R=R, gain=gain, second=R * nc - R * R / math.sqrt(2.0 * math.pi * m2),
                b=b, h=h, s=s)
