r"""plateau_common.py: shared functions of the plateau-order task (the order in n of the plateau of Theorem 3 of
a working note). The note of this task is a working note

The model is that of Lemma 133 (lem:fixedn): n members of one type, positions z_i = a + eps_i in one market, a standard
normal, eps_i normal with variance tau, price gap one, no storage. With m = a + mean(eps), x = |m| and
eta_i = (eps_i - mean(eps)) sign(m), the pivot cost of a group A of a members in one market is

    f_1(A) = (eta(A) - (n - a) x)^+,

x and eta are independent, x is the absolute value of a N(0, v) variable with v = 1 + tau/n, and eta is centred normal
with Var eta_i = tau (1 - 1/n) and Cov(eta_i, eta_j) = -tau/n (Lemma 3 of a working note, checked independently).

Objects (no computation runs at import):
  phi, phi_stable, gamma_gap  the limit pivot cost E f_1(A) = (n - a) h(n)/n - h(n - a), a form of it without
                           cancellation, and the curvature gap Gamma_q = q phi(1) - phi(q);
  second_moment            E f_1(A) f_1(B) in closed form (Lemma 1 of the note) for |A| = a, |B| = b, |A cap B| = c;
  cov_table, cov_matrix    the covariance of the pivot costs of all nonempty subsets of a class of q members;
  half_dist2, half_dist2_lb  E (Y_A - Y_B)^2 for two half-sets of a class of even size (Lemma 2), exact and the bound;
  emax_iid_exact, emax_iid_lb  the mean of the maximum of N independent standard normals: quadrature, and the bound
                           u (1 - Phi(u)^N) - 1/sqrt(2 pi) of Lemma 5 maximised over u;
  band_prob                the logarithm of the binomial probability p outside the band; the code has 1/p words (Lemma 4);
  W_lower                  the proved lower bound of Theorem B for a class of q members, evaluated;
  W_upper_explicit, W_upper_implicit  the proved upper bounds of Theorem A, evaluated;
  sample_markets           one-market draws (x, eta) from a seeded generator;
  cover_deficit            Delta_Q(g) by the linear program of jointregime_common.cover_min (imported, not changed).

Seeds: every random stream is numpy.random.default_rng([MASTER, tag, ...]) with MASTER = 20261122; the tags are listed
in each script and written into each record. Truth sources: closed forms, quadrature (scipy.integrate.quad), linear
programs (HiGHS through scipy), Monte Carlo with recorded seeds.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RECORD = REPO / "paper1a" / "results" / "plateau-order"
for _p in (str(REPO), str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MASTER = 20261122
GAMMA0 = 2.0 / math.sqrt(math.e)
SBAR_C = math.sqrt(2.0 / (3.0 * math.pi))


def h(s, tau):
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / math.sqrt(2.0 * math.pi)


def phi(a, n, tau):
    """Limit pivot cost of a group of a members: E f_1(A) = (n - a) h(n)/n - h(n - a)."""
    a = np.asarray(a, dtype=float)
    return (n - a) * h(n, tau) / n - h(n - a, tau)


def eps_gap(s, tau):
    """eps_s = s + tau/2 - sqrt(s^2 + s tau) = (tau^2/4)/(s + tau/2 + sqrt(s^2 + s tau)), in the stable form."""
    s = np.asarray(s, dtype=float)
    return (tau * tau / 4.0) / (s + tau / 2.0 + np.sqrt(s * s + s * tau))


def phi_stable(a, n, tau):
    """phi(a) = (a tau/(2n) + (n - a) eps_n/n - eps_(n-a))/sqrt(2 pi): the same number as phi, without the
    cancellation of the two large terms (used where differences of phi matter, as in Gamma_q)."""
    a = np.asarray(a, dtype=float)
    return (a * tau / (2.0 * n) + (n - a) * eps_gap(n, tau) / n - eps_gap(n - a, tau)) / math.sqrt(2.0 * math.pi)


def gamma_gap(q, n, tau):
    """Gamma_q = q phi(1) - phi(q) = (eps_(n-q) - q eps_(n-1) + (q - 1) eps_n)/sqrt(2 pi)."""
    return float(eps_gap(n - q, tau) - q * eps_gap(n - 1, tau) + (q - 1) * eps_gap(n, tau)) / math.sqrt(2.0 * math.pi)


def second_moment(n, tau, a, b, c):
    """E f_1(A) f_1(B) for |A| = a, |B| = b, |A cap B| = c (Lemma 1 of the note), 1 <= a, b <= n - 1.
    (1/2 pi) [sqrt(R(s)) + (cov + beta) arcsin((s + beta)/sqrt(gamma + beta^2))] from s = -s_a s_b to s = cov,
    evaluated without cancellation: R is taken in the factored form
    R(s) = (s_a s_b - s)(s_a s_b + s + 2 beta) + v (u_a s_b - u_b s_a)^2, the arcsine as atan2(s + beta, sqrt R)
    (gamma + beta^2 - (s + beta)^2 = R), and the difference of the two angles as one atan2."""
    v = 1.0 + tau / n
    sa = math.sqrt(tau * a * (1.0 - a / n))
    sb = math.sqrt(tau * b * (1.0 - b / n))
    ua, ub = n - a, n - b
    cov = tau * c - tau * a * b / n
    beta = v * ua * ub
    off = v * (ua * sb - ub * sa) ** 2

    def R(s):
        return max((sa * sb - s) * (sa * sb + s + 2.0 * beta), 0.0) + off

    r1, r0 = math.sqrt(R(cov)), math.sqrt(R(-sa * sb))
    y1, y0 = cov + beta, -sa * sb + beta
    dang = math.atan2(y1 * r0 - r1 * y0, r1 * r0 + y1 * y0)
    return (r1 - r0 + (cov + beta) * dang) / (2.0 * math.pi)


def second_moment_quad(n, tau, a, b, c):
    """The same by quadrature of the integral of Lemma 1 (an independent evaluation)."""
    from scipy.integrate import quad
    v = 1.0 + tau / n
    sa2 = tau * a * (1.0 - a / n)
    sb2 = tau * b * (1.0 - b / n)
    ua, ub = n - a, n - b
    cov = tau * c - tau * a * b / n

    def f(s):
        R = sa2 * sb2 - s * s + v * (ua * ua * sb2 - 2.0 * s * ua * ub + ub * ub * sa2)
        return (cov - s) / math.sqrt(max(R, 1e-300))

    return quad(f, -math.sqrt(sa2 * sb2), cov, limit=200)[0] / (2.0 * math.pi)


def second_moment_bound(n, tau, a):
    """The checked independently bound E f_1(A)^2 <= (2/(3 pi n)) tau^(3/2) a^(3/2) (1 - a/n)^(1/2) (independent check, 2.12)."""
    return (2.0 / (3.0 * math.pi * n)) * tau ** 1.5 * a ** 1.5 * math.sqrt(1.0 - a / n)


def cov_table(n, tau, q):
    """cov[a, b, c] = Cov(f_1(A), f_1(B)) for |A| = a, |B| = b, |A cap B| = c, 1 <= a, b <= q, 0 <= c <= min(a, b)."""
    tab = np.full((q + 1, q + 1, q + 1), np.nan)
    ph = phi(np.arange(q + 1), n, tau)
    for a in range(1, q + 1):
        for b in range(a, q + 1):
            for c in range(max(0, a + b - q), a + 1):
                val = second_moment(n, tau, a, b, c) - ph[a] * ph[b]
                tab[a, b, c] = val
                tab[b, a, c] = val
    return tab


def popcounts(q):
    m = np.arange(1 << q)
    size = np.zeros(1 << q, dtype=np.int64)
    for j in range(q):
        size += (m >> j) & 1
    return size


def cov_matrix(n, tau, q):
    """The covariance matrix of (f_1(A)) over the nonempty subsets A of a class of q members, bitmask order
    (row r is the subset with bitmask r + 1)."""
    tab = cov_table(n, tau, q)
    size = popcounts(q)
    masks = np.arange(1, 1 << q)
    inter = size[masks[:, None] & masks[None, :]]
    return tab[size[masks][:, None], size[masks][None, :], inter]


def half_dist2(n, tau, q, c1):
    """E (Y_A - Y_B)^2 for half-sets A, B of a class of q members (q even, |A| = |B| = q/2, |A cap B| = c1), from
    the closed form of Lemma 1: 4 [K(a) + K(0) - K(c1) - K(a - c1)], K(c) = second_moment(n, tau, a, a, c)."""
    a = q // 2
    K = lambda c: second_moment(n, tau, a, a, c)
    return 4.0 * (K(a) + K(0) - K(c1) - K(a - c1))


def half_dist2_lb(n, tau, q, c1):
    """The lower bound of Lemma 2: (8/(3 pi)) tau^(3/2) [a^(3/2) - c1^(3/2) - c2^(3/2)] / sqrt(2 (n - a)(n - a + tau))."""
    a = q // 2
    c2 = a - c1
    return (8.0 / (3.0 * math.pi)) * tau ** 1.5 * (a ** 1.5 - c1 ** 1.5 - c2 ** 1.5) / math.sqrt(
        2.0 * (n - a) * (n - a + tau))


def gfun(lam):
    """g(lambda) = 1 - lambda^(3/2) - (1 - lambda)^(3/2)."""
    return 1.0 - lam ** 1.5 - (1.0 - lam) ** 1.5


def emax_iid_exact(N):
    """E max of N independent standard normals, by quadrature of u d(Phi(u)^N). N may be a float (>= 1)."""
    from scipy.integrate import quad
    from scipy.special import log_ndtr
    if N <= 1:
        return 0.0
    pos = quad(lambda u: -math.expm1(N * log_ndtr(u)), 0.0, 60.0, limit=400)[0]
    neg = quad(lambda u: math.exp(N * log_ndtr(u)), -40.0, 0.0, limit=400)[0]
    return pos - neg


def emax_iid_lb(logN):
    """Lemma 5: E max >= u (1 - Phi(u)^N) - 1/sqrt(2 pi) for every u >= 0; maximised over a grid of u. Takes log N,
    so that N = exp(q/8) does not overflow."""
    from scipy.special import log_ndtr
    if logN <= 0:
        return 0.0
    us = np.linspace(0.0, math.sqrt(2.0 * logN) + 1.0, 4001)
    from scipy.special import ndtr
    t = ndtr(-us)
    lm = np.where(t < 1e-12, log_ndtr(-us), np.log(-np.log1p(-np.minimum(t, 0.5))))
    expo = -np.exp(np.minimum(logN + lm, 700.0))
    vals = us * (-np.expm1(expo))
    return max(0.0, float(vals.max()) - 1.0 / math.sqrt(2.0 * math.pi))


def band_prob(M, s):
    """Log p for p = P(|Bin(M, 1/2) - M/2| > s M), exact up to rounding (scipy.stats.binom, in logarithms so that
    a small p does not underflow), with the band lo <= d <= hi."""
    from scipy.stats import binom
    from scipy.special import logsumexp
    lo = math.ceil(M / 2.0 - s * M - 1e-12)
    hi = math.floor(M / 2.0 + s * M + 1e-12)
    parts = []
    if lo >= 1:
        parts.append(binom.logcdf(lo - 1, M, 0.5))
    if hi <= M - 1:
        parts.append(binom.logsf(hi, M, 0.5))
    logp = float(logsumexp(parts)) if parts else -math.inf
    return logp, lo, hi


def W_lower_even(n, tau, q, grid=60):
    """The proved lower bound of Theorem B for a class of even size q >= 2 (in absolute units): the larger of
    (i) one pair of half-sets, sqrt(d2)/sqrt(2 pi), with |A cap B| = floor(a/2), a = q/2 >= 2;
    (ii) the code: sqrt(delta2/2) m_N, delta2 the smallest bound of Lemma 2 over the band, N >= 1/p,
    m_N >= the bound of Lemma 5, maximised over the band width.
    Returns (bound, detail)."""
    a = q // 2
    best, detail = 0.0, dict(kind="none")
    if a >= 2:
        d2 = half_dist2_lb(n, tau, q, a // 2)
        val = math.sqrt(d2) / math.sqrt(2.0 * math.pi)
        best, detail = val, dict(kind="pair", c1=a // 2)
    M = a
    for j in range(1, grid):
        s = 0.5 * j / grid
        logp, lo, hi = band_prob(M, s)
        if logp == -math.inf or lo > hi:
            continue
        logN = -logp
        if logN < math.log(2.0):
            continue
        gmin = min(gfun(lo / M), gfun(hi / M))
        if gmin <= 0:
            continue
        delta2 = (8.0 / (3.0 * math.pi)) * tau ** 1.5 * M ** 1.5 * gmin / math.sqrt(2.0 * (n - a) * (n - a + tau))
        val = math.sqrt(delta2 / 2.0) * emax_iid_lb(logN)
        if val > best:
            best, detail = val, dict(kind="code", s=s, lo=lo, hi=hi, logN=logN, gmin=gmin)
    return best, detail


def W_lower(n, tau, q):
    """Theorem B evaluated: for odd q the bound of q - 1 (superadditivity, Lemma 7)."""
    if q < 2:
        return 0.0, dict(kind="none")
    return W_lower_even(n, tau, q if q % 2 == 0 else q - 1)


def sbar(n, tau):
    return SBAR_C * tau ** 0.75 / math.sqrt(n)


def upper_constant(q, lam0=2.95):
    """The bracket of Theorem A: lam0 + (2/(lam0 sqrt q)) exp(-mu sqrt q) (1 + 2/(mu sqrt q)), mu = lam0^2/4 - 2/sqrt e."""
    mu = lam0 * lam0 / 4.0 - GAMMA0
    c = mu * math.sqrt(q)
    return lam0 + (2.0 / (lam0 * math.sqrt(q))) * math.exp(-c) * (1.0 + 2.0 / c)


def W_upper_explicit(n, tau, q):
    """Theorem A, explicit form: W(Q) <= 3.26 s-bar q^(5/4)."""
    return 3.26 * sbar(n, tau) * q ** 1.25


def W_upper_old(n, tau, q):
    """Proposition 6 of the working note with the checked independently s_Q: 2 s-bar q sqrt(2 (q - 1) ln 2)."""
    return 2.0 * sbar(n, tau) * q * math.sqrt(2.0 * (q - 1) * math.log(2.0))


def W_upper_implicit(n, tau, q):
    """Theorem A, implicit form: q times int_0^inf min{1, sum_{a=1}^{q-1} binom(q-1, a-1) exp(-u^2/(2 sig_a^2))} du,
    sig_a^2 = s-bar^2 (a^(-1/2) (1 - a/n)^(1/2) + q^(-1/2) (1 - q/n)^(1/2))."""
    from scipy.integrate import quad
    from scipy.special import gammaln
    if q < 2:
        return 0.0
    sb = sbar(n, tau)
    a = np.arange(1, q)
    logbin = gammaln(q) - gammaln(a) - gammaln(q - a + 1)
    sig2 = sb * sb * (np.sqrt((1.0 - a / n) / a) + math.sqrt((1.0 - q / n) / q))

    def tail(u):
        e = logbin - u * u / (2.0 * sig2)
        mx = e.max()
        return min(1.0, math.exp(mx) * float(np.exp(e - mx).sum())) if mx < 700 else 1.0

    umax = 12.0 * sb * q ** 0.25 + 12.0 * sb
    val = quad(tail, 0.0, umax, limit=400, points=[sb * q ** 0.25 * t for t in (0.5, 1, 1.5, 2, 2.5, 3, 4)])[0]
    return q * val


def sample_markets(rng, n, tau, M):
    """M one-market draws: x (length M) and eta (n x M), from positions z_i = a + eps_i."""
    a = rng.standard_normal(M)
    eps = rng.standard_normal((n, M)) * math.sqrt(tau)
    eb = eps.mean(0)
    m = a + eb
    return np.abs(m), (eps - eb[None, :]) * np.sign(m)[None, :]


def cover_deficit(g, q):
    """Delta_Q(g) = g(Q) - M_Q(g) for g in bitmask order with g[0] = 0 (linear program of jointregime_common.cover_min).
    g is rescaled so that its largest absolute value is 10^6 before the program is solved, and the result is scaled
    back: cover_min stops its constraint generation at a violation of 1e-10 max(1, max |g|), which for values of
    order one lies below the feasibility tolerance of the solver (1e-7) and would never be met."""
    import jointregime_common as rc
    top = float(np.abs(g).max())
    if top == 0.0:
        return 0.0
    scale = 1.0e6 / top
    M, z = rc.cover_min(g * scale, q)
    return float(g[(1 << q) - 1] - M / scale)


def two_block_max(g, q):
    """The largest gain of a partition of Q into at most two blocks: max{0, max over nonempty proper A of
    g(Q) - g(A) - g(Q minus A)}, by enumeration. The one-block partition has gain zero, so the value is >= 0, and
    it is a lower bound on the cover deficit."""
    if q < 2:
        return 0.0
    full = (1 << q) - 1
    masks = np.arange(1, full)
    return max(0.0, float((g[full] - g[masks] - g[full ^ masks]).max()))


def dual_sum(g, q, size=None):
    """Sum over i of max over A containing i of (g(Q)/q - g(A)/|A|): the upper bound of Proposition 6."""
    if size is None:
        size = popcounts(q)
    full = (1 << q) - 1
    masks = np.arange(1, full + 1)
    val = g[full] / q - g[masks] / size[masks]
    tot = 0.0
    for i in range(q):
        tot += float(val[((masks >> i) & 1) == 1].max())
    return tot
