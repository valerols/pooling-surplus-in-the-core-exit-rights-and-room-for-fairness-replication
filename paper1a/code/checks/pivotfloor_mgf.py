"""Pivot certificate: one-market moment generating functions, in floating point.

Model: z_it = a_t + eps_it, a ~ N(0, 1), eps ~ N(0, tau), n members, price gap one, no storage.
Notation of a working note, Lemma 3: in one market x = |m| with
m ~ N(0, 1 + tau/n); for a set C of size j, S = eta(C) ~ N(0, j tau (1 - j/n)) and rho_i = eta_i - S/j, independent of
(x, S), with variance v_j = tau (1 - 1/j) and covariances -tau/j.

Functions (all numbers are COMPUTED: Gauss-Legendre quadrature in double precision, no rigorous error control):

  logM_group(n, tau, j, j1, lam, gam)   log of the bound M_{j,j1}(lam, gam) of Lemma 5 on
        E exp(-lam [ (S - (n-j) x)^+ - gam * sum over j1 members i of C of (eta_i - (n-1) x)^+ ]).
  logM_member, logM_two                 logs of the bounds Mmem and Mtwo of Lemma 7.
  logM_single(n, tau, kind, lam, count) log of E_x [ (E exp(lam q(eta, x)))^count ], q the pivot cost
        (kind 'pivot': (eta - (n-1) x)^+) or the own share (kind 'own': (-eta - x)^+) of one member; exact for
        count = 1, an upper bound on the moment generating function of the sum over count members for any real lam.

Run as a script for a self-test against direct simulation of one market.
"""
import math
import numpy as np
from scipy.special import ndtr

_GL = {}


def gl(m):
    if m not in _GL:
        _GL[m] = np.polynomial.legendre.leggauss(m)
    return _GL[m]


def panels(breaks, m):
    """Composite Gauss-Legendre nodes and weights on the panels given by the increasing array breaks."""
    t, w = gl(m)
    lo = np.asarray(breaks[:-1])[:, None]
    hi = np.asarray(breaks[1:])[:, None]
    half = (hi - lo) / 2
    return (lo + half * (t[None, :] + 1)).ravel(), (half * w[None, :]).ravel()


def Gm1(c, a, v):
    """E exp(a (Y + c)^+) - 1 for Y ~ N(0, v), any real a."""
    sv = math.sqrt(v)
    return np.exp(a * c + a * a * v / 2) * ndtr(c / sv + a * sv) - ndtr(c / sv)


def logM_group(n, tau, j, j1, lam, gam, nx=48, mx=12, ns=3, ms=24, both=True):
    s = math.sqrt(1 + tau / n)
    sigS = math.sqrt(j * tau * (1 - j / n))
    v = tau * (1 - 1 / j)
    a = lam * gam
    R = 9.0 * sigS
    X2 = (R / j + 9 * math.sqrt(v) + abs(a) * v) / (n - 1)
    X1 = R / (n - j)
    Xmax = min(9 * s, max(X1, X2))
    if X2 < 0.999 * Xmax:
        br = np.concatenate([np.linspace(0, X2, nx + 1), np.linspace(X2, Xmax, nx + 1)[1:]])
    else:
        br = np.linspace(0, Xmax, 2 * nx + 1)
    x, wx = panels(br, mx)
    dens_x = 2 * np.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    t, w = gl(ms)
    u = ((np.arange(ns)[:, None] + (t[None, :] + 1) / 2) / ns).ravel()
    wu = np.tile(w / 2 / ns, ns)
    S0 = np.minimum((n - j) * x, R)
    total = np.zeros_like(x)
    for lo, hi, upper in ((-R * np.ones_like(x), S0, False), (S0, R * np.ones_like(x), True)):
        width = (hi - lo)[:, None]
        S = lo[:, None] + width * u[None, :]
        phiS = np.exp(-S * S / (2 * sigS * sigS)) / (sigS * math.sqrt(2 * math.pi))
        c = S / j - (n - 1) * x[:, None]
        expo = j1 * np.log1p(Gm1(c, a, v))
        if j1 == j and both:
            expo = np.minimum(expo, a * j * c + j * np.log1p(Gm1(-c, a, v)))
        if upper:
            expo = expo - lam * (S - (n - j) * x[:, None])
        total += (np.expm1(expo) * phiS * wu[None, :]).sum(axis=1) * width[:, 0]
    return math.log1p(float((total * dens_x * wx).sum()))


def logM_single(n, tau, kind, lam, count=1, nx=400, mx=12):
    s = math.sqrt(1 + tau / n)
    v = tau * (1 - 1 / n)
    if kind == 'pivot':
        Xmax = min(9 * s, (9 * math.sqrt(v) + abs(lam) * v) / (n - 1))
        slope = n - 1
    else:
        Xmax = min(9 * s, 9 * math.sqrt(v) + abs(lam) * v)
        slope = 1
    x, wx = panels(np.linspace(0, Xmax, nx + 1), mx)
    dens_x = 2 * np.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    val = np.expm1(count * np.log1p(Gm1(-slope * x, lam, v)))
    return math.log1p(float((val * dens_x * wx).sum()))


def Q(c, a, v):
    """E[exp(a (Y + c)); Y > -c] for Y ~ N(0, v), any real a (for a = 0 it is Phi(c/sqrt(v)))."""
    sv = math.sqrt(v)
    return np.exp(a * c + a * a * v / 2) * ndtr(c / sv + a * sv)


def _xgrid(n, tau, extra, nx, mx):
    s = math.sqrt(1 + tau / n)
    Xmax = min(9 * s, 11 * math.sqrt(tau) + extra)
    X2 = min(11 * math.sqrt(tau) / (n - 1) + extra / (n - 1), 0.5 * Xmax)
    br = np.concatenate([np.linspace(0, X2, nx + 1), np.linspace(X2, Xmax, nx + 1)[1:]])
    x, wx = panels(br, mx)
    return x, wx * 2 * np.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))


def logM_member(n, tau, lam, cself, coth, kpiv, nx=40, mx=12, ms=20):
    """Log of the bound of Lemma 7 on E exp(lam [cself own_i + coth sum_{l != i} own_l + kpiv pivot_i]) in one
    market, own_l = (-eta_l - x)^+, pivot_i = (eta_i - (n-1) x)^+: an integral over (x, eta_i), the others bounded
    by the product of Lemma 4 given (x, eta_i)."""
    ve = tau * (1 - 1 / n)
    v = tau * (1 - 1 / (n - 1))
    R = 9 * math.sqrt(ve) + abs(lam * kpiv) * ve + abs(lam * cself) * ve
    x, wdx = _xgrid(n, tau, abs(lam * coth) * v + abs(lam * cself) * ve, nx, mx)
    t, w = gl(ms)
    u = (t + 1) / 2
    wu = w / 2
    b1 = np.minimum(-x, R) * 1.0
    b2 = np.minimum((n - 1) * x, R)
    total = np.zeros_like(x)
    for lo, hi in ((-R * np.ones_like(x), b1), (b1, b2), (b2, R * np.ones_like(x))):
        for sub in range(2):
            l2 = lo + (hi - lo) * sub / 2
            width = ((hi - lo) / 2)[:, None]
            e = l2[:, None] + width * u[None, :]
            phie = np.exp(-e * e / (2 * ve)) / math.sqrt(2 * math.pi * ve)
            expo = lam * cself * np.maximum(-e - x[:, None], 0) + lam * kpiv * np.maximum(e - (n - 1) * x[:, None], 0) \
                + (n - 1) * np.log1p(Gm1(e / (n - 1) - x[:, None], lam * coth, v))
            total += (np.expm1(expo) * phie * wu[None, :]).sum(axis=1) * width[:, 0]
    return math.log1p(float((total * wdx).sum()))


def logM_two(n, tau, k, lam, cK, cKc, kpivKc, nx=40, mx=12, ns=4, ms=20):
    """Log of the bound of Lemma 7 on E exp(lam [cK sum_{i in K} own_i + cKc sum_{l not in K} own_l
    + kpivKc sum_{l not in K} pivot_l]) in one market, |K| = k: an integral over (x, S = eta(K)); given (x, S) the
    two sides are independent and each is bounded by the product of Lemma 4, which needs cKc and kpivKc of
    opposite signs (or one of them zero)."""
    b1, b2 = lam * cKc, lam * kpivKc
    assert b1 * b2 <= 0, 'the factor of a member outside K must be monotone'
    a = lam * cK
    vk = tau * (1 - 1 / k)
    vc = tau * (1 - 1 / (n - k))
    sigS = math.sqrt(k * tau * (1 - k / n))
    x, wdx = _xgrid(n, tau, (abs(a) + abs(b1) + abs(b2)) * tau, nx, mx)
    S, wS = panels(np.linspace(-9 * sigS, 9 * sigS, ns + 1), ms)
    wS = wS * np.exp(-S * S / (2 * sigS * sigS)) / (sigS * math.sqrt(2 * math.pi))
    X = x[:, None]
    U = (-S / (n - k))[None, :]
    logPK = np.log1p(Gm1(-S[None, :] / k - X, a, vk))
    sv = math.sqrt(vc)
    P = Q(-U - X, b1, vc) + Q(U - (n - 1) * X, b2, vc) + ndtr((-U + (n - 1) * X) / sv) - ndtr((-U - X) / sv)
    val = np.expm1(k * logPK + (n - k) * np.log(P))
    return math.log1p(float((val * wS[None, :]).sum(axis=1) @ wdx))


def simulate_market(n, tau, reps, rng):
    """Reps independent markets: returns x (reps,) and eta (reps, n) with the law of Lemma 3."""
    a = rng.standard_normal(reps)
    eps = math.sqrt(tau) * rng.standard_normal((reps, n))
    m = a + eps.mean(axis=1)
    eta = (eps - eps.mean(axis=1, keepdims=True)) * np.sign(m)[:, None]
    return np.abs(m), eta


if __name__ == '__main__':
    rng = np.random.default_rng(20261117)
    print('self-test: bound M_{j,j1} against the simulated moment (the bound must not be below it; the product')
    print('step is lossy when lam * gam * sqrt(tau) is of order one, as in the first four and the last case)')
    for n, tau, j, j1, lam, gam in [(10, 1.0, 2, 2, 2.0, 0.7), (10, 1.0, 5, 5, 2.0, 0.7), (20, 1 / 16, 6, 6, 8.0, 0.6),
                                    (20, 1 / 16, 10, 10, 8.0, 0.6), (20, 1 / 16, 8, 3, 8.0, 0.6),
                                    (10, 1.0, 9, 9, 1.0, 0.7)]:
        reps = 4_000_000
        acc = []
        for _ in range(5):
            x, eta = simulate_market(n, tau, reps, rng)
            U = np.maximum(eta[:, :j].sum(axis=1) - (n - j) * x, 0) \
                - gam * np.maximum(eta[:, :j1] - (n - 1) * x[:, None], 0).sum(axis=1)
            acc.append(np.expm1(-lam * U))
        e = np.concatenate(acc)
        est, se = e.mean(), e.std() / math.sqrt(e.size)
        b = math.expm1(logM_group(n, tau, j, j1, lam, gam))
        b2 = math.expm1(logM_group(n, tau, j, j1, lam, gam, nx=96, mx=16, ns=6, ms=32))
        print(f'n={n} tau={tau:.4f} j={j} j1={j1} lam={lam} gam={gam}: M-1 bound {b:.6e} (finer grid {b2:.6e}), '
              f'simulated {est:.6e} (se {se:.1e})')
    print('self-test: single-member moments against simulation')
    for n, tau, kind, lam in [(10, 1.0, 'pivot', 3.0), (20, 1 / 16, 'pivot', -5.0), (20, 1 / 16, 'own', 4.0),
                              (10, 1.0, 'own', -2.0)]:
        x, eta = simulate_market(n, tau, 4_000_000, rng)
        q = np.maximum(eta[:, 0] - (n - 1) * x, 0) if kind == 'pivot' else np.maximum(-eta[:, 0] - x, 0)
        e = np.expm1(lam * q)
        print(f'n={n} tau={tau:.4f} {kind} lam={lam}: M-1 {math.expm1(logM_single(n, tau, kind, lam)):.6e}, '
              f'simulated {e.mean():.6e} (se {e.std() / 2000:.1e})')
    print('self-test: member and two-sided moments against simulation (bounds, so not below)')
    n, tau, k = 10, 1.0, 5
    x, eta = simulate_market(n, tau, 4_000_000, rng)
    own = np.maximum(-eta - x[:, None], 0)
    piv = np.maximum(eta - (n - 1) * x[:, None], 0)
    for lam, cs, co, kp in [(0.5, 13 / 15, -2 / 15, 1.5), (0.5, -14 / 15, 1 / 15, 1.5)]:
        e = np.expm1(lam * (cs * own[:, 0] + co * own[:, 1:].sum(axis=1) + kp * piv[:, 0]))
        print(f'member lam={lam} cself={cs:.3f} coth={co:.3f} kpiv={kp}: bound M-1 '
              f'{math.expm1(logM_member(n, tau, lam, cs, co, kp)):.6e} (finer '
              f'{math.expm1(logM_member(n, tau, lam, cs, co, kp, nx=80, ms=32)):.6e}), simulated {e.mean():.6e} '
              f'(se {e.std() / 2000:.1e})')
    for lam, cK, cKc, kp in [(0.5, 0.3 / 3, -0.3 * 2 / 3, 1.0), (0.5, -1 / 3, 2 / 3, 0.0)]:
        e = np.expm1(lam * (cK * own[:, :k].sum(axis=1) + cKc * own[:, k:].sum(axis=1) + kp * piv[:, k:].sum(axis=1)))
        print(f'two-sided lam={lam} cK={cK:.3f} cKc={cKc:.3f} kpiv={kp}: bound M-1 '
              f'{math.expm1(logM_two(n, tau, k, lam, cK, cKc, kp)):.6e} (finer '
              f'{math.expm1(logM_two(n, tau, k, lam, cK, cKc, kp, nx=80, ns=8, ms=32)):.6e}), simulated {e.mean():.6e} '
              f'(se {e.std() / 2000:.1e})')
