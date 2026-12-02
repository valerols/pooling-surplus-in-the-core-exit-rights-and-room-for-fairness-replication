"""Independent check of a working note: an independent evaluation of the moments of Theorem 8.

Written from the formulas of the note (Lemma 5, Lemma 7, Theorem 8) without using pivotfloor_mgf.py. Method: nested
adaptive Gauss-Kronrod quadrature (QUADPACK through scipy.integrate.quad) over (x, S) or (x, e), on the whole
half-plane (infinite limits, no truncation at nine standard deviations), x and S on fixed panels (a first version with
one panel between the kinks missed mass near S = 0 at j = n - 1; record my_quad_cells_v1_onepanel.jsonl), with the kinks of the integrand as
breakpoints: for M_{j,j}, S = (n - j) x (the positive part) and S = j (n - 1) x (c = 0, where the two bounds of K
cross, see check_crossing); for Mmem, e = -x and e = (n - 1) x. The integrand is f - 1 (expm1 of a log), so that a
moment near one keeps its absolute accuracy. Everything is COMPUTED in double precision; QUADPACK's error estimates
are heuristic, not enclosures. Nothing here is certified.

Usage: python my_quad.py OUT.json        (evaluates the cells listed in CELLS against the note's record)
"""
import json
import math
import sys
from math import comb, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, logsumexp, ndtr

EPSABS, EPSREL, LIMIT = 1e-15, 1e-11, 400
INF = np.inf


def logG(c, a, v):
    """Log E exp(a (Y + c)^+), Y ~ N(0, v), any real a: Phi(-c/sv) + exp(a c + a^2 v/2) Phi(c/sv + a sv)."""
    sv = sqrt(v)
    return np.logaddexp(log_ndtr(-c / sv), a * c + a * a * v / 2 + log_ndtr(c / sv + a * sv))


def check_crossing(a, v, j):
    """D(c) = log G(c) - a c - log G(-c) is odd; report its sign on a grid (single zero at 0 expected)."""
    cs = np.linspace(-30 * sqrt(v), 30 * sqrt(v), 6001)
    D = logG(cs, a, v) - a * cs - logG(-cs, a, v)
    neg = D[cs < 0]
    pos = D[cs > 0]
    return bool((neg <= 1e-15).all() and (pos >= -1e-15).all())


def term(ex, logdens):
    """(exp(ex) - 1) exp(logdens), without overflow where the product is finite."""
    if ex < 1.0:
        return math.expm1(ex) * math.exp(logdens)
    return math.exp(ex + logdens) - math.exp(logdens)


def _iq(f, lo, hi):
    return quad(f, lo, hi, epsabs=EPSABS, epsrel=EPSREL, limit=LIMIT)[0]


XPTS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 9.0]


def outer(g):
    """Integral over x in (0, inf) on panels (the inner integral has sharp features near x = 0 when j = n - 1)."""
    tot = sum(_iq(g, lo, hi) for lo, hi in zip(XPTS[:-1], XPTS[1:]))
    return tot + _iq(g, XPTS[-1], INF)


def M_group_minus1(n, tau, j, lam, gam):
    s2 = 1 + tau / n
    sS = sqrt(j * tau * (1 - j / n))
    v = tau * (1 - 1 / j)
    a = lam * gam
    cS = 1 / (sS * sqrt(2 * math.pi))

    def inner(x):
        def f(S):
            c = S / j - (n - 1) * x
            logK = min(j * logG(c, a, v), a * j * c + j * logG(-c, a, v))
            e = logK - lam * max(S - (n - j) * x, 0.0)
            return term(e, math.log(cS) - S * S / (2 * sS * sS))
        pts = sorted({(n - j) * x, j * (n - 1) * x} | {m * sS for m in range(-12, 13, 2)})
        tot = _iq(f, -INF, pts[0]) + _iq(f, pts[-1], INF)
        return tot + sum(_iq(f, lo, hi) for lo, hi in zip(pts[:-1], pts[1:]) if hi > lo)

    dens = lambda x: 2 * math.exp(-x * x / (2 * s2)) / sqrt(2 * math.pi * s2)
    return outer(lambda x: inner(x) * dens(x))


def M_member_minus1(n, tau, lam, cs, co, kp):
    s2 = 1 + tau / n
    ve = tau * (1 - 1 / n)
    v = tau * (1 - 1 / (n - 1))

    def inner(x):
        def f(e):
            ex = lam * cs * max(-e - x, 0.0) + lam * kp * max(e - (n - 1) * x, 0.0) \
                + (n - 1) * logG(e / (n - 1) - x, lam * co, v)
            return term(ex, -e * e / (2 * ve) - 0.5 * math.log(2 * math.pi * ve))
        return _iq(f, -INF, -x) + _iq(f, -x, (n - 1) * x) + _iq(f, (n - 1) * x, INF)

    dens = lambda x: 2 * math.exp(-x * x / (2 * s2)) / sqrt(2 * math.pi * s2)
    return outer(lambda x: inner(x) * dens(x))


def logQ(c, a, v):
    """Log E[exp(a (Y + c)); Y > -c], Y ~ N(0, v)."""
    sv = sqrt(v)
    return a * c + a * a * v / 2 + float(log_ndtr(c / sv + a * sv))


def M_two_minus1(n, tau, k, lam, cK, b1c, b2c):
    s2 = 1 + tau / n
    sS = sqrt(k * tau * (1 - k / n))
    vk = tau * (1 - 1 / k)
    vc = tau * (1 - 1 / (n - k))
    svc = sqrt(vc)
    a, b1, b2 = lam * cK, lam * b1c, lam * b2c

    def inner(x):
        def f(S):
            u = -S / (n - k)
            mid = ndtr((-u + (n - 1) * x) / svc) - ndtr((-u - x) / svc)
            logs = [logQ(-u - x, b1, vc), logQ(u - (n - 1) * x, b2, vc)] + ([math.log(mid)] if mid > 0 else [])
            ex = k * logG(-S / k - x, a, vk) + (n - k) * float(logsumexp(logs))
            return term(ex, -S * S / (2 * sS * sS) - math.log(sS * sqrt(2 * math.pi)))
        return _iq(f, -INF, 0) + _iq(f, 0, INF)

    dens = lambda x: 2 * math.exp(-x * x / (2 * s2)) / sqrt(2 * math.pi * s2)
    return outer(lambda x: inner(x) * dens(x))


def tlog(Mm1, T):
    return T * math.log1p(Mm1)


def minimise(fun, tau, lo=1e-3, hi=40.0):
    sq = sqrt(tau)
    def safe(L):
        try:
            return fun(math.exp(L))
        except (OverflowError, ValueError):
            return 1e300
    r = minimize_scalar(safe, bounds=(math.log(lo / sq), math.log(hi / sq)), method='bounded',
                        options={'xatol': 2e-3})
    return r.fun, math.exp(r.x)


def cell(rec):
    n, T, tau, k = rec['n'], rec['T'], rec['tau'], rec['k']
    A = rec['full']
    gam = A['gamma']
    out = dict(n=n, T=T, tau=tau, k=k, gamma=gam, note_floor=A['r'], note_total=A.get('fail_total'))
    qg, rows = 0.0, {}
    for j, d in sorted(A['sizes'].items(), key=lambda t: int(t[0])):
        j = int(j)
        lam = d['lam']
        Mm1 = M_group_minus1(n, tau, j, lam, gam)
        lm = math.log1p(Mm1)
        rows[j] = dict(lam=lam, logM_note=d['logM'], logM_mine=lm, T_dlogM=T * (lm - d['logM']),
                       crossing_single=check_crossing(lam * gam, tau * (1 - 1 / j), j))
        qg += comb(n, j) * math.exp(T * lm)
    out['sizes'] = rows
    out['q_groups_note'], out['q_groups_mine'] = A['fail_groups'], qg
    W = n + k
    aK = 2 * k / W
    rho = rec['rho']
    e_rho, l_rho = minimise(lambda L: tlog(M_two_minus1(n, tau, k, L, rho * (1 - aK), -rho * aK, 1.0), T), tau)
    out['rho'], out['Tlog_rho_note'], out['Tlog_rho_mine'], out['lam_rho'] = rho, rec.get('rho_expo'), e_rho, l_rho
    eK, lK = minimise(lambda L: tlog(M_member_minus1(n, tau, L, 1 - 2 / W, -2 / W, gam), T), tau)
    eKc, lKc = minimise(lambda L: tlog(M_member_minus1(n, tau, L, -(1 - 1 / W), 1 / W, -gam), T), tau)
    out.update(Tlog_K_note=A.get('expo_member_K'), Tlog_K_mine=eK, lam_K=lK,
               Tlog_Kc_note=A.get('expo_member_Kc'), Tlog_Kc_mine=eKc, lam_Kc=lKc)
    qrho = math.exp(e_rho)
    qmem = k * math.exp(eK) + (n - k) * math.exp(eKc)
    total = qg + qrho + qmem
    out.update(q_rho_mine=qrho, q_members_mine=qmem, total_mine=total,
               floor_mine=gam / (1 + gam * rho) if total <= 0.05 else None)
    return out


CELLS = [(0.0625, 10, 8760), (0.0625, 15, 8760), (0.0625, 20, 8760), (0.0625, 10, 4000), (1.0, 10, 8760),
         (0.0625, 40, 8760)]

if __name__ == '__main__':
    path = sys.argv[1]
    only = sys.argv[2:]
    base = '../tightness-pivot-certificate/'
    recs = {}
    for fn in ('table_tau0.0625.jsonl', 'table_tau1.jsonl'):
        for line in open(base + fn):
            d = json.loads(line)
            recs[(d['tau'], d['n'], d['T'])] = d
    cells = [tuple(map(float, s.split(','))) for s in only] if only else CELLS
    with open(path, 'a') as fh:
        for tau, n, T in cells:
            rec = recs[(tau, int(n), int(T))]
            res = cell(rec)
            fh.write(json.dumps(res) + '\n')
            fh.flush()
            print(json.dumps({k: res[k] for k in ('n', 'T', 'tau', 'gamma', 'q_groups_note', 'q_groups_mine',
                                                    'Tlog_rho_note', 'Tlog_rho_mine', 'Tlog_K_note', 'Tlog_K_mine',
                                                    'Tlog_Kc_note', 'Tlog_Kc_mine', 'total_mine', 'note_total',
                                                    'note_floor', 'floor_mine')}), flush=True)
