"""Pivot certificate: the bound of Theorem 8 of a working note, evaluated.

For n members, T markets, noise variance tau, k = floor(n/2) members of weight two (the set K) and the others of
weight one, and level delta = 0.05, the script computes

  part (i) alone (Theorem 6): the largest gamma on a grid of step 0.001 for which the union bound over the groups
      inside K and inside its complement is at most 0.035 (equal parts over the sizes);
  the full bound (Theorem 8, through Corollary 2): the largest gamma for which the union bound over all groups of
      sizes 2 to n - 1 is at most 0.035 (equal parts over the sizes), rho at failure level 0.002, and the failure
      bounds of the n member events at that gamma. If the total is at most delta the floor is
      r = gamma/(1 + gamma rho), otherwise the script reports no floor (r = 0).

All numbers are COMPUTED (double-precision quadrature, pivotfloor_mgf.py); none is certified.

Usage: python pivotfloor_table.py OUT.jsonl TAU [n ...]      (T = 2000, 4000, 8760; default n = 10 15 20 25 30 40)
"""
import json
import math
import sys
from math import comb, log
from multiprocessing import Pool

from scipy.optimize import minimize_scalar

from pivotfloor_mgf import logM_group, logM_member, logM_single, logM_two

DELTA = 0.05
DELTA_GROUPS = 0.035
DELTA_RHO = 0.002
TS = (2000, 4000, 8760)


def min_logM(n, tau, j, j1, gam, coarse=True, xatol=0.02):
    kw = dict(nx=32, ns=2) if coarse else {}
    f = lambda L: logM_group(n, tau, j, j1, math.exp(L), gam, **kw)
    r = minimize_scalar(f, bounds=(math.log(0.02 / math.sqrt(tau)), math.log(60 / math.sqrt(tau))), method='bounded',
                        options={'xatol': xatol})
    return r.fun, math.exp(r.x)


def gamma_size(n, tau, j, T, logN, logshare):
    """Largest gamma on the grid of step 1/1024 with N exp(T min_lam log M_{j,j}) <= share (0 if none)."""
    lo, hi = 0, 1024
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if T * min_logM(n, tau, j, j, mid / 1024)[0] + logN <= logshare:
            lo = mid
        else:
            hi = mid
    return lo / 1024


def _minimize(f, tau, lo=1e-3, hi=40.0, xatol=1e-3):
    sq = math.sqrt(tau)
    r = minimize_scalar(lambda L: f(math.exp(L)), bounds=(math.log(lo / sq), math.log(hi / sq)), method='bounded',
                        options={'xatol': xatol})
    return r.fun, math.exp(r.x)


def h(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def aux(n, T, tau, k, gam, rho=None):
    """Rho of Theorem 8 at failure level DELTA_RHO (bisection between the ratio of the means and four times it)."""
    ell = log(1 / DELTA_RHO)
    W = n + k
    aK = 2 * k / W
    res = {}
    if rho is None:
        rho0 = (n - k) * ((n - 1) * h(n, tau) / n - h(n - 1, tau)) / (aK * h(n, tau) - k * h(n, tau) / n)
        res['rho_means'] = rho0
        expo = lambda r: T * _minimize(lambda lam: logM_two(n, tau, k, lam, r * (1 - aK), -r * aK, 1.0), tau)[0]
        lo, hi = rho0, 4 * rho0
        if expo(hi) > -ell:
            rho = float('inf')
        else:
            for _ in range(12):
                mid = (lo + hi) / 2
                if expo(mid) <= -ell:
                    hi = mid
                else:
                    lo = mid
            rho = hi
            res['rho_expo'] = expo(rho)
    res['rho'] = rho
    return res


def member_expo(n, T, tau, k, kap_K, kap_Kc):
    """T min_lam log M for the events g_i <= kap_K pi_i (i in K) and -g_j <= kap_Kc pi_j (j outside K)."""
    W = n + k
    c2, c1 = 2 / W, 1 / W
    eK = T * _minimize(lambda lam: logM_member(n, tau, lam, 1 - c2, -c2, kap_K), tau)[0]
    eKc = T * _minimize(lambda lam: logM_member(n, tau, lam, -(1 - c1), c1, kap_Kc), tau)[0]
    return eK, eKc


def cell(args):
    n, T, tau = args
    k = n // 2
    out = dict(n=n, T=T, tau=tau, k=k)

    def route(sizes_counts, delta_c):
        share = log(delta_c / len(sizes_counts))
        gj = {j: gamma_size(n, tau, j, T, log(N), share) for j, N in sizes_counts.items()}
        gam = math.floor(min(gj.values()) * 1000) / 1000
        fail, detail = 0.0, {}
        if gam > 0:
            for j, N in sizes_counts.items():
                lm, lam = min_logM(n, tau, j, j, gam, coarse=False)
                fail += N * math.exp(min(T * lm, 50))
                detail[j] = dict(N=N, gamma_j=gj[j], lam=lam, logM=lm)
        return gam, fail, detail

    sizesB = {j: (comb(k, j) if j <= k else 0) + comb(n - k, j) for j in range(2, n - k + 1)}
    gamB, failB, detB = route(sizesB, DELTA_GROUPS)
    out['part_i'] = dict(gamma=gamB, fail=failB, sizes=detB)
    sizesA = {j: comb(n, j) for j in range(2, n)}
    gamA, failA, detA = route(sizesA, DELTA_GROUPS)
    ax = aux(n, T, tau, k, gamA)
    out['rho'], out['rho_means'] = ax['rho'], ax['rho_means']
    out['rho_expo'] = ax.get('rho_expo')
    A = dict(gamma=gamA, fail_groups=failA, sizes=detA, ok=False, r=0.0)
    if gamA > 0:
        rho = out['rho']
        eK, eKc = member_expo(n, T, tau, k, gamA, -gamA)
        fail_members = k * math.exp(min(eK, 50)) + (n - k) * math.exp(min(eKc, 50))
        total = failA + DELTA_RHO + fail_members
        ok = bool(math.isfinite(rho) and total <= DELTA)
        A.update(expo_member_K=eK, expo_member_Kc=eKc, fail_members=fail_members, fail_total=total, ok=ok,
                 r=gamA / (1 + gamA * rho) if ok else 0.0)
    out['full'] = A
    out['r'] = A['r']
    return out


if __name__ == '__main__':
    path, tau = sys.argv[1], float(sys.argv[2])
    ns = [int(a) for a in sys.argv[3:]] or [10, 15, 20, 25, 30, 40]
    jobs = [(n, T, tau) for n in ns for T in TS]
    with Pool(3) as pool, open(path, 'a') as fh:
        for res in pool.imap_unordered(cell, jobs):
            fh.write(json.dumps(res, default=lambda o: o.item()) + "\n")
            fh.flush()
            A = res['full']
            print(f"n={res['n']} T={res['T']} tau={res['tau']:.4f}: part (i) gamma={res['part_i']['gamma']:.3f} | "
                  f"full: gamma={A['gamma']:.3f} ok={A['ok']} r={A['r']:.3f} total={A.get('fail_total', 9):.4f} "
                  f"groups={A['fail_groups']:.4f} members={A.get('fail_members', 9):.1e} | rho={res['rho']:.4f} "
                  f"(means {res['rho_means']:.4f})", flush=True)
