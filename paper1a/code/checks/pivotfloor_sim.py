"""Pivot certificate: simulated ventures against the event of Theorem 8, for n small enough to list all groups.

For each simulated venture (z_it = a_t + eps_it, k = floor(n/2) members of weight two, the set K = the first k
members) the script computes, by listing all 2^n groups,
  gamma_all  = min over C with 2 <= |C| <= n - 1 of iota(N minus C)/pi(C),
  gamma_side = the same minimum over the groups inside K and inside its complement,
  rho_real   = pi(K')/g(K),
  r_cor2     = the floor of Corollary 2 with the realised values, gamma/(1 + gamma rho_real) at
               gamma = min{1, gamma_all, min over K of g_i/pi_i} (zero if a member outside K has g_j > gamma pi_j),
  r exact    = F L/(2 Pi) with the budget F from a linear program over all groups (HiGHS),
and, given the pair (gamma, rho) of Theorem 8 read from the table file, whether the event of the theorem holds.
It also counts the ventures in which r_cor2 <= r exact, a test of Proposition 1 and Corollary 2 on each venture.
Numbers are ESTIMATED: means over the simulated ventures with Monte Carlo standard errors.

Usage: python pivotfloor_sim.py TABLE.jsonl [TABLE2.jsonl ...] OUT.txt REPS N
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import linprog


def venture(n, T, tau, k, rng):
    z = rng.standard_normal(T)[:, None] + math.sqrt(tau) * rng.standard_normal((T, n))
    ZN = z.sum(axis=1)
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    iota = np.zeros(2 ** n)
    for lo in range(0, T, 1000):
        ZS = z[lo:lo + 1000] @ masks.T
        zn = ZN[lo:lo + 1000, None]
        iota += (np.abs(ZS) * (ZS * zn < 0)).sum(axis=0)
    full = 2 ** n - 1
    idx = np.arange(2 ** n)
    size = masks.sum(axis=1).astype(int)
    xstar = iota[1 << np.arange(n)]
    pi = iota[full - (1 << np.arange(n))]
    piC = masks @ pi
    ok = (size >= 2) & (size <= n - 1)
    ratio = np.full(2 ** n, np.inf)
    ratio[ok] = iota[full - idx[ok]] / piC[ok]
    inK = masks[:, k:].sum(axis=1) == 0
    inKc = masks[:, :k].sum(axis=1) == 0
    V = xstar.sum()
    w = np.where(np.arange(n) < k, 2.0, 1.0)
    g = V * w / w.sum() - xstar
    p = V * w / w.sum()
    prop = (size >= 1) & (size <= n - 1)
    M = masks[prop]
    vS = M @ xstar - iota[prop]
    pS = M @ p
    A_ub = np.vstack([np.hstack([-M, np.zeros((M.shape[0], 1))]), np.hstack([-M, (pS - vS)[:, None]])])
    b_ub = np.concatenate([-vS, -vS])
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=A_ub, b_ub=b_ub, A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method='highs')
    F = res.x[-1] if res.status == 0 else float('nan')
    return dict(gamma_all=ratio.min(), gamma_side=ratio[inK | inKc].min(), pi=pi, g=g, G=g[:k].sum(),
                piKc=pi[k:].sum(), r_exact=F * np.abs(g).sum() / (2 * pi.sum()))


def main():
    *tables, outpath, reps, nsel = sys.argv[1:]
    reps, nsel = int(reps), int(nsel)
    rows = []
    for t in tables:
        rows += [json.loads(line) for line in open(t)]
    rows = sorted((r for r in rows if r['n'] == nsel), key=lambda r: (r['tau'], r['T']))
    rng = np.random.default_rng(20261117)
    with open(outpath, 'a') as fh:
        for r in rows:
            n, T, tau, k = r['n'], r['T'], r['tau'], r['k']
            gam, rho, ok = r['full']['gamma'], r['rho'], r['full']['ok']
            acc = []
            for _ in range(reps):
                v = venture(n, T, tau, k, rng)
                rho_real = v['piKc'] / v['G'] if v['G'] > 0 else math.inf
                gcap = min(1.0, v['gamma_all'], (v['g'][:k] / v['pi'][:k]).min())
                good = gcap > 0 and bool((v['g'][k:] <= gcap * v['pi'][k:]).all())
                r_cor2 = gcap / (1 + gcap * rho_real) if good else 0.0
                event = (v['gamma_all'] > gam and rho_real < rho and bool((v['g'][:k] > gam * v['pi'][:k]).all())
                         and bool((v['g'][k:] < gam * v['pi'][k:]).all()))
                acc.append((v['gamma_all'], v['gamma_side'], rho_real, r_cor2, float(event), v['r_exact'],
                            float(r_cor2 <= v['r_exact'] + 1e-7)))
            a = np.array(acc)
            m, se = a.mean(axis=0), a.std(axis=0, ddof=1) / math.sqrt(reps)
            line = (f'n={n} T={T} tau={tau:.4f} reps={reps}: gamma_all {m[0]:.3f} ({se[0]:.3f}) min {a[:, 0].min():.3f}; '
                    f'gamma_side {m[1]:.3f} ({se[1]:.3f}); rho_real {m[2]:.3f} ({se[2]:.3f}) max {a[:, 2].max():.3f}; '
                    f'r_cor2 {m[3]:.3f} ({se[3]:.3f}) min {a[:, 3].min():.3f}; theorem gamma={gam:.3f} rho={rho:.4f} '
                    f'floor r={r["r"]:.3f} (holds: {ok}); event of the theorem in {int(a[:, 4].sum())} of {reps} ventures; '
                    f'exact r (linear program) {m[5]:.3f} ({se[5]:.3f}) min {a[:, 5].min():.3f}; r_cor2 <= exact r in '
                    f'{int(a[:, 6].sum())} of {reps}; exact r >= floor in {int((a[:, 5] >= r["r"]).sum())} of {reps}')
            print(line, flush=True)
            fh.write(line + '\n')


if __name__ == '__main__':
    main()
