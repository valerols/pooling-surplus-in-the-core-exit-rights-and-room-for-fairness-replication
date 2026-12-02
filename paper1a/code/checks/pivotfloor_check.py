"""Pivot certificate: second evaluation of the failure bound of Theorem 8 on a finer quadrature grid.

Reads rows of the table (pivotfloor_table.py), and for each row with a floor recomputes q_groups at the stored gamma and
the stored lambda_j with twice the panels and more nodes per panel, and q_rho, q_K, q_K' with the Chernoff parameter
minimised again on the finer grid. It prints the largest change of T log M over the sizes and the two totals. This is
a floating-point cross-check of the quadrature (the numbers stay COMPUTED, not certified).

Usage: python pivotfloor_check.py TABLE.jsonl OUT.txt [n ...]
"""
import json
import math
import sys

from pivotfloor_mgf import logM_group, logM_member, logM_two
from pivotfloor_table import _minimize

FINE_G = dict(nx=96, mx=16, ns=6, ms=32)
FINE_M = dict(nx=80, mx=16, ms=32)
FINE_T = dict(nx=80, mx=16, ns=8, ms=32)


def main():
    path, outpath = sys.argv[1], sys.argv[2]
    ns = [int(a) for a in sys.argv[3:]]
    with open(outpath, 'a') as fh:
        for line in open(path):
            r = json.loads(line)
            A = r['full']
            if not A['ok'] or (ns and r['n'] not in ns):
                continue
            n, T, tau, k, gam, rho = r['n'], r['T'], r['tau'], r['k'], A['gamma'], r['rho']
            W = n + k
            aK = 2 * k / W
            q, dmax = 0.0, 0.0
            for j, d in A['sizes'].items():
                lm = logM_group(n, tau, int(j), int(j), d['lam'], gam, **FINE_G)
                dmax = max(dmax, abs(T * (lm - d['logM'])))
                q += d['N'] * math.exp(T * lm)
            e_rho = T * _minimize(lambda lam: logM_two(n, tau, k, lam, rho * (1 - aK), -rho * aK, 1.0, **FINE_T), tau)[0]
            eK = T * _minimize(lambda lam: logM_member(n, tau, lam, 1 - 2 / W, -2 / W, gam, **FINE_M), tau)[0]
            eKc = T * _minimize(lambda lam: logM_member(n, tau, lam, -(1 - 1 / W), 1 / W, -gam, **FINE_M), tau)[0]
            total = q + math.exp(e_rho) + k * math.exp(eK) + (n - k) * math.exp(eKc)
            out = (f'n={n} T={T} tau={tau:.4f} gamma={gam:.3f} rho={rho:.4f}: q_groups {q:.6f} (table '
                   f'{A["fail_groups"]:.6f}), largest change of T log M over sizes {dmax:.2e}; q_rho {math.exp(e_rho):.6f} '
                   f'(level 0.002); q_K {k * math.exp(eK):.3e}, q_K\' {(n - k) * math.exp(eKc):.3e} (table sum '
                   f'{A["fail_members"]:.3e}); total {total:.6f} (table {A["fail_total"]:.6f}); at most 0.05: '
                   f'{total <= 0.05}')
            print(out, flush=True)
            fh.write(out + '\n')


if __name__ == '__main__':
    main()
