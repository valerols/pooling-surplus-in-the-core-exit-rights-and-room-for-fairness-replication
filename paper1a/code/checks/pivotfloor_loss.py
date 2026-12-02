"""Pivot certificate: the loss of the product step (Lemma 4) at the binding size of a cell.

For a row of the table, at the size with the smallest gamma_j and the stored Chernoff parameter, the script
simulates 20 million markets and prints T log of the simulated moment E exp(-lam U) (ESTIMATED, with its standard
error) next to T log M of the bound (COMPUTED).

Usage: python pivotfloor_loss.py TABLE.jsonl OUT.txt n T [n T ...]
"""
import json
import math
import sys

import numpy as np

from pivotfloor_mgf import simulate_market


def main():
    path, outpath, *cells = sys.argv[1:]
    rows = [json.loads(line) for line in open(path)]
    rng = np.random.default_rng(8)
    with open(outpath, 'a') as fh:
        for n, T in zip(map(int, cells[0::2]), map(int, cells[1::2])):
            r = [x for x in rows if x['n'] == n and x['T'] == T][0]
            A, tau = r['full'], r['tau']
            gam = A['gamma']
            j, d = min(A['sizes'].items(), key=lambda kv: kv[1]['gamma_j'])
            j, lam = int(j), d['lam']
            acc = []
            for _ in range(10):
                x, eta = simulate_market(n, tau, 2_000_000, rng)
                U = np.maximum(eta[:, :j].sum(axis=1) - (n - j) * x, 0) \
                    - gam * np.maximum(eta[:, :j] - (n - 1) * x[:, None], 0).sum(axis=1)
                acc.append(np.expm1(-lam * U))
            e = np.concatenate(acc)
            m, se = e.mean(), e.std() / math.sqrt(e.size)
            out = (f'n={n} T={T} tau={tau:.4f} size j={j} lam={lam:.4f} gamma={gam:.3f}: T log M of the bound '
                   f'{T * d["logM"]:.3f}; simulated T log E exp(-lam U) {T * math.log1p(m):.3f} (se {T * se / (1 + m):.3f}), '
                   f'20,000,000 markets, seed 8')
            print(out, flush=True)
            fh.write(out + '\n')


if __name__ == '__main__':
    main()
