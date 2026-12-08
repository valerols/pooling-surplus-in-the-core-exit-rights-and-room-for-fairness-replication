"""Independent check of any-shape: simulated existence of a mirroring halving.

What is estimated. In games of n = 18 members of one type with T = ceil(theta n^(3/2)) markets, the share of games in
which some cut into two halves mirrors the grand coalition in every market (|sum_i u_i eps_it| <= |R_t| for all t; all
C(18, 9)/2 = 24,310 halvings enumerated, member 1 fixed on the first side). Five models with the same s0 = 1/sqrt(2 pi):
  normal shock with normal, uniform, centred exponential and Laplace noise (Theorems A and C: a law-free constant), and
  a uniform shock on [-sqrt(pi/2), sqrt(pi/2)] (density 1/sqrt(2 pi), the same s0) with normal noise (Part 0.1: the shock
  enters only through s0).
At these sizes the limits of the theorems are not reached; the check looks for a shift of the finite-size curve with
the noise law or the shock law, which the theorems say should vanish as n grows. Estimated, with binomial standard
errors; evidence, not proof.
Seeds: master seed 20261125; game g of model j at theta index k uses numpy default_rng([20261125, j, k, g]).
"""
import json
import sys
from itertools import combinations

import numpy as np

MASTER = 20261125
OUT = sys.argv[1] if len(sys.argv) > 1 else None
n = 18
GAMES = 500
THETAS = [0.3, 0.5, 0.7, 0.9]
MODELS = [("normal shock, normal noise", "normal", "normal"),
          ("normal shock, uniform noise", "normal", "uniform"),
          ("normal shock, centred exponential noise", "normal", "cexp"),
          ("normal shock, Laplace noise", "normal", "laplace"),
          ("uniform shock (same s0), normal noise", "uniform", "normal")]


def draw_noise(rng, law, shape):
    if law == "normal":
        return rng.standard_normal(shape)
    if law == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), shape)
    if law == "cexp":
        return rng.exponential(1.0, shape) - 1.0
    return rng.laplace(0.0, 1 / np.sqrt(2), shape)


def draw_shock(rng, law, T):
    if law == "normal":
        return rng.standard_normal(T)
    c = np.sqrt(np.pi / 2)
    return rng.uniform(-c, c, T)


def main():
    cuts = np.array([[1.0 if i in S else -1.0 for i in range(n)] for S in combinations(range(n), n // 2) if 0 in S])
    rows = []
    print(f"Recheckor's check S: share of games with a mirroring halving, n = {n}, {len(cuts)} halvings, {GAMES} games per cell")
    for j, (label, shock, noise) in enumerate(MODELS):
        line = []
        for k, th in enumerate(THETAS):
            T = int(np.ceil(th * n ** 1.5))
            hits = 0
            for g in range(GAMES):
                rng = np.random.default_rng([MASTER, j, k, g])
                a = draw_shock(rng, shock, T)
                eps = draw_noise(rng, noise, (T, n))
                R = n * a + eps.sum(axis=1)
                W = eps @ cuts.T
                hits += bool((np.abs(W) <= np.abs(R)[:, None]).all(axis=0).any())
            p = hits / GAMES
            se = np.sqrt(p * (1 - p) / GAMES)
            rows.append(dict(model=label, theta=th, T=T, games=GAMES, hits=hits, share=p, se=se))
            line.append(f"{p:.3f} ({se:.3f})")
        print(f"  {label:42s} theta = " + ", ".join(map(str, THETAS)) + ": " + "  ".join(line))
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(dict(script="recheck_anyshape_sim.py", master_seed=MASTER, n=n, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
