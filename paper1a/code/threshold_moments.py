"""The two counts behind Proposition 30 (prop:mirror) (Section 4, Figure R15 (fig:moments)), in the smooth model of the remark
after it: one type class, z_it = a_t + eps_it with a_t and eps_it standard normal (sigma = 1, all types equal).

Given the grand coalition's net positions R_t = n a_t + sqrt(n) xi_t, with kappa_t = |R_t|/sqrt(n), it computes exactly
  first   (1/n) ln E[N_U | R], the expected number of mirroring cuts that split the members in half, per member;
  Q       E[N_U^2 | R] / E[N_U | R]^2 = sum_j P(j) exp(Psi(rho_j)), the second-moment ratio,
where the overlap of two random halvings is rho_j = (4j - n)/n with j hypergeometric (n, n/2, n/2), and
Psi(r) = sum_t ln(p2(kappa_t, r) / p(kappa_t)^2). p(kappa) = P(|Z| <= kappa), and the bivariate probability p2 is
computed by Gauss-Legendre quadrature, independently of the Mehler series used in the proof.
The Paley-Zygmund inequality turns Q into the lower bound 1/Q on the probability that a mirroring cut exists.

Seeds: every draw uses numpy.random.default_rng([20261018, n, round(100 * T/n^1.5), rep]), written into each row.
Draws: 20, 10 and 6 for n = 100, 200 and 400, at T/n^{3/2} = 0.2, 0.4, 0.6 and 0.8.

Run: python threshold_moments.py   (about three minutes)
Out: ../results/threshold_moments.jsonl, read by make_threshold_tex.py

Adapted from the script that review cluster C7 wrote to check the note's Remark (ii).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy import special

MASTER = 20261018
PLAN = [(100, 20), (200, 10), (400, 6)]
RATIOS = (0.2, 0.4, 0.6, 0.8)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "threshold_moments.jsonl")
XG, WG = np.polynomial.legendre.leggauss(200)


def phi(x):
    return np.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def ln_p2(kap, r):
    """Ln P(|Z1| <= kappa, |Z2| <= kappa) for standard normals with correlation r, for a vector of kappas."""
    if abs(r) >= 1:
        return np.log(special.erf(kap / math.sqrt(2)))
    s = math.sqrt(1 - r * r)
    x = kap[:, None] * XG[None, :]
    inner = special.ndtr((kap[:, None] - r * x) / s) - special.ndtr((-kap[:, None] - r * x) / s)
    return np.log(kap * np.sum(WG[None, :] * phi(x) * inner, axis=1))


def one(n, ratio, rep):
    seed = [MASTER, n, round(100 * ratio), rep]
    rng = np.random.default_rng(seed)
    T = int(round(ratio * n ** 1.5))
    R = n * rng.standard_normal(T) + math.sqrt(n) * rng.standard_normal(T)
    kap = np.abs(R) / math.sqrt(n)
    lnp = np.log(special.erf(kap / math.sqrt(2)))
    h = n // 2
    lnU = special.gammaln(n + 1) - 2 * special.gammaln(h + 1)
    first = (lnU + lnp.sum()) / n
    js = np.arange(h + 1)
    lnPj = 2 * (special.gammaln(h + 1) - special.gammaln(js + 1) - special.gammaln(h - js + 1)) - lnU
    rho = (4 * js - n) / n
    cache, Psi = {}, np.empty(h + 1)
    for j in js:
        key = round(abs(rho[j]), 12)
        if key not in cache:
            cache[key] = float(np.sum(ln_p2(kap, abs(rho[j])) - 2 * lnp))
        Psi[j] = cache[key]
    return dict(n=n, ratio=ratio, T=T, rep=rep, seed=seed, first=float(first),
                lnQ=float(special.logsumexp(lnPj + Psi)))


def main():
    with open(OUT, "w") as f:
        for n, reps in PLAN:
            for ratio in RATIOS:
                rows = [one(n, ratio, rep) for rep in range(reps)]
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                Q = np.exp([r["lnQ"] for r in rows])
                print(f"n={n:3d} T/n^1.5={ratio:.1f}  first moment median {np.median([r['first'] for r in rows]):+.3f}"
                      f"   Q median {np.median(Q):.3g} (min {Q.min():.3g}, max {Q.max():.3g})", flush=True)


if __name__ == "__main__":
    main()
