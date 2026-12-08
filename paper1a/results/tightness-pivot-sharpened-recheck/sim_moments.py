r"""sim_moments.py (independent check of a working note): Lemmas S3 and S4 against simulated markets.

One market of the model of Proposition 60 (prop:tight): z_i = a + eps_i, a ~ N(0, 1), eps_i ~ N(0, tau), price gap one. The market
quantities are computed from the positions alone, not through Lemma 3: Z(S) = sum_{i in S} z_i,
iota(S) = |Z(S)| 1{Z(S) Z(N) < 0} (Lemma 28 (lem:slack)), pi_i = iota(N minus i), and the own share of the market split
x*_i = z_i^+ if Z(N) < 0 and z_i^- otherwise.

Lemma S4: for C = {1, 2}, U = iota(N minus C) - gamma (pi_1 + pi_2); the estimate of E exp(-lam U) must agree with
M2 (the recheck's quadrature, factor K2) within the standard error; Mt_2 (factor Kt of Lemma C0) is printed beside it.
Lemma S3: X = cK sum_K own + bK sum_K piv + b1 sum_K' own + b2 sum_K' piv; the bound MtwoH (the recheck's quadrature)
must not be below the estimate of E exp(lam X) by more than three standard errors.

Master seed 20261122; the draws of case c use numpy default_rng([MASTER, 4, c]). Standard errors are those of the
mean of iid draws. Usage: python sim_moments.py   (writes sim_moments.txt)
"""
import math
from pathlib import Path

import numpy as np

import recheck_moments as am

MASTER = 20261122
HERE = Path(__file__).resolve().parent
out = []


def say(s):
    out.append(s)
    print(s, flush=True)


def draw(rng, n, tau, N):
    a = rng.normal(0, 1, (N, 1))
    z = a + rng.normal(0, math.sqrt(tau), (N, n))
    ZN = z.sum(axis=1, keepdims=True)
    short = ZN < 0
    own = np.where(short, np.maximum(z, 0), np.maximum(-z, 0))
    Zc = ZN - z
    piv = np.abs(Zc) * (Zc * ZN < 0)
    return z, ZN, own, piv


def mean_se(vals):
    return vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))


def s4_case(c, n, tau, lam, gam, N, chunks):
    rng = np.random.default_rng([MASTER, 4, c])
    acc = []
    for _ in range(chunks):
        z, ZN, own, piv = draw(rng, n, tau, N)
        Zs = ZN[:, 0] - z[:, 0] - z[:, 1]
        iota = np.abs(Zs) * (Zs * ZN[:, 0] < 0)
        U = iota - gam * (piv[:, 0] + piv[:, 1])
        acc.append(np.exp(-lam * U))
    m, se = mean_se(np.concatenate(acc))
    k2, _ = am.M2m1(n, tau, lam, gam, "K2")
    kt, _ = am.M2m1(n, tau, lam, gam, "Kt")
    say(f"  S4 case {c}: n {n} tau {tau} lam {lam} gamma {gam}, {N * chunks} draws: estimate {m:.6f} (SE {se:.6f}); "
        f"M2 {1 + k2:.6f} (z = {(m - 1 - k2) / se:+.2f}); Mt_2 {1 + kt:.6f} (z = {(m - 1 - kt) / se:+.2f})")
    return (m - 1 - k2) / se


def s3_case(c, n, tau, k, lam, cK, bK, b1, b2, m_, N, chunks):
    rng = np.random.default_rng([MASTER, 4, c])
    acc = []
    for _ in range(chunks):
        z, ZN, own, piv = draw(rng, n, tau, N)
        X = cK * own[:, :k].sum(1) + bK * piv[:, :k].sum(1) + b1 * own[:, k:].sum(1) + b2 * piv[:, k:].sum(1)
        acc.append(np.exp(lam * X))
    m, se = mean_se(np.concatenate(acc))
    bnd, _ = am.MtwoHm1(n, tau, k, lam, cK, b1, b2, bK, m_)
    zz = (1 + bnd - m) / se
    say(f"  S3 case {c}: n {n} k {k} tau {tau} lam {lam} cK {cK} bK {bK} b1 {b1} b2 {b2} m {m_}, {N * chunks} draws: "
        f"estimate {m:.6f} (SE {se:.6f}); bound {1 + bnd:.6f}; (bound - estimate)/SE = {zz:+.1f}")
    return zz


say(f"Lemma S4 (exact moment of two members): estimate against M2; master seed {MASTER}")
zs = []
zs.append(s4_case(1, 6, 1.0, 0.5, 1.0, 1_000_000, 4))
zs.append(s4_case(2, 6, 1.0, 1.0, 0.8, 1_000_000, 4))
zs.append(s4_case(3, 4, 1.0, 0.8, 1.0, 1_000_000, 4))
zs.append(s4_case(4, 10, 1 / 16, 3.3018643539447257, 0.662, 1_000_000, 4))
zs.append(s4_case(5, 10, 1.0, 1.5, 0.74, 1_000_000, 4))
say(f"  largest |z| against M2: {max(abs(z) for z in zs):.2f}")
say("\nLemma S3 (two-sided moment with the Hoelder factor): bound against estimate")
zs = []
zs.append(s3_case(11, 6, 1.0, 3, 0.5, 0.4, 0.5, -0.2, 1.0, 1, 1_000_000, 4))
zs.append(s3_case(12, 6, 1.0, 3, 0.5, 0.4, 0.5, -0.2, 1.0, 2, 1_000_000, 4))
zs.append(s3_case(13, 6, 1.0, 3, 0.5, 0.4, 0.0, -0.2, 1.0, 1, 1_000_000, 4))
zs.append(s3_case(14, 4, 1.0, 2, 0.6, 0.5, 1.0, -0.3, 1.0, 1, 1_000_000, 4))
zs.append(s3_case(15, 10, 1.0, 5, 0.4, 0.6, 0.75, -0.3, 1.0, 1, 1_000_000, 4))
zs.append(s3_case(16, 10, 1 / 16, 5, 1.2, 0.8, 0.5, -0.6, 1.0, 1, 1_000_000, 4))
zs.append(s3_case(17, 10, 1 / 16, 8, 0.36029159031418173, 1.4321 * (1 - 16 / 18), 1.0, -1.4321 * 16 / 18, 1.0, 1,
                  1_000_000, 4))
zs.append(s3_case(18, 10, 1 / 16, 5, 0.36029159031418173, 1.4321 * 2 / 3, 1.0, -1.4321 / 3, 1.0, 1, 1_000_000, 4))
say(f"  smallest (bound - estimate)/SE: {min(zs):+.1f}")
(HERE / "sim_moments.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
