"""types_sharp_checks.py: numerical checks of a working note (unequal types below theta_low:
a mirroring cut with probability tending to one).

Run from paper1a:   python code/checks/types_sharp_checks.py
Reads nothing. Writes results/types-sharp/checks.json and prints a console summary. Master seed 20261202; every block
that draws random numbers uses numpy.random.default_rng([20261202, k, ...]) with fixed integers, written into its
record. Takes about five minutes on four cores.

The checks look for errors in the proofs. No statement of the note rests on them.

C1  Lemmas O1 and O2: the exact formula for the moment generating function of the overlap of two halvings, and the
    two bounds [computed, 40 digits].
C2  Lemmas O, O3, O4: the exact law of the overlap for several block structures (by convolution), its variance, its
    moment generating function, the truncated Laplace transform against its bound and against the normal limit, and
    the bound on large overlaps [computed].
C3  Lemma W: the six bounds on shifted windows, on a grid [computed, Gauss-Legendre quadrature].
C4  Proposition R: the ratio Q for one draw of the margins, (a) without shifts for several block structures, exactly;
    (b) with a common shift, exactly; (c) with shifts that depend on the cut, by Monte Carlo over pairs of cuts
    [computed and estimated].
C5  Lemma M' at finite n: the planted means of C_1 and C_2 under windows that are not centred [estimated].
C6  The event itself, by enumeration of all cuts of small games: one type against two and three types [estimated].
C7  Section 7 (three parts; added on the assistant 5.5): Lemma TO, the exact law of the overlap table of one block of 3M
    elements (M = 1..15), its mean and variance against (a) and its moment generating function against (b) and against
    the two-stage bound of the proof; Lemma WT, the bounds on shifted triangles by collapsed Gauss-Legendre rules, and
    (T1), (T6) with p_2 by a product rule; the arithmetic c_T x_three < 1 with the certified upper end of x_three
    [computed]. Seed [20261202, 7].
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from math import comb
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import integrate
from scipy.special import ndtr
from scipy.stats import hypergeom, truncnorm

SEED = 20261202
OUT = Path(__file__).resolve().parents[2] / "results" / "types-sharp" / "checks.json"
S0 = 1.0 / math.sqrt(2.0 * math.pi)
SQ2PI = math.sqrt(2.0 * math.pi)


def phi(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / SQ2PI


def P1(kappa, d=0.0):
    """Pr(|X + d| <= kappa)."""
    return ndtr(kappa - d) - ndtr(-kappa - d)


GL_CACHE = {}


def gl(nodes):
    if nodes not in GL_CACHE:
        GL_CACHE[nodes] = np.polynomial.legendre.leggauss(nodes)
    return GL_CACHE[nodes]


def P2(kappa, r, d1=0.0, d2=0.0, nodes=96):
    """Pr(|X1 + d1| <= kappa, |X2 + d2| <= kappa) for correlation r; kappa an array, r, d1, d2 scalars."""
    kappa = np.atleast_1d(np.asarray(kappa, dtype=float))
    if r >= 1.0 - 1e-13:
        lo = np.maximum(-kappa - d1, -kappa - d2)
        hi = np.minimum(kappa - d1, kappa - d2)
        return np.where(hi > lo, ndtr(hi) - ndtr(lo), 0.0)
    if r <= -1.0 + 1e-13:
        lo = np.maximum(-kappa - d1, -kappa + d2)
        hi = np.minimum(kappa - d1, kappa + d2)
        return np.where(hi > lo, ndtr(hi) - ndtr(lo), 0.0)
    y, w = gl(nodes)
    x = -d1 + kappa[:, None] * y[None, :]
    s = math.sqrt(1.0 - r * r)
    inner = ndtr((kappa[:, None] - d2 - r * x) / s) - ndtr((-kappa[:, None] - d2 - r * x) / s)
    return kappa * np.sum(w[None, :] * phi(x) * inner, axis=1)


def psi(kappa, r, d1=0.0, d2=0.0, nodes=96):
    return np.log(P2(kappa, r, d1, d2, nodes)) - np.log(P1(kappa, d1)) - np.log(P1(kappa, d2))


def w_shift(kappa, d=0.0):
    """E[X^2 - 1 | X in [-kappa - d, kappa - d]]."""
    c2 = -(kappa - d) * phi(kappa - d) - (kappa + d) * phi(kappa + d)
    return c2 / P1(kappa, d)


def m1_shift(kappa, d=0.0):
    return (phi(kappa + d) - phi(kappa - d)) / P1(kappa, d)


def a_fun(kappa):
    return 2.0 * kappa ** 2 * phi(kappa) ** 2 / P1(kappa) ** 2


def omega_fun(kappa):
    kappa = np.asarray(kappa, dtype=float)
    return np.where(kappa < 1.0, 0.5, 2.0 * (kappa + 1.0) * phi(kappa - 1.0) / P1(1.0))


def rate_I(r):
    r = np.clip(np.asarray(r, dtype=float), -1.0, 1.0)
    out = np.zeros_like(r)
    for sgn in (1.0, -1.0):
        z = 1.0 + sgn * r
        out += np.where(z > 0, 0.5 * z * np.log(np.where(z > 0, z, 1.0)), 0.0)
    return out



def block_pmf(N):
    """Law of the number of common first-side members of two independent uniform cuts of a block of N members
    (halvings if N is even, cuts with sum +1 if N is odd). Returns (pmf over l = 0..len-1, offset) with
    <u, u'> = 4 l - offset."""
    if N % 2 == 0:
        M = N // 2
        l = np.arange(M + 1)
        return hypergeom.pmf(l, N, M, M), N
    M = (N - 1) // 2
    l = np.arange(1, M + 2)
    return hypergeom.pmf(l, N, M + 1, M + 1), N - 2


def overlap_law(sizes):
    """Law of X = <u, u'> for a block structure with the given block sizes: values X and probabilities."""
    pmf = np.array([1.0])
    offset = 0
    cache = {}
    for N in sizes:
        if N not in cache:
            cache[N] = block_pmf(N)
        p, off = cache[N]
        pmf = np.convolve(pmf, p)
        offset += off
    X = 4 * np.arange(len(pmf)) - offset
    return X, pmf


def structure_numbers(sizes):
    n = int(sum(sizes))
    K = len(sizes)
    gamma = float(np.prod([1.0 + 1.0 / N for N in sizes if N % 2 == 1]) - 1.0)
    kap = 2.0 * (K / n) * math.log(n / K + 1.0)
    s = n % 2
    return n, K, gamma, kap, s


def thm2_blocks(n):
    L = int(math.ceil(n ** 0.125 - 1e-12))
    K = n // (2 * L)
    sizes = [2 * L] * (K - 1) + [n - 2 * L * (K - 1)]
    return sizes, L


def structures(n):
    out = {}
    out["one block"] = [n]
    if n % 2 == 0:
        h = n // 2
        out["two blocks"] = [h + (h % 2), n - h - (h % 2)]
        t = (n // 3) - ((n // 3) % 2)
        out["three blocks"] = [t, t, n - 2 * t]
        q = int(round(math.sqrt(n)))
        q -= q % 2
        Kq = n // q
        out["blocks of about sqrt n"] = [q] * (Kq - 1) + [n - q * (Kq - 1)]
        out["pairs (K = n/2, violates S1)"] = [2] * (n // 2)
    else:
        h = (n - 1) // 2
        he = h - (h % 2)
        out["two blocks, one odd"] = [he, n - he]
    out["blocks of 2L, L = ceil(n^(1/8)) (Theorem 2)"] = thm2_blocks(n)[0]
    return out



def c1():
    mp.mp.dps = 40

    def mgf_even(M, s):
        return sum(mp.mpf(comb(M, m)) ** 2 * mp.e ** (s * (4 * m - 2 * M)) for m in range(M + 1)) / comb(2 * M, M)

    def formula(M, s):
        p = mp.tanh(s) ** 2
        wj = [mp.mpf(1)]
        for i in range(M):
            wj.append(wj[-1] * mp.mpf(2 * M - 2 * i) / (2 * M - 2 * i - 1))
        return mp.cosh(s) ** (2 * M) * sum(comb(M, j) * p ** j * (1 - p) ** (M - j) * wj[j] for j in range(M + 1))

    def mgf_odd(M, s):
        return sum(mp.mpf(comb(M + 1, l)) * comb(M, M + 1 - l) * mp.e ** (s * (4 * l - 2 * M - 3))
                   for l in range(1, M + 2)) / comb(2 * M + 1, M + 1)

    Ms = [1, 2, 3, 4, 5, 7, 10, 20, 50, 100, 200, 400]
    s_all = [mp.mpf(k) / 40 for k in range(-80, 81)]
    s_small = [s for s in s_all if abs(s) <= mp.mpf(1) / 4]
    s_edge = mp.atanh(mp.mpf(1) / 4)
    id_err = mp.mpf(0)
    slack_o1a = mp.mpf("inf")
    slack_o1b = mp.mpf("inf")
    slack_o2a = mp.mpf("inf")
    slack_o2b = mp.mpf("inf")
    ratio_w = mp.mpf(0)
    for M in Ms:
        for s in s_all:
            a = mgf_even(M, s)
            id_err = max(id_err, abs(a / formula(M, s) - 1))
            o = mgf_odd(M, s)
            slack_o2a = min(slack_o2a, mp.log((1 + mp.mpf(1) / (2 * M + 1)) * mp.cosh(s) * a) - mp.log(o))
        for s in s_small + [s_edge, -s_edge]:
            a = mgf_even(M, s)
            p = mp.tanh(s) ** 2
            slack_o1a = min(slack_o1a, 2 * M * mp.log(mp.cosh(s)) + 5 * p - mp.log(a))
            slack_o1b = min(slack_o1b, M * s * s + 5 * s * s - mp.log(a))
            ratio_w = max(ratio_w, a / mp.cosh(s) ** (2 * M) / mp.e ** (5 * p))
            if abs(s) <= mp.mpf(1) / 4:
                o = mgf_odd(M, s)
                N = 2 * M + 1
                slack_o2b = min(slack_o2b, mp.log(1 + mp.mpf(1) / N) + N * s * s / 2 + 5 * s * s - mp.log(o))
    ok = id_err < mp.mpf(10) ** (-30) and slack_o1a >= 0 and slack_o1b >= 0 and slack_o2a >= -mp.mpf(10) ** (-30) \
        and slack_o2b >= 0
    return {
        "what": "Lemmas O1 and O2 in 40-digit arithmetic, M in " + str(Ms) + ", s on a grid of [-2, 2] (identity, O2 "
                "first bound) and of [-1/4, 1/4] plus tanh^2 s = 1/16 (bounds)",
        "largest relative error of the identity E e^{s<u,u'>} = cosh(s)^N E[w_J]": float(id_err),
        "smallest slack of ln mgf <= N ln cosh s + 5 tanh^2 s": float(slack_o1a),
        "smallest slack of ln mgf <= N s^2/2 + 5 s^2": float(slack_o1b),
        "largest E[w_J]/exp(5 tanh^2 s)": float(ratio_w),
        "smallest slack of Lemma O2, first bound (all s)": float(slack_o2a),
        "smallest slack of Lemma O2, second bound (|s| <= 1/4)": float(slack_o2b),
        "pass": bool(ok),
    }



def c2():
    rows = []
    ok = True
    lams = [0.126, 0.25, 0.40, 0.45]
    varrho = 1.0 / 16.0
    for n in [64, 256, 1024, 4096, 65, 1025]:
        for name, sizes in structures(n).items():
            n_, K, gamma, kap, s = structure_numbers(sizes)
            assert n_ == n
            X, pmf = overlap_law(sizes)
            mean = float(np.sum(pmf * X))
            var = float(np.sum(pmf * (X - mean) ** 2))
            var_formula = float(sum(N * N / (N - 1.0) for N in sizes)) if all(N % 2 == 0 for N in sizes) else None
            sg = np.linspace(-0.25, 0.25, 41)
            logmgf = np.array([np.log(np.sum(pmf * np.exp(sv * X - np.max(sv * X)))) + np.max(sv * X) for sv in sg])
            slack_O = float(np.min(np.log1p(gamma) + sg ** 2 * (n + 10 * K) / 2.0 - logmgf))
            c = 1.0 + 10.0 * K / n
            lap = []
            for lam in lams:
                sel = np.abs(X) <= varrho * n
                val = float(np.sum(pmf[sel] * np.exp(lam * X[sel] ** 2 / n)))
                bound = (1 + gamma) / math.sqrt(1 - 2 * lam * c) + math.exp(-4 * n * varrho ** 2) \
                    if 2 * lam * c < 1 else None
                limit = 1.0 / math.sqrt(1 - 2 * lam)
                if bound is not None and val > bound * (1 + 1e-12):
                    ok = False
                lap.append({"lam": lam, "truncated Laplace transform": val, "bound of Lemma O3": bound,
                            "normal limit (1-2 lam)^(-1/2)": limit})
            nu2 = n - s / n
            r = (X - s / n) / nu2
            with np.errstate(divide="ignore"):
                logp = np.log(pmf)
            pos = pmf > 0
            slack_O4 = float(np.min((math.log(2.0) + 3 * math.log(n + 2.0) + n * kap - n * rate_I(r) - logp)[pos]))
            if slack_O < -1e-9 or slack_O4 < -1e-9:
                ok = False
            if var_formula is not None and abs(var / var_formula - 1) > 1e-9:
                ok = False
            rows.append({"n": n, "structure": name, "K": K, "gamma": gamma, "kap": kap,
                         "mean of X": mean, "variance of X over n": var / n,
                         "sum n_k^2/(n_k-1) over n (even blocks)": None if var_formula is None else var_formula / n,
                         "smallest slack of Lemma O on [-1/4, 1/4]": slack_O,
                         "Lemma O3 (varrho = 1/16)": lap,
                         "smallest slack of Lemma O4 (logs)": slack_O4})
    return {"what": "exact law of the overlap X = <u,u'> by convolution of the block laws", "rows": rows,
            "pass": bool(ok)}



def c3():
    kap = np.concatenate([np.geomspace(1e-3, 1.0, 25)[:-1], np.linspace(1.0, 9.0, 33)])
    ds = [-0.5, -0.3, -0.1, -0.02, 0.0, 0.02, 0.1, 0.3, 0.5]
    rs = [-1.0, -0.95, -0.7, -0.4, -0.15, -0.05, -0.01, 0.01, 0.05, 0.15, 0.4, 0.7, 0.95, 1.0]
    P_half = float(P1(0.5))

    def e_w(k):
        return 2.0 * (k + 0.5) * phi(k - 0.5) / P_half

    def e_1(k):
        return np.where(k < 1.0, 1.0, np.minimum(1.0, e_w(k)))

    def bbar0(k):
        return np.where(k < 1.0, math.exp(0.125) / (2.0 * k * phi(1.0)), 2.0 * (1.0 - ndtr(k - 0.5)) / P_half)

    slack = {"W1": np.inf, "W2": np.inf, "W3a": np.inf, "W3b": np.inf, "W4a": np.inf, "W5": np.inf, "W6": np.inf}
    tight_W3a = 0.0
    for d in ds:
        slack["W2"] = min(slack["W2"], float(np.min(abs(d) * e_1(kap) - np.abs(m1_shift(kap, d)))))
        dw = np.abs(w_shift(kap, d) - w_shift(kap, 0.0))
        bd = d * d * (1 + 2 * kap ** 2 + 3 * kap ** 4)
        slack["W3a"] = min(slack["W3a"], float(np.min(bd - dw)))
        if d != 0:
            tight_W3a = max(tight_W3a, float(np.max(dw / bd)))
        big = kap >= 1.0
        slack["W3b"] = min(slack["W3b"], float(np.min(e_w(kap[big]) - np.abs(w_shift(kap[big], d)))))
        slack["W4a"] = min(slack["W4a"], float(np.min(bbar0(kap) - (1.0 / P1(kap, d) - 1.0))))
        slack["W6"] = min(slack["W6"], float(np.min(P1(kap) - P1(kap, d))))
    for d in ds:
        for d2 in ds:
            for r in rs:
                lhs = psi(kap, r, d, d2, nodes=200)
                bdd = np.sqrt((1.0 / P1(kap, d) - 1.0) * (1.0 / P1(kap, d2) - 1.0))
                rhs = abs(r) * np.abs(m1_shift(kap, d) * m1_shift(kap, d2)) \
                    + 0.5 * r * r * np.abs(w_shift(kap, d) * w_shift(kap, d2)) + np.log1p(abs(r) ** 3 * bdd)
                slack["W1"] = min(slack["W1"], float(np.min(rhs - lhs)))
                rhs5 = psi(kap, r, 0.0, 0.0, nodes=200) + (d * d + d2 * d2) * omega_fun(kap)
                slack["W5"] = min(slack["W5"], float(np.min(rhs5 - lhs)))
    tail = integrate.quad(lambda k: float(bbar0(np.array(k))), 1.0, np.inf)[0]
    Cbar3 = 3.0 * math.exp(0.125) / float(phi(1.0)) + 2.0 * tail
    w4b = np.inf
    for r in [0.5, 0.25, 0.1, 0.03, 0.01, 0.001]:
        J = 2.0 * (integrate.quad(lambda k: math.log1p(r ** 3 * float(bbar0(np.array(k)))), 0.0, 1.0, limit=200)[0]
                   + integrate.quad(lambda k: math.log1p(r ** 3 * float(bbar0(np.array(k)))), 1.0, np.inf)[0])
        w4b = min(w4b, Cbar3 * r ** 3 * (1 + math.log(1 / r)) - J)
    slack["W4b"] = float(w4b)
    tol = 1e-10
    ok = all(v >= -tol for v in slack.values())
    return {"what": "Lemma W on a grid: kappa in [0.001, 9] (57 values), d, d' in " + str(ds) + ", r in " + str(rs)
                    + "; smallest value of (right side - left side) for each bound",
            "smallest slack": slack, "largest |w(kappa;d) - w(kappa)| / bound of (W3)": tight_W3a,
            "Cbar_3": Cbar3, "tolerance": tol, "pass": bool(ok)}



def draw_margins(n, theta, rng):
    """One draw of the margins kappa_t, t = 1..T, standard normal shocks and noise, mean type zero."""
    T = int(math.ceil(theta * n ** 1.5))
    a = rng.standard_normal(T)
    xi = rng.standard_normal(T)
    return np.abs(math.sqrt(n) * a + xi)


def random_block_cuts(sizes, npairs, rng):
    """2 * npairs independent uniform cuts of the block structure (all blocks even), as rows of +-1."""
    n = int(sum(sizes))
    U = np.empty((2 * npairs, n))
    pos = 0
    for N in sorted(set(sizes)):
        cols = [k for k, Nk in enumerate(sizes) if Nk == N]
        starts = np.concatenate([[0], np.cumsum(sizes)])
        for k in cols:
            ranks = np.argsort(rng.random((2 * npairs, N)), axis=1)
            blk = np.ones((2 * npairs, N))
            np.put_along_axis(blk, ranks[:, : N // 2], -1.0, axis=1)
            U[:, starts[k]:starts[k + 1]] = blk
    return U


def two_levels(n):
    sizes, L = thm2_blocks(n)
    K = len(sizes)
    c = 2 * L * (K // 2) + L
    return np.concatenate([-np.ones(c), np.ones(n - c)])


def c4():
    theta = 0.3
    J2 = 2.0 * integrate.quad(lambda k: float(a_fun(k)), 0.0, 12.0, limit=200)[0]
    limit = 1.0 / math.sqrt(1.0 - 2.0 * theta * S0 * J2)
    out = {"theta": theta, "J_2 (quadrature)": J2, "limit (1 - 2 theta s0 J_2)^(-1/2)": limit, "a": [], "b": [],
           "c": []}
    kcut = 8.5
    margins, Psis, Q_thm2 = {}, {}, {}
    for idx, n in enumerate([100, 400, 1600, 101, 401]):
        rng = np.random.default_rng([SEED, 4, idx])
        kap = draw_margins(n, theta, rng)
        s = n % 2
        cn = math.sqrt((n - s) / (n + s))
        kp = cn * kap
        act = kp[kp <= kcut]
        margins[n] = act
        A = float(np.sum(a_fun(act)))
        nu2 = n - s / n
        Xlat = np.arange(-n, n + 1, 1)
        Xlat = Xlat[(Xlat + n + 2 * s) % 4 == 0]
        r_lat = (Xlat - s / n) / nu2
        Psi = {}
        for r in r_lat:
            key = round(abs(float(r)), 12)
            if key not in Psi:
                Psi[key] = float(np.sum(psi(act, abs(float(r)))))
        Psis[n] = Psi
        for name, sizes in structures(n).items():
            Xs, pmf = overlap_law(sizes)
            rr = (Xs - s / n) / nu2
            vals = np.array([Psi[round(abs(float(r)), 12)] for r in rr])
            Q = float(np.sum(pmf * np.exp(vals)))
            mean = float(np.sum(pmf * Xs))
            v = float(np.sum(pmf * (Xs - mean) ** 2)) / n
            pred = 1.0 / math.sqrt(1.0 - 2.0 * A / n) if 2 * A / n < 1 else None
            pred_v = 1.0 / math.sqrt(1.0 - 2.0 * v * A / n) if 2 * v * A / n < 1 else None
            Qsmall = float(np.sum((pmf * np.exp(vals))[np.abs(rr) <= 0.5]))
            if "Theorem 2" in name:
                Q_thm2[n] = Q
            out["a"].append({"n": n, "T": int(len(kap)), "markets with kappa' <= 8.5": int(len(act)),
                             "seed": [SEED, 4, idx], "structure": name, "K": len(sizes), "A/n": A / n,
                             "variance of X over n": v, "(1 - 2A/n)^(-1/2)": pred,
                             "(1 - 2 (A/n) Var(X)/n)^(-1/2)": pred_v, "Q": Q, "part of Q from |r| <= 1/2": Qsmall})
        if n in (100, 400, 1600, 401):
            sizes = thm2_blocks(n)[0]
            Xs, pmf = overlap_law(sizes)
            rr = (Xs - s / n) / nu2
            Q0 = Q_thm2[n]
            Om = float(np.sum(omega_fun(act)))
            x = 2.0 * A / n
            mean = float(np.sum(pmf * Xs))
            v = float(np.sum(pmf * (Xs - mean) ** 2)) / n
            for D in [1.0, 2.0, 4.0]:
                d = D / math.sqrt(nu2)
                with np.errstate(divide="ignore"):
                    vals = np.array([float(np.sum(psi(act, float(r), d, d))) for r in rr])
                Qd = float(np.sum(pmf * np.exp(vals)))
                heur = math.exp(x * x * D ** 4 * v / (2.0 * n * (1.0 - x * v))) if x * v < 1 else None
                out["b"].append({"n": n, "D/sigma": D, "d": d, "Q with the common shift": Qd, "Q without shift": Q0,
                                 "Q shift / Q no shift": Qd / Q0,
                                 "heuristic exp(x^2 D^4 v/(2 n (1 - x v))), x = 2A/n, v = Var(X)/n": heur,
                                 "factor exp(2 d^2 Omega) that Anderson's inequality and the tilt bound cost":
                                     math.exp(min(2 * d * d * Om, 700.0))})
    designs = [("uniform types on [-1, 1]", lambda n, rng: np.sort(rng.uniform(-1.0, 1.0, n))),
               ("two types -1 and +1, the change in the middle of a block", lambda n, rng: two_levels(n)),
               ("five types -1, -1/2, 0, 1/2, 1, the changes in the middle of blocks", lambda n, rng: five_levels(n))]
    for idx, n in enumerate([400, 1600]):
        act = margins[n]
        act6 = act[act <= 6.5]
        sizes, L = thm2_blocks(n)
        for jdx, (dname, dfun) in enumerate(designs):
            rng = np.random.default_rng([SEED, 4, 100 + idx, jdx])
            b = dfun(n, rng)
            assert len(b) == n and np.all(np.diff(b) >= 0)
            npairs = 3000 if n == 400 else 1500
            U = random_block_cuts(sizes, npairs, rng)
            assert np.all(np.abs(U.sum(axis=1)) < 0.5)
            dels = U @ b
            Xp = np.sum(U[0::2] * U[1::2], axis=1)
            diffs = np.empty(npairs)
            base = np.empty(npairs)
            for q in range(npairs):
                r = float(Xp[q]) / n
                d1, d2 = dels[2 * q] / math.sqrt(n), dels[2 * q + 1] / math.sqrt(n)
                p0 = float(np.sum(psi(act6, r, 0.0, 0.0, nodes=64)))
                ps = float(np.sum(psi(act6, r, d1, d2, nodes=64)))
                base[q] = math.exp(p0)
                diffs[q] = math.exp(ps) - math.exp(p0)
            out["c"].append({"n": n, "types": dname, "seed": [SEED, 4, 100 + idx, jdx], "L": L, "K": len(sizes),
                             "pairs of cuts": npairs,
                             "largest |delta_u| drawn": float(np.max(np.abs(dels))),
                             "bound (2L+1)(b_n - b_1)": (2 * L + 1) * float(b[-1] - b[0]),
                             "root mean square of delta_u": float(np.sqrt(np.mean(dels ** 2))),
                             "Q without shifts (exact, same family)": Q_thm2[n],
                             "mean of exp(Psi) without shifts over the pairs": float(np.mean(base)),
                             "its standard error": float(np.std(base, ddof=1) / math.sqrt(npairs)),
                             "estimated Q with shifts minus Q without (paired)": float(np.mean(diffs)),
                             "standard error": float(np.std(diffs, ddof=1) / math.sqrt(npairs))})
    ok = True
    for row in out["a"]:
        if row["n"] >= 400 and "pairs" not in row["structure"] \
                and row["(1 - 2 (A/n) Var(X)/n)^(-1/2)"] is not None:
            if abs(row["Q"] / row["(1 - 2 (A/n) Var(X)/n)^(-1/2)"] - 1.0) > 0.05:
                ok = False
    for row in out["b"]:
        if row["n"] >= 400 and row["D/sigma"] <= 2.0 and abs(row["Q shift / Q no shift"] - 1.0) > 0.05:
            ok = False
    for row in out["c"]:
        if abs(row["estimated Q with shifts minus Q without (paired)"]) > 0.05 + 4 * row["standard error"]:
            ok = False
    out["what"] = ("one draw of the margins per n (an illustration of the model at that n, not an estimate over "
                   "games); markets with kappa' <= 8.5 enter Psi (each of the others adds less than 1e-15)")
    out["pass"] = bool(ok)
    return out


def five_levels(n):
    sizes, L = thm2_blocks(n)
    K = len(sizes)
    cuts = [2 * L * (K * j // 5) + L for j in (1, 2, 3, 4)]
    b = np.empty(n)
    levels = [-1.0, -0.5, 0.0, 0.5, 1.0]
    prev = 0
    for lev, c in zip(levels, cuts + [n]):
        b[prev:c] = lev
        prev = c
    return b



def c5():
    rng = np.random.default_rng([SEED, 5])
    n, nact, reps = 120, 150, 4000
    kap = rng.uniform(0.05, 2.5, nact)
    u = np.ones(n)
    u[rng.permutation(n)[: n // 2]] = -1.0
    V = u / math.sqrt(n)
    w_ref = w_shift(kap, 0.0)
    rows = []
    ok = True
    for d in [0.0, 0.2, 0.5]:
        w_V = w_shift(kap, d)
        m_V = m1_shift(kap, d)
        mu1 = float(np.sum(w_ref * w_V) / (2 * n))
        ww = w_ref * w_V
        e2 = float(np.sum(ww) ** 2 - np.sum(ww ** 2))
        t2 = 1.0 - 1.0 / n
        mu2 = e2 * t2 / (4.0 * n * n)
        x = float(np.sum(w_ref ** 2) / n)
        C1 = np.empty(reps)
        C2 = np.empty(reps)
        for rep in range(reps):
            g = rng.standard_normal((nact, n))
            lo, hi = -kap - d, kap - d
            xi = truncnorm.rvs(lo, hi, random_state=rng)
            g = g + np.outer(xi - g @ V, V)
            C1[rep] = np.sum(w_ref * (np.sum(g * g, axis=1) - n)) / (2.0 * n)
            G = g @ g.T
            H = (g * g) @ (g * g).T
            Mx = (G * G - H) * np.outer(w_ref, w_ref)
            C2[rep] = (np.sum(Mx) - np.trace(Mx)) / (4.0 * n * n)
        z1 = (np.mean(C1) - mu1) / (np.std(C1, ddof=1) / math.sqrt(reps))
        z2 = (np.mean(C2) - mu2) / (np.std(C2, ddof=1) / math.sqrt(reps))
        if abs(z1) > 4 or abs(z2) > 4:
            ok = False
        rows.append({"shift d": d, "largest |E[xi | window]| over the rows": float(np.max(np.abs(m_V))),
                     "planted mean of C_1": float(np.mean(C1)), "prediction (1/2n) sum w_a w_{a,V}": mu1,
                     "z": float(z1), "planted mean of C_2": float(np.mean(C2)),
                     "prediction e_2(V) t_2(V)/(4 n^2)": mu2, "z of C_2": float(z2),
                     "s_1^2(x) = x/2": x / 2.0, "s_2^2(x) = x^2/4": x * x / 4.0,
                     "variance of C_1 under the planted law": float(np.var(C1, ddof=1)),
                     "variance of C_2 under the planted law": float(np.var(C2, ddof=1))})
    return {"what": "Lemma M' at n = 120 with 150 active rows, margins uniform on [0.05, 2.5], one halving u, "
                    "windows [-kappa - d, kappa - d], 4000 draws of the planted law for each d; cycle statistics "
                    "with the reference weights w(kappa)", "seed": [SEED, 5], "rows": rows, "pass": bool(ok)}



def all_cuts(n):
    """All u in {-1,1}^n with sum n mod 2 and, for even n, u_1 = +1 (one representative of each cut)."""
    m = (n + 1) // 2 if n % 2 else n // 2
    rows = []
    if n % 2 == 0:
        for comb_ in itertools.combinations(range(1, n), m - 1):
            u = -np.ones(n)
            u[0] = 1.0
            u[list(comb_)] = 1.0
            rows.append(u)
    else:
        for comb_ in itertools.combinations(range(n), m):
            u = -np.ones(n)
            u[list(comb_)] = 1.0
            rows.append(u)
    return np.array(rows)


def wilson(k, N, z=1.96):
    p = k / N
    den = 1 + z * z / N
    c = (p + z * z / (2 * N)) / den
    h = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
    return [c - h, c + h]


def c6():
    out = {"rows": []}
    ok = True
    games = 400
    n = 20
    U = all_cuts(n)
    cls2 = np.array([0] * 10 + [1] * 10)
    cls3 = np.array([0] * 6 + [1] * 8 + [2] * 6)
    bal2 = (np.abs(U[:, cls2 == 0].sum(axis=1)) < 0.5)
    bal3 = (np.abs(U[:, cls3 == 0].sum(axis=1)) < 0.5) & (np.abs(U[:, cls3 == 1].sum(axis=1)) < 0.5)
    b2 = np.where(cls2 == 0, -1.0, 1.0)
    b3 = np.array([-1.0, 0.0, 1.0])[cls3]
    for tdx, theta in enumerate([0.2, 0.3]):
        T = int(math.ceil(theta * n ** 1.5))
        rng = np.random.default_rng([SEED, 6, tdx])
        cnt = {"one type, all halvings": 0, "one type, halvings that halve the two classes": 0,
               "two types, halvings that halve the two classes": 0, "two types, all halvings": 0,
               "one type, halvings that halve the three classes": 0,
               "three types, halvings that halve the three classes": 0, "three types, all halvings": 0,
               "uniform types, all halvings": 0}
        same2 = same3 = 0
        for _ in range(games):
            a = rng.standard_normal(T)
            eps = rng.standard_normal((n, T))
            bu = np.sort(rng.uniform(-1.0, 1.0, n))
            bu = bu - bu.mean()
            res = {}
            for label, b in (("one", np.zeros(n)), ("two", b2), ("three", b3), ("unif", bu)):
                z = a[None, :] + b[:, None] + eps
                R = z.sum(axis=0)
                Y = U @ z
                res[label] = np.all(np.abs(Y) <= np.abs(R)[None, :], axis=1)
            cnt["one type, all halvings"] += bool(res["one"].any())
            e1 = bool(res["one"][bal2].any())
            e2 = bool(res["two"][bal2].any())
            cnt["one type, halvings that halve the two classes"] += e1
            cnt["two types, halvings that halve the two classes"] += e2
            cnt["two types, all halvings"] += bool(res["two"].any())
            same2 += int(np.array_equal(res["one"][bal2], res["two"][bal2]))
            f1 = bool(res["one"][bal3].any())
            f3 = bool(res["three"][bal3].any())
            cnt["one type, halvings that halve the three classes"] += f1
            cnt["three types, halvings that halve the three classes"] += f3
            cnt["three types, all halvings"] += bool(res["three"].any())
            same3 += int(np.array_equal(res["one"][bal3], res["three"][bal3]))
            cnt["uniform types, all halvings"] += bool(res["unif"].any())
        if same2 != games or same3 != games:
            ok = False
        out["rows"].append({"n": n, "theta": theta, "T": T, "games": games, "seed": [SEED, 6, tdx],
                            "cuts": {"all halvings": int(len(U)), "halve two classes of 10": int(bal2.sum()),
                                     "halve classes of 6, 8, 6": int(bal3.sum())},
                            "share of games with a mirroring cut of the family (and 95 percent Wilson interval)":
                                {k: [v / games] + wilson(v, games) for k, v in cnt.items()},
                            "games in which the set of mirroring class-halvings is the same with one type and with "
                            "two types (same shocks and noise)": same2,
                            "the same for three types": same3})
    out["what"] = ("n = 20, standard normal shocks and noise, all 92378 halvings enumerated; the games with one, two "
                   "(-1, +1; classes of 10) and three types (-1, 0, 1; classes of 6, 8, 6) and with uniform types "
                   "on [-1, 1] (centred) share the shocks and the noise, and the mean type is zero in each")
    out["pass"] = bool(ok)
    return out



QMAT = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0.0, -2 / math.sqrt(6)]])
X3_HI = 0.3824436229881211
C_T = 9.0 / 4.0


def fisher_yates(M):
    """Exact law of the 3 x 3 overlap table of a fixed labelling (M per label) and a uniform ordered partition of 3M
    elements into parts of M: list of (counts as a 3 x 3 integer array, probability), probabilities in floating point
    from exact integers."""
    out = []
    den = math.factorial(3 * M)
    num0 = math.factorial(M) ** 6
    for n11 in range(M + 1):
        for n12 in range(M - n11 + 1):
            n13 = M - n11 - n12
            for n21 in range(M - n11 + 1):
                for n22 in range(M - n21 + 1):
                    n23 = M - n21 - n22
                    n31 = M - n11 - n21
                    n32 = M - n12 - n22
                    n33 = M - n13 - n23
                    if min(n31, n32, n33) < 0:
                        continue
                    tab = np.array([[n11, n12, n13], [n21, n22, n23], [n31, n32, n33]])
                    p = num0
                    q = den
                    for v in tab.ravel():
                        q *= math.factorial(int(v))
                    out.append((tab, p / q))
    tot = sum(p for _, p in out)
    return out, tot


def zero_margin(G):
    """3 x 3 matrix Q G Q^T, rows and columns adding up to zero, Frobenius norm |G|_F."""
    return QMAT @ G @ QMAT.T


def c7_overlap(rng):
    rows = []
    worst_var = 0.0
    worst_ratio_small = 0.0
    worst_chain = np.inf
    for M in range(1, 16):
        law, tot = fisher_yates(M)
        tabs = np.array([t for t, _ in law], dtype=float) - M / 3.0
        probs = np.array([p for _, p in law])
        dirs = [np.eye(2), np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[0.0, 1.0], [0.0, 0.0]]),
                np.array([[1.0, 0.0], [0.0, 0.0]])] + [rng.standard_normal((2, 2)) for _ in range(12)]
        rmax = {}
        for scale in (0.01, 0.05, 0.2):
            rmax[scale] = 0.0
            for G in dirs:
                A = zero_margin(G / np.linalg.norm(G))
                lin = np.tensordot(tabs, A, axes=([1, 2], [0, 1]))
                mean = float(np.sum(probs * lin))
                var = float(np.sum(probs * lin ** 2)) - mean ** 2
                worst_var = max(worst_var, abs(var / (M * M / (3 * M - 1)) - 1.0), abs(mean))
                As = scale * A
                lmgf = math.log(float(np.sum(probs * np.exp(scale * lin))))
                ratio = lmgf / ((M / 3.0) * scale ** 2)
                rmax[scale] = max(rmax[scale], ratio)
                f1 = As[:, 0] - As[:, 2]
                f2 = As[:, 1] - As[:, 2]
                m2 = float(np.mean(np.exp(f2)))
                h = np.exp(f2) / m2
                y = f1 - (h - 1.0) / 2.0
                chain = M * (math.log(m2) + math.log(float(np.mean(np.exp(y)))))
                worst_chain = min(worst_chain, chain - lmgf)
        worst_ratio_small = max(worst_ratio_small, rmax[0.01])
        rows.append({"M": M, "tables": len(law), "total probability - 1": tot - 1.0,
                     "max ln MGF/((M/3)|A|_F^2) at |A|_F = 0.01, 0.05, 0.2": [rmax[0.01], rmax[0.05], rmax[0.2]]})
    ok = worst_var < 1e-9 and worst_ratio_small <= 1.1 and worst_chain >= -1e-12
    return {"what": "Lemma TO: exact law of the overlap table of one block of 3M elements, M = 1..15; 16 directions A "
                    "= Q G Q^T (4 fixed, 12 random) at |A|_F = 0.01, 0.05, 0.2",
            "largest |Var/(M^2 |A|^2/(3M-1)) - 1| or |mean| (Lemma TO(a))": worst_var,
            "largest ln MGF/((M/3)|A|_F^2) at |A|_F = 0.01 (Lemma TO(b) says <= 1.1)": worst_ratio_small,
            "smallest (two-stage bound - ln MGF)": worst_chain, "rows": rows, "pass": bool(ok)}


def tri_vertices(kappa, s=1.0, sh=(0.0, 0.0)):
    v = []
    for a in range(3):
        q = QMAT[a] / np.linalg.norm(QMAT[a])
        v.append(-2.0 * math.sqrt(2.0) * kappa * q)
    return [s * p - np.asarray(sh) for p in v]


def tri_rule(verts, nodes=40):
    """Points and weights of a collapsed Gauss-Legendre rule on the triangle with these vertices."""
    y, w = gl(nodes)
    u = 0.5 * (y + 1.0)
    wu = 0.5 * w
    P0, P1, P2 = verts
    U, V = np.meshgrid(u, u, indexing="ij")
    WU, WV = np.meshgrid(wu, wu, indexing="ij")
    pts = P0[None, None, :] + U[..., None] * (P1 - P0)[None, None, :] + (U * V)[..., None] * (P2 - P1)[None, None, :]
    jac = abs((P1 - P0)[0] * (P2 - P1)[1] - (P1 - P0)[1] * (P2 - P1)[0])
    wts = WU * WV * U * jac
    return pts.reshape(-1, 2), wts.ravel()


def phi2(p):
    return np.exp(-0.5 * np.sum(p * p, axis=-1)) / (2.0 * math.pi)


def window_moments(kappa, s, sh, nodes=40):
    pts, wts = tri_rule(tri_vertices(kappa, s, sh), nodes)
    dens = phi2(pts) * wts
    g = float(np.sum(dens))
    m = np.sum(pts * dens[:, None], axis=0) / g
    S2 = np.einsum("ni,nj,n->ij", pts, pts, dens) / g
    return g, m, S2 - np.eye(2), pts, dens


def c7_triangles(rng):
    kaps = np.concatenate([np.geomspace(0.02, 1.0, 14)[:-1], np.linspace(1.0, 4.0, 13)])
    slack = {"T2": np.inf, "T3a": np.inf, "T3b": np.inf, "T4a": np.inf, "T4b": np.inf}
    largest_T3a_ratio = 0.0
    for kappa in kaps:
        p3, m0, W0, _, _ = window_moments(kappa, 1.0, (0.0, 0.0))
        w3 = float(W0[0, 0])
        r_k = max(math.sqrt(2.0) * kappa - 0.5, 0.0)
        tau = (r_k ** 2 + 3.0) * math.exp(-r_k ** 2 / 2.0)
        e1 = min(max(1.0, 8.0 * kappa ** 2), math.exp(0.125) * tau / p3)
        eW = math.exp(0.125) * tau / p3
        bb3 = math.exp(0.125) * math.exp(-r_k ** 2 / 2.0) / p3
        cW = 1.0 + 8.0 * kappa ** 2 + 23.0 * kappa ** 3
        for s in (1.0, -1.0):
            for rad in (0.02, 0.1, 0.25, 0.5):
                for _ in range(4):
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    sh = rad * np.array([math.cos(ang), math.sin(ang)])
                    g, m, W, _, _ = window_moments(kappa, s, sh)
                    slack["T2"] = min(slack["T2"], rad * e1 - float(np.linalg.norm(m)))
                    dev = float(np.linalg.norm(W - w3 * np.eye(2), 2))
                    slack["T3a"] = min(slack["T3a"], rad * cW - dev)
                    largest_T3a_ratio = max(largest_T3a_ratio, dev / rad)
                    slack["T3b"] = min(slack["T3b"], eW - float(np.linalg.norm(W, 2)))
                    slack["T4a"] = min(slack["T4a"], g - math.exp(-rad ** 2 / 2.0) * p3)
                    slack["T4b"] = min(slack["T4b"], bb3 - (1.0 / g - 1.0))
    t1 = np.inf
    t6 = np.inf
    for kappa in (0.1, 0.2, 0.5, 1.0, 2.0):
        for _ in range(6):
            s = 1.0 if rng.uniform() < 0.5 else -1.0
            rad = 0.25 if kappa <= 0.25 else 0.5
            a1, a2 = rng.uniform(0.0, 2.0 * math.pi, size=2)
            sh1 = rad * rng.uniform() * np.array([math.cos(a1), math.sin(a1)])
            sh2 = rad * rng.uniform() * np.array([math.cos(a2), math.sin(a2)])
            Kraw = rng.standard_normal((2, 2))
            K = Kraw / np.linalg.norm(Kraw) * rng.choice([0.05, 0.15, 0.3])
            g1, m1, W1, P, D1 = window_moments(kappa, s, sh1, nodes=28)
            g2, m2_, W2, Pp, D2 = window_moments(kappa, s, sh2, nodes=28)
            S = np.block([[np.eye(2), K], [K.T, np.eye(2)]])
            Si = np.linalg.inv(S) - np.eye(4)
            Z = np.concatenate([np.repeat(P, len(Pp), axis=0), np.tile(Pp, (len(P), 1))], axis=1)
            quad = np.einsum("ni,ij,nj->n", Z, Si, Z)
            lr = np.exp(-0.5 * quad) / math.sqrt(np.linalg.det(S))
            p2 = float(np.sum(np.repeat(D1, len(Pp)) * np.tile(D2, len(P)) * lr))
            lhs = math.log(p2 / (g1 * g2))
            sv = np.linalg.svd(K, compute_uv=False)
            KF = float(np.linalg.norm(K))
            rhs1 = math.log1p(abs(float(m1 @ K @ m2_)) + 0.5 * np.linalg.norm(W1, 2) * np.linalg.norm(W2, 2) * KF ** 2
                              + sv[0] ** 3 * math.sqrt((1 / g1 - 1) * (1 / g2 - 1)))
            t1 = min(t1, rhs1 - lhs)
            if kappa <= 0.25:
                rhs6 = 3.0 * KF ** 2 + (4.0 / 3.0) * KF * np.linalg.norm(m1) * np.linalg.norm(m2_)
                t6 = min(t6, rhs6 - lhs)
    slack["T1"] = t1
    slack["T6"] = t6
    tol = 1e-8
    ok = all(v >= -tol for v in slack.values())
    return {"what": "Lemma WT: triangle s T(kappa) - sh by collapsed Gauss-Legendre rules (40 x 40 nodes), kappa in "
                    "[0.02, 4] (26 values), s = +-1, |sh| in {0.02, 0.1, 0.25, 0.5}, 4 random directions each; (T1) "
                    "and (T6) at 30 random points with p_2 by a product rule (28 x 28 nodes per triangle)",
            "smallest slack": slack, "largest ||W(A) - w_3 I||/|sh|": largest_T3a_ratio, "tolerance": tol,
            "pass": bool(ok)}


def c7():
    rng = np.random.default_rng([SEED, 7])
    a = c7_overlap(rng)
    b = c7_triangles(rng)
    arith = {"c_T": C_T, "x_three upper end": X3_HI, "c_T x_three": C_T * X3_HI,
             "Lemma TO(b) constant": "e^0.02 ((21/20)/3 + 42e-4 e^0.08) = %.6f <= 0.362; 3 x 0.362 = 1.086 <= 1.1"
             % (math.exp(0.02) * (1.05 / 3 + 42e-4 * math.exp(0.08)))}
    ok_arith = C_T * X3_HI < 1.0 and math.exp(0.02) * (1.05 / 3 + 42e-4 * math.exp(0.08)) <= 0.362
    return {"seed": [SEED, 7], "TO": a, "WT": b, "arithmetic": arith,
            "pass": bool(a["pass"] and b["pass"] and ok_arith)}


def main():
    t0 = time.time()
    res = {"script": "paper1a/code/checks/types_sharp_checks.py", "master_seed": SEED,
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "mpmath": mp.__version__}}
    for name, fun in (("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4), ("C5", c5), ("C6", c6), ("C7", c7)):
        t = time.time()
        res[name] = fun()
        res[name]["seconds"] = round(time.time() - t, 1)
        print(f"{name}: pass = {res[name]['pass']}  ({res[name]['seconds']} s)", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("written", OUT, "in", res["seconds"], "s")
    return 0 if all(res[k]["pass"] for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7")) else 1


if __name__ == "__main__":
    sys.exit(main())
