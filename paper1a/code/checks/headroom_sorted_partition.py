r"""headroom_sorted_partition.py: numerical checks of the lower bound of order theta^(-1/2) on the headroom H^- of the
pivotal-room decomposition, obtained from a partition of the disfavoured side into two blocks chosen from the
positions (the members with the largest scores against the rest), in the one-type Gaussian benchmark (positions
z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau), price gap one, no storage, T = theta n^(3/2) markets).
The favoured side is the fixed set A of the first k members and B is its complement.

Run from paper1a:   python code/checks/headroom_sorted_partition.py
Options: --workers N (processes for part P4, default 3; the results do not depend on N) and --quick (a smoke run of
under a minute that prints and writes nothing).
Reads nothing. Writes results/headroom-sorted-partition/checks.json. Master seed 20261207; every draw uses the
generator numpy.random.default_rng([20261207, part, ...]) with the part number and the integers written next to each
result in the record (cell index, replicate, block of markets). Takes about nine minutes with three processes.

The checks look for errors in the proofs; the proofs do not rest on them.
  P1  constants: the closed form of int_0^inf Phi(-a x) Phi(-b x) dx against quadrature; the integral of d^2 and the
      lower bound on E d(|u|)^2; the elementary bounds Phi(-y) <= exp(-y^2/2)/2 and Var (N - lam)^+ <= 1/2; the
      constants C_1, C_2 of the asymptotic bound C_1 y - C_2 y^2 and the function g(y).
  P2  the representation: eps' = e + m built from (a, eps) has independent N(0, tau) entries uncorrelated with u; the
      slack of N \ S at the market split equals (E_S - (1 - s/n)|u|)^+, computed from the definition of the market
      game.
  P3  the conditional law given the aggregate positions and the scores: the simulated conditional mean of the gain
      of the sorted partition against the exact Gaussian formula and against the first-order-minus-second-order lower
      bound; the conditional variance and the coupling error against their bounds. The mean after the first 200
      resamples is recorded next to the mean after all of them.
  P4  simulated games: the gain of the sorted partition over Pi, times sqrt(theta sqrt(tau)), for n from 100 to 1600,
      against a partition fixed in advance and against C_1 - C_2 y; how often the gain is at least the bound of the
      finite-n statement with r = 3 and at least the conditional lower bound.
  P5  small games: the exact largest gain over all partitions of B (dynamic programme over subsets) against the sorted
      partition, for n from 8 to 28.
  P6  the explicit finite-n bound and its probability at chosen n, theta (computed thresholds).
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

SEED = 20261207
VERSION = "1.0"
OUT = Path(__file__).resolve().parents[2] / "results" / "headroom-sorted-partition" / "checks.json"
SQ2PI = math.sqrt(2 * math.pi)


def psi(y):
    """Normal loss function E (N - y)^+."""
    return norm.pdf(y) - y * ndtr(-y)


def w_of(n, s, tau):
    """w_S = sigma_S / c_S = sqrt(tau n s / (n - s)); the activity probability of N \\ S is Phi(-x / w_S)."""
    return math.sqrt(tau * n * s / (n - s))


def sig_of(n, s, tau):
    return math.sqrt(tau * s * (1 - s / n))


def int_d2(wq, wqp):
    """Closed form of int_0^inf (Phi(-x/wqp) - Phi(-x/wq))^2 dx."""
    return (math.hypot(wq, wqp) - (wq + wqp) / math.sqrt(2)) / SQ2PI


def delta2_lo(n, q, qp, tau):
    """Lower bound on E d(|u|)^2, u ~ N(0, n (n + tau))."""
    su = math.sqrt(n * (n + tau))
    wq, wqp = w_of(n, q, tau), w_of(n, qp, tau)
    return 2 / (su * SQ2PI) * (int_d2(wq, wqp) - math.sqrt(math.pi) * wqp ** 3 / (32 * su ** 2))


def asymptotic_constants(rho, pi):
    """C_1 and C_2 of the bound C_1 y - C_2 y^2 on the gain over c_0 T, y = (theta sqrt(tau))^(-1/2)."""
    lam = norm.ppf(1 - pi)
    pt, ptp = pi * (1 - rho), (1 - pi) * (1 - rho)
    a, ap = pt / (1 - pt), ptp / (1 - ptp)
    omega = math.sqrt(a + ap) - (math.sqrt(a) + math.sqrt(ap)) / math.sqrt(2)
    c1 = 2 * math.sqrt(2) * (1 - rho) * norm.pdf(lam) * math.sqrt(omega)
    c2 = (1 - rho) ** 2 * norm.pdf(lam) ** 2 * (1 / math.sqrt(pt * (1 - pt)) + 1 / math.sqrt(ptp * (1 - ptp)))
    return dict(rho=rho, pi=pi, lam=lam, omega=omega, C1=c1, C2=c2, y_star=c1 / (2 * c2), g_max=c1 ** 2 / (4 * c2),
                theta_sqrt_tau_positive=(c2 / c1) ** 2)


def finite_bound(n, k, theta, tau, b1, q1, q0, lam, r):
    """The explicit lower bound L_S of the finite-n statement, and its pieces. Returns None for g_lo when a
    hypothesis fails."""
    T = int(round(theta * n ** 1.5))
    b = n - k
    q = q1 + q0
    qp = b - q
    c0 = tau / (2 * SQ2PI)
    p = float(ndtr(-lam))
    n_up = b1 * p + r * math.sqrt(b1 * p * (1 - p))
    hyp = (b1 * p - q1 >= r * math.sqrt(b1 * p * (1 - p))) and lam >= 0 and q < qp
    zlo = max(b1 * float(psi(lam)) - r * math.sqrt(b1 / 2), 0.0)
    g_lo = q1 * lam + q1 / n_up * zlo - r * math.sqrt(q0)
    g_up = q1 * lam + b1 * float(psi(lam)) + r * math.sqrt(b1 / 2) + r * math.sqrt(q0)
    ghat = g_up + r * math.sqrt(b)
    d2 = delta2_lo(n, q, qp, tau)
    rootD = max(math.sqrt(max(T * d2, 0.0)) - r / 2, 0.0)
    main = math.sqrt(tau) * g_lo * rootD
    second = tau * ghat ** 2 * (1 / sig_of(n, q, tau) + 1 / sig_of(n, qp, tau)) / (2 * SQ2PI)
    mean0 = c0 * T * tau * (1 - k / n) / (2 * k)
    v0 = 8 / (3 * math.pi) * tau ** 1.5 * n
    fluct = r * (math.sqrt(v0 * T) + 0.5 * math.sqrt(tau * b * T) + 1.5 * math.sqrt(tau * n * T)
                 + math.sqrt(1.25 * tau * n * T + 5 * tau * ghat ** 2))
    L = main - second - mean0 - fluct
    return dict(T=T, hypotheses=bool(hyp and g_lo >= 0), g_lo=g_lo, g_up=g_up, main=main, second=second,
                mean0=mean0, fluct=fluct, L=L, L_over_c0T=L / (c0 * T), c0T=c0 * T)


def part1():
    out = {}
    worst = 0.0
    rows = []
    for a, b in [(1.0, 1.0), (0.3, 2.0), (1.7, 0.2), (5.0, 5.5), (0.05, 0.9), (2.0, 3.0)]:
        closed = (a + b - math.hypot(a, b)) / (2 * SQ2PI * a * b)
        num = quad(lambda x: ndtr(-a * x) * ndtr(-b * x), 0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
        rows.append(dict(a=a, b=b, closed=closed, quadrature=num))
        worst = max(worst, abs(closed - num) / closed)
    out["product_integral"] = dict(rows=rows, largest_relative_difference=worst)
    rows = []
    for n, k, q, tau in [(40, 20, 4, 1.0), (400, 200, 40, 1.0), (400, 100, 90, 0.25), (10000, 5000, 1000, 1.0),
                         (1000, 700, 30, 4.0)]:
        b = n - k
        qp = b - q
        wq, wqp = w_of(n, q, tau), w_of(n, qp, tau)
        su = math.sqrt(n * (n + tau))
        d = lambda x: ndtr(-x / wqp) - ndtr(-x / wq)
        num = quad(lambda x: d(x) ** 2, 0, 60 * wqp, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
        x2 = quad(lambda x: x * x * d(x) ** 2, 0, 60 * wqp, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
        exact_d2 = quad(lambda x: d(x) ** 2 * 2 / su * norm.pdf(x / su), 0, 60 * wqp, epsabs=1e-15, epsrel=1e-12,
                        limit=400)[0]
        rows.append(dict(n=n, k=k, q=q, tau=tau, int_d2_closed=int_d2(wq, wqp), int_d2_quadrature=num,
                         int_x2_d2=x2, int_x2_d2_bound=math.sqrt(math.pi) * wqp ** 3 / 16,
                         E_d2_quadrature=exact_d2, E_d2_lower_bound=delta2_lo(n, q, qp, tau),
                         d_nonnegative=bool(all(d(x) >= 0 for x in np.linspace(0, 20 * wqp, 2001)))))
    out["d_squared"] = rows
    y = np.linspace(0, 12, 4801)
    out["tail_bound_margin_min"] = float(np.min(np.exp(-y * y / 2) / 2 - ndtr(-y)))
    lam = np.linspace(0, 6, 601)
    var = (1 + lam ** 2) * ndtr(-lam) - lam * norm.pdf(lam) - psi(lam) ** 2
    out["variance_positive_part_max"] = float(var.max())
    out["constants"] = [asymptotic_constants(rho, pi) for rho in (0.25, 0.5, 0.75)
                        for pi in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)]
    grid = np.linspace(0.01, 0.49, 481)
    best = max((asymptotic_constants(0.5, float(p)) for p in grid), key=lambda c: c["g_max"])
    out["best_pi_for_g_max_rho_half"] = best
    best1 = max((asymptotic_constants(0.5, float(p)) for p in grid), key=lambda c: c["C1"])
    out["best_pi_for_C1_rho_half"] = best1
    return out


def part2(markets):
    n, tau = 6, 0.7
    rng = np.random.default_rng([SEED, 2])
    a = rng.normal(size=markets)
    eps = rng.normal(0, math.sqrt(tau), (markets, n))
    z = a[:, None] + eps
    u = z.sum(1)
    ebar = eps.mean(1)
    e = eps - ebar[:, None]
    m = (tau / n * a - ebar) / math.sqrt(1 + tau / n)
    epsp = e + m[:, None]
    cov = np.cov(np.column_stack([epsp, u / n]).T)
    target = np.diag([tau] * n + [1 + tau / n])
    s = np.sign(u)
    x = np.abs(u)
    worst = 0.0
    for mask in [1, 5, 22, 31, 62, 63 - 8]:
        S = [i for i in range(n) if mask >> i & 1]
        Q = [i for i in range(n) if not mask >> i & 1]
        zs = z[:, S]
        supply, demand = np.maximum(zs, 0).sum(1), np.maximum(-zs, 0).sum(1)
        value = np.minimum(supply, demand)
        split = np.where(u < 0, supply, demand)
        slack = split - value
        EQ = (e[:, Q].sum(1)) * s
        formula = np.maximum(EQ - (1 - len(Q) / n) * x, 0)
        worst = max(worst, float(np.max(np.abs(slack - formula))))
    return dict(n=n, tau=tau, markets=markets, seed=[SEED, 2],
                covariance_largest_deviation=float(np.max(np.abs(cov - target))),
                covariance_standard_error_scale=float(tau * math.sqrt(2 / markets)),
                mean_identity_largest_error=float(np.max(np.abs(epsp - epsp.mean(1, keepdims=True) - e))),
                slack_formula_largest_error=worst)


def draw_block(rng, m, n, tau):
    """One block of m markets from the primitives (a, eps): |u|, sign u, and eps' = e + m_t (independent N(0, tau),
    independent of u), with e = eps' minus its mean over the members."""
    a = rng.normal(size=m)
    eps = rng.normal(0, math.sqrt(tau), (m, n))
    ssum = eps.sum(1)
    u = n * a + ssum
    ebar = ssum / n
    mt = (tau / n * a - ebar) / math.sqrt(1 + tau / n)
    eps += (mt - ebar)[:, None]
    return np.abs(u), np.sign(u), eps


def game(n, k, theta, tau, b1, q1, q0, seed, chunk=None):
    """One game. Returns the gain of the sorted partition, of a partition fixed in advance, Pi, and the pieces of the
    conditional lower bound. B1 = the first b1 members of B, Q0 = the last q0 members of B."""
    T = int(round(theta * n ** 1.5))
    b = n - k
    q = q1 + q0
    qp = b - q
    wq, wqp, wb = w_of(n, q, tau), w_of(n, qp, tau), w_of(n, b, tau)
    cB, cQ, cQp = k / n, 1 - q / n, 1 - qp / n
    sB, sQ, sQp = sig_of(n, b, tau), sig_of(n, q, tau), sig_of(n, qp, tau)
    chunk = chunk or max(1, min(T, 4_000_000 // n))
    nchunks = (T + chunk - 1) // chunk
    score = np.zeros(b)
    D = 0.0
    for j in range(nchunks):
        m = min(chunk, T - j * chunk)
        x, s, epsp = draw_block(np.random.default_rng(seed + [j]), m, n, tau)
        d = ndtr(-x / wqp) - ndtr(-x / wq)
        score += (d * s) @ epsp[:, k:]
        D += float((d * d).sum())
    gam = score / math.sqrt(tau * D)
    order = np.argsort(-gam[:b1], kind="stable")
    Qidx = np.concatenate([k + order[:q1], np.arange(n - q0, n)]).astype(int)
    GQ = float(gam[Qidx - k].sum())
    GB = float(gam.sum())
    fixed = np.arange(k, k + q)
    G = G_fixed = Pi = iotaA = G0 = first_R = 0.0
    for j in range(nchunks):
        m = min(chunk, T - j * chunk)
        x, s, epsp = draw_block(np.random.default_rng(seed + [j]), m, n, tau)
        e = (epsp - epsp.mean(1, keepdims=True)) * s[:, None]
        EB = e[:, k:].sum(1)
        EQ = e[:, Qidx].sum(1)
        top = np.maximum(EB - cB * x, 0)
        G += float((top - np.maximum(EQ - cQ * x, 0) - np.maximum(EB - EQ - cQp * x, 0)).sum())
        EF = e[:, fixed].sum(1)
        G_fixed += float((top - np.maximum(EF - cQ * x, 0) - np.maximum(EB - EF - cQp * x, 0)).sum())
        iotaA += float(top.sum())
        Pi += float(np.maximum(e - (1 - 1 / n) * x[:, None], 0).sum())
        PB, PQ, PQp = ndtr(-x / wb), ndtr(-x / wq), ndtr(-x / wqp)
        G0 += float((sB * psi(cB * x / sB) - sQ * psi(cQ * x / sQ) - sQp * psi(cQp * x / sQp)).sum())
        first_R += float(((PQp - PQ) * (cB * PB + q / n * PQ - cQp * PQp)).sum())
    first = math.sqrt(tau) * (GQ * math.sqrt(D) + GB * first_R / math.sqrt(D))
    second = tau * ((GQ - q / n * GB) ** 2 / sQ + (cQp * GB - GQ) ** 2 / sQp) / (2 * SQ2PI)
    c0 = tau / (2 * SQ2PI)
    return dict(T=T, gain=G, gain_fixed=G_fixed, Pi=Pi, iota_A=iotaA, Gamma_Q=GQ, Gamma_B=GB, D=D,
                D_expected_lower=T * delta2_lo(n, q, qp, tau), sum_G0=G0, first=first, second=second,
                cond_lower=G0 + first - second, c0T=c0 * T)


def part3(cells):
    rows = []
    for ci, (n, theta, tau, pi, resamples) in enumerate(cells):
        k = n // 2
        b = n - k
        q = int(round(pi * b))
        qp = b - q
        T = int(round(theta * n ** 1.5))
        wq, wqp, wb = w_of(n, q, tau), w_of(n, qp, tau), w_of(n, b, tau)
        cB, cQ, cQp = k / n, 1 - q / n, 1 - qp / n
        sB, sQ, sQp = sig_of(n, b, tau), sig_of(n, q, tau), sig_of(n, qp, tau)
        rng = np.random.default_rng([SEED, 3, ci])
        x, s, epsp = draw_block(rng, T, n, tau)
        d = ndtr(-x / wqp) - ndtr(-x / wq)
        D = float((d * d).sum())
        hh = d / math.sqrt(D)
        gam = (hh * s) @ epsp[:, k:] / math.sqrt(tau)
        order = np.argsort(-gam, kind="stable")
        inQ = np.zeros(b, bool)
        inQ[order[:q]] = True
        GQ, GB = float(gam[inQ].sum()), float(gam.sum())
        muB = math.sqrt(tau) * hh * cB * GB
        muQ = math.sqrt(tau) * hh * (GQ - q / n * GB)
        muQp = math.sqrt(tau) * hh * (cQp * GB - GQ)
        exact = float((sB * psi((cB * x - muB) / sB) - sQ * psi((cQ * x - muQ) / sQ)
                       - sQp * psi((cQp * x - muQp) / sQp)).sum())
        PB, PQ, PQp = ndtr(-x / wb), ndtr(-x / wq), ndtr(-x / wqp)
        G0 = float((sB * psi(cB * x / sB) - sQ * psi(cQ * x / sQ) - sQp * psi(cQp * x / sQp)).sum())
        first = float((muB * PB - muQ * PQ - muQp * PQp).sum())
        second = float(((muQ ** 2).sum() / sQ + (muQp ** 2).sum() / sQp) / (2 * SQ2PI))
        g_true, g_coup = [], []
        for rep in range(resamples):
            r2 = np.random.default_rng([SEED, 3, ci, 1 + rep])
            eta = r2.normal(0, math.sqrt(tau), (T, n))
            zeta = eta[:, k:] - np.outer(hh, hh @ eta[:, k:])
            chi = r2.normal(0, math.sqrt(tau), b)
            for coupled, store in ((False, g_true), (True, g_coup)):
                etaB = math.sqrt(tau) * np.outer(hh, gam) + zeta + (np.outer(hh, chi) if coupled else 0.0)
                mean_all = (etaB.sum(1) + eta[:, :k].sum(1)) / n
                EB = etaB.sum(1) - b * mean_all
                EQ = etaB[:, inQ].sum(1) - q * mean_all
                store.append(float((np.maximum(EB - cB * x, 0) - np.maximum(EQ - cQ * x, 0)
                                    - np.maximum(EB - EQ - cQp * x, 0)).sum()))
        g_true, g_coup = np.array(g_true), np.array(g_coup)
        rows.append(dict(n=n, theta=theta, tau=tau, q=q, T=T, seed=[SEED, 3, ci], resamples=resamples,
                         exact_conditional_mean_coupled=exact,
                         simulated_mean_coupled=float(g_coup.mean()),
                         simulated_mean_coupled_se=float(g_coup.std(ddof=1) / math.sqrt(resamples)),
                         simulated_mean_coupled_first_200=float(g_coup[:200].mean()),
                         simulated_mean_coupled_first_200_se=float(g_coup[:200].std(ddof=1) / math.sqrt(
                             min(200, resamples))),
                         simulated_mean_true=float(g_true.mean()),
                         simulated_mean_true_se=float(g_true.std(ddof=1) / math.sqrt(resamples)),
                         lower_bound_first_minus_second=G0 + first - second, sum_G0=G0, first=first, second=second,
                         simulated_variance_coupled=float(g_coup.var(ddof=1)),
                         variance_bound=1.25 * tau * n * T + tau * ((cB * GB) ** 2 + 2 * (GQ - q / n * GB) ** 2
                                                                     + 2 * (cQp * GB - GQ) ** 2),
                         coupling_error_root_mean_square=float(np.sqrt(np.mean((g_true - g_coup) ** 2))),
                         coupling_error_bound_scale=1.5 * math.sqrt(tau * n * T),
                         Gamma_Q=GQ, Gamma_B=GB, D=D))
    return rows


def sizes(n, pi, beta):
    k = n // 2
    b = n - k
    b1 = int(round(beta * b))
    return k, b, b1, int(round(pi * b1)), int(round(pi * (b - b1)))


def _one_game(task):
    ci, rep, n, theta, tau, pi, beta = task
    k, b, b1, q1, q0 = sizes(n, pi, beta)
    seed = [SEED, 4, ci, rep]
    g = game(n, k, theta, tau, b1, q1, q0, seed)
    g["seed"] = seed
    return (ci, rep), g


def part4(cells, workers, r=3.0):
    tasks = [(ci, rep, n, theta, tau, pi, beta) for ci, (n, theta, tau, pi, beta, reps) in enumerate(cells)
             for rep in range(reps)]
    tasks.sort(key=lambda t: -t[3] * t[2] ** 2.5)
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            results = dict(pool.imap_unordered(_one_game, tasks))
    else:
        results = dict(map(_one_game, tasks))
    rows = []
    for ci, (n, theta, tau, pi, beta, reps) in enumerate(cells):
        k, b, b1, q1, q0 = sizes(n, pi, beta)
        q = q1 + q0
        lam_r = None
        p = q1 / b1 + 2 * r / math.sqrt(b1)
        fb = None
        if p < 0.5:
            lam_r = float(norm.ppf(1 - p))
            fb = finite_bound(n, k, theta, tau, b1, q1, q0, lam_r, r)
        games = [results[(ci, rep)] for rep in range(reps)]
        scale = math.sqrt(theta * math.sqrt(tau))
        ratio = np.array([g["gain"] / g["Pi"] for g in games]) * scale
        ratio_fixed = np.array([g["gain_fixed"] / g["Pi"] for g in games]) * scale
        cond = np.array([g["cond_lower"] / g["c0T"] for g in games]) * scale
        cst = asymptotic_constants(k / n, pi)
        y = 1 / scale
        dev = 1.5 * math.sqrt(tau * n * games[0]["T"]) + math.sqrt(1.25 * tau * n * games[0]["T"])
        rows.append(dict(n=n, k=k, theta=theta, tau=tau, pi=pi, beta=beta, b1=b1, q1=q1, q0=q0, T=games[0]["T"],
                         replicates=reps,
                         scaled_gain_mean=float(ratio.mean()), scaled_gain_se=float(ratio.std(ddof=1) / math.sqrt(reps)),
                         scaled_gain_min=float(ratio.min()),
                         scaled_fixed_mean=float(ratio_fixed.mean()),
                         scaled_fixed_se=float(ratio_fixed.std(ddof=1) / math.sqrt(reps)),
                         scaled_conditional_lower_mean=float(cond.mean()),
                         asymptotic_scaled_bound=beta * cst["C1"] - beta ** 2 * cst["C2"] * y,
                         Pi_over_c0T_mean=float(np.mean([g["Pi"] / g["c0T"] for g in games])),
                         share_gain_positive=float(np.mean(ratio > 0)),
                         share_gain_above_conditional_lower_minus_r_dev=float(np.mean(
                             [g["gain"] >= g["cond_lower"] - r * dev for g in games])),
                         finite_bound_index=fb,
                         share_gain_above_finite_bound=(None if fb is None or not fb["hypotheses"] else float(
                             np.mean([g["gain"] >= fb["L"] for g in games]))),
                         games=games))
    return rows


def best_partition_gain(E, x, n, k):
    """Exact max over the partitions P of B of iota(A) - sum_{Q in P} iota(N \\ Q), from the sign-aligned centred
    positions E (markets by members of B) and x = |u|. Dynamic programme over the subsets of B."""
    b = E.shape[1]
    size = 1 << b
    sums = np.zeros((E.shape[0], size))
    for i in range(b):
        sums[:, 1 << i:1 << (i + 1)] = sums[:, :1 << i] + E[:, i:i + 1]
    pop = np.array([bin(m).count("1") for m in range(size)])
    cost = np.maximum(sums - (1 - pop / n)[None, :] * x[:, None], 0).sum(0)
    iotaA = cost[size - 1]
    cost = cost.tolist()
    best = [0.0] * size
    for mask in range(1, size):
        low = mask & -mask
        rest = mask ^ low
        sub = rest
        val = cost[mask]
        while sub:
            other = rest ^ sub
            v = cost[low | other] + best[sub]
            if v < val:
                val = v
            sub = (sub - 1) & rest
        best[mask] = val
    return iotaA - best[size - 1], iotaA


def part5(cells):
    rows = []
    for ci, (n, theta, tau, reps) in enumerate(cells):
        k = n // 2
        b = n - k
        q = max(1, int(round(0.2 * b)))
        T = int(round(theta * n ** 1.5))
        wq, wqp = w_of(n, q, tau), w_of(n, b - q, tau)
        res = []
        for rep in range(reps):
            seed = [SEED, 5, ci, rep]
            x, s, epsp = draw_block(np.random.default_rng(seed), T, n, tau)
            e = (epsp - epsp.mean(1, keepdims=True)) * s[:, None]
            Pi = float(np.maximum(e - (1 - 1 / n) * x[:, None], 0).sum())
            exact, iotaA = best_partition_gain(e[:, k:], x, n, k)
            d = ndtr(-x / wqp) - ndtr(-x / wq)
            gam = (d * s) @ epsp[:, k:]
            Qi = k + np.argsort(-gam, kind="stable")[:q]
            EB, EQ = e[:, k:].sum(1), e[:, Qi].sum(1)
            sorted_gain = float((np.maximum(EB - k / n * x, 0) - np.maximum(EQ - (1 - q / n) * x, 0)
                                 - np.maximum(EB - EQ - (1 - (b - q) / n) * x, 0)).sum())
            res.append(dict(seed=seed, exact=exact, sorted=sorted_gain, Pi=Pi))
        sc = math.sqrt(theta * math.sqrt(tau))
        ex = np.array([g["exact"] / g["Pi"] for g in res]) * sc
        so = np.array([g["sorted"] / g["Pi"] for g in res]) * sc
        rows.append(dict(n=n, theta=theta, tau=tau, q=q, T=T, replicates=reps,
                         scaled_exact_mean=float(ex.mean()), scaled_exact_se=float(ex.std(ddof=1) / math.sqrt(reps)),
                         scaled_sorted_mean=float(so.mean()), scaled_sorted_se=float(so.std(ddof=1) / math.sqrt(reps)),
                         sorted_never_above_exact=bool(all(g["sorted"] <= g["exact"] + 1e-9 * g["Pi"] for g in res)),
                         games=res))
    return rows


def part6():
    rows = []
    tau, rho, pi = 1.0, 0.5, 0.2
    for r in (3.0, 6.0, 10.0):
        for n in (10 ** 4, 10 ** 6, 10 ** 8, 10 ** 10, 10 ** 12, 10 ** 14, 10 ** 16):
            for theta in (4.0, 16.0, 64.0, 1000.0):
                k = n // 2
                b = n - k
                b1, q1, q0 = b, int(round(pi * b)), 0
                p = q1 / b1 + 2 * r / math.sqrt(b1)
                if p >= 0.5:
                    rows.append(dict(n=n, theta=theta, r=r, hypotheses=False))
                    continue
                fb = finite_bound(n, k, theta, tau, b1, q1, q0, float(norm.ppf(1 - p)), r)
                rows.append(dict(n=n, theta=theta, r=r, hypotheses=fb["hypotheses"], L_over_c0T=fb["L_over_c0T"],
                                 scaled=fb["L_over_c0T"] * math.sqrt(theta * math.sqrt(tau)),
                                 probability_of_partition_event=1 - 8 / r ** 2))
    return dict(tau=tau, rho=rho, pi=pi, rows=rows)


def main():
    quick = "--quick" in sys.argv
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    t0 = time.time()
    out = dict(script="headroom_sorted_partition.py", version=VERSION, master_seed=SEED,
               seed_rule="numpy.random.default_rng([20261207, part, cell, replicate, block of markets])",
               quick=quick, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    out["P1"] = part1()
    print("P1 done", round(time.time() - t0, 1), flush=True)
    out["P2"] = part2(20_000 if quick else 400_000)
    print("P2 done", round(time.time() - t0, 1), flush=True)
    out["P3"] = part3([(100, 4.0, 1.0, 0.2, 40)] if quick else
                      [(100, 4.0, 1.0, 0.2, 4000), (200, 4.0, 1.0, 0.2, 1200), (100, 16.0, 0.25, 0.3, 1000)])
    print("P3 done", round(time.time() - t0, 1), flush=True)
    if quick:
        cells4 = [(100, 4.0, 1.0, 0.2, 1.0, 4), (200, 4.0, 1.0, 0.2, 1.0, 4), (200, 0.25, 1.0, 0.2, 0.5, 4)]
    else:
        cells4 = ([(n, th, 1.0, 0.2, 1.0, 16) for n in (100, 200) for th in (1.0, 4.0, 16.0, 64.0)]
                  + [(400, th, 1.0, 0.2, 1.0, 12) for th in (1.0, 4.0, 16.0)] + [(400, 64.0, 1.0, 0.2, 1.0, 4)]
                  + [(800, 1.0, 1.0, 0.2, 1.0, 8), (800, 4.0, 1.0, 0.2, 1.0, 8), (800, 16.0, 1.0, 0.2, 1.0, 4)]
                  + [(1600, 1.0, 1.0, 0.2, 1.0, 4), (1600, 4.0, 1.0, 0.2, 1.0, 3)]
                  + [(400, 4.0, 0.25, 0.2, 1.0, 12), (400, 4.0, 4.0, 0.2, 1.0, 12)]
                  + [(n, 0.25, 1.0, 0.2, 0.25, 16) for n in (200, 400, 800)]
                  + [(n, 0.25, 1.0, 0.2, 1.0, 16) for n in (200, 400, 800)])
    out["P4"] = part4(cells4, workers)
    print("P4 done", round(time.time() - t0, 1), flush=True)
    if quick:
        cells5 = [(8, 4.0, 1.0, 6), (12, 4.0, 1.0, 6)]
    else:
        cells5 = ([(n, th, 1.0, 40) for n in (8, 12, 16, 20) for th in (4.0, 16.0, 64.0)]
                  + [(24, th, 1.0, 24) for th in (4.0, 16.0, 64.0)] + [(28, th, 1.0, 10) for th in (4.0, 16.0)])
    out["P5"] = part5(cells5)
    print("P5 done", round(time.time() - t0, 1), flush=True)
    out["P6"] = part6()
    out["seconds"] = round(time.time() - t0, 1)
    if quick:
        for row in out["P3"]:
            print({key: row[key] for key in row if key not in ("seed",)})
        for row in out["P4"] + out["P5"]:
            print({key: row[key] for key in row if key not in ("games", "finite_bound_index")})
        print(out["seconds"], "s")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote", OUT.name, out["seconds"], "s")


if __name__ == "__main__":
    main()
