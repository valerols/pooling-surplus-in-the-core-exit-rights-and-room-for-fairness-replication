"""mirror_odd_variances_checks.py: numerical checks of the claims on mirroring cuts with an odd number of members when
the noise variances differ (Proposition 31 (prop:mirrorhet)) or the noise is not normal (Proposition 32 (prop:mirrorgen)).
, Claims H1 to H8 and G1 to G7.

Run from paper1a:   python code/checks/mirror_odd_variances_checks.py
Reads nothing. Writes results/mirror-odd-variances/checks.json. Master seed 20261202; check k uses the generator
numpy.random.default_rng([20261202, k]) with its own integer k (and, inside a check, [20261202, k, j] for its j-th
cell). Takes about 15 seconds (13.1 s in the recorded run).

The checks look for errors in the proofs; the proofs do not rest on them.
  K1  Claim H1: the decomposition Y = R/n + D_u + (pi - 1/n) R'' + W and the sufficient window (simulated games).
  K2  Claims H1, H2: Var W = S(1 - pi^2), Cov(W, R'') = 0, Cov(W_u, W_u') = S(rho - pi pi') (sample moments, z-scores).
  K3  Claim H3: |U'| >= |U|/2 under the conditions (star'), and |pi| <= 1/2 on U'.
  K4  Claims H4, H5: the bounds on d^2, r^2 and lambda, and the one-market inequalities, with exact normal and
      bivariate normal probabilities (Gauss-Legendre quadrature, cross-checked against adaptive quadrature).
  K5  Claim H6/H7: exact enumeration over U x U of E exp(Q') against exp(B_c + 16 A_1 + 4 A_2); E_u eta^2 = D_t and
      E_u eta^4 <= 3 D_t^2.
  K6  Claim H8: the bounds on the means of A_1, A_2, A'_3, A'_4 and B_c, cases (i) and (ii) (estimated).
  K7  Claims G1, G2: the decomposition Y = R/n + e_t + delta_u + sum_k v_k D_k; the conditional symmetry of D given
      (M, eps_n) for skewed noise (sample moments); E e_t^2 = (b_n - bbar)^2 + 1 - 1/n; E|e_t|^5 bounded in n.
  K8  Claim G7: the expected number of markets near balance that fail (G4) only, tau sqrt(n) 2 sqrt(m) Pr(|e| > m^0.3),
      falls with n (estimated).
  K9  The event: share of simulated games with a mirroring cut of the family, odd n against n + 1, for uneven
      variances, Laplace noise, uniform noise and centred exponential noise (estimated, Wilson intervals).
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, special

SEED = 20261202
OUT = Path(__file__).resolve().parents[2] / "results" / "mirror-odd-variances" / "checks.json"

phi = lambda x: np.exp(-np.asarray(x, dtype=float) ** 2 / 2) / math.sqrt(2 * math.pi)
Pabs = lambda k: special.erf(np.asarray(k, dtype=float) / math.sqrt(2))
P1 = float(Pabs(1.0))
D0SQ = P1 / 1.8
XG, WG = np.polynomial.legendre.leggauss(160)


def P_shift(k, d):
    """P(|X + d| <= k) for a standard normal X."""
    k, d = np.asarray(k, dtype=float), np.abs(np.asarray(d, dtype=float))
    return special.ndtr(k - d) - special.ndtr(-k - d)


def p2_gl(k1, k2, r, d1, d2):
    """P(|X1 + d1| <= k1, |X2 + d2| <= k2), standard normals with correlation r, |r| < 1 (Gauss-Legendre in x1)."""
    k1, k2, r, d1, d2 = np.broadcast_arrays(*map(lambda v: np.asarray(v, dtype=float), (k1, k2, r, d1, d2)))
    s = np.sqrt(1 - r * r)
    lo, hi = np.maximum(-k1 - d1, -14.0), np.minimum(k1 - d1, 14.0)
    hi = np.maximum(hi, lo)
    x = 0.5 * (hi - lo)[..., None] * (XG + 1) + lo[..., None]
    w = 0.5 * (hi - lo)[..., None] * WG
    inner = special.ndtr((k2[..., None] - d2[..., None] - r[..., None] * x) / s[..., None]) - \
        special.ndtr((-k2[..., None] - d2[..., None] - r[..., None] * x) / s[..., None])
    return np.sum(w * phi(x) * inner, axis=-1)


def p2_quad(k1, k2, r, d1, d2):
    s = math.sqrt(1 - r * r)
    f = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi) * (
        special.ndtr((k2 - d2 - r * x) / s) - special.ndtr((-k2 - d2 - r * x) / s))
    return integrate.quad(f, -k1 - d1, k1 - d1, epsabs=1e-15, epsrel=1e-12, limit=400)[0]


def a_fun(k):
    return 2 * k * k * phi(k) ** 2 / Pabs(k) ** 2


def b_fun(k):
    return special.erfc(np.asarray(k, dtype=float) / math.sqrt(2)) / Pabs(k)


def abar(k):
    return a_fun(k) + 0.81 * np.sqrt(b_fun(k))


def omega(k):
    k = np.asarray(k, dtype=float)
    return np.where(k < 1, 0.5, 2 * (k + 1) * phi(k - 1) / P1)


def w_fun(k):
    k = np.asarray(k, dtype=float)
    return np.minimum(1 / (2 * D0SQ), np.maximum(-np.log(Pabs(k / 2)) / D0SQ ** 2, 2 / np.maximum(k, 1e-300) ** 2))


def g_fun(k):
    k = np.asarray(k, dtype=float)
    return np.where(k < 1, 2.0, 4 * k * phi(k) / P1 ** 2)


def integral(f):
    pts = [0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1, 2, 4, 8, 16, 40]
    tot = sum(integrate.quad(lambda y: float(f(y)), a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
    return 2 * (tot + integrate.quad(lambda y: float(f(y)), 40, np.inf)[0])


def family_odd(n):
    """u in {-1,1}^n with u_n = 1 splitting the pairs (1,2), (3,4), ... (0-based: (0,1), (2,3), ...)."""
    m = (n - 1) // 2
    U = np.ones((2 ** m, n))
    for row, signs in enumerate(itertools.product((-1.0, 1.0), repeat=m)):
        for k, s in enumerate(signs):
            U[row, 2 * k] = -s
            U[row, 2 * k + 1] = s
    return U


def family_even(n):
    m = n // 2
    U = np.ones((2 ** m, n))
    for row, signs in enumerate(itertools.product((-1.0, 1.0), repeat=m)):
        for k, s in enumerate(signs):
            U[row, 2 * k] = -s
            U[row, 2 * k + 1] = s
    return U


def market_quantities(Vt, U):
    """For one market's variances Vt (length n, member n last) and the odd family U: S, pi_u, eta_u, c, rho, rho0."""
    S = Vt.sum()
    pi = U @ Vt / S
    c = Vt[-1] / S
    eta = pi - c
    rho = (U * Vt[None, :]) @ U.T / S
    rho0 = rho - c
    return S, pi, eta, c, rho, rho0


def k1():
    rng = np.random.default_rng([SEED, 1])
    worst_id, n_win, n_win_mirror, worst_W = 0.0, 0, 0, 0.0
    for n in (5, 7, 9, 11):
        U = family_odd(n)
        for _ in range(50):
            bmax = rng.uniform(0.1, 3.0)
            b = np.sort(rng.uniform(-bmax, bmax, n))
            T = 25
            s = np.exp(rng.normal(0, 0.5, T))
            V = rng.uniform(0.3, 3.0, (n, T)) * s[None, :] ** 2
            a = rng.normal(0, 1.5, T)
            eps = rng.normal(size=(n, T)) * np.sqrt(V)
            z = a[None, :] + b[:, None] + eps
            R, R2 = z.sum(0), eps.sum(0)
            Y = U @ z
            S = V.sum(0)
            pi = (U @ V) / S[None, :]
            W = U @ eps - pi * R2[None, :]
            Wd = np.stack([((U - pi[:, t][:, None]) @ eps[:, t]) for t in range(T)], axis=1)
            worst_W = max(worst_W, float(np.abs(W - Wd).max()))
            D = U @ b - b.mean()
            rhs = R[None, :] / n + D[:, None] + (pi - 1.0 / n) * R2[None, :] + W
            worst_id = max(worst_id, float(np.abs(Y - rhs).max() / (1 + np.abs(Y).max())))
            inside = np.abs(D[:, None] + (pi - 1.0 / n) * R2[None, :] + W) <= (1 - 1.0 / n) * np.abs(R)[None, :]
            n_win += int(inside.sum())
            n_win_mirror += int((inside & (np.abs(Y) <= np.abs(R)[None, :] * (1 + 1e-12))).sum())
    n = 9
    U = family_odd(n)
    S, pi, eta, c, rho, rho0 = market_quantities(np.full(n, 2.0), U)
    eq_err = max(float(np.abs(pi - 1.0 / n).max()), float(np.abs(eta).max()), abs(c - 1.0 / n))
    return {"identity_max_rel_err": worst_id, "W_two_formulas_max_diff": worst_W, "window_cases": n_win,
            "window_cases_that_mirror": n_win_mirror, "equal_variances_pi_minus_1_over_n": eq_err}


def k2():
    rng = np.random.default_rng([SEED, 2])
    n, reps = 7, 400000
    U = family_odd(n)
    Vt = rng.uniform(0.4, 2.5, n)
    S, pi, eta, c, rho, rho0 = market_quantities(Vt, U)
    eps = rng.normal(size=(reps, n)) * np.sqrt(Vt)[None, :]
    R2 = eps.sum(1)
    W = eps @ U.T - R2[:, None] * pi[None, :]
    zs = []
    var_hat = W.var(axis=0)
    var_th = S * (1 - pi ** 2)
    zs_var = (var_hat - var_th) / (var_th * math.sqrt(2.0 / reps))
    cov_R = (W * R2[:, None]).mean(0)
    zs_covR = cov_R / np.sqrt(var_th * S / reps)
    C_hat = W.T @ W / reps
    C_th = S * (rho - np.outer(pi, pi))
    se = np.sqrt((np.outer(var_th, var_th) + C_th ** 2) / reps)
    zs_cov = (C_hat - C_th) / se
    return {"n": n, "reps": reps, "max_abs_z_var": float(np.abs(zs_var).max()),
            "max_abs_z_cov_with_Rpp": float(np.abs(zs_covR).max()),
            "max_abs_z_cov_pairs": float(np.abs(zs_cov).max()), "number_of_z_scores": int(len(zs_var) + len(zs_covR)
                                                                                          + zs_cov.size)}


def k3():
    rng = np.random.default_rng([SEED, 3])
    worst_share, worst_pi, cases, cases_star = 1.0, 0.0, 0, 0
    for n in (9, 11, 13, 15, 17, 19):
        U = family_odd(n)
        for _ in range(300):
            T = int(rng.integers(1, 40))
            hi = rng.uniform(1.05, 6.0)
            V = rng.uniform(1.0, hi, (n, T))
            if rng.random() < 0.3:
                V = np.where(rng.random((n, T)) < 0.5, 1.0, hi)
            S = V.sum(0)
            D = np.array([np.sum((V[1:2 * ((n - 1) // 2):2, t] - V[0:2 * ((n - 1) // 2):2, t]) ** 2) / S[t] ** 2
                          for t in range(T)])
            c = V[-1] / S
            cases += 1
            if not (np.all(D <= 1 / (32 * math.log(4 * T))) and np.all(c <= 0.25)):
                continue
            cases_star += 1
            pi = (U @ V) / S[None, :]
            eta = pi - c[None, :]
            keep = np.all(np.abs(eta) <= 0.25, axis=1)
            worst_share = min(worst_share, float(keep.mean()))
            worst_pi = max(worst_pi, float(np.abs(pi[keep]).max()))
    return {"draws": cases, "draws_with_star": cases_star, "min_share_U_prime": worst_share,
            "max_abs_pi_on_U_prime": worst_pi}


def k4():
    rng = np.random.default_rng([SEED, 4])
    res = {"pairs": 0, "diag": 0, "min_slack_d2": np.inf, "min_slack_r2": np.inf, "min_slack_lambda": np.inf,
           "min_slack_first": np.inf, "min_slack_second": np.inf, "min_slack_anderson": np.inf,
           "gl_vs_quad_max_diff": 0.0}
    Jt = []
    for trial in range(260):
        n = int(rng.choice([7, 9, 11]))
        U = family_odd(n)
        bmax = rng.uniform(0.0, 2.0)
        b = np.sort(rng.uniform(-bmax, bmax, n))
        Du = U @ b - b.mean()
        if trial % 3 == 0:
            Vt = np.where(rng.random(n) < 0.5, 1.0, rng.uniform(1.2, 2.2))
        else:
            Vt = rng.uniform(1.0, 2.2, n)
        Vt *= np.exp(rng.normal(0, 1))
        S, pi, eta, c, rho, rho0 = market_quantities(Vt, U)
        if c > 0.25:
            continue
        keep = np.abs(eta) <= 0.25
        if keep.sum() < 2:
            continue
        Uk = np.where(keep)[0]
        kap = float(rng.choice([rng.uniform(0.01, 1.0), rng.uniform(1.0, 4.0), rng.uniform(0.0, 0.2)]))
        x = float(rng.normal() * rng.choice([1.0, 3.0]))
        e = c - 1.0 / n
        sq = np.sqrt(1 - pi ** 2)
        d = (Du / math.sqrt(S) + (eta + e) * x) / sq
        width = kap / sq
        d2b = 4 * (16 * bmax ** 2 / S + eta ** 2 * x ** 2 + e ** 2 * x ** 2)
        res["min_slack_d2"] = min(res["min_slack_d2"], float(np.min(d2b[Uk] - d[Uk] ** 2)))
        Pk = float(Pabs(kap))
        p1 = P_shift(width[Uk], d[Uk])
        lhs = np.log(p1) - math.log(Pk)
        rhs_exact = -omega(kap) * d[Uk] ** 2 - w_fun(kap) * d[Uk] ** 4
        alpha, beta, gam = 16 * bmax ** 2 / S, eta[Uk] ** 2 * x ** 2, e ** 2 * x ** 2
        rhs_bound = -omega(kap) * 4 * (alpha + beta + gam) - w_fun(kap) * 48 * (alpha ** 2 + beta ** 2 + gam ** 2)
        res["min_slack_first"] = min(res["min_slack_first"], float(np.min(lhs - rhs_exact)),
                                     float(np.min(lhs - rhs_bound)))
        for i in Uk:
            for j in Uk:
                if i == j:
                    p2 = float(P_shift(width[i], d[i]))
                    r = 1.0
                    lam = 1 / sq[i]
                    pand = float(Pabs(lam * kap))
                    res["diag"] += 1
                else:
                    r = (rho[i, j] - pi[i] * pi[j]) / (sq[i] * sq[j])
                    assert abs(r) < 1
                    p2 = float(p2_gl(width[i], width[j], r, d[i], d[j]))
                    lam = max(1 / sq[i], 1 / sq[j])
                    pand = float(p2_gl(lam * kap, lam * kap, r, 0.0, 0.0))
                    res["pairs"] += 1
                    if res["pairs"] % 97 == 0:
                        q = p2_quad(width[i], width[j], r, d[i], d[j])
                        res["gl_vs_quad_max_diff"] = max(res["gl_vs_quad_max_diff"], abs(q - p2))
                r2b = 8 * rho0[i, j] ** 2 + eta[i] ** 2 + eta[j] ** 2 + 9 * c ** 2
                res["min_slack_r2"] = min(res["min_slack_r2"], float(r2b - r * r))
                res["min_slack_lambda"] = min(res["min_slack_lambda"], float(1 + pi[i] ** 2 + pi[j] ** 2 - lam))
                res["min_slack_anderson"] = min(res["min_slack_anderson"], pand - p2)
                bound = 8 * abar(kap) * rho0[i, j] ** 2 + (2 * g_fun(kap) + abar(kap)) * (eta[i] ** 2 + eta[j] ** 2) \
                    + (9 * abar(kap) + 4 * g_fun(kap)) * c ** 2
                res["min_slack_second"] = min(res["min_slack_second"], float(bound - (math.log(p2) - 2 * math.log(Pk))))
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}


def k5():
    rng = np.random.default_rng([SEED, 5])
    worst_ratio, worst_mom2, worst_mom4, tested = 0.0, 0.0, 0.0, 0
    for trial in range(120):
        m = int(rng.integers(2, 9))
        n = 2 * m + 1
        U = family_odd(n)
        T = int(rng.integers(1, 12))
        V = rng.uniform(1.0, rng.uniform(1.1, 3.0), (n, T)) * np.exp(rng.normal(0, 0.7, T))[None, :]
        kap = np.abs(rng.normal(0, 1.5, T))
        S = V.sum(0)
        c = V[-1] / S
        Delta = V[1:2 * m:2] - V[0:2 * m:2]
        wv = V[1:2 * m:2] + V[0:2 * m:2]
        eta = (U[:, 1:2 * m:2] @ Delta) / S[None, :]
        Dt = (Delta ** 2).sum(0) / S ** 2
        worst_mom2 = max(worst_mom2, float(np.abs((eta ** 2).mean(0) - Dt).max()))
        worst_mom4 = max(worst_mom4, float(((eta ** 4).mean(0) / (3 * Dt ** 2)).max()))
        v = U[:, 1:2 * m:2]
        rho0 = np.einsum("uk,wk,kt->uwt", v, v, wv) / S[None, None, :]
        hp = 2 * g_fun(kap) + abar(kap)
        Q = 8 * np.einsum("t,uwt->uw", abar(kap), rho0 ** 2) + (hp[None, :] * eta ** 2).sum(1)[:, None] + \
            (hp[None, :] * eta ** 2).sum(1)[None, :]
        Bc = float(((9 * abar(kap) + 4 * g_fun(kap)) * c ** 2).sum())
        A1 = float((abar(kap) * (wv ** 2).sum(0) / S ** 2).sum())
        A2 = float((hp * Dt).sum())
        scale = 1.0
        if 96 * A1 > 1 or 12 * A2 > 1:
            scale = min(1 / (96 * A1), 1 / (12 * A2)) * rng.uniform(0.5, 1.0)
        lhs = np.mean(np.exp(scale * Q + Bc))
        rhs = math.exp(Bc + scale * (16 * A1 + 4 * A2))
        worst_ratio = max(worst_ratio, float(lhs / rhs))
        tested += 1
    return {"draws": tested, "max_ratio_E_expQ_over_bound": worst_ratio,
            "max_abs_E_eta2_minus_D": worst_mom2, "max_E_eta4_over_3D2": worst_mom4}


def k6():
    """Claim H8: estimated means of A_1, A_2, A'_3, A'_4, B_c against the bounds (cases (i) and (ii))."""
    Jbar, Jw, Jg = integral(abar), integral(w_fun), integral(g_fun)
    J4 = 1 + 4 * (phi(0) + 1) / P1
    Jh = Jg + Jbar / 2
    out = {"Jbar": Jbar, "Jw": Jw, "Jg": Jg, "J4": float(J4), "Jh": Jh}
    rows = []
    for case, n, reps in (("i", 41, 4000), ("i", 101, 3000), ("ii", 401, 4000), ("ii", 1001, 3000)):
        rng = np.random.default_rng([SEED, 6, n, 1 if case == "i" else 2])
        f1 = 1 / math.sqrt(2 * math.pi)
        T = 1
        bmax = 0.8
        b = np.sort(rng.uniform(-bmax, bmax, n))
        m = (n - 1) // 2
        acc = np.zeros((reps, 5))
        for r in range(reps):
            if case == "i":
                s0, sig0, sig1 = 0.7, 1.0, 1.6
                s = s0 + rng.exponential(0.5)
                V = rng.uniform(sig0 ** 2, sig1 ** 2, n) * s ** 2
                if r % 2:
                    V = np.where(rng.random(n) < 0.5, sig0 ** 2, sig1 ** 2) * s ** 2
            else:
                V = rng.exponential(1.0, n)
            S = V.sum()
            Delta = V[1:2 * m:2] - V[0:2 * m:2]
            wv = V[1:2 * m:2] + V[0:2 * m:2]
            Dt, Wt = (Delta ** 2).sum() / S ** 2, (wv ** 2).sum() / S ** 2
            c = V[-1] / S
            e = c - 1.0 / n
            if case == "ii":
                ok = S >= n / 2 and (V ** 2).sum() <= n ** 2 / (128 * math.log(4 * T))
                if not ok:
                    continue
            a = rng.normal()
            x = rng.normal()
            R = n * a + b.sum() + math.sqrt(S) * x
            kp = (1 - 1.0 / n) * abs(R) / math.sqrt(S)
            hp = 2 * g_fun(kp) + abar(kp)
            acc[r] = [abar(kp) * Wt, hp * Dt,
                      omega(kp) * (16 * bmax ** 2 / S + (Dt + e ** 2) * x ** 2),
                      w_fun(kp) * (256 * bmax ** 4 / S ** 2 + (3 * Dt ** 2 + e ** 4) * x ** 4),
                      (9 * abar(kp) + 4 * g_fun(kp)) * c ** 2]
        mean, se = acc.mean(0), acc.std(0, ddof=1) / math.sqrt(reps)
        if case == "i":
            s1 = s0 + 0.5
            tau = f1 * s1 * sig1 * T / n ** 1.5
            q = sig0 ** 2 / sig1 ** 2
            dv = sig1 ** 2 / sig0 ** 2 - 1
            beta = bmax / (s0 * sig0)
            bounds = [3 * Jbar * tau / q ** 2, 1.5 * Jh * dv ** 2 * tau,
                      1.5 * J4 * (16 * beta ** 2 + dv ** 2 * (0.5 + 1.0 / n)) * tau,
                      1.5 * Jw / n * (256 * beta ** 4 + (9 / 4 + 3 / n ** 2) * dv ** 4) * tau,
                      1.5 * (9 * Jbar + 4 * Jg) * tau / (n * q ** 2)]
        else:
            nu, mu = 2.0, 1.0
            tau = f1 * math.sqrt(mu) * T / n ** 1.5
            bounds = [9 * nu * Jbar * tau, 9 * nu * Jh * tau,
                      (48 * bmax ** 2 / mu + 5 * nu + (9 * nu + 3) / n) * J4 * tau,
                      (nu + (1536 * bmax ** 4 / mu ** 2 + 3 * nu) / n + 36 / n ** 3) * Jw * tau,
                      5 * nu * (9 * Jbar + 4 * Jg) * tau / n]
        rows.append({"case": case, "n": n, "reps": reps, "names": ["A1", "A2", "A3'", "A4'", "Bc"],
                     "estimated_mean_per_market": [float(v) for v in mean], "se": [float(v) for v in se],
                     "bound_per_market": [float(v) for v in bounds],
                     "max_ratio_mean_over_bound": float(np.max(mean / np.array(bounds)))})
    out["rows"] = rows
    return out


def k7():
    rng = np.random.default_rng([SEED, 7])
    worst = 0.0
    for n in (7, 11, 15):
        U = family_odd(n)
        m = (n - 1) // 2
        for _ in range(30):
            T = 10
            b = np.sort(rng.uniform(-1, 1, n))
            a = rng.normal(size=T)
            eps = rng.exponential(1.0, (n, T)) - 1.0
            z = a[None, :] + b[:, None] + eps
            R = z.sum(0)
            M = eps[0:2 * m:2] + eps[1:2 * m:2]
            Dk = eps[1:2 * m:2] - eps[0:2 * m:2]
            delta = U[:, 1:2 * m:2] @ (b[1:2 * m:2] - b[0:2 * m:2])
            e = (b[-1] - b.mean()) + (1 - 1.0 / n) * eps[-1] - M.sum(0) / n
            rhs = R[None, :] / n + e[None, :] + delta[:, None] + U[:, 1:2 * m:2] @ Dk
            worst = max(worst, float(np.abs(U @ z - rhs).max()))
    reps = 1_000_000
    e1, e2, en = (rng.exponential(1.0, reps) - 1.0 for _ in range(3))
    M, D = e1 + e2, e2 - e1
    zmax = 0.0
    for h in (M, M ** 2, en, en * M, np.abs(M) * en ** 2):
        for Dp in (D, D ** 3):
            prod = Dp * h
            zmax = max(zmax, abs(prod.mean()) / (prod.std() / math.sqrt(reps)))
    Dbad = e2 - 0.5 * e1
    zbad = abs((Dbad ** 3).mean()) / ((Dbad ** 3).std() / math.sqrt(reps))
    rows = []
    for n in (11, 51, 201, 801):
        reps2 = 200000
        b = np.linspace(-1, 1, n)
        beta = b[-1] - b.mean()
        en = rng.exponential(1.0, reps2) - 1.0
        rest = (rng.gamma(n - 1, 1.0, reps2) - (n - 1))
        e = beta + (1 - 1.0 / n) * en - rest / n
        rows.append({"n": n, "E_e2_est": float((e ** 2).mean()), "E_e2_se": float((e ** 2).std() / math.sqrt(reps2)),
                     "E_e2_formula": float(beta ** 2 + 1 - 1.0 / n), "E_abs_e5_est": float((np.abs(e) ** 5).mean()),
                     "E_abs_e5_se": float((np.abs(e) ** 5).std() / math.sqrt(reps2))})
    return {"identity_max_abs_err": worst, "symmetry_max_abs_z": float(zmax), "symmetry_reps": reps,
            "power_check_z_for_asymmetric_difference": float(zbad), "e_moments": rows}


def k8():
    rng = np.random.default_rng([SEED, 8])
    rows = []
    for n in (21, 101, 401, 1601, 6401):
        m = (n - 1) // 2
        reps = 400000
        en = rng.exponential(1.0, reps) - 1.0
        rest = rng.gamma(n - 1, 1.0, reps) - (n - 1)
        e = (1 - 1.0 / n) * en - rest / n + 1.0
        p = float((np.abs(e) > m ** 0.3).mean())
        rows.append({"n": n, "pr_abs_e_gt_m03": p, "count_per_unit_tau": float(math.sqrt(n) * 2 * math.sqrt(m) * p),
                     "reps": reps})
    return {"rows": rows}


def wilson(k, N, z=1.959964):
    p = k / N
    den = 1 + z * z / N
    cen = (p + z * z / (2 * N)) / den
    half = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
    return cen - half, cen + half


def k9():
    games = 1000
    rows = []
    models = ("uneven", "laplace", "uniform", "cexp")
    for mi, model in enumerate(models):
        for theta in (0.1, 0.25):
            for n_odd in (13, 21):
                for n in (n_odd, n_odd + 1):
                    rng = np.random.default_rng([SEED, 9, mi, int(theta * 100), n])
                    U = family_odd(n) if n % 2 else family_even(n)
                    T = max(1, int(round(theta * n ** 1.5)))
                    hits = 0
                    for _ in range(games):
                        b = np.sort(rng.uniform(-1, 1, n))
                        a = rng.normal(size=T)
                        if model == "uneven":
                            sig2 = rng.uniform(1.0, 4.0, n)
                            s = np.exp(rng.normal(0, 0.3, T))
                            eps = rng.normal(size=(n, T)) * np.sqrt(sig2[:, None] * s[None, :] ** 2)
                        elif model == "laplace":
                            eps = rng.laplace(0, 1 / math.sqrt(2), (n, T))
                        elif model == "uniform":
                            eps = rng.uniform(-math.sqrt(3), math.sqrt(3), (n, T))
                        else:
                            eps = rng.exponential(1.0, (n, T)) - 1.0
                        z = a[None, :] + b[:, None] + eps
                        R = z.sum(0)
                        Y = U @ z
                        hits += int(np.any(np.all(np.abs(Y) <= np.abs(R)[None, :], axis=1)))
                    lo, hi = wilson(hits, games)
                    rows.append({"model": model, "theta": theta, "n": n, "T": T, "cuts": int(U.shape[0]),
                                 "games": games, "share": hits / games, "se": math.sqrt(hits / games *
                                                                                     (1 - hits / games) / games),
                                 "wilson95": [lo, hi], "seed": [SEED, 9, mi, int(theta * 100), n]})
    return {"rows": rows}


def main():
    t0 = time.time()
    out = {"script": "code/checks/mirror_odd_variances_checks.py", "master_seed": SEED,
           "note": "a working note",
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform()}}
    for name, fn in (("K1", k1), ("K2", k2), ("K3", k3), ("K4", k4), ("K5", k5), ("K6", k6), ("K7", k7),
                     ("K8", k8), ("K9", k9)):
        t = time.time()
        out[name] = fn()
        out[name]["seconds"] = round(time.time() - t, 1)
        print(name, json.dumps(out[name], default=float)[:900], flush=True)
    out["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1, default=float)
        fh.write("\n")
    print("wrote", OUT, "in", out["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
