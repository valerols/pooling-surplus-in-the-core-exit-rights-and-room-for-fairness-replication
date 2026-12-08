r"""headroom_lower_bound.py: numerical checks of the lower bounds on the headroom H^- of the pivotal-room decomposition
in the one-type Gaussian benchmark (positions z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau), price gap one,
no storage), with two needs levels (weight two for the first half of the members, one for the others).

Run from paper1a:   python code/checks/headroom_lower_bound.py
Reads nothing. Writes results/headroom-lower-bound/checks.json. Master seed 20261202; every draw uses the generator
numpy.random.default_rng([20261202, part, n, theta_code, k]) with the part number, the number of members n, the
integer theta_code = round(1000 theta) (round(1000 tau) in part 3) and the replicate k, all written into the record. Takes about six minutes.

The checks look for errors in the proofs; the proofs do not rest on them.
  K1  exact budgets by linear programming (HiGHS) for n = 8, 10, 12: the identity (1 - a) H^-(r) + H^+(m) =
      E(div) - a (p(N+) - v(N+)) at the extreme best anchors; the block inequality M(N-) - y(N-) >= iota(N+) -
      sum_Q iota(N \ Q) for every stable y, checked through the least value of M(N-) - y(N-) over the core and over the
      best anchors against the best partition of N- (all partitions enumerated); how often the best anchor's headroom
      equals that bound, and how often the binding collection is a co-partition refining the needs divide.
  K2  the constants J_2, J_4, J_h by two quadratures (scipy and mpmath), and the explicit constants of the probability
      bound (sigma_lo, the window, the Berry-Esseen and Chebyshev terms) at chosen n, theta, tau.
  K3  Monte Carlo of the per-market moments (mean of W_t, its variance against sigma_lo^2, third moment, second moments)
      against the exact formula and the proved bounds.
  K3b, K3c  E (Pi^-_t)^2 by conditioning on u_t; the mean and second moment of a fixed partition's gain (Claim 5).
  K4  the event {-I^- >= (x/2) sigma_W sqrt(T)} and the event N+ = A, estimated in simulated games.
  K5  the best partition of N- found by local search (a computed lower bound on the headroom of every stable split)
      for n up to 96, to compare the proved order theta^(-1/2) n^(-1/4) with theta^(-1/2).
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
from scipy.optimize import linprog
from scipy.stats import norm

SEED = 20261202
OUT = Path(__file__).resolve().parents[2] / "results" / "headroom-lower-bound" / "checks.json"


def rng_for(part, n, theta, k):
    code = int(round(1000 * theta))
    return np.random.default_rng([SEED, part, n, code, k]), [SEED, part, n, code, k]


def weights(n):
    return np.array([2.0] * (n // 2) + [1.0] * (n - n // 2))


def game_all(n, T, tau, rng):
    a = rng.standard_normal(T)
    z = a[None, :] + rng.standard_normal((n, T)) * math.sqrt(tau)
    nS = 1 << n
    B = ((np.arange(nS)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    sumabsZ = np.zeros(nS)
    for c0 in range(0, T, 2000):
        sumabsZ += np.abs(B @ z[:, c0:c0 + 2000]).sum(1)
    v = (B @ np.abs(z).sum(1) - sumabsZ) / 2
    u = z.sum(0)
    xs = np.where(u[None, :] < 0, np.maximum(z, 0), np.maximum(-z, 0)).sum(1)
    return B, v, xs, z, u


def budget_lp(n, B, v, p):
    nS = 1 << n
    V = v[-1]
    pS = B @ p
    prop = np.arange(1, nS - 1)
    Bp = B[prop]
    A1 = -np.hstack([Bp, v[prop][:, None]])
    A2 = -np.hstack([Bp, pS[prop][:, None]])
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.vstack([A1, A2]), b_ub=np.r_[-v[prop], -v[prop]],
                  A_eq=np.r_[np.ones(n), V][None, :], b_eq=[V], bounds=[(None, None)] * n + [(0, 1)], method="highs")
    y = -res.ineqlin.marginals
    lam = y[:len(prop)] + y[len(prop):]
    return res.x[-1], prop, lam, pS


def extreme(n, B, v, p, pS, prop, alpha, cvec, sense):
    """Min (sense=1) or max (sense=-1) of cvec . r over stable r with (1 - alpha) r + alpha p stable."""
    V = v[-1]
    Bp = B[prop]
    Aub = np.vstack([-Bp, -Bp])
    bub = np.r_[-(1 - alpha) * v[prop], -(v[prop] - alpha * pS[prop])]
    res = linprog(sense * cvec, A_ub=Aub, b_ub=bub, A_eq=np.ones((1, n)), b_eq=[(1 - alpha) * V],
                  bounds=[(None, None)] * n, method="highs")
    return res.x / (1 - alpha)


def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for q in set_partitions(rest):
        for k in range(len(q)):
            yield q[:k] + [[first] + q[k]] + q[k + 1:]
        yield [[first]] + q


def k1():
    tau = 1.0
    rows = []
    for n, reps in ((8, 12), (10, 12), (12, 6)):
        full = (1 << n) - 1
        w = weights(n)
        for theta in (4.0, 16.0, 64.0):
            T = int(round(theta * n ** 1.5))
            for k in range(reps):
                rng, seed = rng_for(1, n, theta, k)
                B, v, xs, z, u = game_all(n, T, tau, rng)
                V = v[-1]
                p = V * w / w.sum()
                F, prop, lam, pS = budget_lp(n, B, v, p)
                iota = B @ xs - v
                Mcap = lambda S: V - v[full - S]
                d = p - xs
                Np = [i for i in range(n) if d[i] > 0]
                Nm = [i for i in range(n) if d[i] <= 0]
                Sp = sum(1 << i for i in Np); Sm = full - Sp
                Pi = float(sum(Mcap(1 << i) - xs[i] for i in range(n)))
                Pim = float(sum(Mcap(1 << i) - xs[i] for i in Nm))
                Im = Pim - iota[Sp]
                gam, bestP = -np.inf, None
                for P in set_partitions(Nm):
                    g = iota[Sp] - sum(iota[full - sum(1 << i for i in Q)] for Q in P)
                    if g > gam:
                        gam, bestP = g, P
                Xloc, _ = best_partition(z, u, Nm)
                Xloc = min(Xloc, comp_cost(u, z[Nm].sum(0)))
                cm = np.zeros(n); cm[Nm] = 1.0
                Ediv = iota[Sp] + iota[Sm]
                out = dict(n=n, theta=theta, T=T, k=k, seed=seed, F=F, Pi=Pi, t=len(Np),
                           NplusA=bool(all(w[Np] == 2.0) and len(Np) == n // 2),
                           Gamma_minus=gam, minus_Im=-Im, Gamma_blocks=len(bestP),
                           Gamma_local_search=iota[Sp] - Xloc)
                ycore = extreme(n, B, v, p, pS, prop, 0.0, cm, -1)
                out["core_min_Hminus"] = Mcap(Sm) - ycore[Nm].sum()
                alpha = F * (1 - 1e-9)
                resid = []
                for sense, tag in ((-1, "min"), (1, "max")):
                    r = extreme(n, B, v, p, pS, prop, alpha, cm, sense)
                    m = (1 - alpha) * r + alpha * p
                    Hm = Mcap(Sm) - r[Nm].sum()
                    Hp = Mcap(Sp) - m[Np].sum()
                    out[f"{tag}_Hminus"] = Hm
                    out[f"Hplus_at_{tag}"] = Hp
                    resid.append(abs((1 - alpha) * Hm + Hp - (Ediv - alpha * (pS[Sp] - v[Sp]))) / Pi)
                out["identity_resid_over_Pi"] = max(resid)
                out["Mdiv_over_Pi"] = (Ediv - F * (max(pS[Sp] - v[Sp], 0) + max(pS[Sm] - v[Sm], 0))) / Pi
                sup = prop[lam > 1e-9 * lam.max()]
                comps = [full - S for S in sup]
                cover = sum(bin(c).count("1") for c in comps)
                union = 0
                for c in comps:
                    union |= c
                disjoint = cover == bin(union).count("1") and union == full and len(comps) >= 2
                refines = all((c & Sp) == c or (c & Sm) == c for c in comps)
                out["binding_copartition"] = bool(disjoint)
                out["binding_copartition_refines_divide"] = bool(disjoint and refines)
                rows.append(out)
    viol_core = max((r["Gamma_minus"] - r["core_min_Hminus"]) / r["Pi"] for r in rows)
    viol_best = max((r["Gamma_minus"] - r["min_Hminus"]) / r["Pi"] for r in rows)
    eq = [abs(r["min_Hminus"] - max(r["Gamma_minus"], 0.0)) / r["Pi"] < 1e-6 for r in rows]
    summary = dict(instances=len(rows), tau=tau,
                   max_identity_resid_over_Pi=max(r["identity_resid_over_Pi"] for r in rows),
                   max_violation_block_bound_core_over_Pi=viol_core,
                   max_violation_block_bound_best_over_Pi=viol_best,
                   share_min_Hminus_equals_Gamma=float(np.mean(eq)),
                   share_binding_copartition_refining_divide=float(np.mean([r["binding_copartition_refines_divide"] for r in rows])),
                   share_equality_given_copartition=float(np.mean([e for e, r in zip(eq, rows) if r["binding_copartition_refines_divide"]])),
                   share_NplusA=float(np.mean([r["NplusA"] for r in rows])),
                   share_local_search_finds_Gamma=float(np.mean([abs(r["Gamma_local_search"] - r["Gamma_minus"]) / r["Pi"] < 1e-9 for r in rows])),
                   worst_local_search_shortfall_over_Pi=max((r["Gamma_minus"] - r["Gamma_local_search"]) / r["Pi"] for r in rows),
                   share_min_Hminus_positive=float(np.mean([r["min_Hminus"] / r["Pi"] > 1e-6 for r in rows])))
    cells = {}
    for r in rows:
        key = f"n={r['n']},theta={r['theta']:g}"
        cells.setdefault(key, []).append(r)
    summary["cells"] = {key: dict(reps=len(c),
                                  mean_min_Hminus_over_Pi=float(np.mean([x["min_Hminus"] / x["Pi"] for x in c])),
                                  se_min_Hminus_over_Pi=float(np.std([x["min_Hminus"] / x["Pi"] for x in c], ddof=1) / math.sqrt(len(c))),
                                  mean_Gamma_minus_over_Pi=float(np.mean([x["Gamma_minus"] / x["Pi"] for x in c])),
                                  mean_minus_Im_over_Pi=float(np.mean([x["minus_Im"] / x["Pi"] for x in c])),
                                  mean_Mdiv_over_Pi=float(np.mean([x["Mdiv_over_Pi"] for x in c])))
                        for key, c in cells.items()}
    return summary, rows


def psi(y):
    return norm.pdf(y) - y * norm.sf(y)


def psi2(y):
    return max((1 + y * y) * norm.sf(y) - y * norm.pdf(y), 0.0)


def constants():
    J2 = quad(lambda y: psi(y) ** 2, 0, np.inf, epsabs=1e-13)[0]
    J4 = quad(lambda y: y * y * psi(y) ** 2, 0, np.inf, epsabs=1e-13)[0]
    Jh = quad(lambda y: math.sqrt(psi2(y)), 0, 40, limit=400, epsabs=1e-12)[0]
    import mpmath as mp
    mp.mp.dps = 60
    mpsi = lambda y: mp.npdf(y) - y * mp.ncdf(-y)
    mpsi2 = lambda y: (1 + y * y) * mp.ncdf(-y) - y * mp.npdf(y)
    J2m = float(mp.quad(lambda y: mpsi(y) ** 2, [0, 5, mp.inf]))
    J4m = float(mp.quad(lambda y: y * y * mpsi(y) ** 2, [0, 5, mp.inf]))
    Jhm = float(mp.quad(lambda y: mp.sqrt(mpsi2(y)), [0, 5, 20]))
    return dict(J2=J2, J4=J4, Jh=Jh, J2_mpmath=J2m, J4_mpmath=J4m, Jh_mpmath=Jhm)


def bound_terms(n, theta, tau, t, x, omega, mw, C):
    """The explicit quantities of Theorem H (see the working note)."""
    J2, J4 = C["J2"], C["J4"]
    beta = math.sqrt(1 + tau) - 1
    c0 = tau / (2 * math.sqrt(2 * math.pi))
    T = theta * n ** 1.5
    se2 = tau * (1 - 1 / n)
    se = math.sqrt(se2)
    su = math.sqrt(n * (n + tau))
    cn = 1 - 1 / n
    Gam = 2 / (math.sqrt(2 * math.pi) * su * cn) * se ** 3 * (J2 - se2 * J4 / (2 * cn ** 2 * su ** 2))
    rho = t / n
    sD2 = tau * t * (1 - rho)
    inner = n * n * Gam - c0 ** 2
    sig_lo = (1 - rho) * math.sqrt(max(inner, 0.0)) - math.sqrt(2 / (3 * math.pi) * tau ** 1.5 * math.sqrt(t) * (1 - rho) ** 1.5)
    mu_up = c0 * (1 - rho) * tau / (2 * t)
    g3 = ((n - t) * (3 * se2 ** 2 / (4 * math.sqrt(2 * math.pi) * n * cn)) ** (1 / 3)
          + (3 * sD2 ** 2 / (4 * math.sqrt(2 * math.pi) * t)) ** (1 / 3) + mu_up) ** 3
    BE = 0.56 * g3 / (sig_lo ** 3 * math.sqrt(T)) if sig_lo > 0 else float("inf")
    etap = beta * mw / (4 * math.sqrt(2 * math.pi))
    cheb = (16 * (1 + tau) ** 2 * (3 + 48 / T) * (n + omega ** 4) / (etap ** 4 * T ** 2)
            + 32 * (1 + tau) / (3 * math.sqrt(tau) * theta * math.sqrt(n)))
    window = x * x * sig_lo ** 2 / (4 * mu_up ** 2 * n ** 1.5) if sig_lo > 0 else 0.0
    prob = norm.cdf(-x) - BE - cheb
    ratio = x * sig_lo / (4 * c0 * math.sqrt(T)) if sig_lo > 0 else 0.0
    Kinf = 2 * tau ** 1.5 * J2 / math.sqrt(2 * math.pi)
    return dict(n=n, theta=theta, tau=tau, t=t, x=x, Gamma_n=Gam, sigma_lo=sig_lo, sigma_lo_over_sqrt_n=sig_lo / math.sqrt(n),
                K_inf=Kinf, mu_up=mu_up, gamma3_up=g3, BE=BE, chebyshev=cheb, theta_window_max=window,
                in_window=theta <= window and n >= tau / beta, prob_lower=prob, Hminus_over_Pi_lower=ratio,
                coefficient_of_theta_m12_n_m14=ratio * math.sqrt(theta) * n ** 0.25)


def k2(C):
    out = dict(constants=C, agreement=max(abs(C["J2"] - C["J2_mpmath"]), abs(C["J4"] - C["J4_mpmath"]), abs(C["Jh"] - C["Jh_mpmath"])))
    ex = []
    for tau in (1.0, 1 / 16):
        for n in (400, 2000, 10 ** 4, 10 ** 5):
            for theta in (100.0, 1000.0, 10 ** 4):
                ex.append(bound_terms(n, theta, tau, n // 2, 1.0, 2.0, 1 / 3, C))
    out["examples"] = ex
    return out


def market_draw(n, M, tau, rng):
    a = rng.standard_normal(M)
    z = a[:, None] + rng.standard_normal((M, n)) * math.sqrt(tau)
    u = z.sum(1)
    s = np.sign(u)[:, None]
    piv = np.maximum(s * z - np.abs(u)[:, None], 0.0)
    t = n // 2
    ZA = z[:, :t].sum(1)
    iA = np.maximum(-np.sign(u) * ZA, 0.0)
    Pim = piv[:, t:].sum(1)
    return piv.sum(1), Pim, iA


def k3(C):
    rows = []
    for tau in (1.0, 1 / 16):
        for n in (40, 400):
            rng, seed = rng_for(3, n, tau, 0)
            M = 400000 if n == 40 else 200000
            Pi, Pim, iA = [], [], []
            for _ in range(M // 20000):
                a, b, c = market_draw(n, 20000, tau, rng)
                Pi.append(a); Pim.append(b); iA.append(c)
            Pi = np.concatenate(Pi); Pim = np.concatenate(Pim); iA = np.concatenate(iA)
            W = Pim - iA
            t = n // 2
            c0 = tau / (2 * math.sqrt(2 * math.pi))
            kap = lambda s: 2 / (math.sqrt(1 + tau / s) + math.sqrt(1 + tau / n))
            mu = c0 * (1 - t / n) * (kap(n - 1) - kap(t))
            bt = bound_terms(n, 1.0, tau, t, 1.0, 2.0, 1 / 3, C)
            se2 = tau * (1 - 1 / n); cn = 1 - 1 / n
            rows.append(dict(n=n, tau=tau, seed=seed, markets=int(W.size),
                             mean_W=float(W.mean()), se_mean_W=float(W.std(ddof=1) / math.sqrt(W.size)), mu_W_exact=mu,
                             mu_W_upper=bt["mu_up"],
                             var_W=float(W.var(ddof=1)), sigma_lo_sq=bt["sigma_lo"] ** 2,
                             third_abs_W=float(np.mean(np.abs(W - W.mean()) ** 3)), gamma3_up=bt["gamma3_up"],
                             E_Pi2=float(np.mean(Pi ** 2)), se_E_Pi2=float(np.std(Pi ** 2, ddof=1) / math.sqrt(Pi.size)),
                             E_Pi2_upper=2 * n * se2 ** 1.5 / (3 * math.pi * cn),
                             E_Pi=float(Pi.mean()), se_E_Pi=float(Pi.std(ddof=1) / math.sqrt(Pi.size)), E_Pi_exact=c0 * kap(n - 1),
                             E_iA2=float(np.mean(iA ** 2)), se_E_iA2=float(np.std(iA ** 2, ddof=1) / math.sqrt(iA.size)),
                             var_Pim=float(Pim.var(ddof=1)), var_Pim_lower=(n - t) ** 2 * bt["Gamma_n"] - ((1 - t / n) * c0) ** 2,
                             E_iA2_upper=2 / (3 * math.pi) * tau ** 1.5 * math.sqrt(t) * (1 - t / n) ** 1.5))
    return rows


def k3b(C):
    """E (Pi^-_t)^2 by conditioning on u_t: Monte Carlo over the noise deviations e for u on a grid, then the integral
    against the density of u. The naive Monte Carlo of K3 is noisy because Pi_t is large only near balance."""
    rows = []
    for tau in (1.0, 1 / 16):
        for n in (40, 400):
            rng, seed = rng_for(6, n, tau, 0)
            t = n // 2
            se = math.sqrt(tau * (1 - 1 / n)); su = math.sqrt(n * (n + tau)); cn = 1 - 1 / n
            draws = 4000
            eps = rng.standard_normal((draws, n)) * math.sqrt(tau)
            e = eps - eps.mean(1, keepdims=True)
            eB = e[:, t:]
            h = 0.025 * se
            ys = np.arange(0.0, 12 * se / cn + h, h)
            m2 = np.array([np.mean(np.maximum(eB - cn * y, 0.0).sum(1) ** 2) for y in ys])
            wts = 2 * norm.pdf(ys / su) / su * h
            wts[0] /= 2
            EPim2 = float(np.sum(m2 * wts))
            c0 = tau / (2 * math.sqrt(2 * math.pi))
            kap = 2 / (math.sqrt(1 + tau / (n - 1)) + math.sqrt(1 + tau / n))
            EPim = (1 - t / n) * c0 * kap
            bt = bound_terms(n, 1.0, tau, t, 1.0, 2.0, 1 / 3, C)
            jensen = (n - t) ** 2 * 2 * quad(lambda y: (se * psi(cn * y / se)) ** 2 * norm.pdf(y / su) / su, 0, 60 * se)[0]
            rows.append(dict(n=n, tau=tau, seed=seed, noise_draws=draws, grid_step=h,
                             E_Pim2_conditional=EPim2, Var_Pim_conditional=EPim2 - EPim ** 2,
                             Jensen_lower_exact=jensen - EPim ** 2,
                             var_Pim_lower_closed_form=(n - t) ** 2 * bt["Gamma_n"] - ((1 - t / n) * c0) ** 2))
    return rows


def k3c():
    """Claim 5: mean and variance of the per-market gain G_t of a partition of N- fixed in advance."""
    rows = []
    for tau in (1.0, 1 / 16):
        n, M = 40, 200000
        t = n // 2
        rng, seed = rng_for(7, n, tau, 0)
        c0 = tau / (2 * math.sqrt(2 * math.pi))
        kap = lambda s: 2 / (math.sqrt(1 + tau / s) + math.sqrt(1 + tau / n))
        parts = []
        for sizes in ([1] * 20, [2] * 10, [4] * 5, [5, 5, 10], [20], [3, 7, 1, 9]):
            blocks, start = [], t
            for q in sizes:
                blocks.append(list(range(start, start + q)))
                start += q
            parts.append(blocks)
        for blocks in parts:
            G = []
            for _ in range(M // 20000):
                a = rng.standard_normal(20000)
                z = a[:, None] + rng.standard_normal((20000, n)) * math.sqrt(tau)
                u = z.sum(1)
                sg = np.sign(u)
                g = np.maximum(-sg * z[:, :t].sum(1), 0.0)
                for Q in blocks:
                    g = g - np.maximum(sg * z[:, Q].sum(1) - np.abs(u), 0.0)
                G.append(g)
            G = np.concatenate(G)
            mean_exact = c0 * (1 - t / n) * kap(t) - sum(c0 * (len(Q) / n) * kap(n - len(Q)) for Q in blocks)
            rows.append(dict(n=n, tau=tau, seed=seed, block_sizes=[len(Q) for Q in blocks], markets=int(G.size),
                             mean_G=float(G.mean()), se_mean_G=float(G.std(ddof=1) / math.sqrt(G.size)),
                             mean_G_exact=mean_exact, mean_lower=-c0 * (1 - t / n) * tau / (2 * t),
                             E_G2=float(np.mean(G ** 2)), se_E_G2=float(np.std(G ** 2, ddof=1) / math.sqrt(G.size)),
                             E_G2_upper=8 / (3 * math.pi) * tau ** 1.5 * n))
    return rows


def iota_cost(u, Z):
    return float(np.sum(np.maximum(-np.sign(u) * Z, 0.0)))


def k4(C):
    rows = []
    tau = 1.0
    for n, theta, reps in ((100, 4.0, 300), (100, 16.0, 300), (400, 4.0, 100)):
        T = int(round(theta * n ** 1.5))
        w = weights(n)
        t = n // 2
        bt = bound_terms(n, theta, tau, t, 1.0, 2.0, 1 / 3, C)
        hits, hitsA, ratios = 0, 0, []
        for k in range(reps):
            rng, seed = rng_for(4, n, theta, k)
            a = rng.standard_normal(T)
            z = a[None, :] + rng.standard_normal((n, T)) * math.sqrt(tau)
            u = z.sum(0)
            xs = np.where(u[None, :] < 0, np.maximum(z, 0), np.maximum(-z, 0)).sum(1)
            V = (np.abs(z).sum() - np.abs(u).sum()) / 2
            p = V * w / w.sum()
            NpA = bool(np.all((p - xs > 0) == (w > w.mean())))
            piv = np.maximum(np.sign(u)[None, :] * z - np.abs(u)[None, :], 0.0).sum(1)
            Pi = float(piv.sum())
            Im = float(piv[t:].sum()) - iota_cost(u, z[:t].sum(0))
            hits += (-Im >= 0.5 * bt["sigma_lo"] * math.sqrt(T))
            hitsA += NpA
            ratios.append(-Im / Pi)
        ratios = np.array(ratios)
        ph = hits / reps
        rows.append(dict(n=n, theta=theta, T=T, reps=reps, seed_rule=[SEED, 4, n, int(round(1000 * theta)), "k"],
                         share_event=ph, wilson95=wilson(hits, reps), share_NplusA=hitsA / reps,
                         Phi_minus_1=float(norm.cdf(-1.0)), proved_prob_lower=bt["prob_lower"],
                         in_window=bt["in_window"], mean_minus_Im_over_Pi=float(ratios.mean()),
                         share_minus_Im_positive=float(np.mean(ratios > 0))))
    return rows


def wilson(k, m, zc=1.96):
    ph = k / m
    den = 1 + zc * zc / m
    c = (ph + zc * zc / (2 * m)) / den
    h = zc * math.sqrt(ph * (1 - ph) / m + zc * zc / (4 * m * m)) / den
    return [c - h, c + h]


def comp_cost(u, ZQ):
    """iota(N \\ Q) summed over markets: (s_t Z_t(Q) - |u_t|)^+."""
    return float(np.sum(np.maximum(np.sign(u) * ZQ - np.abs(u), 0.0)))


def best_partition(z, u, members, sweeps=25):
    blocks = [dict(m={i}, Z=z[i].copy(), X=comp_cost(u, z[i])) for i in members]
    for _ in range(sweeps):
        moved = False
        for i in members:
            bi = next(k for k, b in enumerate(blocks) if i in b["m"])
            src = blocks[bi]
            Zs = src["Z"] - z[i]
            Xs = comp_cost(u, Zs) if len(src["m"]) > 1 else 0.0
            best = (0.0, None, None, None)
            for k, b in enumerate(blocks):
                if k == bi:
                    continue
                Zt = b["Z"] + z[i]
                Xt = comp_cost(u, Zt)
                delta = Xs + Xt - src["X"] - b["X"]
                if delta < best[0] - 1e-12 * (abs(src["X"]) + 1):
                    best = (delta, k, Zt, Xt)
            if len(src["m"]) > 1:
                Xt = comp_cost(u, z[i])
                delta = Xs + Xt - src["X"]
                if delta < best[0] - 1e-12 * (abs(src["X"]) + 1):
                    best = (delta, -1, z[i].copy(), Xt)
            if best[1] is not None:
                _, k, Zt, Xt = best
                if k == -1:
                    blocks.append(dict(m={i}, Z=Zt, X=Xt))
                else:
                    blocks[k].update(m=blocks[k]["m"] | {i}, Z=Zt, X=Xt)
                if len(src["m"]) > 1:
                    src.update(m=src["m"] - {i}, Z=Zs, X=Xs)
                else:
                    blocks.pop(bi)
                moved = True
        if not moved:
            break
    return sum(b["X"] for b in blocks), len(blocks)


def k5():
    tau = 1.0
    rows = []
    for theta in (16.0, 64.0):
        for n, reps in ((12, 8), (24, 8), (48, 8), (96, 10)) + (((192, 5),) if theta == 16.0 else ()):
            T = int(round(theta * n ** 1.5))
            w = weights(n)
            vals = []
            for k in range(reps):
                rng, seed = rng_for(5, n, theta, k)
                a = rng.standard_normal(T)
                z = a[None, :] + rng.standard_normal((n, T)) * math.sqrt(tau)
                u = z.sum(0)
                xs = np.where(u[None, :] < 0, np.maximum(z, 0), np.maximum(-z, 0)).sum(1)
                V = (np.abs(z).sum() - np.abs(u).sum()) / 2
                p = V * w / w.sum()
                d = p - xs
                Np = [i for i in range(n) if d[i] > 0]
                Nm = [i for i in range(n) if d[i] <= 0]
                Pi = sum(comp_cost(u, z[i]) for i in range(n))
                iNp = iota_cost(u, z[Np].sum(0))
                X, nb = best_partition(z, u, Nm)
                X = min(X, comp_cost(u, z[Nm].sum(0)))
                Im = sum(comp_cost(u, z[i]) for i in Nm) - iNp
                vals.append((max(iNp - X, 0.0) / Pi, -Im / Pi, nb, seed))
            g = np.array([v[0] for v in vals]); s = np.array([v[1] for v in vals])
            rows.append(dict(n=n, theta=theta, T=T, reps=reps, seeds=[v[3] for v in vals],
                             mean_Gamma_found_over_Pi=float(g.mean()), se=float(g.std(ddof=1) / math.sqrt(reps)),
                             times_sqrt_theta=float(g.mean() * math.sqrt(theta)),
                             times_sqrt_theta_n14=float(g.mean() * math.sqrt(theta) * n ** 0.25),
                             mean_minus_Im_over_Pi=float(s.mean()), mean_blocks=float(np.mean([v[2] for v in vals]))))
    return rows


def main():
    t0 = time.time()
    rec = dict(script="headroom_lower_bound.py", master_seed=SEED,
               seed_rule="numpy.random.default_rng([20261202, part, n, round(1000 theta), k])",
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    C = constants()
    times = {}
    s = time.time(); rec["K2"] = k2(C); times["K2"] = time.time() - s
    s = time.time(); rec["K3"] = k3(C); times["K3"] = time.time() - s
    s = time.time(); rec["K3b"] = k3b(C); times["K3b"] = time.time() - s
    s = time.time(); rec["K3c"] = k3c(); times["K3c"] = time.time() - s
    s = time.time(); summ, rows = k1(); rec["K1"] = dict(summary=summ, instances=rows); times["K1"] = time.time() - s
    s = time.time(); rec["K4"] = k4(C); times["K4"] = time.time() - s
    s = time.time(); rec["K5"] = k5(); times["K5"] = time.time() - s
    rec["seconds"] = dict(times, total=time.time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as f:
        json.dump(rec, f, indent=1, default=float)
        f.write("\n")
    print(json.dumps(dict(K1=summ, seconds=rec["seconds"]), indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
