"""exactness_refinements_checks.py: numerical checks of two refinements of the exactness results of Section 8 and
Appendix E (the limit constant n g(n) with three or more needs levels, and the approach of the tightness ratio to its
limit as markets are added at fixed membership).

Run from paper1a:   python code/checks/exactness_refinements_checks.py [--quick]
Reads nothing. Writes results/exactness-refinements/checks.json and prints a console summary. Master seed 20261202;
every block that draws random numbers uses numpy.random.default_rng([20261202, block, ...]) with fixed integers,
written into its record. Takes about four minutes on one core (--quick: about one minute).

The checks look for errors in the proofs. No statement rests on them.

K1  The limit constant with several needs levels [computed]. n g(n) = n E(1 - r_inf) as an exact sum over the
    multinomial law of the class counts, with r_inf from the closed form of Proposition 58(a) (prop:gnw(a)) restricted to
    upper sets (Lemma 135(b) (lem:binding-cuts(b))); for small n also with the minimum over every size t, and at a few profiles
    again with 40 digits (mpmath). Laws: two levels (the constant of Lemma 134(e) (lem:gn(e)), and an unequal share), three
    levels without an atom at the mean, and two laws with an atom at the mean (one symmetric, one skewed), at
    tau = 1/16 and tau = 1. The values are compared with the predicted limits and n^(-1/2) coefficients.
K2  The uniform expansion behind K1 [computed]: over every count vector of the good event, the largest of
    n |n(1 - r_inf) - V| with V the predicted max-form, at several n.
K3  The second-order coefficients c_r(w) and c_F(w) of the mean of r and of F at fixed membership [estimated]: relative
    covariances of four market statistics by Monte Carlo (batch means for the standard errors), benchmark
    tau = 1/16 with weights one and two, and the profiles of K4.
K4  The budget itself at a finite number of markets [estimated]: games of the model with the budget from the linear
    program of Definition 1 (def:budget) (HiGHS), the mean of T (r - r_inf - linear term) against c_r(w) and of
    T (F - F_inf - linear term) against c_F(w), at tau = 1 and, at n = 4, at tau = 1/16; and the profile with equal
    weights, sqrt(T) E r against its constant.
K5  The case-(b) margins of the profiles and the curvature gap of the limit pivot costs at n = 3 to 6 [computed].
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import gammaln

SEED = 20261202
VERSION = "1"
OUT = Path(__file__).resolve().parents[2] / "results" / "exactness-refinements" / "checks.json"
QUICK = "--quick" in sys.argv
PHI0 = 1.0 / math.sqrt(2.0 * math.pi)



def kap(s, tau):
    """kappa(s) = s + tau/2 - sqrt(s^2 + s tau), written without cancellation."""
    s = np.asarray(s, float)
    return (tau ** 2 / 4) / (s + tau / 2 + np.sqrt(s * s + s * tau))


def counts_all(n, m):
    if m == 1:
        return np.array([[n]])
    out = []
    for c0 in range(n + 1):
        rest = counts_all(n - c0, m - 1)
        out.append(np.hstack([np.full((rest.shape[0], 1), c0), rest]))
    return np.vstack(out)


def counts_band(n, q, width=12.0):
    """Count vectors of three classes within `width` standard deviations of the mean in the first two classes."""
    sd = [math.sqrt(n * qi * (1 - qi)) for qi in q]
    lo = [max(0, int(math.floor(n * qi - width * s))) for qi, s in zip(q, sd)]
    hi = [min(n, int(math.ceil(n * qi + width * s))) for qi, s in zip(q, sd)]
    a, b = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    a = a.ravel(); b = b.ravel(); c = n - a - b
    ok = (c >= lo[2]) & (c <= hi[2])
    return np.stack([a[ok], b[ok], c[ok]], 1)


def one_minus_r(C, lv, tau, all_sizes=False):
    """1 - r_inf for count vectors C (rows), levels lv in decreasing order. With all_sizes the minimum of
    Proposition 58(a) (prop:gnw(a)) runs over every size t (top-t sets), otherwise over the upper sets (ends of classes)."""
    C = np.asarray(C, float); lv = np.asarray(lv, float)
    n = C.sum(1)
    beta = math.sqrt(1 + tau) - 1
    W = C @ lv
    wbar = W / n
    mad = (C * np.abs(lv[None, :] - wbar[:, None])).sum(1) / (n * wbar)
    hn = beta * n - tau / 2 + kap(n, tau)
    g = lambda s: np.sqrt(1 + tau / s)
    Pi = tau / (g(n - 1) + g(n))
    F = np.ones_like(n)
    if all_sizes:
        nn = int(n[0])
        cuts = []
        for t in range(1, nn):
            Wt = np.zeros(len(C)); left = np.full(len(C), float(t))
            for j in range(len(lv)):
                take = np.minimum(C[:, j], left)
                Wt += take * lv[j]; left -= take
            cuts.append((np.full(len(C), float(t)), Wt))
    else:
        tc = np.cumsum(C, 1); Wc = np.cumsum(C * lv[None, :], 1)
        cuts = [(tc[:, j], Wc[:, j]) for j in range(len(lv) - 1)]
    for t, Wt in cuts:
        ok = (t > 0) & (t < n)
        tt = np.where(ok, t, 1)
        pi = Wt / W
        E = tau / 2 + kap(n, tau) - kap(tt, tau) - kap(n - tt, tau)
        D = beta * n * (pi - tt / n) + (tau / 2) * (1 - pi) + kap(n, tau) * pi - kap(tt, tau)
        adm = ok & (D > E)
        F = np.minimum(F, np.where(adm, E / np.where(adm, D, 1), np.inf))
    r = F * hn * mad / (2 * Pi)
    r = np.where((C > 0).sum(1) <= 1, 0.0, r)
    return 1 - r


def one_minus_r_mp(counts, lv, tau, dps=40):
    """The same quantity with mpmath at `dps` digits, straight from h(s) = s sqrt(1 + tau) - sqrt(s^2 + s tau)."""
    mp.mp.dps = dps
    tau = mp.mpf(tau)
    hh = lambda s: s * mp.sqrt(1 + tau) - mp.sqrt(s * s + s * tau)
    n = sum(counts)
    W = sum(c * mp.mpf(l) for c, l in zip(counts, lv)); wbar = W / n
    mad = sum(c * abs(mp.mpf(l) - wbar) for c, l in zip(counts, lv)) / (n * wbar)
    Pi = (n - 1) * hh(n) - n * hh(n - 1)
    F = mp.mpf(1); t = 0; Wt = mp.mpf(0)
    for c, l in zip(counts[:-1], lv[:-1]):
        t += c; Wt += c * mp.mpf(l)
        if 0 < t < n:
            E = hh(n) - hh(t) - hh(n - t); D = hh(n) * Wt / W - hh(t)
            if D > E:
                F = min(F, E / D)
    if sum(1 for c in counts if c > 0) <= 1:
        return mp.mpf(1)
    return 1 - F * hh(n) * mad / (2 * Pi)


def ngn(n, lv, q, tau, band=True):
    m = len(lv)
    C = counts_band(n, q) if (band and m == 3 and n > 200) else counts_all(n, m)
    lp = gammaln(n + 1) - gammaln(C + 1).sum(1) + (C * np.log(np.asarray(q))[None, :]).sum(1)
    p = np.exp(lp)
    return float(n * (p * one_minus_r(C, lv, tau)).sum()), float(p.sum())


def dfun(rho, pi, G, tau):
    beta = math.sqrt(1 + tau) - 1
    return (tau / 4) * (1 / rho + 1 / (1 - rho) - 1) + tau / (2 * beta) - tau / 2 + tau * (1 - pi) / (2 * beta * G)


def predicted(lv, q, tau, h=1.0):
    """The limit and, with an atom at the mean, the n^(-1/2) coefficient K of the note (Theorems A and B)."""
    lv = np.asarray(lv, float); q = np.asarray(q, float)
    mq = float((lv * q).sum()); a = lv - mq
    above = a > 1e-12; at = np.abs(a) <= 1e-12

    def dt(s, with_atom):
        s = s / s.sum(); wb = float((s * lv).sum())
        up = above | at if with_atom else above
        rho = s[up].sum(); pi = (s * lv)[up].sum() / wb
        return dfun(rho, pi, pi - rho, tau)
    if not at.any():
        return dict(limit=dt(q, False), K=0.0)
    i0 = int(np.argmax(at))
    dA = dt(q, False); dB = dt(q, True)
    sig = math.sqrt(float((q * a * a).sum())); lam3 = float((q * a ** 3).sum()) / sig ** 3
    Gs = float((q * np.maximum(a, 0)).sum()) / mq
    c = q[i0] / (mq * Gs)
    v = q * a
    e = 1e-6
    grad = ((dt(q + e * v, False) - dt(q - e * v, False)) - (dt(q + e * v, True) - dt(q - e * v, True))) / (2 * e)
    Dd = abs(dA - dB)
    win = Dd / 2 + sum(max(Dd - c * j * h, 0.0) for j in range(1, 100000))
    K = h * PHI0 / sig * win + lam3 * PHI0 / 6 * (dB - dA) + PHI0 / sig * grad
    return dict(limit=(dA + dB) / 2, dA=dA, dB=dB, K=K, K_lattice=h * PHI0 / sig * win,
                K_skew=lam3 * PHI0 / 6 * (dB - dA), K_gradient=PHI0 / sig * grad, c=c, sigma=sig, lambda3=lam3)


def vmax_form(C, lv, q, tau):
    """The predicted max-form V of n(1 - r_inf) on the good event, for three classes with the middle one at the mean."""
    C = np.asarray(C, float); lv = np.asarray(lv, float)
    n = C.sum(1); s = C / n[:, None]
    wb = s @ lv
    S = C @ (lv - (np.asarray(q) * lv).sum())
    out = []
    for withB in (False, True):
        up = np.array([True, withB, False])
        rho = s[:, up].sum(1); pi = (s[:, up] * lv[up]).sum(1) / wb
        out.append((rho, pi, pi - rho))
    (rA, pA, GA), (rB, pB, GB) = out
    Gs = np.maximum(GA, GB)
    dA = dfun(rA, pA, GA, tau); dB = dfun(rB, pB, GB, tau)
    c = s[:, 1] / (wb * Gs)
    return np.maximum(dA - c * np.maximum(-S, 0), dB - c * np.maximum(S, 0)) * 1.0 + 0 * n, S


def block_K():
    laws = [("two levels {1,2}, shares 1/2", [2, 1], [0.5, 0.5]),
            ("two levels {1,2}, share 0.3 of weight 2", [2, 1], [0.3, 0.7]),
            ("{1,2,4}, equal shares (no atom at the mean)", [4, 2, 1], [1 / 3] * 3),
            ("{1,2,3}, equal shares (atom at the mean)", [3, 2, 1], [1 / 3] * 3),
            ("{1,2,4}, shares (1/4,1/4,1/2) (atom at the mean, skewed)", [4, 2, 1], [0.25, 0.25, 0.5])]
    sizes = [25, 50, 100, 200, 400, 800, 1600, 3200] + ([] if QUICK else [6400, 12800, 25600])
    res = []
    for tau in (1 / 16, 1.0):
        for name, lv, q in laws:
            pr = predicted(lv, q, tau)
            rows = []
            for n in sizes:
                if len(lv) == 2 and n > 3200:
                    continue
                v, ps = ngn(n, lv, q, tau)
                resid = v - pr["limit"] - pr["K"] / math.sqrt(n)
                rows.append(dict(n=n, n_g_n=v, prob_mass=ps, scaled_dev=(v - pr["limit"]) * math.sqrt(n),
                                 n_times_residual=n * resid))
            res.append(dict(tau=tau, law=name, levels=lv, shares=q, prediction=pr, rows=rows))
            last = rows[-1]
            print("K1 tau=%-6g %-58s limit %.6f K %+.5f | n=%d n g(n)=%.6f n*resid=%+.3f" % (
                tau, name, pr["limit"], pr["K"], last["n"], last["n_g_n"], last["n_times_residual"]), flush=True)
    worst_sizes = 0.0
    for lv, q in [([4, 2, 1], [1 / 3] * 3), ([3, 2, 1], [1 / 3] * 3), ([5, 3, 2, 1], [0.25] * 4)]:
        for n in (5, 9, 17, 33):
            C = counts_all(n, len(lv))
            for tau in (1 / 16, 1.0):
                d = np.abs(one_minus_r(C, lv, tau) - one_minus_r(C, lv, tau, all_sizes=True)).max()
                worst_sizes = max(worst_sizes, float(d))
    rng = np.random.default_rng([SEED, 1])
    worst_mp = 0.0
    for _ in range(40):
        n = int(rng.integers(3, 3000)); tau = float(rng.choice([1 / 16, 1.0]))
        cnt = rng.multinomial(n, [1 / 3] * 3)
        lv = [3, 2, 1] if rng.random() < 0.5 else [4, 2, 1]
        a = float(one_minus_r(cnt[None, :], lv, tau)[0]); b = one_minus_r_mp(list(map(int, cnt)), lv, tau)
        worst_mp = max(worst_mp, abs(n * (a - float(b))))
    print("K1 cross-checks: max |difference| upper sets vs every size %.2e; max n|float - 40 digits| %.2e" % (
        worst_sizes, worst_mp), flush=True)
    k2 = []
    for lv, q in [([3, 2, 1], [1 / 3] * 3), ([4, 2, 1], [0.25, 0.25, 0.5])]:
        for tau in (1 / 16, 1.0):
            for n in (400, 1600, 6400):
                C = counts_band(n, q, width=4.0)
                one = one_minus_r(C, lv, tau)
                V, S = vmax_form(C, lv, q, tau)
                dev = n * np.abs(n * one - V)
                k2.append(dict(levels=lv, shares=q, tau=tau, n=n, profiles=int(len(C)), max_n_dev=float(dev.max())))
            print("K2 levels %s shares %s tau=%g: max n|n(1-r) - V| over the band = %s" % (
                lv, [round(x, 3) for x in q], tau, ", ".join("%.2f" % d["max_n_dev"] for d in k2[-3:])), flush=True)
    return dict(laws=res, cross_check_all_sizes=worst_sizes, cross_check_40_digits_scaled=worst_mp,
                uniform_expansion=k2, seed=[SEED, 1])



def hval(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) * PHI0


def limits_profile(n, k, tau):
    W = 2 * k + (n - k); pi = 2 * k / W
    mu = np.array([hval(n, tau), hval(k, tau), hval(n - k, tau), hval(n, tau) * k / n, n * hval(n - 1, tau)])
    E = mu[0] - mu[1] - mu[2]; D = mu[0] * pi - mu[1]
    caseb = abs(mu[0] * (1 - pi) - mu[2]) < 1e-12 * mu[0]
    F = E / D if (D > E and mu[0] * (1 - pi) - mu[2] < 0) else 1.0
    r = F * (mu[0] * pi - mu[3]) / ((n - 1) * mu[0] - mu[4])
    return mu, pi, F, r, caseb


FORMS = lambda n, pi: np.array([[1, -1, -1, 0, 0], [pi, 0, 0, -1, 0], [pi, -1, 0, 0, 0], [n - 1, 0, 0, 0, -1]], float)


def market_stats(rng, n, k, tau, M):
    """(v(N), v(H), v(N minus H), sum of the market split over H, sum_i v(N minus i)) in M markets."""
    a = rng.standard_normal(M)
    z = a[:, None] + math.sqrt(tau) * rng.standard_normal((M, n))
    az = np.abs(z); ZN = z.sum(1); AN = az.sum(1)
    ZH = z[:, :k].sum(1); AH = az[:, :k].sum(1)
    return np.stack([(AN - np.abs(ZN)) / 2, (AH - np.abs(ZH)) / 2, (AN - AH - np.abs(ZN - ZH)) / 2,
                     (AH - np.sign(ZN) * ZH) / 2, ((n - 1) * AN - np.abs(ZN[:, None] - z).sum(1)) / 2], 1)


def second_order(n, k, tau, M, seed, batches=20):
    rng = np.random.default_rng(seed)
    mu, pi, F, r, caseb = limits_profile(n, k, tau)
    A = FORMS(n, pi); fmu = A @ mu
    vals = []
    per = M // batches
    for _ in range(batches):
        S2 = np.zeros((4, 4)); left = per
        while left > 0:
            m = min(200000, left); left -= m
            Y = (market_stats(rng, n, k, tau, m) - mu) @ A.T / fmu
            S2 += Y.T @ Y
        C = S2 / per
        if F < 1:
            cr = r * (C[2, 2] + C[3, 3] + C[0, 1] - C[0, 2] - C[0, 3] - C[1, 2] - C[1, 3] + C[2, 3])
            cF = F * (C[2, 2] - C[0, 2])
        else:
            cr = r * (C[3, 3] - C[1, 3]); cF = 0.0
        vals.append((cr, cF))
    vals = np.array(vals)
    return dict(n=n, k=k, tau=tau, F_inf=F, r_inf=r, case_b=bool(caseb), c_r=float(vals[:, 0].mean()),
                c_r_se=float(vals[:, 0].std(ddof=1) / math.sqrt(batches)), c_F=float(vals[:, 1].mean()),
                c_F_se=float(vals[:, 1].std(ddof=1) / math.sqrt(batches)), markets=per * batches, seed=list(seed))


def block_C3():
    out = []
    tau = 1 / 16
    nlist = [4, 5, 6, 8] if QUICK else [4, 5, 6, 8, 10, 12]
    M = 1_000_000 if QUICK else 4_000_000
    for n in nlist:
        tot = 0.0; tot_var = 0.0; rows = []
        for k in range(1, n):
            d = second_order(n, k, tau, M, [SEED, 3, n, k])
            w = math.comb(n, k) / 2 ** n
            tot += w * d["c_r"]; tot_var += (w * d["c_r_se"]) ** 2
            rows.append(d)
        out.append(dict(n=n, tau=tau, profiles=rows, cbar=tot, cbar_se=math.sqrt(tot_var)))
        print("K3 tau=1/16 n=%2d  cbar_n = sum_k P(k) c_r(k) = %.3f (se %.3f); c_r by k: %s" % (
            n, tot, math.sqrt(tot_var), ", ".join("%.2f" % d["c_r"] for d in rows)), flush=True)
    return out


def coalitions(n):
    return [[i for i in range(n) if m >> i & 1] for m in range(1, 2 ** n - 1)]


def lp_budget(vT, pT, n, coal):
    """F of Definition 1 (def:budget): the largest alpha with a stable anchor whose mix with the target is stable
    (variables r' = (1 - alpha) r and alpha)."""
    rows = []; b = []
    for S, vS in zip(coal, vT):
        ind = np.zeros(n); ind[S] = 1
        rows.append(np.r_[-ind, -vS]); b.append(-vS)
        rows.append(np.r_[-ind, -pT[S].sum()]); b.append(-vS)
    V = pT.sum()
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(rows), b_ub=np.array(b),
                  A_eq=np.r_[np.ones(n), V][None, :], b_eq=[V], bounds=[(None, None)] * n + [(0, 1)],
                  method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    assert res.status == 0, res.message
    return float(res.x[-1])


def game(rng, n, k, tau, T, coal, w):
    v = np.zeros(len(coal)); xi = np.zeros(n); V = 0.0; vNi = np.zeros(n); left = T
    while left > 0:
        m = min(250000, left); left -= m
        a = rng.standard_normal(m)
        z = a[:, None] + math.sqrt(tau) * rng.standard_normal((m, n))
        az = np.abs(z); ZN = z.sum(1); AN = az.sum(1)
        for j, S in enumerate(coal):
            v[j] += ((az[:, S].sum(1) - np.abs(z[:, S].sum(1))) / 2).sum()
        V += ((AN - np.abs(ZN)) / 2).sum()
        xi += ((az - np.sign(ZN)[:, None] * z) / 2).sum(0)
        for i in range(n):
            vNi[i] += ((AN - az[:, i] - np.abs(ZN - z[:, i])) / 2).sum()
    vT, VT, xiT, vNiT = v / T, V / T, xi / T, vNi / T
    pT = VT * w / w.sum()
    F = lp_budget(vT, pT, n, coal)
    P = (n - 1) * VT - vNiT.sum()
    r = F * np.abs(pT - xiT).sum() / (2 * P)
    if 0 < k < n:
        X = np.array([VT, vT[coal.index(list(range(k)))], vT[coal.index(list(range(k, n)))], xiT[:k].sum(), vNiT.sum()])
    else:
        X = None
    return F, r, X


def block_C4():
    out = []
    cells = [(3, 2, 1.0, [1000, 4000, 16000], 2000), (4, 3, 1.0, [1000, 4000, 16000], 2000),
             (4, 1, 1.0, [100000, 400000], 300),
             (4, 1, 1 / 16, [8000], 1000), (4, 2, 1 / 16, [8000], 1000), (4, 3, 1 / 16, [8000], 1000)]
    if QUICK:
        cells = [(3, 2, 1.0, [4000], 500), (4, 3, 1.0, [4000], 500)]
    for n, k, tau, Ts, reps in cells:
        coal = coalitions(n); w = np.r_[np.full(k, 2.0), np.ones(n - k)]
        so = second_order(n, k, tau, 4_000_000, [SEED, 4, n, k])
        mu, pi, F0, r0, _ = limits_profile(n, k, tau)
        A = FORMS(n, pi); fmu = A @ mu
        sig = np.array([1, 1, -1, -1.0]) if F0 < 1 else np.array([0, 1, 0, -1.0])
        gr = r0 * (sig / fmu) @ A
        gF = F0 * (np.array([1, 0, -1, 0.0]) / fmu) @ A if F0 < 1 else np.zeros(5)
        rows = []
        for T in Ts:
            rng = np.random.default_rng([SEED, 5, n, k, T])
            vr, vf, at1 = [], [], 0
            t0 = time.time()
            for _ in range(reps):
                F, r, X = game(rng, n, k, tau, T, coal, w)
                vr.append(T * (r - r0 - gr @ (X - mu))); vf.append(T * (F - F0 - gF @ (X - mu))); at1 += F >= 1 - 1e-9
            vr = np.array(vr); vf = np.array(vf)
            rows.append(dict(T=T, reps=reps, mean_T_r=float(vr.mean()), se_T_r=float(vr.std(ddof=1) / math.sqrt(reps)),
                             mean_T_F=float(vf.mean()), se_T_F=float(vf.std(ddof=1) / math.sqrt(reps)),
                             share_F_one=at1 / reps, seconds=round(time.time() - t0, 1), seed=[SEED, 5, n, k, T]))
            print("K4 n=%d k=%d tau=%g T=%7d: T(E r - r_inf) = %.3f (se %.3f) vs c_r %.3f (se %.3f); "
                  "T(E F - F_inf) = %.3f (se %.3f) vs c_F %.3f" % (n, k, tau, T, rows[-1]["mean_T_r"], rows[-1]["se_T_r"],
                                                                   so["c_r"], so["c_r_se"], rows[-1]["mean_T_F"],
                                                                   rows[-1]["se_T_F"], so["c_F"]), flush=True)
        out.append(dict(n=n, k=k, tau=tau, F_inf=F0, r_inf=r0, second_order=so, rows=rows))
    eq = []
    for n, tau in ([(4, 1.0)] if QUICK else [(4, 1.0), (5, 1 / 16)]):
        rng = np.random.default_rng([SEED, 6, n])
        X = market_stats(rng, n, 1, tau, 4_000_000)
        s_n = float(np.std(X[:, 0] / n - X[:, 3]))
        Pibar = (n - 1) * hval(n, tau) - n * hval(n - 1, tau)
        const = n * s_n / (math.sqrt(2 * math.pi) * Pibar)
        coal = coalitions(n); w = np.ones(n); rows = []
        for T in ([1000] if QUICK else [250, 1000, 4000]):
            rng = np.random.default_rng([SEED, 7, n, T])
            reps = 400 if QUICK else 1500
            vals = np.array([math.sqrt(T) * game(rng, n, 0, tau, T, coal, w)[1] for _ in range(reps)])
            rows.append(dict(T=T, reps=reps, mean_sqrtT_r=float(vals.mean()),
                             se=float(vals.std(ddof=1) / math.sqrt(reps)), seed=[SEED, 7, n, T]))
            print("K4 equal weights n=%d tau=%g T=%5d: sqrt(T) E r = %.4f (se %.4f) vs n s_n/(sqrt(2 pi) Pi) = %.4f" % (
                n, tau, T, rows[-1]["mean_sqrtT_r"], rows[-1]["se"], const), flush=True)
        eq.append(dict(n=n, tau=tau, s_n=s_n, constant=const, rows=rows, seed_s_n=[SEED, 6, n]))
    return dict(cells=out, equal_weights=eq)


def block_C5():
    """Two sizes that govern the radius of the local closed form: the case-(b) margin of each profile,
    (pbar(N_hi) - (h(n) - h(n - k)))/h(n) (zero exactly in case (b); negative means F_inf = 1), and the curvature gap
    Upsilon_2 = 2 f_inf(1) - f_inf(2) of the limit pivot costs f_inf(a) = (n - a) h(n)/n - h(n - a) [computed]."""
    out = []
    for tau in (1 / 16, 1.0):
        for n in (3, 4, 5, 6):
            hn = hval(n, tau)
            fi = lambda a_: (n - a_) * hn / n - hval(n - a_, tau)
            ups2 = 2 * fi(1) - fi(2)
            for k in range(1, n):
                marg = (hn * 2 * k / (n + k) - (hn - hval(n - k, tau))) / hn
                out.append(dict(tau=tau, n=n, k=k, case_b_margin=marg, upsilon_2=ups2, f_inf_1=fi(1)))
    for d in out:
        if d["n"] == 4:
            print("K5 tau=%g n=4 k=%d: case-(b) margin %.3e, Upsilon_2 %.3e, f_inf(1) %.3e" % (
                d["tau"], d["k"], d["case_b_margin"], d["upsilon_2"], d["f_inf_1"]), flush=True)
    return out


def main():
    t0 = time.time()
    rec = dict(script="code/checks/exactness_refinements_checks.py", version=VERSION, master_seed=SEED, quick=QUICK,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               mpmath=mp.__version__)
    rec["K1_K2"] = block_K()
    rec["K3"] = block_C3()
    rec["K4"] = block_C4()
    rec["K5"] = block_C5()
    rec["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print("wrote %s in %.0f s" % (OUT, rec["seconds"]))


if __name__ == "__main__":
    main()
