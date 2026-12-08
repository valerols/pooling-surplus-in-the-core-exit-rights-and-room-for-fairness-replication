"""Independent recomputation of the constants and numbers of the exactness refinements.

What it computes (model of Lemma 133 (lem:fixedn) of Paper 1A: n members, positions z_it = a_t + eps_it,
a_t ~ N(0, 1), eps_it ~ N(0, tau), price gap one, no storage, needs-based target):

  R1  the limit constants d_Q (no atom at the mean) and d_A, d_B, K_Q (atom at the mean, lattice levels),
      with the three parts of K_Q (lattice, skewness, gradient); the gradient is a central difference
      in 50-digit arithmetic (mpmath);
  R2  n g(n) as an exact multinomial sum of 1 - r_inf over the class counts (counts within 12 standard
      deviations of the mean; the kept probability mass is printed), with r_inf from the closed form of
      Proposition 58(a) (prop:gnw(a)); cross-checked against the minimum over every size t for small n and against
      a 40-digit evaluation at a few profiles; two further laws (span 2, and a strongly skewed law) are added;
  index  Lemma F on an exactly computable case: a = Exp(1) - 1, A = Gamma(T) - T; the deviations
      sqrt(T) (E|A| - sqrt(2T/pi)) and E[A|A|]/sqrt(T) are printed (the lemma says both stay bounded);
  R4  the second-order constants c_r(w), c_F(w) of the regular profiles (relative covariances of four market
      statistics, Monte Carlo over simulated markets, standard errors from 20 batches), cbar_4 at tau = 1/16
      with weights {1, 2} uniform, the kink coefficient n s_n / (sqrt(2 pi) Pibar) for equal weights,
      and b_inf at n = 4.

Run: python exactness_refinements_recheck.py   (about ten minutes on one core)
Reads nothing. Writes recheck.json and recheck-console.txt next to this script.
Seeds: master seed 20261203; R4 draws use numpy SeedSequence([20261203, 4, n, k, tau_code]).
"""
import json
import math
import os
import sys
import time

import mpmath as mp
import numpy as np
from scipy.special import gammaln

MASTER = 20261203
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def kappa(s, tau):
    s = np.asarray(s, dtype=float)
    return (tau * tau / 4.0) / (s + tau / 2.0 + np.sqrt(s * s + s * tau))


def h(s, tau):
    beta = math.sqrt(1 + tau) - 1
    return beta * np.asarray(s, float) - tau / 2.0 + kappa(s, tau)


def r_inf_upper(counts, levels, tau):
    """r_inf for an array of class-count vectors (rows), levels in decreasing order.
    Minimum over the upper sets ending a class (Lemma 135(b) (lem:binding-cuts(b)))."""
    counts = np.asarray(counts, float)
    lv = np.asarray(levels, float)
    n = counts.sum(axis=1)
    W = counts @ lv
    wbar = W / n
    beta = math.sqrt(1 + tau) - 1
    hn = h(n, tau)
    Lbar = hn * (counts * np.abs(lv[None, :] - wbar[:, None])).sum(axis=1) / W
    Pibar = tau / (np.sqrt(1 + tau / (n - 1)) + np.sqrt(1 + tau / n))
    F = np.ones_like(n)
    m = len(lv)
    t = np.zeros_like(n)
    wU = np.zeros_like(n)
    for k in range(m - 1):
        t = t + counts[:, k]
        wU = wU + counts[:, k] * lv[k]
        ok = (t >= 1) & (t <= n - 1)
        tt = np.where(ok, t, 1.0)
        E = tau / 2 + kappa(n, tau) - kappa(tt, tau) - kappa(n - tt, tau)
        piU = wU / W
        D = beta * (n * piU - tt) + (kappa(n, tau) - tau / 2) * piU + tau / 2 - kappa(tt, tau)
        adm = ok & (D > E)
        ratio = np.where(adm, E / np.where(adm, D, 1.0), np.inf)
        F = np.minimum(F, ratio)
    r = F * Lbar / (2 * Pibar)
    return np.where(Lbar > 0, r, 0.0)


def r_inf_all_sizes(weights, tau):
    """r_inf by Proposition 58(a) (prop:gnw(a)): minimum over every size t (exact h, numpy)."""
    w = np.sort(np.asarray(weights, float))[::-1]
    n = len(w)
    W = w.sum()
    hn = float(h(n, tau))
    F = 1.0
    for t in range(1, n):
        Pt = hn * w[:t].sum() / W
        num = hn - float(h(n - t, tau)) - float(h(t, tau))
        den = Pt - float(h(t, tau))
        if Pt > hn - float(h(n - t, tau)):
            F = min(F, num / den)
    Lbar = hn * np.abs(w / W - 1.0 / n).sum()
    Pibar = (n - 1) * hn - n * float(h(n - 1, tau))
    return F * Lbar / (2 * Pibar)


def r_inf_mp(counts, levels, tau, dps=40):
    with mp.workdps(dps):
        tau = mp.mpf(tau)
        B = mp.sqrt(1 + tau)
        H = lambda s: s * B - mp.sqrt(s * s + s * tau)
        n = sum(counts)
        W = sum(c * mp.mpf(l) for c, l in zip(counts, levels))
        hn = H(n)
        F = mp.mpf(1)
        t = 0
        wU = mp.mpf(0)
        for k in range(len(levels) - 1):
            t += counts[k]
            wU += counts[k] * mp.mpf(levels[k])
            if 1 <= t <= n - 1:
                Pt = hn * wU / W
                if Pt > hn - H(n - t):
                    F = min(F, (hn - H(n - t) - H(t)) / (Pt - H(t)))
        Lbar = hn * sum(c * abs(mp.mpf(l) * n / W - 1) for c, l in zip(counts, levels)) / n
        Pibar = (n - 1) * hn - n * H(n - 1)
        return F * Lbar / (2 * Pibar)


def constants(levels, q, tau):
    """d_Q (no atom) or d_A, d_B, K_Q (atom at the mean) from the statements of Theorems A and B."""
    mp.mp.dps = 50
    lv = [mp.mpf(x) for x in levels]
    q = [mp.mpf(x) for x in q]
    tau = mp.mpf(tau)
    beta = mp.sqrt(1 + tau) - 1
    m = sum(a * b for a, b in zip(q, lv))
    tol = mp.mpf(10) ** -30
    if any(abs(b - m) < mp.mpf(10) ** -12 for b in lv):
        m = mp.nint(m)
    above = [j for j in range(len(lv)) if lv[j] - m > tol]
    at = [j for j in range(len(lv)) if abs(lv[j] - m) <= tol]

    def dX(s, cls):
        wb = sum(a * b for a, b in zip(s, lv))
        rho = sum(s[j] for j in cls)
        pi = sum(s[j] * lv[j] for j in cls) / wb
        G = pi - rho
        return (tau / 4) * (1 / rho + 1 / (1 - rho) - 1) + tau / (2 * beta) - tau / 2 + tau * (1 - pi) / (2 * beta * G)

    mad = sum(a * abs(b - m) for a, b in zip(q, lv)) / m
    if not at:
        return {"d_Q": float(dX(q, above)), "mean": float(m), "MAD": float(mad)}
    j0 = at[0]
    A = above
    Bc = above + [j0]
    dA, dB = dX(q, A), dX(q, Bc)
    sigma = mp.sqrt(sum(a * (b - m) ** 2 for a, b in zip(q, lv)))
    lam3 = sum(a * (b - m) ** 3 for a, b in zip(q, lv)) / sigma ** 3
    devs = [b - m for b in lv if b != m]
    from math import gcd
    hh = 0
    for d in devs:
        hh = gcd(hh, int(abs(d)))
    hh = mp.mpf(hh)
    GQ = mad / 2
    c = q[j0] / (m * GQ)
    Delta = dA - dB
    phi0 = 1 / mp.sqrt(2 * mp.pi)
    ssum = mp.mpf(0)
    N = 1
    while abs(Delta) - c * N * hh > 0:
        ssum += abs(Delta) - c * N * hh
        N += 1
    K_lat = (hh * phi0 / sigma) * (abs(Delta) / 2 + ssum)
    K_skew = (lam3 * phi0 / 6) * (dB - dA)
    v = [a * (b - m) for a, b in zip(q, lv)]
    eps = mp.mpf(10) ** -15
    f = lambda e: dX([qq + e * vv for qq, vv in zip(q, v)], A) - dX([qq + e * vv for qq, vv in zip(q, v)], Bc)
    Dv = (f(eps) - f(-eps)) / (2 * eps)
    K_grad = (phi0 / sigma) * Dv
    K = K_lat + K_skew + K_grad
    return {"d_A": float(dA), "d_B": float(dB), "limit": float((dA + dB) / 2), "K_Q": float(K),
            "K_lattice": float(K_lat), "K_skew": float(K_skew), "K_gradient": float(K_grad),
            "c": float(c), "h": float(hh), "sigma": float(sigma), "lambda3": float(lam3), "mean": float(m)}


def n_g_n(levels, q, tau, n, width=12.0):
    q = np.asarray(q, float)
    m = len(q)
    assert m == 3
    sd = np.sqrt(n * q * (1 - q))
    lo0 = max(0, int(math.floor(n * q[0] - width * sd[0])))
    hi0 = min(n, int(math.ceil(n * q[0] + width * sd[0])))
    lo1 = max(0, int(math.floor(n * q[1] - width * sd[1])))
    hi1 = min(n, int(math.ceil(n * q[1] + width * sd[1])))
    a = np.arange(lo0, hi0 + 1)
    b = np.arange(lo1, hi1 + 1)
    A, Bm = np.meshgrid(a, b, indexing="ij")
    A = A.ravel()
    Bm = Bm.ravel()
    C = n - A - Bm
    keep = C >= 0
    A, Bm, C = A[keep], Bm[keep], C[keep]
    logp = (gammaln(n + 1) - gammaln(A + 1) - gammaln(Bm + 1) - gammaln(C + 1)
            + A * math.log(q[0]) + Bm * math.log(q[1]) + C * math.log(q[2]))
    p = np.exp(logp)
    counts = np.stack([A, Bm, C], axis=1)
    r = r_inf_upper(counts, levels, tau)
    mass = p.sum()
    return n * float((p * (1 - r)).sum() + (1 - mass)), float(mass)


def lemma_f_gamma(T):
    mp.mp.dps = 40
    T = mp.mpf(T)
    EabsA = 2 * mp.exp(T * mp.log(T) - T - mp.loggamma(T))
    devF1 = mp.sqrt(T) * (EabsA - mp.sqrt(2 * T / mp.pi))
    P = lambda k: mp.gammainc(T + k, 0, T, regularized=True) * mp.gamma(T + k) / mp.gamma(T)
    EA2neg = P(2) - 2 * T * P(1) + T * T * P(0)
    EAabsA = T - 2 * EA2neg
    return float(devF1), float(EAabsA / mp.sqrt(T))


def coalitions(n):
    return [S for S in range(1, 2 ** n)]


def market_block(rng, n, tau, size):
    z = rng.standard_normal((size, 1)) + math.sqrt(tau) * rng.standard_normal((size, n))
    zp = np.maximum(z, 0)
    zm = np.maximum(-z, 0)
    vals = {}
    for S in coalitions(n):
        idx = [i for i in range(n) if S >> i & 1]
        vals[S] = np.minimum(zp[:, idx].sum(1), zm[:, idx].sum(1))
    full = 2 ** n - 1
    short = zp.sum(1) < zm.sum(1)
    xi = np.where(short[:, None], zp, zm)
    return vals, xi, full


def hs(s, tau):
    return float(h(s, tau)) / math.sqrt(2 * math.pi) if s > 0 else 0.0


def regular_constants(n, k, tau, markets=4_000_000, batches=20, tau_code=0):
    """c_r(w), c_F(w) of Theorem C for the profile with k members of weight 2, n - k of weight 1."""
    w = np.array([2.0] * k + [1.0] * (n - k))
    W = w.sum()
    hn = hs(n, tau)
    F = 1.0
    Qt = None
    for t in range(1, n):
        Pt = hn * w[:t].sum() / W
        if Pt > hn - hs(n - t, tau):
            ratio = (hn - hs(n - t, tau) - hs(t, tau)) / (Pt - hs(t, tau))
            if ratio < F:
                F, Qt = ratio, t
    Lbar = hn * np.abs(w / W - 1 / n).sum()
    Pibar = (n - 1) * hn - n * hs(n - 1, tau)
    rinf = F * Lbar / (2 * Pibar)
    sgn = np.sign(w / W - 1 / n)
    ss = np.random.SeedSequence([MASTER, 4, n, k, tau_code])
    rng = np.random.default_rng(ss)
    per = markets // batches
    cr_b, cF_b = [], []
    for _ in range(batches):
        vals, xi, full = market_block(rng, n, tau, per)
        vN = vals[full]
        J = (sgn[None, :] * (vN[:, None] * w[None, :] / W - xi)).sum(1)
        P = (n - 1) * vN - sum(vals[full ^ (1 << i)] for i in range(n))
        eJ = J / Lbar - 1
        eP = P / Pibar - 1
        if Qt is not None:
            Qmask = (1 << Qt) - 1
            EQ = vN - vals[Qmask] - vals[full ^ Qmask]
            DQ = vN * w[:Qt].sum() / W - vals[Qmask]
            eE = EQ / (hn - hs(Qt, tau) - hs(n - Qt, tau)) - 1
            eD = DQ / (hn * w[:Qt].sum() / W - hs(Qt, tau)) - 1
            M = np.cov(np.stack([eE, eJ, eD, eP]))
            VD, VP = M[2, 2], M[3, 3]
            cr = rinf * (VD + VP + M[0, 1] - M[0, 2] - M[0, 3] - M[1, 2] - M[1, 3] + M[2, 3])
            cF = F * (VD - M[0, 2])
        else:
            M = np.cov(np.stack([eJ, eP]))
            cr = rinf * (M[1, 1] - M[0, 1])
            cF = 0.0
        cr_b.append(cr)
        cF_b.append(cF)
    cr_b, cF_b = np.array(cr_b), np.array(cF_b)
    return {"n": n, "k": k, "tau": tau, "F_inf": F, "r_inf": rinf,
            "c_r": float(cr_b.mean()), "c_r_se": float(cr_b.std(ddof=1) / math.sqrt(batches)),
            "c_F": float(cF_b.mean()), "c_F_se": float(cF_b.std(ddof=1) / math.sqrt(batches)),
            "markets": markets, "seed": [MASTER, 4, n, k, tau_code]}


def kink_coefficient(n, tau, markets=4_000_000, tau_code=0):
    rng = np.random.default_rng(np.random.SeedSequence([MASTER, 5, n, tau_code]))
    acc = []
    for _ in range(20):
        vals, xi, full = market_block(rng, n, tau, markets // 20)
        acc.append(np.var(xi[:, 0] - vals[full] / n, ddof=1))
    s_n = math.sqrt(float(np.mean(acc)))
    Pibar = (n - 1) * hs(n, tau) - n * hs(n - 1, tau)
    return s_n, n * s_n / (math.sqrt(2 * math.pi) * Pibar)


def main():
    t0 = time.time()
    res = {"master_seed": MASTER, "python": sys.version.split()[0], "numpy": np.__version__,
           "mpmath": mp.__version__}
    laws = [
        ("{1,2,4} equal", [4, 2, 1], [1 / 3, 1 / 3, 1 / 3]),
        ("{1,2,3} equal", [3, 2, 1], [1 / 3, 1 / 3, 1 / 3]),
        ("{1,2,4} P(4)=P(2)=1/4", [4, 2, 1], [0.25, 0.25, 0.5]),
        ("{1,3,5} (0.3,0.4,0.3), span 2", [5, 3, 1], [0.3, 0.4, 0.3]),
        ("{1,2,5} P(5)=P(2)=0.2, skewed", [5, 2, 1], [0.2, 0.2, 0.6]),
    ]
    res["R1"] = {}
    res["R2"] = {}
    for tau in (1 / 16, 1.0):
        for name, lv, q in laws:
            qq = [mp.mpf(1) / 3] * 3 if "equal" in name else [mp.mpf(x) for x in q]
            if "skewed" in name and lv == [5, 2, 1]:
                qq = [mp.mpf(1) / 5, mp.mpf(1) / 5, mp.mpf(3) / 5]
            cst = constants(lv, qq, tau)
            key = f"tau={tau:g} {name}"
            res["R1"][key] = cst
            say("R1", key, json.dumps({a: round(b, 6) for a, b in cst.items()}))
            lim = cst.get("limit", cst.get("d_Q"))
            K = cst.get("K_Q", 0.0)
            rows = []
            for n in (100, 400, 1600, 6400, 25600):
                ng, mass = n_g_n(lv, q, tau, n)
                rows.append({"n": n, "n_g_n": ng, "mass": mass,
                             "sqrt_n_dev": (ng - lim) * math.sqrt(n),
                             "n_resid": n * (ng - lim - K / math.sqrt(n))})
                say(f"R2 {key} n={n:6d} n g(n)={ng:.6f} mass={mass:.12f} "
                    f"sqrt(n)(ng-lim)={(ng - lim) * math.sqrt(n):+.4f} n*resid={n * (ng - lim - K / math.sqrt(n)):+.3f}")
            res["R2"][key] = rows
    rng = np.random.default_rng(np.random.SeedSequence([MASTER, 2]))
    worst_sizes = 0.0
    for tau in (1 / 16, 1.0):
        for n in (5, 9, 17, 33):
            for _ in range(40):
                lv = [5, 2, 1]
                c = rng.multinomial(n, [0.3, 0.3, 0.4])
                wts = sum([[l] * int(cc) for l, cc in zip(lv, c)], [])
                a = r_inf_all_sizes(wts, tau)
                b = float(r_inf_upper(c[None, :], lv, tau)[0])
                worst_sizes = max(worst_sizes, abs(a - b))
    worst_mp = 0.0
    for tau in (1 / 16, 1.0):
        for n in (50, 400, 3000):
            for _ in range(5):
                c = rng.multinomial(n, [1 / 3, 1 / 3, 1 / 3])
                a = float(r_inf_upper(c[None, :], [3, 2, 1], tau)[0])
                b = float(r_inf_mp([int(x) for x in c], [3, 2, 1], tau))
                worst_mp = max(worst_mp, n * abs(a - b))
    res["R2_crosscheck"] = {"max_abs_upper_vs_all_sizes": worst_sizes, "max_n_abs_float_vs_40_digits": worst_mp}
    say(f"R2 cross-checks: upper sets vs every size {worst_sizes:.2e}; n|float - 40 digits| {worst_mp:.2e}")
    res["R3"] = []
    for T in (10, 100, 1000, 10000, 100000):
        a, b = lemma_f_gamma(T)
        res["R3"].append({"T": T, "sqrtT_dev_EabsA": a, "E_A_absA_over_sqrtT": b})
        say(f"Index T={T:6d} sqrt(T)(E|A| - sqrt(2T/pi)) = {a:+.6f}   E[A|A|]/sqrt(T) = {b:+.6f}")
    res["R4"] = []
    pk = {}
    for (n, k, tau, code) in [(4, 1, 1 / 16, 16), (4, 2, 1 / 16, 16), (4, 3, 1 / 16, 16),
                              (3, 2, 1.0, 1), (4, 3, 1.0, 1), (4, 1, 1.0, 1)]:
        rr = regular_constants(n, k, tau, tau_code=code)
        res["R4"].append(rr)
        pk[(n, k, tau)] = rr
        say(f"R4 n={n} k={k} tau={tau:g}: F_inf={rr['F_inf']:.4f} r_inf={rr['r_inf']:.4f} "
            f"c_r={rr['c_r']:+.3f} (se {rr['c_r_se']:.3f}) c_F={rr['c_F']:+.3f} (se {rr['c_F_se']:.3f})")
    for (n, k, tau, code) in [(4, 2, 1 / 16, 1016), (4, 3, 1 / 16, 1016)]:
        rr = regular_constants(n, k, tau, markets=16_000_000, tau_code=code)
        res["R4"].append(rr)
        say(f"R4 (16e6 markets) n={n} k={k} tau={tau:g}: c_r={rr['c_r']:+.3f} (se {rr['c_r_se']:.3f})")
    cbar = sum(math.comb(4, k) / 16 * pk[(4, k, 1 / 16)]["c_r"] for k in (1, 2, 3))
    cse = math.sqrt(sum((math.comb(4, k) / 16 * pk[(4, k, 1 / 16)]["c_r_se"]) ** 2 for k in (1, 2, 3)))
    say(f"R4 cbar_4 (tau=1/16, weights 1,2 uniform) = {cbar:.3f} (se {cse:.3f})")
    res["R4_cbar4"] = {"value": cbar, "se": cse}
    for n, tau, code in [(4, 1.0, 1), (5, 1 / 16, 16), (4, 1 / 16, 16)]:
        s_n, coef = kink_coefficient(n, tau, tau_code=code)
        line = f"R4 equal weights n={n} tau={tau:g}: s_n={s_n:.5f}, n s_n/(sqrt(2pi) Pibar) = {coef:.4f}"
        if n == 4 and tau == 1 / 16:
            line += f"; b_inf(n=4) = -2^(1-n) * that = {-coef * 2 ** (1 - n):.4f}"
        say(line)
        res.setdefault("R4_kink", []).append({"n": n, "tau": tau, "s_n": s_n, "coef": coef})
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "recheck.json"), "w") as f:
        json.dump(res, f, indent=1)
    say(f"done in {res['seconds']} s")
    with open(os.path.join(HERE, "recheck-console.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
