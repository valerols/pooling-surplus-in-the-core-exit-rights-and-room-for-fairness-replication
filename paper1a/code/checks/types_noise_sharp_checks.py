"""types_noise_sharp_checks.py: numerical checks of the lower end of the threshold of mirroring cuts with unequal types
and (a) normal noise whose variance differs across members, or (b) independent and identically distributed noise of
any shape.

Run from paper1a:   python code/checks/types_noise_sharp_checks.py
Reads nothing. Writes results/types-noise-sharp/checks.json and prints a console summary (Unix line endings). Master
seed 20261202; every block that draws random numbers uses numpy.random.default_rng([20261202, k, ...]) with fixed
integers k, written into its record. Takes two and a half minutes on an idle four-core machine, about eight under heavy load.

The checks look for errors in the proofs. No statement rests on them.

V1  The weighted overlap of two uniform halvings of one block (and of two uniform cuts of a block of odd size with
    the same imbalance): its exact moment generating function, by enumeration of all pairs, against the two bounds of
    the proof (the comparison with the unweighted overlap at the mean weight, and the final sub-Gaussian bound with
    the excess 7 N v + 10 lambda_max^2); and the exchangeability of the vector of agreements [computed, exact].
V2  The weighted overlap of a block family with classes of equal weight: its exact law by convolution, the truncated
    Laplace transform E[exp(lam X^2/n); |X| <= rho n] against (1 - 2 lam m)^(-1/2) and against the bound of the
    Laplace lemma [computed].
V3  The cycle statistics with vertex weights: null means and variances of C_1 and C_2, and their means under the
    planted law of one frame whose rows are proportional to the square roots of the weights, against
    s_1^2 = x m / 2, s_2^2 = (x m)^2 / 4 and the planted shifts d s_k^2, for centred and for shifted windows
    [estimated, seed [20261202, 3]].
V4  The constants: J_1, J_2, theta_low; the rate I_Lambda of the weighted overlap for two-point and three-point laws
    of the weight; inf_r I_Lambda(r)/J_psi(r) and where it is attained; the largest spread of a two-point law for which
    it is attained at r = 1 [computed, adaptive quadrature].
V5  The upper half: the probability that a cut with a given correlation rho with the grand coalition's noise sum
    mirrors in one market, given only the grand coalition's position, against P(kappa) [computed, quadrature].
V6  Noise of any shape: the coefficients of the term of order n^(-1/2) of the density expansion for one and for two
    cut frames (two row values), which vanish for even n and are O(1/n) for odd n [computed, exact rational].
V7  Noise of any shape: for uniform noise conditioned on a zero sum, the ratio pi_2/(pi pi') for two halvings with
    shifted windows against its normal value, and the correction c_4 w(K) w(K')/n [estimated, seed [20261202, 7]].
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, optimize
from scipy.special import ndtr

SEED = 20261202
OUT = Path(__file__).resolve().parents[2] / "results" / "types-noise-sharp" / "checks.json"
SQ2PI = math.sqrt(2.0 * math.pi)
S0 = 1.0 / SQ2PI


def phi(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / SQ2PI


def Pk(kappa, d=0.0):
    """Pr(|X + d| <= kappa) for standard normal X."""
    return ndtr(kappa - d) - ndtr(-kappa - d)


def cuts_with_sum(N, e):
    """All u in {-1,1}^N with sum e, as an array."""
    k_plus = (N + e) // 2
    rows = []
    for S in itertools.combinations(range(N), k_plus):
        u = -np.ones(N)
        u[list(S)] = 1.0
        rows.append(u)
    return np.array(rows)


def check_v1():
    rng = np.random.default_rng([SEED, 1])
    out = []
    worst_mid, worst_fin = -np.inf, -np.inf
    exch_max = 0.0
    for N in list(range(2, 13, 2)) + list(range(3, 12, 2)):
        e = 0 if N % 2 == 0 else 1
        U = cuts_with_sum(N, e)
        for rep in range(3):
            lam = rng.uniform(0.25, 4.0, size=N) if rep < 2 else np.r_[np.full(N - 1, 1.0), 4.0]
            lbar = lam.max()
            lB = lam.mean()
            vB = ((lam - lB) ** 2).mean()
            Dl = np.abs(lam - lB).max()
            eps = (U[:, None, :] * U[None, :, :]).reshape(-1, N)
            Y = eps @ lam
            X = eps.sum(axis=1)
            K = (eps < 0).sum(axis=1)
            for k in np.unique(K):
                sel = eps[K == k]
                freq = (sel < 0).mean(axis=0)
                exch_max = max(exch_max, float(np.abs(freq - k / N).max()))
            for s in np.linspace(-1.0 / (4 * lbar), 1.0 / (4 * lbar), 9):
                if s == 0:
                    continue
                mgf = np.mean(np.exp(s * Y))
                mid = math.exp(2 * s * s * vB * math.exp(2 * abs(s) * Dl) * N) * np.mean(np.exp(s * lB * X))
                fin = (1 + (1.0 / N if N % 2 else 0.0)) * math.exp(
                    0.5 * s * s * ((lam ** 2).sum() + 7 * N * vB + 10 * lbar ** 2))
                worst_mid = max(worst_mid, math.log(mgf) - math.log(mid))
                worst_fin = max(worst_fin, math.log(mgf) - math.log(fin))
            out.append(dict(N=N, rep=rep, lam_max=float(lbar), v=float(vB)))
    return dict(cases=len(out), worst_log_ratio_mgf_over_middle_bound=worst_mid,
                worst_log_ratio_mgf_over_final_bound=worst_fin,
                exchangeability_max_deviation=exch_max, seed=[SEED, 1],
                passes=bool(worst_mid <= 1e-12 and worst_fin <= 1e-12 and exch_max <= 1e-12))


def halving_overlap_law(N):
    """Law of <u,u'> for two independent uniform halvings of N = 2M elements: values 4m - N, Pr C(M,m)^2/C(N,M)."""
    M = N // 2
    tot = math.comb(N, M)
    return {4 * m - N: Fraction(math.comb(M, m) ** 2, tot) for m in range(M + 1)}


def check_v2():
    """Two classes of equal weight, each one block halved; the law of X = sum_k lam_k X_k is the outer product of the
    two hypergeometric overlap laws."""
    res = []
    for (lam_vals, n_per) in [((0.5, 1.5), 400), ((0.5, 1.5), 4000), ((0.2, 1.8), 4000), ((1.0, 1.0), 4000)]:
        lam_vals = np.array(lam_vals) / np.mean(lam_vals)
        n = 2 * n_per
        m = float((lam_vals ** 2).mean())
        M = n_per // 2
        ms = np.arange(M + 1)
        from scipy.special import gammaln
        lp = 2 * (gammaln(M + 1) - gammaln(ms + 1) - gammaln(M - ms + 1)) - (gammaln(n_per + 1) - 2 * gammaln(M + 1))
        p = np.exp(lp)
        x = 4.0 * ms - n_per
        X = lam_vals[0] * x[:, None] + lam_vals[1] * x[None, :]
        Pm = p[:, None] * p[None, :]
        var = float((Pm * X ** 2).sum())
        for lam in [0.1, 0.2, 0.3]:
            if 2 * lam * m >= 1:
                continue
            for rho, label in [(1.0 / (16 * lam_vals.max()), "rho = 1/(16 lam_max)"), (0.25, "rho = 1/4")]:
                sel = np.abs(X) <= rho * n
                lt = float((Pm[sel] * np.exp(lam * X[sel] ** 2 / n)).sum())
                c = m + 10 * 2 * lam_vals.max() ** 2 / n
                bound = (1.0 / math.sqrt(1 - 2 * lam * c) + math.exp(-4 * n * rho ** 2)) if 2 * lam * c < 1 else None
                res.append(dict(n=n, weights=[float(v) for v in lam_vals], m=m, var_over_n=var / n, lam=lam,
                                rho=label, truncated_laplace=lt, normal_limit=1 / math.sqrt(1 - 2 * lam * m),
                                bound=bound, ok=bool(bound is None or rho > 1.0 / (16 * lam_vals.max()) or lt <= bound)))
    return dict(cases=res, passes=all(r["ok"] for r in res))


def w_of(kappa, d=0.0):
    """E[X^2 - 1 | X in [-kappa - d, kappa - d]] for standard normal X."""
    a, b = -kappa - d, kappa - d
    p = ndtr(b) - ndtr(a)
    return (a * phi(a) - b * phi(b)) / p


def sample_trunc(rng, a, b, size):
    """Standard normal conditioned on [a, b] by inversion."""
    ua = ndtr(a)
    ub = ndtr(b)
    u = rng.uniform(ua, ub, size=size)
    from scipy.special import ndtri
    return ndtri(u)


def cycle_stats(H, w, lam):
    n = H.shape[1]
    C1 = (w[:, None] * lam[None, :] * (H ** 2 - 1)).sum() / (2 * n)
    G = (H * lam[None, :]) @ H.T
    S = (H ** 2 * lam[None, :] ** 2) @ (H ** 2).T
    M = G ** 2 - S
    np.fill_diagonal(M, 0.0)
    C2 = (w[:, None] * w[None, :] * M).sum() / (4 * n * n)
    return C1, C2


def check_v3(reps=4000):
    rng = np.random.default_rng([SEED, 3])
    n = 160
    T = 120
    lam = np.r_[np.full(n // 2, 0.4), np.full(n // 2, 1.6)]
    lam = lam / lam.mean()
    m = float((lam ** 2).mean())
    u = np.r_[np.tile([1.0, -1.0], n // 4), np.tile([1.0, -1.0], n // 4)]
    V = np.sqrt(lam) * u / math.sqrt(n)
    assert abs(V @ V - 1) < 1e-12 and abs((lam * V) @ V - m) < 1e-12
    kap = np.linspace(0.05, 2.5, T)
    out = {}
    for label, shift in [("centred", 0.0), ("shifted", 0.3)]:
        w = np.array([w_of(k, shift) for k in kap])
        x = float((w ** 2).sum() / n)
        s1, s2 = x * m / 2, (x * m) ** 2 / 4
        null, plant = [], []
        for r in range(reps):
            H = rng.standard_normal((T, n))
            null.append(cycle_stats(H, w, lam))
            Xt = sample_trunc(rng, -kap - shift, kap - shift, T)
            G = rng.standard_normal((T, n))
            Hp = G - np.outer(G @ V, V) + np.outer(Xt, V)
            plant.append(cycle_stats(Hp, w, lam))
        null = np.array(null)
        plant = np.array(plant)
        out[label] = dict(n=n, T=T, x=x, m=m, s1sq=s1, s2sq=s2,
                          null_mean=null.mean(0).tolist(), null_mean_se=(null.std(0) / math.sqrt(reps)).tolist(),
                          null_var=null.var(0).tolist(),
                          planted_mean_minus_null_mean=(plant.mean(0) - null.mean(0)).tolist(),
                          planted_se=(plant.std(0) / math.sqrt(reps)).tolist(),
                          unweighted_prediction_s1=x / 2, unweighted_prediction_s2=x * x / 4)
    ok = True
    for label in out:
        o = out[label]
        for k, s in enumerate([o["s1sq"], o["s2sq"]]):
            dev = abs(o["planted_mean_minus_null_mean"][k] - s)
            se = math.hypot(o["planted_se"][k], o["null_mean_se"][k])
            o[f"planted_shift_C{k+1}_z"] = dev / se
            ok &= dev <= 4 * se + 0.05 * s
            o[f"null_var_C{k+1}_rel_dev"] = abs(o["null_var"][k] - s) / s
            ok &= abs(o["null_var"][k] - s) / s <= 0.15
    return dict(results=out, reps=reps, seed=[SEED, 3], passes=bool(ok))


def P2(k, r):
    if r >= 1:
        return Pk(k)
    s = math.sqrt(1 - r * r)
    f = lambda x: math.exp(-x * x / 2) / SQ2PI * (ndtr((k - r * x) / s) - ndtr((-k - r * x) / s))
    return integrate.quad(f, -k, k, epsabs=1e-14, epsrel=1e-12)[0]


def Jpsi(r):
    f = lambda y: math.log(P2(y, r) / Pk(y) ** 2)
    return 2 * (integrate.quad(f, 0, 1, limit=200)[0] + integrate.quad(f, 1, 12, limit=200)[0])


def lncosh(x):
    x = abs(x)
    return x + math.log1p(math.exp(-2 * x)) - math.log(2)


def I_lam(r, ls, ws):
    if r >= 1:
        return math.log(2)
    g = lambda y: -(y * r - sum(w * lncosh(y * l) for l, w in zip(ls, ws)))
    res = optimize.minimize_scalar(g, bounds=(0, 2000), method='bounded', options={'xatol': 1e-12})
    return -res.fun


def check_v4():
    J1 = 2 * (integrate.quad(lambda y: -math.log(Pk(y)), 0, 1)[0] + integrate.quad(lambda y: -math.log(Pk(y)), 1, 40)[0])
    a_ = lambda k: 0.5 * (2 * k * math.exp(-k * k / 2) / SQ2PI / Pk(k)) ** 2
    J2 = 2 * integrate.quad(a_, 0, 40, limit=200)[0]
    rs = np.concatenate([np.linspace(0.01, 0.95, 95), np.linspace(0.955, 0.999, 45), [0.9995, 1.0]])
    Jp = np.array([Jpsi(r) for r in rs])
    Ieq = lambda r: math.log(2) if r >= 1 else (1 + r) / 2 * math.log(1 + r) + (1 - r) / 2 * math.log(1 - r)
    dev_eq = max(abs(I_lam(r, [1.0], [1.0]) - Ieq(r)) for r in rs[:-1])
    laws = []
    for a in [0.0, 0.2, 0.4, 0.6, 0.7, 0.75, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9]:
        laws.append(("two-point", a, [1 - a, 1 + a], [0.5, 0.5]))
    for a in [0.5, 0.8]:
        laws.append(("three-point", a, [1 - a, 1.0, 1 + a], [1 / 3, 1 / 3, 1 / 3]))
    laws.append(("two-point 1:4 weights 0.8/0.2", None, [1 / 1.6, 4 / 1.6], [0.8, 0.2]))
    rows = []
    for name, a, ls, ws in laws:
        ratio = np.array([I_lam(r, ls, ws) / j for r, j in zip(rs, Jp)])
        i = int(np.argmin(ratio))
        m = sum(w * l * l for l, w in zip(ls, ws))
        rows.append(dict(law=name, a=a, values=ls, weights=ws, m=m, inf_ratio=float(ratio[i]), argmin_r=float(rs[i]),
                         ratio_at_1=float(ratio[-1]), limit_at_0=1 / (2 * m * J2),
                         theta_Lambda_over_theta_low=float(ratio[i] / ratio[-1]),
                         theta_Lambda_s0_1_over_sqrt2pi=float(ratio[i] / S0)))
    return dict(J1=J1, J2=J2, theta_low_s0=math.log(2) / (S0 * J1), x_low=2 * math.log(2) * J2 / J1,
                I_equal_weights_max_dev=dev_eq, grid_points=len(rs), laws=rows,
                passes=bool(dev_eq < 1e-8 and abs(rows[0]["theta_Lambda_over_theta_low"] - 1) < 1e-12))


def check_v5():
    rows = []
    worst = -np.inf
    for n in [100, 1000, 10000]:
        for rho in [0.0, 0.3, 0.6]:
            tau = math.sqrt(1 - rho * rho)
            for kappa in [0.05, 0.3, 1.0, 2.5]:
                r = kappa * math.sqrt(n)
                f = lambda a: math.exp(-a * a / 2) / SQ2PI
                q = lambda e: math.exp(-e * e / 2) * f((r - e * math.sqrt(n)) / n)
                Z = integrate.quad(q, -12, 12, limit=200)[0]
                for dshift in [0.0, 0.2]:
                    g = lambda e: Pk(kappa / tau, -(rho * e + dshift) / tau)
                    pr = integrate.quad(lambda e: g(e) * q(e), -12, 12, limit=200)[0] / Z
                    ratio = pr / Pk(kappa)
                    worst = max(worst, ratio)
                    rows.append(dict(n=n, rho=rho, kappa=kappa, d=dshift, prob=pr, P_kappa=float(Pk(kappa)),
                                     ratio=ratio))
    worst_by_n = {}
    for row in rows:
        worst_by_n[row["n"]] = max(worst_by_n.get(row["n"], 0.0), row["ratio"])
    ns = sorted(worst_by_n)
    return dict(rows=rows, worst_ratio_by_n={str(k): v for k, v in worst_by_n.items()},
                passes=bool(worst_by_n[ns[-1]] <= 1 + 1e-4 and all(worst_by_n[a] >= worst_by_n[b] for a, b in zip(ns, ns[1:]))))


def check_v6():
    """For one cut frame (two row values v+, v- with shares nu+, nu-, sum nu v = 0, sum nu v^2 = 1) the coefficient of
    the order n^(-1/2) term is sum nu v^3. For two frames with an overlap table mu (margins nu, nu) the polynomial
    P_1(w, w', 0) has the coefficients T3 = sum mu v^3, T3' = sum mu v'^3, A = sum mu v^2 v', B = sum mu v v'^2
    (the terms with an odd power of the derivative in the sum coordinate vanish at 0, and those with d_y^2 carry
    sum nu v = 0). Exact rational arithmetic with v = +-1 (even n) and, for odd n, the values scaled by
    1/sqrt(1 - 1/n^2): v+ = (1 - 1/n) s, v- = (-1 - 1/n) s with s^2 = n^2/(n^2 - 1); the odd powers are computed as
    s^k times rationals."""
    out = []
    ok = True
    for n in [10, 11, 40, 41, 400, 401]:
        s_ = n % 2
        if s_ == 0:
            vp, vm = Fraction(1), Fraction(-1)
            nup, num = Fraction(1, 2), Fraction(1, 2)
            scale2 = Fraction(1)
        else:
            vp, vm = Fraction(n - 1, n), Fraction(-n - 1, n)
            nup, num = Fraction(n + 1, 2 * n), Fraction(n - 1, 2 * n)
            scale2 = Fraction(n * n, n * n - 1)
        assert nup * vp + num * vm == 0
        assert (nup * vp ** 2 + num * vm ** 2) * scale2 == 1
        T3 = (nup * vp ** 3 + num * vm ** 3)
        worst = abs(float(T3) * float(scale2) ** 1.5)
        for k in range(0, 21):
            mpp = nup * Fraction(k, 20)
            mpm = nup - mpp
            mmp = nup - mpp
            mmm = num - mpm
            if mmm < 0:
                continue
            mu = {(vp, vp): mpp, (vp, vm): mpm, (vm, vp): mmp, (vm, vm): mmm}
            A = sum(p * a * a * b for (a, b), p in mu.items())
            B = sum(p * a * b * b for (a, b), p in mu.items())
            worst = max(worst, abs(float(A) * float(scale2) ** 1.5), abs(float(B) * float(scale2) ** 1.5))
        out.append(dict(n=n, max_abs_coefficient=worst, n_times_max=worst * n))
        if n % 2 == 0:
            ok &= worst == 0.0
        else:
            ok &= worst * n <= 3.0
    return dict(rows=out, passes=bool(ok))


def check_v7(n=24, batches=40, batch=200000):
    rng = np.random.default_rng([SEED, 7])
    a = math.sqrt(3.0)
    c4 = -0.3
    u = np.r_[np.ones(n // 2), -np.ones(n // 2)]
    up = np.r_[np.ones(n // 4), -np.ones(n // 4), np.ones(n // 4), -np.ones(n // 4)]
    V, Vp = u / math.sqrt(n), up / math.sqrt(n)
    cases = [(0.6, 0.15, -0.1), (1.0, 0.2, 0.2), (0.3, 0.1, 0.0)]
    acc = {c: [0, 0, 0, 0] for c in cases}
    tot = 0
    for b in range(batches):
        E = rng.uniform(-a, a, size=(batch, n - 1))
        last = -E.sum(axis=1)
        keep = np.abs(last) <= a
        Z = np.c_[E[keep], last[keep]]
        tot += Z.shape[0]
        x, xp = Z @ V, Z @ Vp
        for (kap, d, dp) in cases:
            i1 = np.abs(x + d) <= kap
            i2 = np.abs(xp + dp) <= kap
            acc[(kap, d, dp)][0] += int(i1.sum())
            acc[(kap, d, dp)][1] += int(i2.sum())
            acc[(kap, d, dp)][2] += int((i1 & i2).sum())
    rows = []
    for (kap, d, dp), (c1, c2, c12, _) in acc.items():
        pi1, pi2, pi12 = c1 / tot, c2 / tot, c12 / tot
        ratio = pi12 / (pi1 * pi2)
        pred = 1 + c4 * float(w_of(kap, d)) * float(w_of(kap, dp)) / n
        se = math.sqrt((1 - pi12) / (pi12 * tot) + (1 - pi1) / (pi1 * tot) + (1 - pi2) / (pi2 * tot)) * ratio
        rows.append(dict(kappa=kap, d=d, d_prime=dp, pi=pi1, pi_prime=pi2, ratio=ratio, ratio_se=se,
                         normal_value=1.0, predicted_with_c4=pred, z_against_prediction=(ratio - pred) / se,
                         one_frame_pi_minus_normal=pi1 - float(Pk(kap, d)), samples=tot))
    return dict(n=n, samples=tot, rows=rows, seed=[SEED, 7],
                passes=bool(all(abs(r["z_against_prediction"]) <= 4 for r in rows)))


def main():
    t0 = time.time()
    rec = dict(script="types_noise_sharp_checks.py", master_seed=SEED, python=sys.version.split()[0],
               numpy=np.__version__, scipy=scipy.__version__, platform=platform.machine())
    for name, fn in [("V1", check_v1), ("V2", check_v2), ("V6", check_v6), ("V5", check_v5), ("V4", check_v4),
                     ("V3", check_v3), ("V7", check_v7)]:
        t = time.time()
        rec[name] = fn()
        rec[name]["seconds"] = round(time.time() - t, 1)
        print(f"{name}: passes={rec[name]['passes']}  ({rec[name]['seconds']} s)", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1, default=float)
        fh.write("\n")
    print(json.dumps({k: (v["passes"] if isinstance(v, dict) and "passes" in v else v) for k, v in rec.items()},
                     indent=1))


if __name__ == "__main__":
    main()
