"""mirror_odd_types_checks.py: numerical checks of the claims on mirroring cuts with an odd number of members and
unequal types (note a working note, Claims 1 to 8).

Run from paper1a:   python code/checks/mirror_odd_types_checks.py
Reads nothing. Writes results/mirror-odd-types/checks.json. Master seed 20261202; each check uses the generator
numpy.random.default_rng([20261202, k]) with its own integer k. Takes about two minutes.

The checks look for errors in the proof; the proof does not rest on them. K1 to K5 test identities and inequalities,
K6 estimates the share of simulated games with a mirroring cut of the family (set one member aside, split pairs of
neighbouring types among the others).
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
from scipy.stats import multivariate_normal, norm

SEED = 20261202
OUT = Path(__file__).resolve().parents[2] / "results" / "mirror-odd-types" / "checks.json"


def family(n):
    """All u in {-1,1}^n with u_n = 1 that split the pairs (1,2), (3,4), ..."""
    m = (n - 1) // 2
    U = np.ones((2 ** m, n))
    for row, signs in enumerate(itertools.product((-1.0, 1.0), repeat=m)):
        for k, s in enumerate(signs):
            U[row, 2 * k] = -s
            U[row, 2 * k + 1] = s
    return U


def P1(kappa, d=0.0):
    return norm.cdf(kappa - d) - norm.cdf(-kappa - d)


def P2(kappa, r, d1=0.0, d2=0.0):
    if r >= 1 - 1e-12:
        return P1(kappa, d1) if abs(d1 - d2) < 1e-15 else float("nan")
    mvn = multivariate_normal(mean=[-d1, -d2], cov=[[1, r], [r, 1]])
    k = kappa
    return float(mvn.cdf([k, k]) - mvn.cdf([k, -k]) - mvn.cdf([-k, k]) + mvn.cdf([-k, -k]))


def omega(kappa):
    return 0.5 if kappa < 1 else 2 * (kappa + 1) * norm.pdf(kappa - 1) / P1(1.0)


def k1_k2_k3():
    rng = np.random.default_rng([SEED, 1])
    worst_id, worst_D, n_window, n_window_mirror = 0.0, 0.0, 0, 0
    cov_err = 0.0
    for n in (5, 7, 9, 11):
        U = family(n)
        for _ in range(40):
            bmax, sigma = rng.uniform(0.1, 3.0), rng.uniform(0.3, 2.0)
            b = np.sort(rng.uniform(-bmax, bmax, n))
            T = 30
            a = rng.normal(0, 2.0, T)
            eps = rng.normal(0, sigma, (n, T))
            z = a[None, :] + b[:, None] + eps
            R = z.sum(0)
            Y = U @ z
            W = (U - 1.0 / n) @ eps
            D = U @ b - b.mean()
            worst_id = max(worst_id, float(np.abs(Y - (W + R[None, :] / n + D[:, None])).max()))
            worst_D = max(worst_D, float(np.abs(D).max() / (2 * (b[-1] - b[0]))))
            inside = np.abs(W + D[:, None]) <= (1 - 1.0 / n) * np.abs(R)[None, :]
            n_window += int(inside.sum())
            n_window_mirror += int((inside & (np.abs(Y) <= np.abs(R)[None, :] + 1e-12)).sum())
    n, sigma, reps = 7, 1.3, 400000
    U = family(n)
    eps = rng.normal(0, sigma, (reps, n))
    W = eps @ (U - 1.0 / n).T
    S = eps.sum(1)
    cov_err = max(cov_err, float(np.abs(W.T @ S / reps).max()))
    C = W.T @ W / reps
    target = sigma ** 2 * (U @ U.T - 1.0 / n)
    return dict(K1_max_identity_error=worst_id, K1_cuts_in_window=n_window, K1_of_which_mirror=n_window_mirror,
                K2_max_ratio_D_over_2range=worst_D, K3_max_abs_cov_W_with_sum=cov_err,
                K3_max_abs_cov_error=float(np.abs(C - target).max()), K3_reps=reps,
                K3_note="sampling error of a covariance entry is about sigma^2 n/sqrt(reps) = %.3g" % (sigma**2 * n / math.sqrt(reps)))


def k4():
    """Claim 5: E[N'|F] >= exp(-dbar^2 Omega') |U| prod P, and the ratio bound, with exact probabilities."""
    rng = np.random.default_rng([SEED, 4])
    out = []
    for n in (5, 7, 9):
        U = family(n)
        nu = len(U)
        for trial in range(6):
            sigma = 1.0
            bmax = math.sqrt(n / 48.0) * sigma * rng.uniform(0.3, 1.0)
            b = np.sort(rng.uniform(-bmax, bmax, n))
            T = int(rng.integers(2, 6))
            kap = np.abs(rng.normal(0, 1.5, T)) + 0.05
            cn = math.sqrt((n - 1) / (n + 1))
            kp = cn * kap
            d = (U @ b - b.mean()) / (sigma * math.sqrt(n - 1 / n))
            dbar2 = 16 * bmax ** 2 / (sigma ** 2 * (n - 1 / n))
            Om = sum(omega(k) for k in kp)
            rho = (U @ U.T - 1 / n) / (n - 1 / n)
            m1 = sum(math.prod(P1(k, d[i]) for k in kp) for i in range(nu))
            lower = math.exp(-dbar2 * Om) * nu * math.prod(P1(k) for k in kp)
            m2 = 0.0
            psi_avg = 0.0
            for i in range(nu):
                for j in range(nu):
                    if i == j:
                        m2 += math.prod(P1(k, d[i]) for k in kp)
                        psi_avg += math.prod(P1(k) / P1(k) ** 2 for k in kp)
                    else:
                        m2 += math.prod(P2(k, rho[i, j], d[i], d[j]) for k in kp)
                        psi_avg += math.prod(P2(k, rho[i, j]) / P1(k) ** 2 for k in kp)
            psi_avg /= nu * nu
            ratio = m2 / m1 ** 2
            upper = math.exp(2 * dbar2 * Om) * psi_avg
            out.append(dict(n=n, T=T, dbar2=dbar2, mean=m1, mean_lower_bound=lower, ratio=ratio, ratio_upper_bound=upper,
                            ok=bool(m1 >= lower * (1 - 1e-9) and ratio <= upper * (1 + 1e-6))))
    return dict(K4_cases=len(out), K4_failures=sum(not o["ok"] for o in out),
                K4_min_mean_over_bound=min(o["mean"] / o["mean_lower_bound"] for o in out),
                K4_max_ratio_over_bound=max(o["ratio"] / o["ratio_upper_bound"] for o in out), K4_detail=out)


def k5():
    """Claim 8 by exact enumeration of X = sum of m signs."""
    worst_ii, worst_iii, worst_iv, worst_i = -1e9, 0.0, -1e9, 0.0
    for m in range(1, 401):
        n = 2 * m + 1
        ks = np.arange(0, m + 1)
        X = 2 * ks - m
        logp = np.array([math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1) - m * math.log(2) for k in ks])
        p = np.exp(logp)
        rho = (2 * X + 1 - 1 / n) / (n - 1 / n)
        worst_i = max(worst_i, float(np.abs(rho).max()))
        lhs = n * rho ** 2 / 16
        rhs = X ** 2 / (4 * m) + 1 / (16 * m)
        worst_ii = max(worst_ii, float((lhs - rhs).max()))
        worst_iii = max(worst_iii, float((p * np.exp(lhs)).sum()))
        tail = float(p[np.abs(rho) > 0.5].sum())
        worst_iv = max(worst_iv, tail - 2 * math.exp(-(n - 1) / 144))
    return dict(K5_max_abs_rho=worst_i, K5_max_lhs_minus_rhs_ii=worst_ii, K5_max_E_exp_iii=worst_iii,
                K5_bound_iii=math.sqrt(2) * math.exp(1 / 16), K5_max_tail_minus_bound_iv=worst_iv, K5_m_range=[1, 400])


def k6():
    """Share of simulated games with a mirroring cut of the family, odd n with unequal types against n + 1 members
    (pairs of neighbours, no member set aside), standard normal shocks, sigma = 1, types uniform on [-0.5, 0.5]."""
    rng = np.random.default_rng([SEED, 6])
    rows = []
    games = 2000
    for theta in (0.05, 0.2):
        for n in (11, 12, 15, 16):
            odd = n % 2 == 1
            if odd:
                U = family(n)
            else:
                U = family(n + 1)[:, :n]
            T = max(1, round(theta * n ** 1.5))
            hits = 0
            hits_window = 0
            for _ in range(games):
                b = np.sort(rng.uniform(-0.5, 0.5, n))
                z = rng.normal(0, 1, T)[None, :] + b[:, None] + rng.normal(0, 1, (n, T))
                R = z.sum(0)
                Y = U @ z
                hits += bool((np.abs(Y) <= np.abs(R)[None, :]).all(1).any())
                if odd:
                    hits_window += bool((np.abs(Y - R[None, :] / n) <= (1 - 1 / n) * np.abs(R)[None, :]).all(1).any())
            share = hits / games
            rows.append(dict(theta=theta, n=n, T=T, games=games, share_with_mirroring_cut=share,
                             se=math.sqrt(share * (1 - share) / games),
                             share_counted_by_window=(hits_window / games if odd else None)))
    return dict(K6=rows)


def main():
    t0 = time.time()
    res = dict(script="code/checks/mirror_odd_types_checks.py", master_seed=SEED,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    for f in (k1_k2_k3, k4, k5, k6):
        res.update(f())
        print(f.__name__, "done", round(time.time() - t0, 1), "s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    brief = {k: v for k, v in res.items() if k not in ("K4_detail",)}
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
