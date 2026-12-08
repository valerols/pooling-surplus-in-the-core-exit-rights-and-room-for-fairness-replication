"""unequal_variances_exactness_checks.py: the limit game of two-sided games with a common normal shock and member-specific
normal noise variances, its budget by a linear program over classes of members, the tightness ratio r = F L/(2 Pi) of
the limit game, and the explicit balanced collection that bounds it.

Run from paper1a:   python code/checks/unequal_variances_exactness_checks.py
Reads nothing. Writes results/unequal-variances-exactness/checks.json. Master seed 20261205; the Monte Carlo check
U1 uses numpy.random.default_rng([20261205, 1, j]) for its instance j. Takes about five minutes.

Model. Positions z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau_i), all independent, price gap one, no storage.
The limit game gives coalition S the expected value per market
    u(S) = (2 pi)^(-1/2) [ sum_{i in S} sqrt(1 + tau_i) - sqrt(|S|^2 + sum_{i in S} tau_i) ],
the market split pays member i per market, in expectation, xbar_i = (2 pi)^(-1/2) s_i (1 - rho_i) with
s_i = sqrt(1 + tau_i), rho_i = (n + tau_i)/(s_i sqrt(n^2 + sum_j tau_j)). The target is pbar = u(N) w/W.
Designs: four classes of n/4 members each, noise standard deviations (sigma_lo, sigma_lo, sigma_hi, sigma_hi) and
needs weights (1, 2, 1, 2).

What is computed, and how.
  U1  The closed forms of u(S) and xbar_i against Monte Carlo means over 2,000,000 markets (seeded), for a few
      coalitions of a five-member game with unequal variances; standard errors printed.
  U2  The class program (budget of the limit game over anchors constant on classes, one constraint per vector of
      class counts) against the linear program over all 2^n - 2 coalitions at n = 8 (both HiGHS, floating point).
  U3  Equal variances (sigma = 0.25), the control: the class program against the closed form of Lemma 134(b) (lem:gn(b))
      for F_inf and r_inf at n = 16, 32, 64, 100, 128.
  U4  Unequal variances (sigma 0.2/0.4 and 0.1/0.5): r, n F, 2 n Pi/L of the limit game by the class program at
      n = 16, 32, 64, 100, 128, the count vectors with positive dual multipliers, and the ratio of the explicit
      collection {A} + {N minus i : i in A}, A the class of low variance and high need, against the program.
  U5  The ratio of that collection, times L/(2 Pi), at n up to 10^8 from the closed forms in 60-digit arithmetic
      (mpmath), and its limit kappa_A,
      the latter certified with interval arithmetic (mpmath.iv); a grid of kappa_A over (sigma_lo, sigma_hi).
  U6  A four-member limit game that is not convex (supermodularity fails), certified with interval arithmetic.
The checks look for errors in the proofs; the proofs do not rest on them.
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath
import numpy as np
import scipy
from scipy.optimize import linprog

SEED = 20261205
OUT = Path(__file__).resolve().parents[2] / "results" / "unequal-variances-exactness" / "checks.json"
C0 = 1.0 / math.sqrt(2 * math.pi)


class Design:
    def __init__(self, cnt, sig, w):
        self.cnt = np.array(cnt, dtype=np.int64)
        self.tau = np.array(sig, float) ** 2
        self.w = np.array(w, float)
        self.s = np.sqrt(1 + self.tau)
        self.n = int(self.cnt.sum())
        n = self.n
        self.V = self.u(self.cnt)
        self.W = float((self.cnt * self.w).sum())
        self.p = self.V * self.w / self.W
        Sig = math.sqrt(n * n + float((self.cnt * self.tau).sum()))
        rho = (n + self.tau) / (self.s * Sig)
        self.x = C0 * self.s * (1 - rho)
        C = len(self.cnt)
        self.M = np.array([self.V - self.u(self.cnt - np.eye(C, dtype=np.int64)[c]) for c in range(C)])
        self.Pi = float((self.cnt * self.M).sum() - self.V)
        self.L = float((self.cnt * np.abs(self.p - self.x)).sum())

    def u(self, k):
        k = np.asarray(k)
        m = k.sum()
        if m == 0:
            return 0.0
        return C0 * (float((k * self.s).sum()) - math.sqrt(float(m * m + (k * self.tau).sum())))

    def u_many(self, K):
        m = K.sum(axis=1).astype(float)
        return C0 * (K @ self.s - np.sqrt(m * m + K @ self.tau))


def class_program(d):
    """Max alpha over anchors constant on classes; rows for every proper vector of class counts. Returns F, the
    anchor per class, the count vectors with positive multipliers (anchor or mix row) and the multipliers."""
    C = len(d.cnt)
    grids = np.meshgrid(*[np.arange(c + 1) for c in d.cnt], indexing="ij")
    K = np.stack([g.ravel() for g in grids], axis=1)
    K = K[(K.sum(axis=1) > 0) & ~(K == d.cnt).all(axis=1)]
    uk = d.u_many(K)
    pk = K @ d.p
    A = np.vstack([np.hstack([-K, -uk[:, None]]), np.hstack([-K, -pk[:, None]])]).astype(float)
    b = np.concatenate([-uk, -uk])
    res = linprog(np.r_[np.zeros(C), -1.0], A_ub=A, b_ub=b, A_eq=[np.r_[d.cnt, d.V]], b_eq=[d.V],
                  bounds=[(None, None)] * C + [(0.0, 1.0)], method="highs")
    if res.status != 0:
        return None
    F = float(res.x[C])
    mu = -res.ineqlin.marginals
    m = len(K)
    act = [dict(counts=K[j % m].tolist(), row="anchor" if j < m else "mix", multiplier=float(mu[j]))
           for j in np.flatnonzero(mu > 1e-9 * mu.max())]
    return F, (res.x[:C] / (1 - F)).tolist(), act


def full_program(tau, w):
    """The budget of the limit game over all 2^n - 2 coalitions (small n)."""
    n = len(tau)
    s = np.sqrt(1 + tau)

    def u(S):
        S = list(S)
        return 0.0 if not S else C0 * (s[S].sum() - math.sqrt(len(S) ** 2 + tau[S].sum()))
    V = u(range(n))
    p = V * w / w.sum()
    A, b = [], []
    for k in range(1, n):
        for S in itertools.combinations(range(n), k):
            row = np.zeros(n + 1)
            row[list(S)] = -1
            vS = u(S)
            r1 = row.copy(); r1[n] = -vS; A.append(r1); b.append(-vS)
            r2 = row.copy(); r2[n] = -p[list(S)].sum(); A.append(r2); b.append(-vS)
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(A), b_ub=b, A_eq=[np.r_[np.ones(n), V]], b_eq=[V],
                  bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs")
    return float(res.x[n])


def design(n, slo, shi):
    q = n // 4
    return Design([q, q, q, n - 3 * q], [slo, slo, shi, shi], [1.0, 2.0, 1.0, 2.0])


def collection_ratio(d, a=1):
    """E/D of the collection {A} + {N minus i : i in A}, each with weight 1/k, A = class a (k members)."""
    k = int(d.cnt[a])
    eA = np.zeros(len(d.cnt), dtype=np.int64)
    eA[a] = k
    uA = d.u(eA)
    E = d.M[a] - uA / k
    D = max(d.p[a] - uA / k, 0.0) + max(d.M[a] - d.p[a], 0.0)
    return E / D, E, D


def kappa_A(slo, shi, a=1, iv=False):
    """The limit of the collection's ratio times L/(2 Pi) for the four-class design (class a, share 1/4)."""
    lib = mpmath.iv if iv else mpmath.mp
    if iv:
        lib.dps = 40
    q = lib.mpf(1) / 4
    tau = [lib.mpf(slo) ** 2, lib.mpf(slo) ** 2, lib.mpf(shi) ** 2, lib.mpf(shi) ** 2]
    y = [lib.mpf(2) / 3, lib.mpf(4) / 3, lib.mpf(2) / 3, lib.mpf(4) / 3]
    beta = [lib.sqrt(1 + t) - 1 for t in tau]
    bbar = q * sum(beta)
    tbar = q * sum(tau)
    Lam = q * sum(abs(bbar * yc - bc) for yc, bc in zip(y, beta))
    den = bbar * y[a] - beta[a]
    return (tbar + tau[a] * (1 / q - 1)) * Lam / (2 * tbar * den), den


def u1():
    tau = np.array([0.01, 0.04, 0.16, 0.25, 1.0])
    n = len(tau)
    s = np.sqrt(1 + tau)
    Sig = math.sqrt(n * n + tau.sum())
    xbar = C0 * s * (1 - (n + tau) / (s * Sig))
    coal = [(0,), (0, 1), (2, 3), (0, 3, 4), (0, 1, 2, 3), (0, 1, 2, 3, 4)]
    reps, chunk = 2_000_000, 200_000
    out = []
    acc_v = np.zeros((len(coal), 2))
    acc_x = np.zeros((n, 2))
    for j in range(reps // chunk):
        rng = np.random.default_rng([SEED, 1, j])
        a = rng.standard_normal(chunk)
        z = a[:, None] + rng.standard_normal((chunk, n)) * np.sqrt(tau)
        for c, S in enumerate(coal):
            zs = z[:, list(S)]
            val = np.minimum(np.clip(zs, 0, None).sum(1), np.clip(-zs, 0, None).sum(1))
            acc_v[c] += [val.sum(), (val ** 2).sum()]
        Z = z.sum(1)
        xs = np.where(Z[:, None] < 0, np.clip(z, 0, None), np.clip(-z, 0, None))
        acc_x += np.stack([xs.sum(0), (xs ** 2).sum(0)], axis=1)
    for c, S in enumerate(coal):
        m = acc_v[c, 0] / reps
        se = math.sqrt(max(acc_v[c, 1] / reps - m * m, 0) / reps)
        S_ = list(S)
        closed = C0 * (s[S_].sum() - math.sqrt(len(S_) ** 2 + tau[S_].sum()))
        out.append(dict(coalition=[i + 1 for i in S], closed_form=closed, mc_mean=m, mc_se=se,
                        z=(m - closed) / se if se > 0 else None))
    xo = []
    for i in range(n):
        m = acc_x[i, 0] / reps
        se = math.sqrt(max(acc_x[i, 1] / reps - m * m, 0) / reps)
        xo.append(dict(member=i + 1, closed_form=float(xbar[i]), mc_mean=m, mc_se=se, z=(m - xbar[i]) / se))
    return dict(U1_closed_forms_against_monte_carlo=dict(noise_variances=tau.tolist(), markets=reps,
                                                          seeds=[[SEED, 1, j] for j in range(reps // chunk)],
                                                          values=out, market_split=xo,
                                                          sum_of_market_split_minus_value_of_N=float(
                                                              xbar.sum() - C0 * (s.sum() - Sig))))


def u2():
    rows = []
    for slo, shi in ((0.25, 0.25), (0.2, 0.4), (0.1, 0.5)):
        d = design(8, slo, shi)
        tau = np.repeat(d.tau, d.cnt)
        w = np.repeat(d.w, d.cnt)
        Ff = full_program(tau, w)
        Fc = class_program(d)[0]
        rows.append(dict(sigma=[slo, shi], n=8, F_all_coalitions=Ff, F_class_program=Fc, difference=Ff - Fc))
    return dict(U2_class_program_against_all_coalitions=rows)


def h_eq(s, tau):
    return C0 * (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau))


def u3():
    tau = 0.0625
    rows = []
    for n in (16, 32, 64, 100, 128):
        d = design(n, 0.25, 0.25)
        F, anc, act = class_program(d)
        k = int(d.cnt[1] + d.cnt[3])
        psi = (h_eq(n, tau) - h_eq(n - k, tau)) / k
        pH = 2 * h_eq(n, tau) / (n + k)
        Fg = min(1.0, (psi - h_eq(k, tau) / k) / (pH - h_eq(k, tau) / k))
        Lbar = h_eq(n, tau) * sum(abs(wi / (n + k) * 1.0 - 1 / n) for wi in [1.0] * (n - k) + [2.0] * k)
        Pibar = (n - 1) * h_eq(n, tau) - n * h_eq(n - 1, tau)
        rows.append(dict(n=n, F_class_program=F, F_lem_gn=Fg, difference=F - Fg, r_class_program=F * d.L / (2 * d.Pi),
                         r_lem_gn=Fg * Lbar / (2 * Pibar), nF=n * F, L_difference=d.L - Lbar, Pi_difference=d.Pi - Pibar))
    return dict(U3_equal_variances_control=dict(sigma=0.25, rows=rows,
                                                limit_nF_lem_gn_d=tau * 1.5 / (2 * (math.sqrt(1 + tau) - 1) * 0.5 * 0.5),
                                                limit_r=1.0))


def u4():
    out = {}
    for slo, shi in ((0.2, 0.4), (0.1, 0.5)):
        rows = []
        for n in (16, 32, 64, 100, 128):
            d = design(n, slo, shi)
            t0 = time.time()
            res = class_program(d)
            if res is None:
                rows.append(dict(n=n, failed=True))
                continue
            F, anc, act = res
            R, E, D = collection_ratio(d)
            rows.append(dict(n=n, F=F, nF=n * F, r=F * d.L / (2 * d.Pi), two_n_Pi_over_L=2 * n * d.Pi / d.L,
                             collection_ratio=R, collection_bound_on_r=R * d.L / (2 * d.Pi),
                             F_minus_collection_ratio=F - R, anchor_per_member_by_class=anc, xbar=d.x.tolist(),
                             positive_multipliers=act, seconds=round(time.time() - t0, 1)))
        k, den = kappa_A(slo, shi)
        out[f"sigma {slo}/{shi}"] = dict(rows=rows, kappa_A=float(k))
    return dict(U4_unequal_variances_class_program=out)


def collection_bound_mp(n, slo, shi, a=1):
    """The collection's ratio times L/(2 Pi), n times its ratio and 2 n Pi/L for the four-class design, in 60-digit
    arithmetic (the caps and the pivotal surplus are differences of numbers of order n)."""
    mp = mpmath.mp
    mp.dps = 60
    q = n // 4
    cnt = [q, q, q, n - 3 * q]
    tau = [mp.mpf(slo) ** 2, mp.mpf(slo) ** 2, mp.mpf(shi) ** 2, mp.mpf(shi) ** 2]
    w = [mp.mpf(1), mp.mpf(2), mp.mpf(1), mp.mpf(2)]
    s = [mp.sqrt(1 + t) for t in tau]
    c0 = 1 / mp.sqrt(2 * mp.pi)

    def u(k):
        m = sum(k)
        return mp.mpf(0) if m == 0 else c0 * (sum(kc * sc for kc, sc in zip(k, s))
                                               - mp.sqrt(m * m + sum(kc * t for kc, t in zip(k, tau))))
    V = u(cnt)
    W = sum(c * x for c, x in zip(cnt, w))
    p = [V * x / W for x in w]
    Sig = mp.sqrt(n * n + sum(c * t for c, t in zip(cnt, tau)))
    x = [c0 * sc * (1 - (n + t) / (sc * Sig)) for sc, t in zip(s, tau)]
    M = [V - u([cnt[j] - (j == c) for j in range(4)]) for c in range(4)]
    Pi = sum(c * m for c, m in zip(cnt, M)) - V
    L = sum(c * abs(pc - xc) for c, pc, xc in zip(cnt, p, x))
    k = cnt[a]
    uA = u([k if j == a else 0 for j in range(4)])
    E = M[a] - uA / k
    D = max(p[a] - uA / k, 0) + max(M[a] - p[a], 0)
    R = E / D
    return float(R * L / (2 * Pi)), float(n * R), float(2 * n * Pi / L)


def u5():
    out = {}
    for slo, shi in ((0.2, 0.4), (0.1, 0.5), (0.25, 0.25)):
        rows = []
        for n in (16, 64, 256, 1024, 4096, 16384, 10 ** 5, 10 ** 6, 10 ** 8):
            br, nr, pl = collection_bound_mp(n, slo, shi)
            rows.append(dict(n=n, bound_on_r=br, n_times_ratio=nr, two_n_Pi_over_L=pl))
        k, den = kappa_A(slo, shi, iv=True)
        out[f"sigma {slo}/{shi}"] = dict(rows=rows, kappa_A_interval=[float(mpmath.mpf(k.a)), float(mpmath.mpf(k.b))],
                                         betabar_yA_minus_betaA_interval=[float(mpmath.mpf(den.a)),
                                                                          float(mpmath.mpf(den.b))])
    grid = {}
    for slo in (0.05, 0.1, 0.2, 0.3):
        for shi in (0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0):
            if shi <= slo:
                continue
            k, den = kappa_A(slo, shi)
            grid[f"{slo}/{shi}"] = dict(kappa_A=float(k), condition_positive=bool(den > 0))
    out["grid_kappa_A"] = grid
    return dict(U5_explicit_collection=out)


def u6():
    iv = mpmath.iv
    iv.dps = 40
    tau = [iv.mpf("0.04")] * 3 + [iv.mpf("0.16")]
    c0 = 1 / iv.sqrt(2 * iv.pi)

    def u(S):
        if not S:
            return iv.mpf(0)
        return c0 * (sum(iv.sqrt(1 + tau[i]) for i in S) - iv.sqrt(len(S) ** 2 + sum(tau[i] for i in S)))
    gain_S = u([0, 3]) - u([3])
    gain_T = u([0, 1, 2, 3]) - u([1, 2, 3])
    diff = gain_T - gain_S
    return dict(U6_not_convex=dict(noise_variances=["0.04", "0.04", "0.04", "0.16"], member=1, S=[4], T=[2, 3, 4],
                                   marginal_to_S=[float(mpmath.mpf(gain_S.a)), float(mpmath.mpf(gain_S.b))],
                                   marginal_to_T=[float(mpmath.mpf(gain_T.a)), float(mpmath.mpf(gain_T.b))],
                                   marginal_to_T_minus_to_S=[float(mpmath.mpf(diff.a)), float(mpmath.mpf(diff.b))],
                                   certified_negative=bool(diff.b < 0)))


def main():
    t0 = time.time()
    res = dict(script="code/checks/unequal_variances_exactness_checks.py", master_seed=SEED,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               mpmath=mpmath.__version__)
    for f in (u6, u5, u2, u3, u1, u4):
        res.update(f())
        print(f.__name__, "done", round(time.time() - t0, 1), "s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
