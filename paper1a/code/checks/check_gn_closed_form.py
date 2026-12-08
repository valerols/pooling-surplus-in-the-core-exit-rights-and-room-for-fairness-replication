r"""check_gn_closed_form.py: checks of the closed form of the fixed-membership limit.

Deterministic evaluation, not a simulation. The model is that of Lemma 133 (lem:fixedn) (equal types, standard
normal shocks, normal noises with variance tau, price gap one, no storage) with needs weights in {1, 2}. Checks:
  1. Lemma 1, h(s) = (s sqrt(1+tau) - sqrt(s^2 + s tau))/sqrt(2 pi), against a seeded Monte Carlo of the definition
     (seed 20261102, 400,000 markets per size; agreement within 4 standard errors);
  2. Proposition 1 (closed form of F_inf for two needs levels) against the exact linear program of the budget on the
     expected game (scipy HiGHS), every k, n = 3, 4, 6, 8; tolerance 1e-7;
  3. the exact factorization r_inf = (1-a1)(1-a2)(1+a3)/(1+a4) of Theorem B (60-digit arithmetic, tolerance 1e-40);
  4. Lemma B1, |n(1 - r_inf) - d(k/n)| <= K/n, on a grid of n >= n0 and every k in [n/4, 3n/4];
  5. Theorem B, |n g(n) - c| <= (K + D2/8)/n + (2c + 2n) exp(-n/8), at n = n0, 2 n0 and 1000;
  6. Theorems A and C numerically: g(n) > 0 and E[n F_inf | w nonconstant] approaching C* = 3 tau/beta.
Checks 3 to 5 run for tau = 1/16 (the runners' sigma = 0.25), 1/4 and 1. They are evidence for the stated
constants, not a substitute for the proofs in the note.

Outputs: results/gn_closed_form.json, results/gn_closed_form.txt, theory/gn-data.tex (macros, generated, do not edit).
Run from anywhere: python paper1a/code/checks/check_gn_closed_form.py   (about one minute; needs numpy, scipy, mpmath)
"""
from __future__ import annotations
import itertools, json, math, platform
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import mpmath as mpm
from mpmath import mp, mpf

PAPER = Path(__file__).resolve().parents[2]
RESULTS, THEORY = PAPER / "results", PAPER / "theory"
SEED = 20261102
mp.dps = 60


def make(tau):
    tau = mpf(tau); B = mpm.sqrt(1 + tau); beta = B - 1
    g = lambda s: mpm.sqrt(1 + tau / s)
    f = lambda s: mpm.sqrt(s * s + s * tau)
    h = lambda s: s * (B - g(s)) if s > 0 else mpf(0)
    return tau, beta, g, f, h


def F_closed(n, k, h):
    if k in (0, n):
        return mpf(1)
    hn = h(n); phik = h(k) / k; psik = (hn - h(n - k)) / k; pH = 2 * hn / (n + k)
    return mpf(1) if pH <= psik else (psik - phik) / (pH - phik)


def r_inf(n, k, h):
    if k in (0, n):
        return mpf(0)
    hn = h(n); L = 2 * hn * k * (n - k) / (n * (n + k)); Pi = n * (hn - h(n - 1)) - hn
    return F_closed(n, k, h) * L / (2 * Pi)


def g_of_n(n, h):
    w = [mpm.binomial(n, k) * mpf(2) ** (-n) for k in range(n + 1)]
    return 1 - sum(w[k] * r_inf(n, k, h) for k in range(n + 1))


def constants(tau, beta):
    Abar = 9 * tau / 4 + 5 * tau / (2 * beta) + 4 * tau**2 + tau / 2 + tau**2 / 2 + tau**2 / (8 * beta) + 15 * tau**2 / beta
    n0 = int(mpm.ceil(max(30 * tau / beta, 8 * Abar))) + 4
    K = 4 * tau**2 + tau**2 / (8 * beta) + tau / 2 + tau**2 / 2 + 15 * tau**2 / beta + 3 * Abar**2
    D2 = 64 * tau + 64 * tau / beta
    c = 3 * tau / (2 * beta) + tau / 4
    return Abar, n0, K, D2, c


def main():
    out = dict(script="code/checks/check_gn_closed_form.py", python=platform.python_version(), numpy=np.__version__,
               seed=SEED, note="a working note", checks={})
    L = []
    tau, beta, g, f, h = make(mpf(1) / 16)
    rng = np.random.default_rng([SEED, 1])
    mc = {}
    for s in (1, 2, 5, 20):
        a = rng.normal(size=(400000, 1)); z = a + 0.25 * rng.normal(size=(400000, s))
        m = np.minimum(np.clip(z, 0, None).sum(1), np.clip(-z, 0, None).sum(1))
        closed = float(h(s)) / math.sqrt(2 * math.pi)
        se = m.std() / math.sqrt(len(m))
        ok = abs(m.mean() - closed) <= 4 * se + 1e-12
        mc[s] = dict(closed=closed, mc=float(m.mean()), se=float(se), ok=bool(ok)); assert ok, mc[s]
    out["checks"]["lemma1_monte_carlo"] = mc
    L.append("1. Lemma 1 vs Monte Carlo (4 SE): " + ", ".join(f"s={s} ok" for s in mc))
    worst = 0.0
    for n in (3, 4, 6, 8):
        for k in range(1, n):
            w = np.array([2.0] * k + [1.0] * (n - k)); V = float(h(n)); p = V * w / w.sum()
            A, b = [], []
            for r in range(1, n):
                for S in itertools.combinations(range(n), r):
                    mvec = np.zeros(n); mvec[list(S)] = 1; vS = float(h(r)); pS = p[list(S)].sum()
                    A.append(np.r_[-mvec, vS]); b.append(0.0)
                    A.append(np.r_[-mvec, pS]); b.append(pS - vS)
            res = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(A), b_ub=np.array(b), A_eq=np.array([np.r_[np.ones(n), -V]]),
                          b_eq=[0.0], bounds=[(None, None)] * n + [(0, 1)], method="highs")
            worst = max(worst, abs((1 - res.x[-1]) - float(F_closed(n, k, h))))
    assert worst < 1e-7, worst
    out["checks"]["prop1_vs_lp_max_abs_diff"] = worst
    L.append(f"2. Proposition 1 vs exact LP, n = 3, 4, 6, 8, every k: max |diff| = {worst:.1e}")
    out["checks"]["theoremB"] = {}
    for tv in (mpf(1) / 16, mpf(1) / 4, mpf(1)):
        tau, beta, g, f, h = make(tv)
        Abar, n0, K, D2, c = constants(tau, beta)
        kap = lambda s: tau**2 / (4 * (s + tau / 2 + f(s)))
        mu = lambda s: (tau**2 / (4 * s * s)) / (1 + tau / (2 * s) + g(s))
        d = lambda r: (tau / 4) * (1 / r + 1 / (1 - r) - 1) + tau / (2 * beta) * (1 + 1 / r) - tau / 2
        fact_err = mpf(0); b1 = mpf(0); smax = mpf(0)
        grid = list(range(n0, n0 + 60)) + [200, 500, 1000, 3000, 10000]
        for n in grid:
            for k in range(-(-n // 4), (3 * n) // 4 + 1):
                hn = h(n); psik = (hn - h(n - k)) / k; pH = 2 * hn / (n + k)
                assert pH > psik, ("regime", n, k)
                a1 = 2 * (kap(k) + kap(n - k) - kap(n)) / tau
                a2 = (tau / (2 * n) - mu(n)) / beta
                a3 = tau / (4 * (n - 1)) + tau / (4 * n) - (mu(n - 1) + mu(n)) / 2
                a4 = (n + k) / (beta * (n - k)) * (tau * (mpf(1) / (2 * k) - mpf(1) / (n + k)) + 2 * n * mu(n) / (n + k) - mu(k))
                r = r_inf(n, k, h)
                fact_err = max(fact_err, abs(r - (1 - a1) * (1 - a2) * (1 + a3) / (1 + a4)))
                smax = max(smax, (abs(a1) + abs(a2) + abs(a3) + abs(a4)) * n / Abar)
                b1 = max(b1, abs(n * (1 - r) - d(mpf(k) / n)) * n / K)
        assert fact_err < mpf(10) ** -40 and b1 <= 1 and smax <= 1
        tb = {}
        for n in (n0, 2 * n0, 1000):
            gn = g_of_n(n, h); bound = (K + D2 / 8) / n + (2 * c + 2 * n) * mpm.exp(-mpf(n) / 8)
            tb[n] = dict(n_g=float(n * gn), c=float(c), abs_diff=float(abs(n * gn - c)), bound=float(bound))
            assert abs(n * gn - c) <= bound
        out["checks"]["theoremB"][float(tv)] = dict(n0=n0, Abar=float(Abar), K=float(K), D2=float(D2), c=float(c),
                                                     factorization_max_err=float(fact_err), lemmaB1_max_ratio=float(b1),
                                                     s_over_Abar_max=float(smax), bound_checks=tb)
        L.append(f"3-5. tau = {float(tv)}: n0 = {n0}, K = {float(K):.4g}; factorization error {float(fact_err):.1e}; "
                 f"Lemma B1 uses at most {float(b1):.2f} of K; s <= {float(smax):.2f} Abar/n; Theorem B bound holds at n = "
                 + ", ".join(str(x) for x in tb))
    tau, beta, g, f, h = make(mpf(1) / 16)
    Abar, n0, K, D2, c = constants(tau, beta)
    vals = {}
    for n in (10, 15, 20, 25, 30, 40, 100, 1000):
        gn = g_of_n(n, h)
        nF = sum(mpm.binomial(n, k) * mpf(2) ** (-n) * n * F_closed(n, k, h) for k in range(1, n)) / (1 - 2 * mpf(2) ** (-n))
        vals[n] = dict(g=float(gn), n_g=float(n * gn), mean_nF_nonconstant=float(nF))
        assert gn > 0
    out["sigma_0p25"] = dict(values=vals, c=float(c), Cstar=float(3 * tau / beta))
    for n, v in vals.items():
        L.append(f"6. sigma = 0.25, n = {n}: g = {v['g']:.4f}, n g = {v['n_g']:.4f}, E[nF | nonconstant] = {v['mean_nF_nonconstant']:.4f}")
    L.append(f"   c = 3 tau/(2 beta) + tau/4 = {float(c):.4f}; C* = 3 tau/beta = {float(3 * tau / beta):.4f}")
    (RESULTS / "gn_closed_form.json").write_text(json.dumps(out, indent=1, default=str))
    (RESULTS / "gn_closed_form.txt").write_text("\n".join(L) + "\n")
    names = {10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive", 30: "Thirty"}
    M = ["% generated by code/checks/check_gn_closed_form.py -- do not edit by hand"]
    for n, nm in names.items():
        M.append(f"\\newcommand{{\\gnClosed{nm}}}{{{vals[n]['g']:.3f}}}")
    M += [f"\\newcommand{{\\gnConst}}{{{float(c):.2f}}}", f"\\newcommand{{\\gnCstar}}{{{float(3 * tau / beta):.2f}}}",
          f"\\newcommand{{\\gnNgThousand}}{{{vals[1000]['n_g']:.2f}}}"]
    (THEORY / "gn-data.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L)); print("OK: all checks passed")


if __name__ == "__main__":
    main()
