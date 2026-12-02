r"""verify_rate.py: numerical checks of the general rate theorem (research note for an earlier revision).

Checks, for linear production games v(S) = max{c.x : A x <= b(S), x >= 0} with members drawn at random:
  1. lemma     the shadow-price formula for the pivotal surplus Pi (Lemma 1) against direct LP computation
  2. scaling   Pr(Pi > 0) and E Pi for growing n: exponential decay (nondegenerate) vs n^(-1/2) (degenerate)
  3. markets   many separate markets with spread imbalances (energy-like): n * Pi / V / sqrt(ln n) should stay flat
  4. budget    the needs budget F itself for small n (exact LP over all groups): F*L <= 2*Pi, and E F ~ n^(-1/2)
               in the balanced glove market (part (d) of the theorem)

Run from Research:   python tools\verify_rate.py            (all checks, about 5-15 minutes)
                     python tools\verify_rate.py scaling    (one check)
                     python tools\verify_rate.py --quick    (fewer draws, about a minute)
Results: tools\output\verify_rate\  (one .csv per check + summary.txt). Send summary.txt to the assistant.
Needs: numpy, scipy (already installed for the calibration).
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parent / "output" / "verify_rate"
OUT.mkdir(parents=True, exist_ok=True)
QUICK = "--quick" in sys.argv
RNG = np.random.default_rng(20261012)
LOG: list[str] = []


def say(line: str = "") -> None:
    print(line, flush=True)
    LOG.append(line)


def lp_value(A, c, b) -> float:
    r = linprog(-c, A_ub=A, b_ub=b, bounds=[(0, None)] * len(c), method="highs")
    return -r.fun


def dual_vertices(A, c) -> np.ndarray:
    """Vertices of {y >= 0 : y^T A >= c} by enumerating bases (fine for m <= 4)."""
    m, k = A.shape
    rows = [(A[:, j], c[j]) for j in range(k)] + [(np.eye(m)[i], 0.0) for i in range(m)]
    out: list[np.ndarray] = []
    for comb in itertools.combinations(range(len(rows)), m):
        M = np.array([rows[q][0] for q in comb])
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        y = np.linalg.solve(M, np.array([rows[q][1] for q in comb]))
        if (y >= -1e-9).all() and (y @ A >= c - 1e-9).all() and not any(np.allclose(y, z) for z in out):
            out.append(np.maximum(y, 0))
    return np.array(out)


def pivotal(Y, b):
    """V, Pi, dual-price split x* from the shadow-price formula (Lemma 1)."""
    B = b.sum(0)
    vals = Y @ B
    ys = Y[vals.argmin()]
    D = Y - ys
    Pi_i = np.maximum(0.0, (b @ D.T - D @ B).max(1))
    return vals.min(), Pi_i.sum(), b @ ys


A3 = np.array([[1.0, 0.4, 0.7], [0.3, 1.0, 0.5], [0.6, 0.2, 1.0]])
C3 = np.array([1.0, 0.9, 1.1])
Y3 = dual_vertices(A3, C3)


def degenerate_mean():
    mu0 = np.array([0.5, 0.5, 0.5])
    o = np.argsort(Y3 @ mu0)
    u = Y3[o[1]] - Y3[o[0]]
    return np.clip(mu0 - (u @ mu0) / (u @ u) * u, 0.05, None)


def draw(mu, n):
    return np.clip(mu + RNG.uniform(-0.3, 0.3, (n, len(mu))) * mu.mean(), 0, None)


def check_lemma():
    say("== 1. Lemma 1: M_i - y*.b_i = max_k (delta_k.b_i - delta_k.B)^+")
    worst, count = 0.0, 0
    for _ in range(100 if QUICK else 400):
        A = RNG.uniform(0.2, 1.0, (3, 3)); c = RNG.uniform(0.5, 1.5, 3)
        Y = dual_vertices(A, c); n = 6
        b = RNG.uniform(0, 1, (n, 3)); B = b.sum(0)
        V = lp_value(A, c, B)
        vals = Y @ B; ys = Y[vals.argmin()]; D = Y - ys
        worst = max(worst, abs(vals.min() - V))
        for i in range(n):
            Mi = V - lp_value(A, c, B - b[i])
            formula = max(0.0, ((D @ b[i]) - (D @ B)).max())
            worst = max(worst, abs((Mi - ys @ b[i]) - formula)); count += 1
    say(f"   {count} members checked; largest difference {worst:.2e}  ->  {'OK' if worst < 1e-8 else 'FAIL'}")
    return worst < 1e-8


def check_scaling():
    say("== 2. Scaling of the pivotal surplus (three resources, three products)")
    sizes = [25, 100, 400, 1600] if QUICK else [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
    reps = 300 if QUICK else 2000
    rows = []
    for name, mu in [("degenerate", degenerate_mean()), ("nondegenerate", np.array([0.5, 0.65, 0.4]))]:
        for n in sizes:
            pis, ratios = [], []
            for _ in range(reps):
                V, Pi, _ = pivotal(Y3, draw(mu, n)); pis.append(Pi); ratios.append(Pi / V)
            pis = np.array(pis)
            rows.append((name, n, (pis > 1e-12).mean(), pis.mean(), pis.mean() / np.sqrt(n), np.mean(ratios)))
            say(f"   {name:13s} n={n:5d}  Pr(Pi>0)={rows[-1][2]:.4f}  sqrt(n)*Pr={np.sqrt(n)*rows[-1][2]:6.3f}"
                f"  E Pi/sqrt(n)={rows[-1][4]:.4f}  E Pi/V={rows[-1][5]:.2e}")
    np.savetxt(OUT / "scaling.csv", np.array([r[1:] for r in rows]), delimiter=",",
               header="n,P(Pi>0),E Pi,E Pi/sqrt(n),E Pi/V  (degenerate rows first, then nondegenerate)", comments="")
    say("   expected: degenerate sqrt(n)*Pr(Pi>0) roughly constant; nondegenerate Pr(Pi>0) = 0 for large n")


def check_markets():
    say("== 3. Many markets with spread imbalances (energy-like hours): n*Pi/V/sqrt(ln n) should stay bounded")
    T = 200 if QUICK else 1000
    sizes = [10, 30, 100, 300, 1000] if QUICK else [10, 30, 100, 300, 1000, 3000]
    reps = 20 if QUICK else 60
    m_bias = RNG.uniform(-0.6, 0.6, T)
    rows = []
    for n in sizes:
        vals = []
        for _ in range(reps):
            prod = RNG.random((n, T)) < 0.5
            size = RNG.uniform(0.5, 1.5, (n, T))
            s = np.where(prod, size * (1 + m_bias), 0.0); d = np.where(~prod, size * (1 - m_bias), 0.0)
            S, Dm = s.sum(0), d.sum(0)
            V = np.minimum(S, Dm).sum()
            M = np.minimum(S, Dm)[None, :] - np.minimum(S[None, :] - s, Dm[None, :] - d)
            Pi = M.sum() - V
            vals.append(n * Pi / V)
        r = np.mean(vals)
        rows.append((n, r, r / np.sqrt(np.log(n))))
        say(f"   n={n:5d}  E[n*Pi/V]={r:8.3f}  divided by sqrt(ln n)={r/np.sqrt(np.log(n)):7.3f}")
    np.savetxt(OUT / "markets.csv", np.array(rows), delimiter=",", header="n,E[n Pi/V],E[n Pi/V]/sqrt(ln n)", comments="")


def needs_budget(v_of, n, p):
    """Exact needs budget F = 1 - beta* (Program 3 of Paper 1) by enumerating all proper groups."""
    groups = [S for r in range(1, n) for S in itertools.combinations(range(n), r)]
    V = v_of(tuple(range(n)))
    A_ub, b_ub = [], []
    for S in groups:
        vS = v_of(S); row = np.zeros(n + 1); row[list(S)] = -1.0
        a = row.copy(); a[n] = vS; A_ub.append(a); b_ub.append(0.0)
        mrow = row.copy(); pS = p[list(S)].sum(); mrow[n] = pS; A_ub.append(mrow); b_ub.append(pS - vS)
    A_eq = [np.r_[np.ones(n), -V]]
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=[0.0],
                bounds=[(None, None)] * n + [(0, 1)], method="highs")
    return 1 - r.x[n]


def check_budget():
    say("== 4. The needs budget F itself (exact, all groups)")
    sizes = [4, 6, 8, 10] if QUICK else [4, 6, 8, 10, 12]
    reps = 30 if QUICK else 150
    viol, rows = 0.0, []
    for n in sizes:
        Fs = []
        for _ in range(reps):
            b = draw(degenerate_mean(), n); w = RNG.choice([1.0, 2.0], n)
            V, Pi, xs = pivotal(Y3, b); p = V * w / w.sum(); L = np.abs(p - xs).sum()
            F = needs_budget(lambda S: (Y3 @ b[list(S)].sum(0)).min(), n, p)
            viol = max(viol, F * L - 2 * Pi)
        for _ in range(reps):
            prod = RNG.random(n) < 0.5
            v = lambda S: float(min(prod[list(S)].sum(), (~prod[list(S)]).sum()))
            V = v(tuple(range(n)))
            if V == 0:
                Fs.append(0.0); continue
            Fs.append(needs_budget(v, n, np.full(n, V / n)))
        EF = float(np.mean(Fs)); rows.append((n, EF, np.sqrt(2 / (np.pi * n))))
        say(f"   glove n={n:3d}  E F={EF:.3f}   sqrt(2/(pi n))={rows[-1][2]:.3f}   E F*sqrt(n)={EF*np.sqrt(n):.3f}")
    say(f"   largest F*L - 2*Pi over random production games: {viol:.2e}  ->  {'OK' if viol < 1e-7 else 'FAIL'}")
    np.savetxt(OUT / "budget.csv", np.array(rows), delimiter=",", header="n,E F (glove),sqrt(2/(pi n))", comments="")


CHECKS = {"lemma": check_lemma, "scaling": check_scaling, "markets": check_markets, "budget": check_budget}

if __name__ == "__main__":
    chosen = [a for a in sys.argv[1:] if a in CHECKS] or list(CHECKS)
    t0 = time.time()
    say(f"verify_rate.py  {time.strftime('%Y-%m-%d %H:%M')}  checks: {', '.join(chosen)}{'  (quick)' if QUICK else ''}")
    for name in chosen:
        t = time.time(); CHECKS[name](); say(f"   ({time.time() - t:.0f} s)")
    say(f"total {time.time() - t0:.0f} s; results in {OUT}")
    (OUT / "summary.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
