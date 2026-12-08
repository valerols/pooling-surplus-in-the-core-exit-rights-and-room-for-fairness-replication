"""Independent recheck of a working note (independent check).

Run from paper1a:   python results/unequal-variances-exactness-recheck/recheck.py
Writes results/unequal-variances-exactness-recheck/recheck.json. Own code; it imports nothing from the author's script.
Master seed: the integer tuple (2026, 12, 2, 7); instance j of check R8 uses numpy.random.default_rng([2026, 12, 2, 7, j]).

R1  Proposition 1(b): E[U^+ 1{V < 0}] = (1 - rho)/(2 sqrt(2 pi)) by one-dimensional quadrature (mpmath, 40 digits)
    of int_0^inf u phi(u) Phi(-rho u / sqrt(1 - rho^2)) du, at several rho [computed].
R2  Proposition 2(a): max over balanced collections of sum lambda_S u(S) (Bondareva-Shapley LP, HiGHS) against u(N),
    random unequal variances, n = 3 to 7; and Pibar > 0 [computed].
Index  Proposition 3: the independent checker's class program against the independent checker's program over all coalitions, n = 8 and 12 [computed].
R4  Proposition 4(b): the three marginal contributions in arb ball arithmetic from exact rationals [certified].
R5  Proposition 5: kappa_A, betabar y_a - beta_a, Lambda, the limsup bound on n Fbar_n, in arb at 256 bits from exact
    rational variances (0.2^2 = 1/25 and so on) [certified]; the gap between the exact value and the value at the
    binary doubles nearest to 0.2, 0.4, 0.1 (the author's inputs) [certified].
R6  Proposition 5 at finite n: the collection's bound on rbar_n, R L/(2 Pi), at n = 16, 32, 64, 100, 128 in arb
    [certified]; the class program's Fbar_n against R [computed]; the limits of (a), (b) at n up to 10^8 [certified
    values]; Pibar against c0 taubar/2 [certified values].
Berry-Esseen  Section 7: (B6) of Assumption 2 (ass:markets) in the design: x°_i = c0 beta_i (quadrature) and d0 = Lambda/betabar.
R8  Proposition 2 by simulation: the finite game with n = 8 members (design 0.2/0.4, two per class), T = 2*10^5
    markets, 4 replications: F, L/T, Pi/T, r against the limit game [estimated].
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
from flint import arb, ctx, fmpq
from scipy.optimize import linprog

MASTER = (2026, 12, 2, 7)
HERE = Path(__file__).resolve().parent
ctx.prec = 256


def arb_str(x, d=25):
    return x.str(d, radius=True)


C0 = 1 / math.sqrt(2 * math.pi)


def u_float(tau_S):
    tau_S = np.asarray(tau_S, float)
    if tau_S.size == 0:
        return 0.0
    m = tau_S.size
    return C0 * (np.sqrt(1 + tau_S).sum() - math.sqrt(m * m + tau_S.sum()))


def budget_lp(coal_vals, coal_mats, pvec, V, nvar):
    """Max alpha s.t. y.k >= (1-alpha) u_k, y.k + alpha p.k >= u_k, y.cnt + alpha V = V.
    coal_mats: rows k (count or indicator vectors), coal_vals u_k; pvec per variable; returns alpha."""
    K = np.asarray(coal_mats, float)
    uk = np.asarray(coal_vals, float)
    pk = K @ pvec
    A1 = np.hstack([-K, -uk[:, None]])
    A2 = np.hstack([-K, -pk[:, None]])
    A = np.vstack([A1, A2])
    b = np.concatenate([-uk, -uk])
    return A, b


def solve_budget(K, uk, p, cnt, V):
    A, b = budget_lp(uk, K, p, V, len(cnt))
    c = np.zeros(len(cnt) + 1)
    c[-1] = -1
    res = linprog(c, A_ub=A, b_ub=b, A_eq=[np.r_[np.asarray(cnt, float), V]], b_eq=[V],
                  bounds=[(None, None)] * len(cnt) + [(0, 1)], method="highs",
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    assert res.status == 0, res.message
    return float(res.x[-1])


def r1():
    mpmath.mp.dps = 40
    out = []
    for rho in ("0.1", "0.5", "0.9", "0.99"):
        r = mpmath.mpf(rho)
        f = lambda u: u * mpmath.npdf(u) * mpmath.ncdf(-r * u / mpmath.sqrt(1 - r * r))
        q = mpmath.quad(f, [0, mpmath.inf])
        closed = (1 - r) / (2 * mpmath.sqrt(2 * mpmath.pi))
        out.append(dict(rho=rho, quadrature=float(q), closed_form=float(closed), difference=float(q - closed)))
    return dict(R1_stein_identity=out)


def r2():
    rng = np.random.default_rng(list(MASTER) + [0])
    rows = []
    for n in range(3, 8):
        for rep in range(5):
            tau = rng.uniform(0.005, 1.0, n)
            coals = [S for k in range(1, n) for S in itertools.combinations(range(n), k)]
            uS = np.array([u_float(tau[list(S)]) for S in coals])
            Ainc = np.zeros((n, len(coals)))
            for j, S in enumerate(coals):
                Ainc[list(S), j] = 1
            res = linprog(-uS, A_eq=Ainc, b_eq=np.ones(n), bounds=[(0, None)] * len(coals), method="highs")
            uN = u_float(tau)
            Pi = (n - 1) * uN - sum(u_float(np.delete(tau, i)) for i in range(n))
            rows.append(dict(n=n, max_balanced_sum=-res.fun, uN=uN, gap=uN + res.fun, Pibar=Pi))
    return dict(R2_strict_balancedness=dict(rows=rows, min_gap=min(r["gap"] for r in rows),
                                             min_Pibar=min(r["Pibar"] for r in rows)))


def class_design(n, slo2, shi2):
    q = n // 4
    cnt = [q, q, q, n - 3 * q]
    tau = [slo2, slo2, shi2, shi2]
    w = [1.0, 2.0, 1.0, 2.0]
    return cnt, tau, w


def class_budget(cnt, tau, w):
    tau = np.asarray(tau, float)
    s = np.sqrt(1 + tau)
    K = np.array([k for k in itertools.product(*[range(c + 1) for c in cnt])
                  if 0 < sum(k) and list(k) != list(cnt)], float)
    m = K.sum(1)
    uk = C0 * (K @ s - np.sqrt(m * m + K @ tau))
    n = sum(cnt)
    V = C0 * (np.dot(cnt, s) - math.sqrt(n * n + np.dot(cnt, tau)))
    p = V * np.asarray(w) / np.dot(cnt, w)
    return solve_budget(K, uk, p, cnt, V)


def full_budget(tau_m, w_m):
    n = len(tau_m)
    K = np.array([[1.0 if i in S else 0.0 for i in range(n)]
                  for k in range(1, n) for S in itertools.combinations(range(n), k)])
    s = np.sqrt(1 + tau_m)
    m = K.sum(1)
    uk = C0 * (K @ s - np.sqrt(m * m + K @ tau_m))
    V = u_float(tau_m)
    p = V * w_m / w_m.sum()
    return solve_budget(K, uk, p, np.ones(n), V)


def r3():
    rows = []
    for n in (8, 12):
        for slo2, shi2 in ((0.0625, 0.0625), (0.04, 0.16), (0.01, 0.25)):
            cnt, tau, w = class_design(n, slo2, shi2)
            Fc = class_budget(cnt, tau, w)
            Ff = full_budget(np.repeat(tau, cnt), np.repeat(w, cnt))
            rows.append(dict(n=n, variances=[slo2, shi2], F_class=Fc, F_all=Ff, difference=Fc - Ff))
    return dict(R3_class_reduction=rows)


def A(x):
    return arb(fmpq(*x)) if isinstance(x, tuple) else arb(x)


C0A = 1 / (2 * arb.pi()).sqrt()


def u_arb(counts, taus):
    m = sum(counts)
    if m == 0:
        return arb(0)
    return C0A * (sum((arb(c) * (1 + t).sqrt() for c, t in zip(counts, taus)), arb(0))
                  - (arb(m) ** 2 + sum((arb(c) * t for c, t in zip(counts, taus)), arb(0))).sqrt())


def r4():
    t1 = A((1, 25))
    t4 = A((4, 25))
    u = lambda a, b: u_arb([a, b], [t1, t4])
    to_S = u(1, 1) - u(0, 1)
    to_T = u(3, 1) - u(2, 1)
    d = to_T - to_S
    return dict(R4_not_convex=dict(marginal_to_S=arb_str(to_S), marginal_to_T=arb_str(to_T),
                                   T_minus_S=arb_str(d), certified_negative=bool(d < 0)))


def kappa_arb(taus, ys, qa_idx=1, q=A((1, 4))):
    beta = [(1 + t).sqrt() - 1 for t in taus]
    bbar = q * sum(beta, arb(0))
    tbar = q * sum(taus, arb(0))
    Lam = q * sum(((bbar * y - b).__abs__() for y, b in zip(ys, beta)), arb(0))
    G = bbar * ys[qa_idx] - beta[qa_idx]
    X = tbar + taus[qa_idx] * (1 / q - 1)
    return dict(kappa=X * Lam / (2 * tbar * G), G=G, Lambda=Lam, nF_bound=X / (2 * G), betabar=bbar,
                d0=Lam / bbar, taubar=tbar)


def r5():
    ys = [A((2, 3)), A((4, 3)), A((2, 3)), A((4, 3))]
    out = {}
    for name, lo, hi, lo_d, hi_d in (("0.2/0.4", (1, 25), (4, 25), 0.2, 0.4),
                                     ("0.1/0.5", (1, 100), (1, 4), 0.1, 0.5),
                                     ("0.25/0.25", (1, 16), (1, 16), 0.25, 0.25)):
        k = kappa_arb([A(lo), A(lo), A(hi), A(hi)], ys)
        kd = kappa_arb([arb(lo_d) ** 2, arb(lo_d) ** 2, arb(hi_d) ** 2, arb(hi_d) ** 2], ys)
        out[name] = {key: arb_str(v) for key, v in k.items()}
        out[name]["kappa_at_binary_doubles"] = arb_str(kd["kappa"])
        out[name]["kappa_exact_minus_at_doubles"] = arb_str(k["kappa"] - kd["kappa"], 5)
        out[name]["exact_in_point_enclosure_at_doubles"] = bool(kd["kappa"].overlaps(k["kappa"]))
    return dict(R5_constants=out)


def design_arb(n, lo, hi):
    q = n // 4
    cnt = [q, q, q, n - 3 * q]
    taus = [A(lo), A(lo), A(hi), A(hi)]
    w = [arb(1), arb(2), arb(1), arb(2)]
    s = [(1 + t).sqrt() for t in taus]
    V = u_arb(cnt, taus)
    W = sum((arb(c) * x for c, x in zip(cnt, w)), arb(0))
    p = [V * x / W for x in w]
    Sig = (arb(n) ** 2 + sum((arb(c) * t for c, t in zip(cnt, taus)), arb(0))).sqrt()
    xb = [C0A * sc * (1 - (n + t) / (sc * Sig)) for sc, t in zip(s, taus)]
    M = [V - u_arb([cnt[j] - (1 if j == c else 0) for j in range(4)], taus) for c in range(4)]
    Pi = sum((arb(c) * m for c, m in zip(cnt, M)), arb(0)) - V
    L = sum((arb(c) * (pc - xc).__abs__() for c, pc, xc in zip(cnt, p, xb)), arb(0))
    k = cnt[1]
    uA = u_arb([0, k, 0, 0], taus)
    E = M[1] - uA / k
    D1 = p[1] - uA / k
    D2 = M[1] - p[1]
    return dict(cnt=cnt, V=V, Pi=Pi, L=L, E=E, D1=D1, D2=D2, taubar=sum(taus, arb(0)) / 4,
                sumx_minus_V=sum((arb(c) * x for c, x in zip(cnt, xb)), arb(0)) - V)


def r6():
    out = {}
    for name, lo, hi, s2 in (("0.2/0.4", (1, 25), (4, 25), (0.04, 0.16)), ("0.1/0.5", (1, 100), (1, 4), (0.01, 0.25))):
        rows = []
        for n in (16, 32, 64, 100, 128):
            d = design_arb(n, lo, hi)
            assert d["D1"] > 0 and d["D2"] < 0, "sign pattern of D"
            R = d["E"] / d["D1"]
            bound = R * d["L"] / (2 * d["Pi"])
            cnt, tau, w = class_design(n, *s2)
            F = class_budget(cnt, tau, w)
            rows.append(dict(n=n, collection_ratio=arb_str(R, 20), bound_on_r=arb_str(bound, 20),
                             bound_below_0_70=bool(bound < arb("0.7")), F_class_program=F,
                             F_minus_R=F - float(R.mid()), r_class_program=F * float((d["L"] / (2 * d["Pi"])).mid()),
                             sum_xbar_minus_V=arb_str(d["sumx_minus_V"], 5)))
        lim = []
        for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 8):
            d = design_arb(n, lo, hi)
            R = d["E"] / d["D1"]
            lim.append(dict(n=n, nE=arb_str(n * d["E"], 15), D=arb_str(d["D1"], 15),
                            Lbar_over_n=arb_str(d["L"] / n, 15), Pibar=arb_str(d["Pi"], 15),
                            Pibar_minus_c0_taubar_over_2_times_n=arb_str(n * (d["Pi"] - C0A * d["taubar"] / 2), 10),
                            bound_on_r=arb_str(R * d["L"] / (2 * d["Pi"]), 15), nR=arb_str(n * R, 15)))
        d = design_arb(4, lo, hi)
        taus = [A(lo), A(lo), A(hi), A(hi)]
        tbar = sum(taus, arb(0)) / 4
        out[name] = dict(finite_n=rows, large_n=lim,
                         limit_nE=arb_str(C0A / 2 * (tbar + taus[1] * 3), 15),
                         limit_Pibar=arb_str(C0A * tbar / 2, 15))
    return dict(R6_collection=out)


def r7():
    mpmath.mp.dps = 30
    out = {}
    for t in ("0.04", "0.16", "0.01", "0.25"):
        tau = mpmath.mpf(t)
        s = mpmath.sqrt(1 + tau)
        r = 1 / s
        f = lambda u: u * mpmath.npdf(u) * mpmath.ncdf(-r * u / mpmath.sqrt(1 - r * r))
        xo = 2 * s * mpmath.quad(f, [0, mpmath.inf])
        out[t] = dict(x_circ=float(xo), c0_beta=float((s - 1) / mpmath.sqrt(2 * mpmath.pi)))
    return dict(R7_B6=out)


def r8():
    tau_c = np.array([0.04, 0.04, 0.16, 0.16])
    w_c = np.array([1.0, 2.0, 1.0, 2.0])
    tau = np.repeat(tau_c, 2)
    w = np.repeat(w_c, 2)
    n = 8
    coals = [S for k in range(1, n) for S in itertools.combinations(range(n), k)]
    Kmat = np.zeros((n, len(coals)))
    for j, S in enumerate(coals):
        Kmat[list(S), j] = 1
    uS = np.array([u_float(tau[list(S)]) for S in coals])
    uN = u_float(tau)
    Sig = math.sqrt(n * n + tau.sum())
    s = np.sqrt(1 + tau)
    xbar = C0 * s * (1 - (n + tau) / (s * Sig))
    pbar = uN * w / w.sum()
    Fbar = solve_budget(Kmat.T, uS, pbar, np.ones(n), uN)
    Pibar = (n - 1) * uN - sum(u_float(np.delete(tau, i)) for i in range(n))
    Lbar = np.abs(pbar - xbar).sum()
    rbar = Fbar * Lbar / (2 * Pibar)
    T, chunk = 200_000, 50_000
    reps = []
    for j in range(4):
        rng = np.random.default_rng(list(MASTER) + [j])
        vS = np.zeros(len(coals))
        vN = 0.0
        x = np.zeros(n)
        for _ in range(T // chunk):
            a = rng.standard_normal(chunk)
            z = a[:, None] + rng.standard_normal((chunk, n)) * np.sqrt(tau)
            zp, zm = np.clip(z, 0, None), np.clip(-z, 0, None)
            vS += np.minimum(zp @ Kmat, zm @ Kmat).sum(0)
            vN += np.minimum(zp.sum(1), zm.sum(1)).sum()
            short = z.sum(1) < 0
            x += np.where(short[:, None], zp, zm).sum(0)
        p = vN * w / w.sum()
        F = solve_budget(Kmat.T, vS / T, p / T, np.ones(n), vN / T)
        vNi = np.array([vS[coals.index(tuple(k for k in range(n) if k != i))] for i in range(n)])
        Pi = (n - 1) * vN - vNi.sum()
        L = np.abs(p - x).sum()
        reps.append(dict(seed=list(MASTER) + [j], F=F, L_over_T=L / T, Pi_over_T=Pi / T, r=F * L / (2 * Pi)))
    rs = np.array([r["r"] for r in reps])
    return dict(R8_finite_game_simulation=dict(n=n, T=T, limit=dict(Fbar=Fbar, Lbar=Lbar, Pibar=Pibar, rbar=rbar),
                                               replications=reps, mean_r=float(rs.mean()),
                                               se_r=float(rs.std(ddof=1) / math.sqrt(len(rs)))))


def main():
    t0 = time.time()
    res = dict(script="results/unequal-variances-exactness-recheck/recheck.py", master_seed=list(MASTER),
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               mpmath=mpmath.__version__, arb_precision_bits=ctx.prec)
    for f in (r1, r2, r3, r4, r5, r6, r7, r8):
        res.update(f())
        print(f.__name__, round(time.time() - t0, 1), flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    (HERE / "recheck.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
