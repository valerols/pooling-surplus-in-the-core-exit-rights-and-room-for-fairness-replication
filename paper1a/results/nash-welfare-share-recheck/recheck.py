"""recheck.py: the independent recheck of a working note (Paper 1A).

Written by the independent checker without reading the author's check code for the parts below except to compare outputs
afterwards. Run from the repository root:   python3 paper1a/results/nash-welfare-share-recheck/recheck.py
Writes paper1a/results/nash-welfare-share-recheck/recheck.json.

Master seed: the integer tuple (2026, 12, 2, 35) (date of the recheck and the portfolio row R35). Every random draw uses
numpy.random.default_rng(numpy.random.SeedSequence([2026, 12, 2, 35, part, index])), with `part` the number of the
part below and `index` documented there. No hash() of a string anywhere.

Words: "certified" = python-flint arb ball arithmetic at 256 bits from exact rational inputs (the ball is printed and
its sign decided rigorously); "computed" = floating point or an LP / NLP solver without rigorous error control.

Parts.
  A  Certified values of kappa = MAD (1 - y1)/(2 Th) and kappa* = MAD (ytilde - y1)/(2 Th) at every law the note
     prints, from exact rational shares and levels (Q_t at exact t = 1/10, 1/100, 1/1000), and kappa(Q) for the
     uniform law on [1, 2] in closed form.
  B  Theorem 5 (a) to (d): two-level grid in closed form (computed), the two analytic limits of (a) and (c), the chain
     of inequalities of (b) at exact t (certified), and random laws with 2 to 6 levels (certified per law: sign of
     kappa* - 1 and of kappa* - kappa), plus adversarial laws with a rare lowest or highest level.
  C  The limit game (values h(|S|), tau = 1/16): (i) F_inf by an LP over all 2^n - 2 coalitions against the closed form
     of Proposition 58(a) (prop:gnw(a)), n <= 10; (ii) the Nash core rule by SLSQP over all coalitions against the independent checker's own pool-
     adjacent-violators solution of the prefix-relaxed problem, n <= 9; (iii) share/F at n = 10^2 .. 10^6 for the
     five fixed-share laws of the note's N5, a law with a rare low level, and drawn uniform weights (N6), with the full
     core check (sorted prefix sums) of every computed rule.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from flint import arb, ctx, fmpq
from scipy.optimize import linprog, minimize

ctx.prec = 256
MASTER = (2026, 12, 2, 35)
OUT = Path(__file__).resolve().parent / "recheck.json"
TAU = 1.0 / 16.0
SQ = math.sqrt(1 + TAU)
BETA = SQ - 1


def rng(part, index):
    return np.random.default_rng(np.random.SeedSequence(list(MASTER) + [part, index]))


def kappas_arb(shares, levels):
    """shares, levels: fmpq. Returns arb (kappa, kappa*, MAD, Th, y1)."""
    tot = sum(shares, fmpq(0))
    rho = [s / tot for s in shares]
    wbar = sum((r * w for r, w in zip(rho, levels)), fmpq(0))
    y = [w / wbar for w in levels]
    y1 = min(y)
    mad = sum((r * abs(t - 1) for r, t in zip(rho, y)), fmpq(0))
    up = sum((r * (t - 1) for r, t in zip(rho, y) if t > 1), fmpq(0))
    ey = sum((r * t * (t - 1) for r, t in zip(rho, y) if t > 1), fmpq(0))
    ytil = ey / up
    th = sum((arb(r) * arb(t) * arb(t).log() for r, t in zip(rho, y)), arb(0))
    k = arb(mad) * arb(1 - y1) / (2 * th)
    ks = arb(mad) * arb(ytil - y1) / (2 * th)
    return k, ks, mad, th, y1, ytil


def s(x, d=12):
    return x.str(d, radius=True) if isinstance(x, arb) else str(x)


def q(a, b=1):
    return fmpq(a, b)


def part_a():
    laws = {
        "1,2 equal": ([q(1), q(1)], [q(1), q(2)]),
        "1,2,3 equal": ([q(1)] * 3, [q(1), q(2), q(3)]),
        "1,9,11 in 0.01,0.50,0.49": ([q(1, 100), q(50, 100), q(49, 100)], [q(1), q(9), q(11)]),
        "two levels, high share 0.001, R=2": ([q(999, 1000), q(1, 1000)], [q(1), q(2)]),
        "two levels, high share 0.01, R=100": ([q(99, 100), q(1, 100)], [q(1), q(100)]),
        "two levels, high share 0.01, R=2": ([q(99, 100), q(1, 100)], [q(1), q(2)]),
        "two levels, high share 0.999, R=1e4": ([q(1, 1000), q(999, 1000)], [q(1), q(10000)]),
        "two levels, high share 0.1, R=2": ([q(9, 10), q(1, 10)], [q(1), q(2)]),
        "two levels, high share 0.9, R=2": ([q(1, 10), q(9, 10)], [q(1), q(2)]),
    }
    for t in (q(1, 10), q(1, 100), q(1, 1000)):
        b = (t * t + t / 2) / (q(1, 2) - t * t)
        laws[f"Q_t, t={t}"] = ([t * t, q(1, 2), q(1, 2) - t * t], [q(1, 2), 1 - t / 2, 1 + b / 2])
    out = {}
    for name, (sh, lv) in laws.items():
        k, ks, mad, th, y1, yt = kappas_arb(sh, lv)
        out[name] = dict(kappa=s(k), kappa_star=s(ks), MAD=str(mad), Th=s(th), y1=str(y1), ytilde=str(yt))
    k, ks, mad, th, *_ = kappas_arb([q(1), q(1)], [q(1), q(2)])
    d = k - 1 / (18 * th)
    out["1,2 equal: kappa - 1/(18 Th)"] = s(d, 5)
    out["1,2 equal: kappa < 1 certified"] = bool(k < 1)
    thq = (2 * arb(2).log() - arb(q(3, 4))) / arb(q(3, 2)) - arb(q(3, 2)).log()
    kq = arb(q(1, 6)) * arb(q(1, 3)) / (2 * thq)
    out["uniform[1,2]"] = dict(Th_Q=s(thq), kappa_Q=s(kq))
    rem = {}
    for e in (q(1, 100), q(1, 1000), q(1, 10 ** 6)):
        k2, *_ = kappas_arb([e, (1 - e) / 2, (1 - e) / 2], [q(1, 2), q(1), q(2)])
        rem[str(e)] = s(k2, 8)
    out["1,2 equal plus share eps at 1/2"] = rem
    return out


def f(u):
    return u * math.log(u) - u + 1


def two_level(rho, R):
    """Rho = share of the high level, levels 1 and R; floating point from the closed forms of the note's proof."""
    wbar = 1 - rho + rho * R
    yl, yh = 1 / wbar, R / wbar
    sgap = yh - yl
    th = (1 - rho) * f(yl) + rho * f(yh)
    return rho ** 2 * (1 - rho) * sgap ** 2 / th, rho * (1 - rho) * sgap ** 2 / th


def part_b():
    out = {}
    rhos = np.concatenate([np.logspace(-4, -1, 31), np.linspace(0.11, 0.89, 79), 1 - np.logspace(-1, -4, 31)])
    Rs = np.concatenate([1 + np.logspace(-3, 0, 31), np.logspace(np.log10(2.1), 5, 60)])
    kmax, ksmin, bad = (-1, None), (1e99, None), 0
    for r in rhos:
        for R in Rs:
            k, ks = two_level(float(r), float(R))
            if k > kmax[0]:
                kmax = (k, [float(r), float(R)])
            if ks < ksmin[0]:
                ksmin = (ks, [float(r), float(R)])
            bad += (k >= 2) + (ks <= 1) + (k >= ks)
    out["two_level_grid"] = dict(cells=len(rhos) * len(Rs), largest_kappa=kmax, smallest_kappa_star=ksmin,
                                 cells_violating_k_lt_2_or_ks_gt_1_or_k_lt_ks=int(bad))
    out["kappa_at_R=1+1e-4_vs_2rho"] = {str(r): [two_level(r, 1 + 1e-4)[0], 2 * r] for r in (0.2, 0.5, 0.9)}
    out["kappa_star_at_rho=1-1e-7_vs_(1-u)^2/f(u)"] = {
        str(R): [two_level(1 - 1e-7, R)[1], (1 - 1 / R) ** 2 / f(1 / R)] for R in (2.0, 10.0, 1e3)}
    chain = {}
    for t in (q(1, 4), q(1, 10), q(1, 100), q(1, 1000)):
        b = (t * t + t / 2) / (q(1, 2) - t * t)
        pa = [t * t, q(1, 2), q(1, 2) - t * t]
        A = [q(-1), -t, b]
        EA = sum((p * a for p, a in zip(pa, A)), fmpq(0))
        EabsA = sum((p * abs(a) for p, a in zip(pa, A)), fmpq(0))
        EA2 = sum((p * a * a for p, a in zip(pa, A)), fmpq(0))
        k, ks, mad, th, y1, yt = kappas_arb(pa, [1 + a / 2 for a in A])
        chain[str(t)] = dict(EA=str(EA), EabsA_ge_t=bool(EabsA >= t), EA2_lt_3t2=bool(EA2 < 3 * t * t),
                             EA2_over_t2=float(EA2 / (t * t)), Th_le_EA2_over_4=bool(th <= arb(EA2 / 4)),
                             kappa=s(k, 8), bound_1_over_6t=float(1 / (6 * t)), kappa_ge_bound=bool(k >= arb(1 / (6 * t))))
    out["Q_t_chain"] = chain
    G = rng(2, 0)
    planned, certified_ks_gt_1, certified_k_lt_ks, undecided = 3000, 0, 0, 0
    worst = (1e99, None)
    for it in range(planned):
        m = int(G.integers(2, 7))
        lv = sorted(set(int(x) for x in G.integers(1, 10 ** int(G.integers(1, 7)), m)))
        if len(lv) < 2:
            lv = [1, 2]
        sh = [int(x) for x in G.integers(1, 10 ** int(G.integers(1, 7)), len(lv))]
        k, ks, *_ = kappas_arb([q(x) for x in sh], [q(x) for x in lv])
        a1, a2 = ks > 1, ks > k
        certified_ks_gt_1 += bool(a1)
        certified_k_lt_ks += bool(a2)
        undecided += (not a1) + (not a2)
        if float(ks.mid()) < worst[0]:
            worst = (float(ks.mid()), dict(shares=sh, levels=lv))
    adv = {}
    for e in (q(1, 10 ** 4), q(1, 10 ** 8)):
        for R in (10 ** 3, 10 ** 6):
            k, ks, *_ = kappas_arb([e, 1 - e], [q(1), q(R)])
            adv[f"low share {e}, R {R}"] = dict(kappa=s(k, 6), kappa_star=s(ks, 10), ks_gt_1=bool(ks > 1))
            k, ks, *_ = kappas_arb([1 - e, e], [q(1), q(R)])
            adv[f"high share {e}, R {R}"] = dict(kappa=s(k, 6), kappa_star=s(ks, 10), ks_gt_1=bool(ks > 1))
    out["random_laws"] = dict(seed=list(MASTER) + [2, 0], planned=planned, kappa_star_gt_1_certified=certified_ks_gt_1,
                              kappa_lt_kappa_star_certified=certified_k_lt_ks, undecided=undecided,
                              smallest_kappa_star=worst)
    out["adversarial"] = adv
    return out


def phi(sz, n):
    """phi_n(s) = s h(n)/n - h(s) = tau (1 - s/n)/((sqrt(1+tau/s) + sqrt(1+tau/n)) sqrt(2 pi)); phi(0) = 0."""
    sz = np.asarray(sz, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = TAU * (1 - sz / n) / ((np.sqrt(1 + TAU / sz) + math.sqrt(1 + TAU / n)) * math.sqrt(2 * math.pi))
    return np.where(sz == 0, 0.0, val)


def vbar(n):
    return (SQ - math.sqrt(1 + TAU / n)) / math.sqrt(2 * math.pi)


def h(sz, n):
    return np.asarray(sz, float) * vbar(n) - phi(sz, n)


def F_closed(w):
    """Prop:gnw(a) in the form of the paper (sorted weights)."""
    n = len(w)
    W = w.sum()
    ws = np.sort(w)[::-1]
    best = 1.0
    for t in range(1, n):
        Pt = h(n, n) * ws[:t].sum() / W
        if Pt > h(n, n) - h(n - t, n):
            best = min(best, float((h(n, n) - h(n - t, n) - h(t, n)) / (Pt - h(t, n))))
    return best


def F_lp(w):
    """Budget of the limit game by LP over all coalitions: max a s.t. y(S) >= (1-a) v(S), y(S) + a p(S) >= v(S),
    y(N) = (1-a) V, variables (y, a)."""
    n = len(w)
    V = float(h(n, n))
    p = V * w / w.sum()
    A, bnd = [], []
    for k in range(1, n):
        for S in itertools.combinations(range(n), k):
            ind = np.zeros(n + 1)
            ind[list(S)] = 1.0
            vS = float(h(k, n))
            r1 = -ind.copy(); r1[n] = -vS; A.append(r1); bnd.append(-vS)
            r2 = -ind.copy(); r2[n] = -p[list(S)].sum(); A.append(r2); bnd.append(-vS)
    Aeq = np.zeros((1, n + 1)); Aeq[0, :n] = 1; Aeq[0, n] = V
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(A), b_ub=np.array(bnd), A_eq=Aeq, b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    return float(res.x[n]), res.status


def nash_pava(w):
    """Nash core rule of the limit game from the prefix-relaxed problem in the weight order, by pool-adjacent-violators
    on the ratios x_i/w_i (recheckor's implementation). w sorted increasingly. Blocks start at class boundaries."""
    n = len(w)
    C = np.concatenate([[0.0], np.cumsum(w)])
    H = np.concatenate([[0.0], h(np.arange(1, n + 1), n)])
    H[n] = n * vbar(n)
    ends = [j for j in range(1, n) if w[j] > w[j - 1]] + [n]
    blocks = []
    st = 0
    for e in ends:
        blocks.append([st, e, (H[e] - H[st]) / (C[e] - C[st])])
        while len(blocks) >= 2 and blocks[-2][2] <= blocks[-1][2]:
            a0, _, _ = blocks[-2]
            _, b1, _ = blocks[-1]
            blocks.pop(); blocks.pop()
            blocks.append([a0, b1, (H[b1] - H[a0]) / (C[b1] - C[a0])])
        st = e
    x = np.empty(n)
    for a0, b1, sl in blocks:
        x[a0:b1] = w[a0:b1] * sl
    return x


def core_violation(x):
    n = len(x)
    pre = np.cumsum(np.sort(x))
    return float(np.max(h(np.arange(1, n), n) - pre[:-1])), float(abs(pre[-1] - n * vbar(n)))


def nash_slsqp(w):
    n = len(w)
    V = n * vbar(n)
    cons = [dict(type="eq", fun=lambda x: x.sum() - V)]
    rows, rhs = [], []
    for k in range(1, n):
        for S in itertools.combinations(range(n), k):
            r = np.zeros(n); r[list(S)] = 1; rows.append(r); rhs.append(float(h(k, n)))
    M, b = np.array(rows), np.array(rhs)
    cons.append(dict(type="ineq", fun=lambda x: M @ x - b, jac=lambda x: M))
    x0 = np.full(n, vbar(n))
    res = minimize(lambda x: -np.sum(w * np.log(x)), x0, jac=lambda x: -w / x, constraints=cons, method="SLSQP",
                   bounds=[(1e-12, None)] * n, options=dict(ftol=1e-15, maxiter=1000))
    return res.x, res.success


def share_and_F(w):
    w = np.sort(np.asarray(w, float))
    n = len(w)
    x = nash_pava(w)
    vb = vbar(n)
    wbar = w.mean()
    y = w / wbar
    gain = float(np.sum(w * np.log(x / vb)))
    gap = float(np.sum(w * np.log(y)))
    t = np.arange(1, n)
    top = np.cumsum(y[::-1] - 1)[:-1]
    den = vb * top + phi(t, n)
    cond = vb * top - phi(n - t, n) > 0
    num = phi(t, n) + phi(n - t, n)
    F = min(1.0, float(np.min(num[cond] / den[cond]))) if cond.any() else 1.0
    mad = float(np.mean(np.abs(y - 1)))
    th = float(np.mean(y * np.log(y)))
    kplus = mad * (1 - w[0] / wbar) / (2 * th)
    viol, toterr = core_violation(x)
    return dict(n=n, nF=n * F, n_share=n * gain / gap, share_over_F=(gain / gap) / F, kappa_n_plus=kplus,
                core_violation=viol, total_error=toterr, smallest_payment=float(x.min()))


def part_c():
    out = {}
    G = rng(3, 1)
    lp = []
    for n in (3, 4, 5, 6, 8, 10):
        for rep in range(3):
            w = np.round(G.uniform(1, 3, n), 3) if rep else np.array([1.0] * (n - n // 2) + [2.0] * (n // 2))
            a, st = F_lp(w)
            lp.append(dict(n=n, w=w.tolist(), F_lp=a, F_closed=F_closed(w), status=st))
    out["F_inf_LP_vs_closed_form"] = dict(seed=list(MASTER) + [3, 1], rows=lp,
                                          max_abs_diff=max(abs(r["F_lp"] - r["F_closed"]) for r in lp))
    G = rng(3, 2)
    nl = []
    for n in (3, 4, 5, 6, 7, 8, 9):
        for rep in range(3):
            w = np.sort(np.round(G.uniform(1, 3, n), 3)) if rep else np.sort(np.array([1.0] * (n - 1) + [5.0]))
            xs, ok = nash_slsqp(w)
            xp = nash_pava(w)
            nl.append(dict(n=n, w=w.tolist(), max_rel_diff=float(np.max(np.abs(xs - xp) / xp)), slsqp_ok=bool(ok),
                           pava_core_violation=core_violation(xp)[0],
                           welfare_pava_minus_slsqp=float(np.sum(w * np.log(xp)) - np.sum(w * np.log(xs)))))
    out["Nash_rule_SLSQP_full_core_vs_PAVA"] = dict(seed=list(MASTER) + [3, 2], rows=nl)
    laws = {"1,2 in 1/2,1/2": ([0.5, 0.5], [1, 2]), "1,2 in 0.9,0.1": ([0.9, 0.1], [1, 2]),
            "1,2 in 0.1,0.9": ([0.1, 0.9], [1, 2]), "1,2,3 equal": ([1 / 3, 1 / 3, 1 / 3], [1, 2, 3]),
            "1,9,11 in 0.01,0.50,0.49": ([0.01, 0.5, 0.49], [1, 9, 11]),
            "0.5,1,2 in 0.001,0.4995,0.4995": ([0.001, 0.4995, 0.4995], [0.5, 1, 2])}
    big = {}
    for name, (rho, lev) in laws.items():
        rows = []
        for n in (10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
            cnt = [int(math.floor(r * n + 0.5)) for r in rho]
            cnt[-1] = n - sum(cnt[:-1])
            w = np.concatenate([np.full(c, float(l)) for c, l in zip(cnt, lev)])
            rows.append(dict(counts=cnt, **share_and_F(w)))
        big[name] = rows
    G6 = {}
    for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        w = rng(3, n).uniform(1, 2, n)
        G6[str(n)] = dict(seed=list(MASTER) + [3, n], **share_and_F(w))
    out["large_n_fixed_shares"] = big
    out["large_n_uniform_1_2"] = G6
    return out


def main():
    t0 = time.time()
    res = dict(script="paper1a/results/nash-welfare-share-recheck/recheck.py", master_seed=list(MASTER), tau=TAU,
               python=sys.version.split()[0], numpy=np.__version__)
    res["A_certified_values"] = part_a()
    print("A", round(time.time() - t0, 1), flush=True)
    res["B_theorem5"] = part_b()
    print("B", round(time.time() - t0, 1), flush=True)
    res["C_limit_game"] = part_c()
    res["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
