"""nash_welfare_share_checks.py: checks of the ratio of the welfare share that the Nash core rule closes to the claims
budget, in the benchmark of Proposition 60 (prop:tight) (normal shocks and noises, gap one, needs weights independent of
the positions), as n and theta_n grow.

Run from paper1a:   python code/checks/nash_welfare_share_checks.py
Reads nothing. Writes results/nash-welfare-share/checks.json. Master seed 20261204; the random needs laws of N4 use
numpy.random.default_rng([20261204, 4]) and the drawn weights of N6 use numpy.random.default_rng([20261204, 6, n]).
Takes about one minute.

Notation. Y = w/wbar under the needs law, y1 = the smallest value of Y (the lowest point of the support),
MAD = E|Y - 1|, Th = E[Y ln Y] (the Theil index), ytilde = E[Y (Y - 1)^+]/E[(Y - 1)^+]. The two ratios are
    kappa      = MAD (1 - y1)/(2 Th)       (share measured from the market split)
    kappa_star = MAD (ytilde - y1)/(2 Th)  (share measured from a best anchor).

What is computed, and how.
  N1  kappa and kappa_star at needs one and two in equal shares, certified with interval arithmetic (mpmath.iv), and
      1/(18 Th) at the same law.
  N2  Two needs levels on a grid of shares and ratios w_H/w_L: largest kappa (below 2?), smallest kappa_star (above
      1?), kappa <= kappa_star; floating point.
  N3  Certified values (interval arithmetic) at single laws: three levels in equal shares; levels 1, 9, 11 in shares
      0.01, 0.50, 0.49; a family of three-level laws along which kappa grows without bound; two-level laws with kappa
      close to 0, with kappa_star close to 1 and with kappa_star large.
  N4  Random laws with two to six levels: E[Y ln Y] <= E[(Y - y1)(Y - 1)^+] (equivalently kappa_star >= 1) and
      kappa <= kappa_star; 50-digit arithmetic (mpmath), the smallest margins reported.
  N5  The limit game of Lemma 134 (lem:gn) and Proposition 58 (prop:gnw) (coalition values h(|S|), market split h(n)/n each,
      noise variance 1/16): n F_inf from Proposition 58(a) (prop:gnw(a)); the welfare-maximizing stable split from the least concave
      majorant of the points (C_k, h(k)), C_k the cumulative weight of the k lowest weights, checked against every
      prefix constraint of the core; n times its welfare share; the ratio of the share to F_inf against kappa, for
      sizes 10^2 to 10^6 and five needs laws with fixed class shares.
  N6  As N5 with weights drawn independently from the uniform law on [1, 2] (lowest point of the support 1), sizes
      10^3 to 10^6, one draw per size.
The checks look for errors in the proofs; the proofs do not rest on them.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath
import numpy as np
import scipy

SEED = 20261204
OUT = Path(__file__).resolve().parents[2] / "results" / "nash-welfare-share" / "checks.json"
TAU = 1.0 / 16.0
BETA = math.sqrt(1.0 + TAU) - 1.0


def ratios(rho, w):
    """kappa, kappa_star, MAD, Th, y1 in floating point for shares rho and levels w."""
    rho = np.asarray(rho, float)
    rho = rho / rho.sum()
    w = np.asarray(w, float)
    y = w / (rho @ w)
    mad = rho @ np.abs(y - 1)
    th = rho @ (y * np.log(y))
    up = rho @ np.maximum(y - 1, 0)
    yt = (rho @ (y * np.maximum(y - 1, 0))) / up
    y1 = y.min()
    return mad * (1 - y1) / (2 * th), mad * (yt - y1) / (2 * th), mad, th, y1


def ratios_iv(rho, w):
    """Kappa and kappa_star as intervals (mpmath.iv), rho and w given as integers or strings of rationals."""
    iv = mpmath.iv
    iv.dps = 40
    rho = [iv.mpf(x) for x in rho]
    tot = sum(rho)
    rho = [x / tot for x in rho]
    w = [iv.mpf(x) for x in w]
    wbar = sum(r * x for r, x in zip(rho, w))
    y = [x / wbar for x in w]
    mad = sum(r * abs(t - 1) for r, t in zip(rho, y))
    th = sum(r * t * iv.log(t) for r, t in zip(rho, y))
    lo = min(range(len(w)), key=lambda j: float(mpmath.mpf(w[j].a)))
    pos = [iv.mpf([max(mpmath.mpf((t - 1).a), 0), max(mpmath.mpf((t - 1).b), 0)]) for t in y]
    up = sum(r * q for r, q in zip(rho, pos))
    yt = sum(r * t * q for r, t, q in zip(rho, y, pos)) / up
    k = mad * (1 - y[lo]) / (2 * th)
    ks = mad * (yt - y[lo]) / (2 * th)
    return k, ks, th


def iv_pair(x):
    return [float(mpmath.mpf(x.a)), float(mpmath.mpf(x.b))]


def n1():
    k, ks, th = ratios_iv([1, 1], [1, 2])
    r = 1 / (18 * th)
    return dict(N1_needs_one_two_equal=dict(kappa=iv_pair(k), kappa_star=iv_pair(ks), one_over_18_Th=iv_pair(r),
                                            kappa_equals_one_over_18_Th=bool(abs(float(mpmath.mpf((k - r).b))) < 1e-30
                                                                             and abs(float(mpmath.mpf((k - r).a)))
                                                                             < 1e-30)))


def n2():
    shares = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
    Rs = [1.0001, 1.001, 1.01, 1.1, 1.5, 2, 3, 5, 10, 30, 100, 1000, 1e4]
    kmax = (-1, None)
    ksmin = (1e9, None)
    ksmax = (-1, None)
    order_viol = 0
    for rho in shares:
        for R in Rs:
            k, ks, *_ = ratios([1 - rho, rho], [1, R])
            if k > kmax[0]:
                kmax = (k, [rho, R])
            if ks < ksmin[0]:
                ksmin = (ks, [rho, R])
            if ks > ksmax[0]:
                ksmax = (ks, [rho, R])
            order_viol += k > ks + 1e-12
    table = {f"rho_H={rho}": {f"R={R}": [round(x, 4) for x in ratios([1 - rho, rho], [1, R])[:2]] for R in
                              (1.01, 2, 10, 100)} for rho in (0.01, 0.1, 0.5, 0.9, 0.99)}
    return dict(N2_two_levels=dict(grid_cells=len(shares) * len(Rs), largest_kappa=kmax[0], at_share_and_ratio=kmax[1],
                                   smallest_kappa_star=ksmin[0], at=ksmin[1], largest_kappa_star=ksmax[0],
                                   at_largest=ksmax[1], cells_with_kappa_above_kappa_star=order_viol,
                                   kappa_and_kappa_star_at_selected_cells=table))


def three_level_family(t):
    """Y = 1 + eps A with A in {-1, -t, b}, P(A = -1) = t^2, P(A = -t) = 1/2, P(A = b) = 1/2 - t^2, mean zero; eps = 1/2.
    Returned as shares and levels (strings of rationals)."""
    t = mpmath.mpf(t)
    q1, q2 = t ** 2, mpmath.mpf(1) / 2
    q3 = 1 - q1 - q2
    b = (q1 + q2 * t) / q3
    eps = mpmath.mpf(1) / 2
    return [q1, q2, q3], [1 - eps, 1 - eps * t, 1 + eps * b]


def n3():
    out = {}
    k, ks, _ = ratios_iv([1, 1, 1], [1, 2, 3])
    out["levels_1_2_3_equal_shares"] = dict(kappa=iv_pair(k), kappa_star=iv_pair(ks))
    k, ks, _ = ratios_iv(["0.01", "0.50", "0.49"], [1, 9, 11])
    out["levels_1_9_11_shares_001_050_049"] = dict(kappa=iv_pair(k), kappa_star=iv_pair(ks))
    fam = {}
    for t in ("0.1", "0.01", "0.001"):
        rho, w = three_level_family(t)
        k, ks, _ = ratios_iv([mpmath.nstr(x, 40) for x in rho], [mpmath.nstr(x, 40) for x in w])
        fam[f"t={t}"] = dict(shares=[float(x) for x in rho], levels=[float(x) for x in w], kappa=iv_pair(k),
                             kappa_star=iv_pair(ks))
    out["three_level_family"] = fam
    k, ks, _ = ratios_iv(["0.999", "0.001"], [1, 2])
    out["two_levels_share_high_0001_ratio_2"] = dict(kappa=iv_pair(k), kappa_star=iv_pair(ks))
    k, ks, _ = ratios_iv(["0.001", "0.999"], [1, 10000])
    out["two_levels_share_high_0999_ratio_10000"] = dict(kappa=iv_pair(k), kappa_star=iv_pair(ks))
    k, ks, _ = ratios_iv(["0.99", "0.01"], [1, 100])
    out["two_levels_share_high_001_ratio_100"] = dict(kappa=iv_pair(k), kappa_star=iv_pair(ks))
    k, ks, _ = ratios_iv(["0.5", "0.5"], ["1", "1.001"])
    out["two_levels_equal_shares_ratio_1001"] = dict(kappa=iv_pair(k), kappa_star=iv_pair(ks))
    return dict(N3_certified_values=out)


def n4():
    """Random laws; every quantity in 50-digit arithmetic (mpmath), because the Theil index of nearly equal levels
    is a difference of nearly equal numbers in floating point."""
    rng = np.random.default_rng([SEED, 4])
    mp = mpmath.mp
    mp.dps = 50
    planned = 200000
    min_margin = (mpmath.inf, None)
    min_ks = (mpmath.inf, None)
    order_viol = 0
    equal_levels = 0
    for it in range(planned):
        m = int(rng.integers(2, 7))
        rho = rng.dirichlet(np.ones(m) * float(rng.choice([0.2, 1.0, 5.0])))
        w = np.exp(rng.normal(0, float(rng.choice([0.01, 0.3, 1.0, 3.0])), m))
        if w.max() == w.min():
            equal_levels += 1
            continue
        r = [mp.mpf(float(x)) for x in rho]
        tot = mp.fsum(r)
        r = [x / tot for x in r]
        ww = [mp.mpf(float(x)) for x in w]
        wbar = mp.fsum(x * y for x, y in zip(r, ww))
        y = [x / wbar for x in ww]
        y1 = min(y)
        th = mp.fsum(x * (t * mp.log(t) - t + 1) for x, t in zip(r, y))
        mad = mp.fsum(x * abs(t - 1) for x, t in zip(r, y))
        up = mp.fsum(x * max(t - 1, 0) for x, t in zip(r, y))
        rhs = mp.fsum(x * (t - y1) * max(t - 1, 0) for x, t in zip(r, y))
        ks = mad * (rhs / up) / (2 * th)
        k = mad * (1 - y1) / (2 * th)
        margin = (rhs - th) / rhs
        if margin < min_margin[0]:
            min_margin = (margin, dict(shares=rho.tolist(), levels=w.tolist()))
        if ks < min_ks[0]:
            min_ks = (ks, dict(shares=rho.tolist(), levels=w.tolist()))
        order_viol += k > ks
    return dict(N4_random_laws=dict(planned=planned, all_levels_equal=equal_levels, compared=planned - equal_levels,
                                    arithmetic="mpmath, 50 digits",
                                    smallest_relative_margin_of_theil_below_bound=float(min_margin[0]),
                                    at=min_margin[1], smallest_kappa_star=float(min_ks[0]), at_smallest=min_ks[1],
                                    laws_with_kappa_above_kappa_star=order_viol))


def phi(s, n):
    """phi_n(s) = s h(n)/n - h(s), written without cancellation."""
    s = np.asarray(s, float)
    return TAU * (1 - s / n) / ((np.sqrt(1 + TAU / np.maximum(s, 1e-300)) + math.sqrt(1 + TAU / n))
                                * math.sqrt(2 * math.pi))


def vbar(n):
    return (math.sqrt(1 + TAU) - math.sqrt(1 + TAU / n)) / math.sqrt(2 * math.pi)


def limit_game(w):
    """w sorted increasingly (numpy array). Returns n F_inf, n times the welfare share of the welfare-maximizing stable
    split from the equal split, the largest violation of a core constraint by that split, whether it is sorted."""
    n = len(w)
    vb = vbar(n)
    wbar = w.mean()
    y = w / wbar
    t = np.arange(1, n)
    top = np.cumsum((y - 1)[::-1])[:-1]
    Pt_minus_hn_plus_hnt = vb * top - phi(n - t, n)
    num = phi(t, n) + phi(n - t, n)
    den = vb * top + phi(t, n)
    ok = Pt_minus_hn_plus_hnt > 0
    F = min(1.0, float(np.min(num[ok] / den[ok]))) if ok.any() else 1.0
    C = np.concatenate([[0.0], np.cumsum(w)])
    k = np.arange(0, n + 1)
    D = np.concatenate([[0.0], vb * np.cumsum(1 - y)]) - np.concatenate([[0.0], phi(k[1:], n)])
    D[-1] = 0.0
    cand = [0] + [j for j in range(1, n) if w[j - 1] < w[j]] + [n]
    hull = [0]
    for j in cand[1:]:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (D[b] - D[a]) * (C[j] - C[a]) <= (D[j] - D[a]) * (C[b] - C[a]):
                hull.pop()
            else:
                break
        hull.append(j)
    slope = np.empty(n)
    for a, b in zip(hull[:-1], hull[1:]):
        slope[a:b] = (D[b] - D[a]) / (C[b] - C[a])
    x = w * (vb / wbar + slope)
    xs = np.sort(x)
    pref = np.cumsum(xs)[:-1]
    hk = vb * np.arange(1, n) - phi(np.arange(1, n), n)
    viol = float(np.max(hk - pref)) if n > 1 else 0.0
    gain = float(np.sum(w * np.log(x / vb)))
    gap = float(n * wbar * np.mean(y * np.log(y)))
    return n * F, n * gain / gap, viol, float(np.min(np.diff(x)) / x.max()), float(x.min())


def kappa_limit(rho, w):
    k, ks, mad, th, y1 = ratios(rho, w)
    return dict(kappa=k, n_share_limit=TAU * (1 - y1) / (2 * BETA * th), nF_limit=TAU / (BETA * mad))


def n5():
    laws = {"1,2 in shares 1/2,1/2": ([0.5, 0.5], [1, 2]), "1,2 in shares 0.9,0.1": ([0.9, 0.1], [1, 2]),
            "1,2 in shares 0.1,0.9": ([0.1, 0.9], [1, 2]), "1,2,3 in equal shares": ([1 / 3, 1 / 3, 1 / 3], [1, 2, 3]),
            "1,9,11 in shares 0.01,0.50,0.49": ([0.01, 0.50, 0.49], [1, 9, 11])}
    out = {}
    for name, (rho, lev) in laws.items():
        lim = kappa_limit(rho, lev)
        rows = []
        for n in (100, 1000, 10000, 100000, 1000000):
            cnt = [int(round(r * n)) for r in rho]
            cnt[-1] = n - sum(cnt[:-1])
            w = np.concatenate([np.full(c, float(l)) for c, l in zip(cnt, lev)])
            nF, nsh, viol, srt, xmin = limit_game(w)
            rho_n = [c / n for c in cnt]
            rows.append(dict(n=n, n_F_inf=nF, n_share=nsh, share_over_F=nsh / nF,
                             kappa_at_realized_shares=ratios(rho_n, lev)[0], largest_core_violation=viol,
                             smallest_step_in_weight_order_over_largest_payment=srt, smallest_payment=xmin))
        out[name] = dict(limits=lim, sizes=rows)
    return dict(N5_limit_game_fixed_shares=out)


def n6():
    a, b = 1.0, 2.0
    wbar = 1.5
    mad = 0.25 / wbar
    ewlnw = (2 ** 2 * math.log(2) / 2 - 2 ** 2 / 4) - (1 ** 2 * math.log(1) / 2 - 1 / 4)
    th = ewlnw / wbar - math.log(wbar)
    kap = mad * (1 - a / wbar) / (2 * th)
    rows = []
    for n in (1000, 10000, 100000, 1000000):
        rng = np.random.default_rng([SEED, 6, n])
        w = np.sort(rng.uniform(a, b, n))
        nF, nsh, viol, srt, xmin = limit_game(w)
        y = w / w.mean()
        madn = float(np.mean(np.abs(y - 1)))
        thn = float(np.mean(y * np.log(y)))
        rows.append(dict(n=n, seed=[SEED, 6, n], n_F_inf=nF, n_share=nsh, share_over_F=nsh / nF,
                         kappa_with_smallest_drawn_weight=madn * (1 - w[0] / w.mean()) / (2 * thn),
                         largest_core_violation=viol, smallest_step_in_weight_order_over_largest_payment=srt))
    return dict(N6_limit_game_uniform_weights=dict(MAD_Q=mad, Th_Q=th, kappa_Q=kap,
                                                   n_share_limit=TAU * (1 - a / wbar) / (2 * BETA * th),
                                                   nF_limit=TAU / (BETA * mad), sizes=rows))


def main():
    t0 = time.time()
    res = dict(script="code/checks/nash_welfare_share_checks.py", master_seed=SEED, tau=TAU,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               mpmath=mpmath.__version__)
    for f in (n1, n2, n3, n4, n5, n6):
        res.update(f())
        print(f.__name__, "done", round(time.time() - t0, 1), "s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1, default=lambda o: o.item()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
