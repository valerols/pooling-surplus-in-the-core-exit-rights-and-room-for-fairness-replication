"""Independent check, part 1: the limit game of the welfare note (Facts L1 to L5, Fact S instance, limits).

Master seed 2026111638. Every random draw uses numpy default_rng([MASTER, tag, n, k]); the seed list is written
into each record. Output: limit_game_recheck.jsonl (one record per check instance) and limit_game_recheck.txt.
Run:  python recheck_limit_game.py
"""
import json
import math
import sys
import time

import numpy as np

from recheck_common import (h, consts, phi, masks, budget_lp, anchor_extremes, welfare_max, Phi_diff, theil, mad,
                          profile, SQ2PI)

MASTER = 2026111638
TOL = 1e-7
out = open("limit_game_recheck.jsonl", "w")
log = open("limit_game_recheck.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.write(s + "\n")


def rec(d):
    out.write(json.dumps(d) + "\n")


fails = {}


def check(name, ok, info=None):
    c = fails.setdefault(name, [0, 0])
    c[0] += 1
    if not ok:
        c[1] += 1
        say("FAIL", name, info)


t0 = time.time()

rng = np.random.default_rng([MASTER, 0])
for tau in (1.0 / 16, 1.0):
    for s in (1, 2, 5):
        Tn = 2_000_000
        a = rng.standard_normal(Tn)
        z = a[:, None] + math.sqrt(tau) * rng.standard_normal((Tn, s))
        val = np.minimum(np.maximum(z, 0).sum(1), np.maximum(-z, 0).sum(1))
        est, se = float(val.mean()), float(val.std() / math.sqrt(Tn))
        hv = float(h(s, tau))
        check("h_closed_form_vs_mc", abs(est - hv) <= 4 * se + 1e-12, (tau, s, est, hv, se))
        rec(dict(check="h_mc", tau=tau, s=s, mc=est, se=se, closed=hv, seed=[MASTER, 0], draws=Tn))

for tau in (1.0 / 64, 1.0 / 16, 0.25, 1.0, 4.0, 25.0):
    for n in range(2, 41):
        C = consts(n, tau)
        s = np.arange(0, n + 1)
        hs = h(s, tau)
        d2 = hs[2:] - 2 * hs[1:-1] + hs[:-2]
        check("h_convex", bool(np.all(d2 > 0)) and abs(hs[0]) < 1e-15 and abs(hs[1]) < 1e-15)
        kap = 2.0 / (np.sqrt(1 + tau / s[1:]) + math.sqrt(1 + tau / n))
        check("phi_identity", np.allclose(phi(s[1:], n, tau), C["c0"] * (1 - s[1:] / n) * kap, atol=1e-13))
        for q in range(1, n):
            D = hs[q + 1] - hs[q]
            check("h1", D >= hs[q + 1] / (q + 1) - 1e-15 and C["vbar"] - D <= C["c0"] / q + 1e-15)
        if n >= tau / C["beta"]:
            check("h2", 2 * C["a2"] - 1e-15 <= C["vbar"] <= C["beta"] / SQ2PI + 1e-15)
        for b in range(1, n):
            lowpay, highpay = hs[b] / b, (hs[n] - hs[b]) / (n - b)
            ok = lowpay <= highpay + 1e-15
            for k in range(1, n + 1):
                smallest = k * lowpay if k <= b else hs[b] + (k - b) * highpay
                ok = ok and smallest >= hs[k] - 1e-13
            check("L1_xB_in_core", ok, (tau, n, b))

def gnw_a(n, tau, w):
    hs = h(np.arange(0, n + 1), tau)
    ws = np.sort(w)[::-1]
    W = w.sum()
    best, arg = math.inf, []
    ratios = {}
    for t in range(1, n):
        P = hs[n] * ws[:t].sum() / W
        if P > hs[n] - hs[n - t] + 1e-14:
            r = (hs[n] - hs[n - t] - hs[t]) / (P - hs[t])
            ratios[t] = r
    if ratios:
        best = min(ratios.values())
        arg = [t for t, r in ratios.items() if r <= best * (1 + 1e-9)]
    return min(1.0, best), arg, ratios


zero_iff = {"t1_and_zero": 0, "t1_not_zero": 0, "not_t1_zero": 0, "not_t1_pos": 0}
cases = []
for tau in (1.0 / 16, 1.0):
    for n in range(3, 10):
        for name in ("two-equal", "two-skew", "three", "one-needy", "one-low"):
            cases.append((tau, n, name, None))
        for k in range(12):
            cases.append((tau, n, "random", [MASTER, 2, n, k]))
        for k in range(6):
            cases.append((tau, n, "near-omega", [MASTER, 3, n, k]))
cases.append((1.0 / 16, 4, "fact-S", None))
for tau, n, name, seed in cases:
    if name == "fact-S":
        w = np.array([3.0, 1.0, 1.0, 1.0])
    else:
        w = profile(name, n, np.random.default_rng(seed) if seed else None)
    M, size = masks(n)
    hs = h(np.arange(0, n + 1), tau)
    v = hs[size]
    V = float(hs[n])
    p = V * w / w.sum()
    F = budget_lp(M, v, V, p)
    Fc, arg, ratios = gnw_a(n, tau, w)
    check("L2_budget_LP_vs_closed", abs(F - Fc) <= 1e-7, (tau, n, name, F, Fc))
    r = dict(check="limit_anchor", tau=tau, n=n, profile=name, seed=seed, w=w.tolist(), F_lp=F, F_closed=Fc,
             argmin_t=arg)
    if Fc < 1 - 1e-6:
        obj = [np.eye(n)[i] for i in range(n)]
        ext, a = anchor_extremes(M, v, V, p, F, obj)
        rmin = np.array([e[0] for e in ext])
        order = np.argsort(-w, kind="stable")
        ws = np.sort(w)[::-1]
        ok = True
        bound = np.full(n, -np.inf)
        for t in arg:
            for i in range(n):
                if w[i] < ws[t - 1] - 1e-12:
                    bd = hs[t + 1] - hs[t]
                elif w[i] > (ws[t] if t < n else -1) + 1e-12:
                    bd = (hs[n - t + 1] - hs[n - t] - Fc * p[i]) / (1 - Fc)
                else:
                    continue
                bound[i] = max(bound[i], bd)
                ok = ok and rmin[i] >= bd - 1e-6
        check("L3_member_bounds", ok, (tau, n, name, rmin.tolist(), bound.tolist()))
        least = float(rmin.min())
        iszero = least <= 1e-6
        t1 = 1 in arg
        key = ("t1_" if t1 else "not_t1_") + (("and_zero" if t1 else "zero") if iszero else ("not_zero" if t1 else "pos"))
        zero_iff[key] += 1
        if t1:
            imax = int(np.argmax(w))
            uniq = np.sum(w >= w.max() - 1e-12) == 1
            if uniq:
                check("FactS_limit_t1_pays_zero", ext[imax][1] <= 1e-6, (tau, n, name, ext[imax]))
        r.update(rmin=rmin.tolist(), rmax=[e[1] for e in ext], L3_bound=[None if not np.isfinite(b) else float(b) for b in bound],
                 least_over_vbar=least / (V / n), alpha_used=a)
    rec(r)
    if name == "fact-S":
        say("Fact S instance tau=1/16 n=4 w=(3,1,1,1): F_lp=%.6f F_closed=%.6f argmin t=%s rmin=%s rmax=%s"
            % (F, Fc, arg, np.round(r.get("rmin", []), 8).tolist(), np.round(r.get("rmax", []), 8).tolist()))
say("least payoff of a best anchor is zero vs the minimizing cut isolates one member:", zero_iff)

for tau in (1.0 / 16, 1.0):
    for n in range(4, 11):
        for name, seed in (("two-equal", None), ("two-skew", None), ("three", None), ("random", [MASTER, 4, n, 0]),
                           ("near-omega", [MASTER, 5, n, 0])):
            w = profile(name, n, np.random.default_rng(seed) if seed else None)
            C = consts(n, tau)
            M, size = masks(n)
            hs = h(np.arange(0, n + 1), tau)
            v, V = hs[size], float(hs[n])
            xhat, st, wgap, wslack = welfare_max(M, v, V, w)
            xbar = np.full(n, C["vbar"])
            gain = Phi_diff(w, xhat, xbar)
            ws = np.sort(w)
            k = np.arange(1, n)
            A = float(np.sum((ws[1:] - ws[:-1]) * phi(k, n, tau)))
            check("xhat_certificate", wgap <= 1e-5 and wslack >= -1e-9, (tau, n, name, wgap, wslack))
            check("L4_upper", gain + wgap <= A / C["vbar"] + 1e-9 and A <= C["c0"] * (w.mean() - w.min()) + 1e-12,
                  (tau, n, name, gain, A / C["vbar"]))
            p = V * w / w.sum()
            check("L4_gap_is_theil", abs(Phi_diff(w, p, xbar) - n * w.mean() * theil(w)) <= 1e-10)
            best_lower = -math.inf
            for b in range(2, n):
                WB = ws[:b].sum()
                lb = WB * math.log(hs[b] / (b * C["vbar"])) + (w.sum() - WB) * math.log((hs[n] - hs[b]) / ((n - b) * C["vbar"]))
                best_lower = max(best_lower, lb)
                check("L4_lower", gain >= lb - 1e-7, (tau, n, name, b, gain, lb))
            r = dict(check="limit_welfare", tau=tau, n=n, profile=name, seed=seed, w=w.tolist(), gain=gain,
                     upper=A / C["vbar"], best_lower=best_lower, status=st, xhat_gap=wgap, xhat_slack=wslack)
            if name in ("two-equal", "two-skew"):
                kk = int(np.sum(w == w.max()))
                wH, wL = w.max(), w.min()
                psi = (hs[n] - hs[n - kk]) / kk
                pH = V * wH / w.sum()
                if pH > psi:
                    closed = np.where(w == wH, psi, hs[n - kk] / (n - kk))
                    err = float(np.max(np.abs(xhat - closed)))
                    check("L5_xhat_closed_form", err <= 2e-6, (tau, n, name, err))
                    num = kk * wH * math.log(psi / C["vbar"]) + (n - kk) * wL * math.log(hs[n - kk] / ((n - kk) * C["vbar"]))
                    den = kk * wH * math.log(wH / w.mean()) + (n - kk) * wL * math.log(wL / w.mean())
                    share = gain / Phi_diff(w, p, xbar)
                    check("L5_share_closed_form", abs(share - num / den) <= 1e-7, (tau, n, name, share, num / den))
                    r.update(xhat_err=err, share=share, share_closed=num / den)
            rec(r)

for tau in (1.0 / 16, 1.0):
    C0 = consts(10, tau)
    for rho, wH, wL in ((0.5, 2.0, 1.0), (0.25, 3.0, 1.0), (0.5, 1.05, 0.95)):
        for n in (10**3, 10**4, 10**5, 10**6):
            k = int(round(rho * n))
            hn, hnk = float(h(n, tau)), float(h(n - k, tau))
            vbar = hn / n
            wbar = (k * wH + (n - k) * wL) / n
            psi = (hn - hnk) / k
            num = k * wH * math.log1p(psi / vbar - 1) + (n - k) * wL * math.log1p(hnk / ((n - k) * vbar) - 1)
            K = (k * wH * math.log(wH / wbar) + (n - k) * wL * math.log(wL / wbar)) / (n * wbar)
            nshare = n * num / (n * wbar * K)
            lim = (tau / (2 * C0["beta"])) * (1 - wL / wbar) / K
            madv = 2 * (k / n) * (1 - k / n) * (wH - wL) / wbar
            rec(dict(check="L5_limit", tau=tau, rho=rho, wH=wH, wL=wL, n=n, n_share=nshare, limit=lim, K=K,
                     ratio_to_budget_limit=madv * (1 - wL / wbar) / (2 * K)))
            if n == 10**6:
                check("L5_limit", abs(nshare / lim - 1) <= 2e-3, (tau, rho, wH, wL, nshare, lim))
                say("L5 limit tau=%g rho=%g wH=%g wL=%g: n*share(n=1e6)=%.5f limit=%.5f K=%.5f MAD(1-wL/wbar)/(2K)=%.4f"
                    % (tau, rho, wH, wL, nshare, lim, K, madv * (1 - wL / wbar) / (2 * K)))

say("")
say("check name: evaluated, failed")
for k_, (a_, b_) in sorted(fails.items()):
    say("  %-28s %6d %4d" % (k_, a_, b_))
say("runtime %.1f s" % (time.time() - t0))
json.dump(dict(checks={k_: dict(evaluated=a_, failed=b_) for k_, (a_, b_) in fails.items()}, zero_iff=zero_iff,
               master_seed=MASTER, runtime_s=time.time() - t0), open("limit_game_recheck_summary.json", "w"), indent=1)
out.close()
log.close()
sys.exit(1 if any(b_ for a_, b_ in fails.values()) else 0)
