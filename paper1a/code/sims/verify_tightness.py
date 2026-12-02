r"""verify_tightness.py: numerical check of the density and tightness conjectures in their own setting. Protocol:
a working note. A simulation: it can be consistent or inconsistent with the two conjectures,
it proves neither.

Setting: identical members, z_it = a_t + eps_it with shocks a_t ~ N(0, 1) (balance point a* = 0,
f(a*) = 1/sqrt(2 pi)) and noise eps_it ~ N(0, sigma^2), price gap 1, no storage, needs weights i.i.d. uniform on
{1, 2} (MAD = 1/3), T = round(theta n^1.5) markets. For every instance: exact F (needs_budget, exact separation MIP),
Pi, L, V, the market split, r = F L / (2 Pi), nF, C* = f0 sigma^2 / (vbar MAD), the plug-in constant
C*_i = f0 sigma^2 n T / L (so that nF / C*_i = r * Pi / (c0 T)), and the adversarial isolation cost
rho_large = min over |S| >= n/4 of iota(S) / [c0 T (1 - |S|/n)] (exact, Dinkelbach steps on the MIP). With the size
profile (pilot, and n <= 20 in the other modes): for every size k the least iota(S) with |S| = k, against the linear
prediction c0 T (1 - k/n) and against the exact expected cost T phi_n(k) (quadrature).

Modes (one worker process per instance, HiGHS on one thread; every finished instance is appended at once to
results\verify_tightness_pilot.jsonl or, for core and full together, results\verify_tightness_main.jsonl; a restarted run
skips what is done, so Ctrl+C is safe, and --full after --core solves only the extra cells):
    --pilot   n = 10, 15, 20, theta = 5, 10, 20, sigma = 0.25, 10 seeds per cell, adversarial search and size
              profile on every instance, brute-force validation at n = 10 (about 10 minutes on 4 cores)
    --core    n = 10 to 30 at every theta, n = 40 at theta <= 20, sigma = 0.25 (seeds of the protocol)
    --full    the core plus n = 40 at theta = 30 and 50, the sigma = 0.5 block, and Pi-only runs for n = 50 to 200
Seeds: [20261012, 13, n, theta, sigma index, rep], written into each record.

Run from paper1a\code\sims:
    python verify_tightness.py --pilot [workers]
    python verify_tightness.py --core [workers] [--n 20 25] [--theta 30 50]
    python verify_tightness.py --full [workers]
    python verify_tightness.py --plan --core [workers]      grid and time estimate, solve nothing
    python verify_tightness.py --summary --core             tables only, from the existing jsonl
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
RESULTS = CODE.parent / "results"
SEED = 20261012
S_A = 1.0
F0 = 1.0 / (S_A * math.sqrt(2 * math.pi))
MAD = 1.0 / 3.0
SIGMAS = (0.25, 0.5)
THETAS = (5, 10, 20, 30, 50)
ADV_THETAS = (5, 20, 50)
SEEDS = {10: (100, 100, 20), 15: (100, 100, 20), 20: (100, 50, 10), 25: (50, 30, 5), 30: (30, 20, 5), 40: (10, 10, 3)}
SENS = {"n": (10, 20, 30), "theta": (10, 50), "seeds": 20}


@lru_cache(maxsize=None)
def constants(sigma):
    """c0 = f0 sigma^2 / 2, vbar = lim V/(nT) = E min(E(a+eps)^+, E(a+eps)^-) (adaptive quadrature),
    C* = f0 sigma^2 / (vbar MAD)."""
    def mplus(a):
        return a * ndtr(a / sigma) + sigma * math.exp(-(a / sigma) ** 2 / 2) / math.sqrt(2 * math.pi)
    dens = lambda a: math.exp(-(a / S_A) ** 2 / 2) / (S_A * math.sqrt(2 * math.pi))
    vbar = quad(lambda a: dens(a) * min(mplus(a), mplus(a) - a), -12 * S_A, 12 * S_A, points=[0.0], limit=400)[0]
    return dict(sigma=sigma, f0=F0, c0=F0 * sigma ** 2 / 2, vbar=vbar, Cstar=F0 * sigma ** 2 / (vbar * MAD))


@lru_cache(maxsize=None)
def phi(n, s, sigma):
    """Exact expected isolation cost per market of a group of s identical members out of n, for Gaussian shocks:
    E[(Z_S)^- 1{Z > 0} + (Z_S)^+ 1{Z < 0}] with (Z_S, Z) zero-mean bivariate normal, sd s_X of Z_S and correlation
    rho, equals s_X (1 - rho) / sqrt(2 pi). (Standard normals U, V with correlation rho have
    E[U 1{V > 0}] = rho / sqrt(2 pi) and E[U 1{U > 0, V > 0}] = (1 + rho) / (2 sqrt(2 pi)).)
    For large s it is c0 (1 - s/n) to first order in sigma^2 / s."""
    vx = s * s * S_A ** 2 + s * sigma ** 2
    vy = n * n * S_A ** 2 + n * sigma ** 2
    cov = s * n * S_A ** 2 + s * sigma ** 2
    rho = cov / math.sqrt(vx * vy)
    return math.sqrt(vx) * (1 - rho) / math.sqrt(2 * math.pi)


def draw(n, theta, si, rep):
    rng = np.random.default_rng([SEED, 13, n, theta, si, rep])
    T = int(round(theta * n ** 1.5))
    a = rng.normal(0.0, S_A, T)
    Z = a[None, :] + rng.normal(0.0, SIGMAS[si], (n, T))
    w = rng.choice([1.0, 2.0], n)
    return Z, w, T


def iota(game, xs, mask):
    """Isolation cost x*(S) - v(S)."""
    return float(xs[mask].sum() - game.value(mask))


def set_size(oracle, lo, hi):
    oracle.h.changeRowBounds(2 * oracle.T, float(lo), float(hi))


def dinkelbach(game, oracle, xs, lower):
    """Min over groups with lower <= |S| <= n-1 of iota(S) / (n - |S|), exact (Dinkelbach steps on the MIP)."""
    n = game.n
    set_size(oracle, lower, n - 1)
    try:
        M = ~np.eye(n, dtype=bool)
        S = M[int(np.argmin([iota(game, xs, m) for m in M]))]
        mu = iota(game, xs, S) / (n - S.sum())
        steps = 0
        while steps < 60:
            steps += 1
            mask, obj, _ = oracle.maximize(1.0, xs + mu)
            if -obj - mu * n >= -1e-9 * game.V:
                break
            S, mu = mask, iota(game, xs, mask) / (n - mask.sum())
        return S, mu, steps
    finally:
        set_size(oracle, 1, n - 1)


def enumerate_groups(game, xs, y, beta, mix, chunk=1 << 14):
    """All 2^n - 2 proper groups: for every size k the least isolation cost and its group, and the least slack of the
    anchor constraint y(S) - beta v(S) and of the mix constraint mix(S) - v(S). The size-fixed MIP is not used: HiGHS
    1.15.1 returned wrong optima for it (invalid root cuts), with presolve on and off."""
    from nbcore import all_masks
    n = game.n
    M = all_masks(n)
    best = {k: (np.inf, None) for k in range(1, n)}
    wa = wm = np.inf
    for a in range(0, len(M), chunk):
        Mc = M[a:a + chunk].astype(np.float64)
        vals = game.values(Mc)
        wa = min(wa, float((Mc @ y - beta * vals).min()))
        wm = min(wm, float((Mc @ mix - vals).min()))
        io = Mc @ xs - vals
        sz = Mc.sum(1).astype(int)
        for k in range(1, n):
            sel = np.flatnonzero(sz == k)
            if len(sel):
                j = sel[int(np.argmin(io[sel]))]
                if io[j] < best[k][0]:
                    best[k] = (float(io[j]), np.flatnonzero(Mc[j] > 0.5).tolist())
    return [best[k][0] for k in range(1, n)], [best[k][1] for k in range(1, n)], wa, wm


def task(args):
    n, theta, si, rep, adv, prof, brute, tl = args
    from nbcore import Game, ExactOracle, needs_budget, needs_budget_bruteforce
    sigma = SIGMAS[si]
    t0 = time.perf_counter()
    rec = dict(n=n, theta=theta, sigma=sigma, rep=rep, seed=[SEED, 13, n, theta, si, rep])
    try:
        Z, w, T = draw(n, theta, si, rep)
        game = Game(Z, g=1.0)
        xs = game.market_split()
        V, Pi = game.V, game.pivotal_surplus()
        p = V * w / w.sum()
        L = float(np.abs(p - xs).sum())
        k = constants(sigma)
        rec.update(T=T, T_trade=game.T, V=V, Pi=Pi, L=L, weights=w.tolist(), market=xs.tolist(),
                   constant_needs=bool(np.ptp(w) == 0))
        rng = np.random.default_rng([SEED, 13, n, theta, si, rep, 1])
        chk = {}
        for sz in sorted({1, math.ceil(n / 4), n // 2, n - 1}):
            vals = []
            for _ in range(20):
                m = np.zeros(n, bool)
                m[rng.choice(n, sz, replace=False)] = True
                vals.append(iota(game, xs, m))
            chk[str(sz)] = float(np.mean(vals) / (T * phi(n, sz, sigma)))
        rec["random_iota_over_phi"] = chk
        oracle = ExactOracle(game, time_limit=tl)
        oracle.h.setOptionValue("presolve", "off")
        rec["presolve"] = "off"
        t1 = time.perf_counter()
        r = needs_budget(game, w, oracle=oracle, seed=rep)
        rec["seconds_F"] = time.perf_counter() - t1
        groups = r.certificate.get("groups") or []
        d = p - xs
        rec.update(F=r.F, beta=r.beta, rounds=r.rounds, exact_calls=r.exact_calls,
                   cert_type=r.certificate.get("type"), cert_ratio=r.certificate.get("ratio"),
                   cert_groups=[[list(g), float(lam)] for g, lam in groups],
                   cert_sign_pure=[bool(np.all(d[list(g)] >= 0) or np.all(d[list(g)] <= 0)) for g, _ in groups],
                   r_uncapped=r.F * L / (2 * Pi) if Pi > 0 else float("nan"),
                   r_capped=r.F / min(1.0, 2 * Pi / L), capped=bool(2 * Pi >= L),
                   need_favoured=(d > 0).tolist(),
                   nF=n * r.F, Cstar=k["Cstar"], Cplug=k["f0"] * sigma ** 2 * n * T / L,
                   Pi_over_c0T=Pi / (k["c0"] * T), Lnorm=L / (n * T * k["vbar"]) / MAD)
        rec["nF_over_Cstar"] = rec["nF"] / rec["Cstar"]
        rec["nF_over_Cplug"] = rec["nF"] / rec["Cplug"]
        if adv:
            t1 = time.perf_counter()
            for name, lower in (("large", math.ceil(n / 4)), ("all", 1)):
                S, mu, steps = dinkelbach(game, oracle, xs, lower)
                s = int(S.sum())
                rec[f"adv_{name}"] = dict(size=s, members=np.flatnonzero(S).tolist(), steps=steps,
                                          iota=float(mu * (n - s)), rho=float(n * mu / (k["c0"] * T)))
            rec["rho_large"] = rec["adv_large"]["rho"]
            rec["seconds_adv"] = time.perf_counter() - t1
        y = r.mix - (1 - r.beta) * r.p
        tol = 1e-9 * V
        if prof:
            t1 = time.perf_counter()
            io, masks, wa, wm = enumerate_groups(game, xs, y, r.beta, r.mix)
            ph = [phi(n, s, sigma) for s in range(1, n)]
            lin = [k["c0"] * (1 - s / n) for s in range(1, n)]
            rec.update(F_check="enumeration", F_exact=bool(wa >= -tol and wm >= -tol), anchor_min_slack=wa,
                       mix_min_slack=wm, profile_iota=io, profile_members=masks,
                       profile_ratio_linear=[i / (T * l) for i, l in zip(io, lin)],
                       profile_ratio_phi=[i / (T * f) if f > 0 else float("nan") for i, f in zip(io, ph)],
                       phi_over_linear=[f / l for f, l in zip(ph, lin)])
            big = [x for s, x in zip(range(1, n), rec["profile_ratio_linear"]) if s >= math.ceil(n / 4)]
            rec["rho_large_profile"] = float(min(big))
            rec["rho_phi_all"] = float(np.nanmin(rec["profile_ratio_phi"]))
            if adv:
                rec["rho_large_diff_enumeration"] = abs(rec["rho_large_profile"] - rec["rho_large"])
            rec["seconds_profile"] = time.perf_counter() - t1
        else:
            o2 = ExactOracle(game, time_limit=tl)
            _, va, _ = o2.maximize(r.beta, y)
            _, vm, _ = o2.maximize(1.0, r.mix)
            rec.update(F_check="second MIP, presolve on", F_exact=bool(va <= tol and vm <= tol),
                       anchor_min_slack=-va, mix_min_slack=-vm)
        if brute:
            Fb = needs_budget_bruteforce(game, w)
            rec["brute"] = dict(F=Fb, F_diff=abs(Fb - r.F))
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc(limit=3)
    rec["seconds"] = time.perf_counter() - t0
    return rec


def task_pi(args):
    """Pi and L only (no MIP), for large n (full mode)."""
    n, theta, si, rep = args[:4]
    from nbcore import Game
    sigma = SIGMAS[si]
    Z, w, T = draw(n, theta, si, rep)
    game = Game(Z, g=1.0)
    xs = game.market_split()
    V, Pi = game.V, game.pivotal_surplus()
    L = float(np.abs(V * w / w.sum() - xs).sum())
    k = constants(sigma)
    return dict(n=n, theta=theta, sigma=sigma, rep=rep, seed=[SEED, 13, n, theta, si, rep], T=T, T_trade=game.T,
                V=V, Pi=Pi, L=L, Pi_over_c0T=Pi / (k["c0"] * T), bound=2 * Pi / L, Lnorm=L / (n * T * k["vbar"]) / MAD,
                ok=True)


def grid(mode, ns=None, thetas=None):
    """Tasks (n, theta, sigma index, rep, adversarial, profile, brute force, time limit)."""
    cells = []
    if mode == "pilot":
        for n in (10, 15, 20):
            for th in (5, 10, 20):
                cells.append((n, th, 0, 10, 10, True, n == 10))
    else:
        for n, (s_lo, s_hi, s_adv) in SEEDS.items():
            for th in THETAS:
                if mode == "core" and n == 40 and th >= 30:
                    continue
                reps = s_lo if th <= 20 else s_hi
                adv = s_adv if th in ADV_THETAS and not (n == 40 and th == 50) else 0
                cells.append((n, th, 0, reps, adv, n <= 20, False))
        if mode == "full":
            for n in SENS["n"]:
                for th in SENS["theta"]:
                    cells.append((n, th, 1, SENS["seeds"], 0, False, False))
    tasks = []
    for n, th, si, reps, adv, prof, brute in cells:
        if (ns and n not in ns) or (thetas and th not in thetas):
            continue
        tl = 600.0 if n <= 25 else 3600.0
        for rep in range(reps):
            a = rep < adv
            tasks.append((n, th, si, rep, a, prof and a, brute, tl))
    return tasks


def estimate(t):
    """Seconds per instance, fitted to the pilot (n = 10 to 20, theta = 5 to 20). Beyond n = 20 it is
    an extrapolation: exact F on measured data ran 3 to 7 times slower than this model at n = 30."""
    n, th, adv, prof = t[0], t[1], t[4], t[5]
    tt = max(20.0, (0.230 + 0.0065 * n) * th * n ** 1.5)
    f = math.exp(-4.93 + 0.205 * n + 0.43 * math.log(tt))
    a = math.exp(-11.68 + 0.097 * n + 2.00 * math.log(tt)) if adv else 0.0
    e = 1.47e-8 * 2.0 ** n * tt if prof else 2 * f / 3
    return f + a + e


def done_keys(path):
    out = set()
    if path.exists():
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("ok"):
                out.add((r["n"], r["theta"], r["sigma"], r["rep"]))
    return out


def run(tasks, workers, path, fn):
    done = done_keys(path)
    todo = [t for t in tasks if (t[0], t[1], SIGMAS[t[2]], t[3]) not in done]
    todo.sort(key=lambda t: -t[0] * t[1])
    print(f"{len(todo)} instances to solve ({len(tasks) - len(todo)} already done), {workers} workers", flush=True)
    path.parent.mkdir(exist_ok=True)
    t0 = time.time()
    if not todo:
        return
    with mp.Pool(workers) as pool, open(path, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(fn, todo), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            msg = (f"n={rec['n']} theta={rec['theta']} sigma={rec['sigma']} rep={rec['rep']} "
                   + (f"F={rec['F']:.4f} r={rec.get('r_uncapped', float('nan')):.3f} {rec['seconds']:.0f}s" if "F" in rec else "")
                   + ("" if rec.get("ok") else f" FAILED {rec.get('error')}"))
            print(f"[{i}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {msg}", flush=True)


def stats(v, rng, B=2000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(mean=float("nan"), median=float("nan"), sd=float("nan"), p05=float("nan"), p95=float("nan"),
                    median_ci=[float("nan")] * 2, k=0)
    b = np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1) if len(v) > 1 else np.array([v[0]])
    return dict(mean=float(v.mean()), median=float(np.median(v)), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                median_ci=[float(np.percentile(b, 5)), float(np.percentile(b, 95))], k=int(len(v)))


KEYS = ["F", "Pi", "L", "V", "r_uncapped", "r_capped", "nF", "nF_over_Cstar", "nF_over_Cplug", "Pi_over_c0T", "Lnorm",
        "rho_large", "rho_large_profile", "rho_phi_all", "seconds", "seconds_F", "seconds_adv", "seconds_profile"]


def ols(x, y):
    """OLS of y on x with an intercept: coefficients (intercept, slope) and classical standard errors."""
    X = np.c_[np.ones(len(x)), x]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = max(len(y) - 2, 1)
    cov = (res @ res / dof) * np.linalg.inv(X.T @ X)
    return beta, np.sqrt(np.diag(cov))


def convergence(G, rng, B=2000):
    """For each (sigma, n), over theta >= 10 and instances with r_uncapped < 1:
    (i) log(1 - r) = intercept + slope log theta;  (ii) 1 - r = g + b theta^(-1/2), g the limiting gap.
    OLS on instances, classical standard errors, and 90% bootstrap intervals (resampling within theta cells)."""
    out = {}
    for sg, n in sorted({(r["sigma"], r["n"]) for r in G}):
        S = [r for r in G if (r["sigma"], r["n"]) == (sg, n) and r["theta"] >= 10 and np.isfinite(r["r_uncapped"])
             and r["r_uncapped"] < 1]
        ths = sorted({r["theta"] for r in S})
        if len(ths) < 2:
            continue
        th = np.array([r["theta"] for r in S], float)
        gap = np.array([1 - r["r_uncapped"] for r in S])
        idx = [np.flatnonzero(th == t) for t in ths]
        fits = {"log": (np.log(th), np.log(gap)), "sqrt": (th ** -0.5, gap)}
        res = dict(sigma=sg, n=n, thetas=ths, instances=len(S),
                   median_gap={str(t): float(np.median(gap[th == t])) for t in ths})
        for name, (x, y) in fits.items():
            beta, se = ols(x, y)
            bs = []
            for _ in range(B):
                ix = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in idx])
                bs.append(ols(x[ix], y[ix])[0])
            bs = np.array(bs)
            ci = lambda k: [float(np.percentile(bs[:, k], 5)), float(np.percentile(bs[:, k], 95))]
            if name == "log":
                res["log"] = dict(intercept=float(beta[0]), intercept_se=float(se[0]), intercept_ci=ci(0),
                                  slope=float(beta[1]), slope_se=float(se[1]), slope_ci=ci(1))
            else:
                res["sqrt"] = dict(g=float(beta[0]), g_se=float(se[0]), g_ci=ci(0),
                                   b=float(beta[1]), b_se=float(se[1]), b_ci=ci(1))
        out[f"{sg}|{n}"] = res
    return out


def profile_sizes(n):
    return [1, math.ceil(n / 4), n // 2, n - 1]


def summary(mode):
    path = data_file(mode)
    R = [json.loads(l) for l in open(path)] if path.exists() else []
    if mode == "core":
        keep = {(t[0], t[1], SIGMAS[t[2]], t[3]) for t in grid("core")}
        R = [r for r in R if (r["n"], r["theta"], r["sigma"], r["rep"]) in keep]
    last = {}
    for r in R:
        key = (r["n"], r["theta"], r["sigma"], r["rep"])
        if r.get("ok") or key not in last:
            last[key] = r
    A = list(last.values())
    G = [r for r in A if r.get("ok")]
    out = {"mode": mode, "records": len(R), "instances": len(A), "ok": len(G), "constants": {}, "cells": [],
           "brute": {}, "convergence": {}}
    for sg in sorted({r["sigma"] for r in A}):
        out["constants"][str(sg)] = constants(sg)
    L_ = [f"verify_tightness {mode}: {len(G)} of {len(A)} instances ok ({len(R)} records). Seeds [20261012, 13, n, theta,"
          f" sigma index, rep]; bootstrap seeds [20261012, 13, 0, n, theta] and [20261012, 13, 1]."]
    for sg, kk in out["constants"].items():
        L_.append(f"constants sigma={sg}: f0={kk['f0']:.5f} c0={kk['c0']:.5f} vbar={kk['vbar']:.5f} C*={kk['Cstar']:.4f}")
    L_.append("")
    L_.append("Table 1. Per cell: median [5%, 95% of instances]; cap = share with 2 Pi / L >= 1; done = completion rate")
    L_.append(f"{'sig':>4s} {'n':>3s} {'th':>3s} {'done':>5s} {'cap':>4s} {'r_uncapped':>20s} {'r_capped':>20s} "
              f"{'Pi/(c0T)':>20s} {'nF/C*_i':>20s} {'rho_large':>20s} {'rho_phi':>20s} {'sec':>6s}")
    for sg, n, th in sorted({(r["sigma"], r["n"], r["theta"]) for r in A}):
        C = [r for r in A if (r["sigma"], r["n"], r["theta"]) == (sg, n, th)]
        Gc = [r for r in C if r.get("ok")]
        rng = np.random.default_rng([SEED, 13, 0, n, th])
        c = dict(sigma=sg, n=n, theta=th, instances=len(C), ok=len(Gc), completion=len(Gc) / len(C),
                 capped_share=float(np.mean([r["capped"] for r in Gc])) if Gc else float("nan"),
                 T_trade_median=float(np.median([r["T_trade"] for r in Gc])) if Gc else float("nan"))
        for key in KEYS:
            c[key] = stats([r.get(key, float("nan")) for r in Gc], rng)
        P = [r for r in Gc if "profile_iota" in r]
        if P:
            k_ = constants(sg)
            prof = {}
            for k in profile_sizes(n):
                io = np.array([r["profile_iota"][k - 1] for r in P])
                Ts = np.array([r["T"] for r in P], float)
                lin = io / (k_["c0"] * Ts * (1 - k / n))
                ph = io / (Ts * phi(n, k, sg))
                w = int(np.argmin(lin))
                rw = P[w]
                mem = rw["profile_members"][k - 1]
                fav = sum(rw["need_favoured"][i] for i in mem)
                prof[str(k)] = dict(mean_iota=float(io.mean()), mean_ratio_linear=float(lin.mean()),
                                    mean_ratio_phi=float(ph.mean()), min_ratio_linear=float(lin.min()),
                                    phi_over_linear=float(phi(n, k, sg) / (k_["c0"] * (1 - k / n))),
                                    worst=dict(rep=rw["rep"], members=mem, need_favoured_members=int(fav),
                                               ratio_linear=float(lin[w])))
            c["profile"] = prof
        out["cells"].append(c)

        def f(key, d=3):
            s = c[key]
            return f"{s['median']:.{d}f} [{s['p05']:.{d}f}, {s['p95']:.{d}f}]".rjust(20)
        L_.append(f"{sg:4.2f} {n:3d} {th:3d} {c['completion']:5.2f} {c['capped_share']:4.2f} {f('r_uncapped')} "
                  f"{f('r_capped')} {f('Pi_over_c0T')} {f('nF_over_Cplug')} {f('rho_large')} {f('rho_phi_all')} "
                  f"{c['seconds']['median']:6.1f}")
    L_.append("")
    L_.append("Table 2. Means (sd) of F, Pi, L, nF, r_uncapped, nF/C*; median T_trade; runtime per instance in seconds"
              " (median, max; F, adversarial search, size profile)")
    for c in out["cells"]:
        L_.append(f"  sigma={c['sigma']:.2f} n={c['n']:2d} theta={c['theta']:2d} T_trade {c['T_trade_median']:6.0f}: "
                  + "  ".join(f"{k} {c[k]['mean']:.4g} ({c[k]['sd']:.3g})" for k in ("F", "Pi", "L", "nF", "r_uncapped",
                                                                                  "nF_over_Cstar"))
                  + f"; time {c['seconds']['median']:.1f} (max {c['seconds']['p95']:.1f} at 95%): F "
                  f"{c['seconds_F']['median']:.1f}, adv {c['seconds_adv']['median']:.1f}, "
                  f"profile {c['seconds_profile']['median']:.1f}")
    L_.append("")
    L_.append("Table 3. Size profile: for |S| = k the least isolation cost iota(S) (enumeration of all groups); means over "
              "instances of iota, iota / [c0 T (1 - k/n)] and iota / [T phi_n(k)]; worst instance: its minimizing group "
              "and how many of its members need favours (d_i > 0)")
    for c in out["cells"]:
        if "profile" not in c:
            continue
        for k, v in c["profile"].items():
            w = v["worst"]
            L_.append(f"  sigma={c['sigma']:.2f} n={c['n']:2d} theta={c['theta']:2d} k={int(k):2d}: mean iota "
                      f"{v['mean_iota']:8.3f}  /linear {v['mean_ratio_linear']:.3f} (min {v['min_ratio_linear']:.3f})  "
                      f"/phi {v['mean_ratio_phi']:.3f}  phi/linear {v['phi_over_linear']:.3f};  worst rep {w['rep']}: "
                      f"S = {w['members']} ({w['need_favoured_members']} of {int(k)} need-favoured)")
    L_.append("")
    L_.append("Checks. F exact: the returned anchor and mix are stable against every group (enumeration for n <= 20, "
              "otherwise a second separation MIP with presolve on); Dinkelbach rho_large against enumeration; F against "
              "the brute-force LP over all groups (n = 10).")
    checks = {}
    for n in sorted({r["n"] for r in G}):
        Gn = [r for r in G if r["n"] == n]
        ex = [r["F_exact"] for r in Gn if "F_exact" in r]
        dr = [r["rho_large_diff_enumeration"] for r in Gn if "rho_large_diff_enumeration" in r]
        fb = [r["brute"]["F_diff"] for r in Gn if "brute" in r]
        checks[str(n)] = dict(F_checked=len(ex), F_exact=int(sum(ex)), method=sorted({r.get("F_check") for r in Gn}),
                              rho_large_checked=len(dr), rho_large_max_diff=max(dr) if dr else None,
                              F_brute_checked=len(fb), F_brute_max_diff=max(fb) if fb else None)
        c = checks[str(n)]
        L_.append(f"  n={n:2d}: F proved exact {c['F_exact']} of {c['F_checked']} ({', '.join(c['method'])}); "
                  f"Dinkelbach vs enumeration max |rho_large diff| "
                  + (f"{c['rho_large_max_diff']:.1e} over {c['rho_large_checked']}" if dr else "n/a")
                  + (f"; F vs brute-force LP max diff {c['F_brute_max_diff']:.1e} over {c['F_brute_checked']}" if fb else ""))
    out["checks"] = checks
    out["convergence"] = convergence(G, np.random.default_rng([SEED, 13, 1]))
    if out["convergence"]:
        L_.append("")
        L_.append("Table 4. Convergence over theta >= 10 (instances with r_uncapped < 1), OLS with classical SE and 90% "
                  "bootstrap CI. (i) log(1 - r) = a + slope log theta: slope -1/2 is a concentration error. (ii) "
                  "1 - r = g + b theta^(-1/2): g is the limiting gap.")
        for v in out["convergence"].values():
            lg, sq = v["log"], v["sqrt"]
            L_.append(f"  sigma={v['sigma']:.2f} n={v['n']:2d} theta {v['thetas']} ({v['instances']} inst.), median "
                      f"1 - r " + " ".join(f"{t}:{g:.3f}" for t, g in v["median_gap"].items()))
            L_.append(f"      (i)  slope {lg['slope']:+.3f} (se {lg['slope_se']:.3f}) [{lg['slope_ci'][0]:+.3f}, "
                      f"{lg['slope_ci'][1]:+.3f}], intercept {lg['intercept']:+.3f} (se {lg['intercept_se']:.3f}) "
                      f"[{lg['intercept_ci'][0]:+.3f}, {lg['intercept_ci'][1]:+.3f}]")
            L_.append(f"      (ii) g {sq['g']:+.3f} (se {sq['g_se']:.3f}) [{sq['g_ci'][0]:+.3f}, {sq['g_ci'][1]:+.3f}], "
                      f"b {sq['b']:+.3f} (se {sq['b_se']:.3f}) [{sq['b_ci'][0]:+.3f}, {sq['b_ci'][1]:+.3f}]")
    (RESULTS / f"verify_tightness_{mode}_summary.json").write_text(json.dumps(out, indent=1))
    (RESULTS / f"verify_tightness_{mode}_summary.txt").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def task_verify(args):
    """Exact check without trusting the MIP (n <= 20): all 2^n - 2 groups. F is exact if the returned anchor and mix
    are stable against every group (F is never below the true budget, because the certificate is a valid upper
    bound). The size profile, rho_large and rho_phi are recomputed by enumeration."""
    n, theta, si, rep = args[:4]
    from nbcore import Game, ExactOracle, needs_budget, all_masks
    sigma = SIGMAS[si]
    t0 = time.perf_counter()
    Z, w, T = draw(n, theta, si, rep)
    game = Game(Z, g=1.0)
    xs = game.market_split()
    oracle = ExactOracle(game)
    oracle.h.setOptionValue("presolve", "off")
    r = needs_budget(game, w, oracle=oracle, seed=rep)
    y = r.mix - (1 - r.beta) * r.p
    M = all_masks(n)
    worst_a = worst_m = np.inf
    best = {k: np.inf for k in range(1, n)}
    for a in range(0, len(M), 1 << 14):
        Mc = M[a:a + (1 << 14)].astype(np.float64)
        vals = game.values(Mc)
        worst_a = min(worst_a, float((Mc @ y - r.beta * vals).min()))
        worst_m = min(worst_m, float((Mc @ r.mix - vals).min()))
        io = Mc @ xs - vals
        sz = Mc.sum(1).astype(int)
        for k in range(1, n):
            sel = sz == k
            if sel.any():
                best[k] = min(best[k], float(io[sel].min()))
    k_ = constants(sigma)
    prof = [best[k] for k in range(1, n)]
    big = [prof[k - 1] / (k_["c0"] * T * (1 - k / n)) for k in range(math.ceil(n / 4), n)]
    tol = 1e-9 * game.V
    return dict(n=n, theta=theta, sigma=sigma, rep=rep, F=r.F, anchor_min_slack=worst_a, mix_min_slack=worst_m,
                F_exact=bool(worst_a >= -tol and worst_m >= -tol), profile_iota=prof,
                rho_large=float(min(big)),
                rho_phi_all=float(min(prof[k - 1] / (T * phi(n, k, sigma)) for k in range(1, n))),
                seconds=time.perf_counter() - t0, ok=True)


def verify(mode, workers):
    path = data_file(mode)
    R = [json.loads(l) for l in open(path)]
    R = [r for r in R if r.get("ok") and r["n"] <= 20]
    out = RESULTS / f"verify_tightness_{mode}_verify.jsonl"
    tasks = [(r["n"], r["theta"], SIGMAS.index(r["sigma"]), r["rep"]) for r in R]
    run(tasks, workers, out, task_verify)
    V = {(x["n"], x["theta"], x["rep"]): x for x in map(json.loads, open(out)) if x.get("ok")}
    lines = [f"Enumeration check of {len(V)} instances (n <= 20), all 2^n - 2 groups:"]
    for n, th in sorted({(r["n"], r["theta"]) for r in R}):
        C = [(r, V[(r["n"], r["theta"], r["rep"])]) for r in R if (r["n"], r["theta"]) == (n, th)
             and (r["n"], r["theta"], r["rep"]) in V]
        nonexact = sum(not b["F_exact"] for _, b in C)
        dF = max(abs(a["F"] - b["F"]) for a, b in C)
        dprof = max(max(abs(x - z) for x, z in zip(a["profile_iota"], b["profile_iota"])) / a["V"] for a, b in C)
        drho = max(abs(a["rho_large"] - b["rho_large"]) for a, b in C)
        lines.append(f"  n={n:2d} theta={th:2d}: F not proved exact {nonexact} of {len(C)}, max |F run - F recomputed| "
                     f"{dF:.1e}; MIP size profile vs enumeration: max diff / V {dprof:.1e}, max |rho_large diff| "
                     f"{drho:.1e}; enumerated rho_large median {np.median([b['rho_large'] for _, b in C]):.3f}, "
                     f"rho_phi median {np.median([b['rho_phi_all'] for _, b in C]):.3f}")
    (RESULTS / f"verify_tightness_{mode}_verify.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


EXT = {"n": (10, 15, 20), "theta": (100, 200), "seeds": 20}
EXT_TOL = 1e-8


def task_extended(args):
    """Exact F, Pi, L, V, market split and the ratios only (no adversarial search, no size profile). Safeguards:
    n = 10 brute-force LP over all groups; n >= 15 a second, independent needs_budget with presolve on; every n <= 20
    an exactness proof by enumeration (the returned anchor and mix stable against all 2^n - 2 groups)."""
    n, theta, si, rep = args[:4]
    tl = args[4] if len(args) > 4 else 3600.0
    from nbcore import Game, ExactOracle, needs_budget, needs_budget_bruteforce
    sigma = SIGMAS[si]
    t0 = time.perf_counter()
    rec = dict(n=n, theta=theta, sigma=sigma, rep=rep, seed=[SEED, 13, n, theta, si, rep], status="PROVISIONAL",
               time_limit=tl)
    try:
        Z, w, T = draw(n, theta, si, rep)
        game = Game(Z, g=1.0)
        xs = game.market_split()
        V, Pi = game.V, game.pivotal_surplus()
        p = V * w / w.sum()
        L = float(np.abs(p - xs).sum())
        k = constants(sigma)
        oracle = ExactOracle(game, time_limit=tl)
        oracle.h.setOptionValue("presolve", "off")
        t1 = time.perf_counter()
        r = needs_budget(game, w, oracle=oracle, seed=rep)
        rec["seconds_F"] = time.perf_counter() - t1
        rec.update(T=T, T_trade=game.T, V=V, Pi=Pi, L=L, weights=w.tolist(), market=xs.tolist(), F=r.F,
                   beta=r.beta, rounds=r.rounds, exact_calls=r.exact_calls, cert_type=r.certificate.get("type"),
                   r_uncapped=r.F * L / (2 * Pi) if Pi > 0 else float("nan"),
                   r_capped=r.F / min(1.0, 2 * Pi / L), capped=bool(2 * Pi >= L), nF=n * r.F, Cstar=k["Cstar"],
                   Pi_over_c0T=Pi / (k["c0"] * T))
        rec["nF_over_Cstar"] = rec["nF"] / rec["Cstar"]
        if n == 10:
            Fb = float(needs_budget_bruteforce(game, w))
            rec.update(F_brute=Fb, F_brute_diff=abs(Fb - r.F), flag=bool(abs(Fb - r.F) > EXT_TOL))
        else:
            o2 = ExactOracle(game, time_limit=tl)
            t1 = time.perf_counter()
            r2 = needs_budget(game, w, oracle=o2, seed=rep + 1000)
            rec.update(F_second=r2.F, F_second_diff=abs(r2.F - r.F), flag=bool(abs(r2.F - r.F) > EXT_TOL),
                       seconds_second=time.perf_counter() - t1)
        if n <= 20:
            t1 = time.perf_counter()
            y = r.mix - (1 - r.beta) * r.p
            _, _, wa, wm = enumerate_groups(game, xs, y, r.beta, r.mix)
            tol = 1e-9 * V
            rec.update(F_exact=bool(wa >= -tol and wm >= -tol), anchor_min_slack=wa, mix_min_slack=wm,
                       seconds_enum=time.perf_counter() - t1)
            rec["flag"] = rec["flag"] or not rec["F_exact"]
        rec["ok"] = True
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
    rec["seconds"] = time.perf_counter() - t0
    return rec


def summary_extended():
    E = [json.loads(l) for l in open(RESULTS / "verify_tightness_extended.jsonl")]
    P = [json.loads(l) for l in open(RESULTS / "verify_tightness_pilot.jsonl")]
    P = [dict(r, source="pilot") for r in P if r.get("ok") and r["theta"] in (10, 20) and r["n"] in EXT["n"]]
    last = {}
    for r in E:
        key = (r["n"], r["theta"], r["rep"])
        if r.get("ok") or key not in last:
            last[key] = r
    E = list(last.values())
    G = [r for r in E if r.get("ok")]
    k = constants(SIGMAS[0])
    L_ = ["Tightness extended-theta diagnostic. STATUS: PROVISIONAL until the HiGHS cut-bug recheck is complete.",
          f"sigma = 0.25, c0 = {k['c0']:.5f}, C* = {k['Cstar']:.4f}. Seeds [20261012, 13, n, theta, 0, rep]; bootstrap "
          "seeds [20261012, 13, 2, n, theta] and [20261012, 13, 3, n].", ""]
    out = {"status": "PROVISIONAL", "cells": [], "fits": {}, "validation": {}}
    L_.append("Table 1. Per cell: median [5%, 95% of instances] (sd); median CI is a 90% bootstrap interval; "
              "theta = 10, 20 from the pilot (10 seeds)")
    L_.append(f"{'n':>3s} {'th':>4s} {'src':>6s} {'done':>5s} {'cap':>4s} {'F':>28s} {'r_uncapped':>28s} "
              f"{'r med CI':>15s} {'r_capped med':>12s} {'nF':>24s} {'nF/C*':>6s} {'Pi/c0T':>6s} {'sec':>6s}")
    for n in EXT["n"]:
        for th in (10, 20) + EXT["theta"]:
            C = [r for r in (P if th <= 20 else E) if r["n"] == n and r["theta"] == th]
            Gc = [r for r in C if r.get("ok", True)]
            rng = np.random.default_rng([SEED, 13, 2, n, th])
            c = dict(n=n, theta=th, source="pilot" if th <= 20 else "extended", instances=len(C), ok=len(Gc),
                     completion=len(Gc) / max(len(C), 1), capped_share=float(np.mean([r["capped"] for r in Gc])))
            for key in ("F", "Pi", "L", "V", "r_uncapped", "r_capped", "nF", "nF_over_Cstar", "Pi_over_c0T", "seconds"):
                c[key] = stats([r.get(key, float("nan")) for r in Gc], rng)
            out["cells"].append(c)
            f = lambda key, d=4: f"{c[key]['median']:.{d}f} [{c[key]['p05']:.{d}f}, {c[key]['p95']:.{d}f}] ({c[key]['sd']:.{d}f})"
            ci = c["r_uncapped"]["median_ci"]
            L_.append(f"{n:3d} {th:4d} {c['source'][:6]:>6s} {c['completion']:5.2f} {c['capped_share']:4.2f} "
                      f"{f('F'):>28s} {f('r_uncapped', 3):>28s} [{ci[0]:.3f},{ci[1]:.3f}] "
                      f"{c['r_capped']['median']:12.3f} {f('nF', 2):>24s} {c['nF_over_Cstar']['median']:6.3f} "
                      f"{c['Pi_over_c0T']['median']:6.3f} {c['seconds']['median']:6.1f}")
    L_.append("")
    L_.append("Table 2. Means (sd): F, Pi, L, V, r_uncapped, nF")
    for c in out["cells"]:
        L_.append(f"  n={c['n']:2d} theta={c['theta']:3d}: " + "  ".join(
            f"{key} {c[key]['mean']:.4g} ({c[key]['sd']:.3g})" for key in ("F", "Pi", "L", "V", "r_uncapped", "nF")))
    b10 = [r for r in G if r["n"] == 10]
    sec = [r for r in G if r["n"] >= 15]
    val = dict(n10_checked=len(b10), n10_max_diff=max((r["F_brute_diff"] for r in b10), default=None),
               second_checked=len(sec), second_discrepancies=sum(r["F_second_diff"] > EXT_TOL for r in sec),
               second_max_diff=max((r["F_second_diff"] for r in sec), default=None),
               enumeration_checked=len(G), enumeration_not_exact=sum(not r["F_exact"] for r in G),
               flagged=sum(r["flag"] for r in G), failed=len(E) - len(G))
    out["validation"] = val
    L_.append("")
    L_.append(f"Solver validation: n = 10 MIP vs brute-force LP, max |diff| {val['n10_max_diff']:.1e} over "
              f"{val['n10_checked']}; n = 15, 20 second needs_budget with presolve on: {val['second_discrepancies']} "
              f"discrepancies > 1e-8 over {val['second_checked']} (max |diff| {val['second_max_diff']:.1e}); "
              f"enumeration proof of exactness: {val['enumeration_checked'] - val['enumeration_not_exact']} of "
              f"{val['enumeration_checked']}; flagged {val['flagged']}; failed runs {val['failed']}")
    L_.append("")
    L_.append("Table 3. Fit per n of 1 - r_uncapped = g + b theta^(-1/2) on instances at theta = 10, 20 (pilot) and 100,"
              " 200 (extended); OLS with classical SE, 90% bootstrap CI within theta cells. Also log(1 - r) on log theta.")
    allR = P + G
    for n in EXT["n"]:
        S = [r for r in allR if r["n"] == n and np.isfinite(r["r_uncapped"])]
        th = np.array([r["theta"] for r in S], float)
        gap = np.array([1 - r["r_uncapped"] for r in S])
        idx = [np.flatnonzero(th == t) for t in sorted(set(th))]
        rng = np.random.default_rng([SEED, 13, 3, n])
        beta, se = ols(th ** -0.5, gap)
        bs = []
        for _ in range(2000):
            ix = np.concatenate([g_[rng.integers(0, len(g_), len(g_))] for g_ in idx])
            bs.append(ols(th[ix] ** -0.5, gap[ix])[0])
        bs = np.array(bs)
        pos = gap > 0
        bl, sel = ols(np.log(th[pos]), np.log(gap[pos]))
        g_, b_ = float(beta[0]), float(beta[1])
        fit = dict(n=n, g=g_, g_se=float(se[0]), g_ci=[float(np.percentile(bs[:, 0], 5)), float(np.percentile(bs[:, 0], 95))],
                   b=b_, b_se=float(se[1]), b_ci=[float(np.percentile(bs[:, 1], 5)), float(np.percentile(bs[:, 1], 95))],
                   log_slope=float(bl[1]), log_slope_se=float(sel[1]),
                   median_r={str(int(t)): float(np.median(1 - gap[th == t])) for t in sorted(set(th))},
                   r_500=1 - g_ - b_ / math.sqrt(500), r_1000=1 - g_ - b_ / math.sqrt(1000),
                   theta_for_09_if_g0=(b_ / 0.1) ** 2,
                   theta_for_09_fitted=((b_ / (0.1 - g_)) ** 2) if g_ < 0.1 else float("inf"),
                   limit_r=1 - g_)
        out["fits"][str(n)] = fit
        L_.append(f"  n={n:2d}: g {g_:+.3f} (se {fit['g_se']:.3f}) [{fit['g_ci'][0]:+.3f}, {fit['g_ci'][1]:+.3f}];  "
                  f"b {b_:.3f} (se {fit['b_se']:.3f}) [{fit['b_ci'][0]:.3f}, {fit['b_ci'][1]:.3f}];  log slope "
                  f"{fit['log_slope']:+.3f} (se {fit['log_slope_se']:.3f});  median r by theta "
                  + " ".join(f"{t}:{v:.3f}" for t, v in fit["median_r"].items()))
        L_.append(f"         extrapolation: r(500) = {fit['r_500']:.3f}, r(1000) = {fit['r_1000']:.3f}; theta for r >= 0.9 "
                  f"if g = 0: {fit['theta_for_09_if_g0']:.0f}; with the fitted g: "
                  + (f"{fit['theta_for_09_fitted']:.0f}" if np.isfinite(fit['theta_for_09_fitted']) else "never")
                  + f"; limiting r = 1 - g = {fit['limit_r']:.3f}")
    F_ = out["fits"]
    gs = [F_[str(n)]["g"] for n in EXT["n"]]
    excl = [F_[str(n)]["g_ci"][0] > 0 for n in EXT["n"]]
    rising = all(F_[str(n)]["median_r"]["200"] > F_[str(n)]["median_r"]["100"] > F_[str(n)]["median_r"]["20"]
                 for n in EXT["n"])
    falling = any(F_[str(n)]["median_r"]["200"] < F_[str(n)]["median_r"]["20"] - 0.05 for n in EXT["n"])
    pi_out = [c["Pi_over_c0T"]["median"] for c in out["cells"] if c["theta"] >= 100]
    if val["n10_max_diff"] > EXT_TOL or val["second_discrepancies"] or val["enumeration_not_exact"]:
        verdict = "SOLVER VALIDATION FAILED; RESULTS PROVISIONAL AND NOT INTERPRETABLE"
    elif falling:
        verdict = "INCONSISTENT WITH THE CONJECTURE"
    elif all(excl):
        verdict = "EVIDENCE AGAINST tightness AS STATED"
    elif gs[-1] < gs[0] and gs[-1] <= 0.02 and rising:
        verdict = "SUPPORTS tightness, PROCEED TO CORE RUN AFTER HIGHS RECHECK"
    elif rising:
        verdict = "CONSISTENT WITH THE CONJECTURE, NEEDS LARGER n OR T"
    else:
        verdict = "UNCLASSIFIED (see the fits)"
    note = ("" if all(0.9 <= x <= 1.1 for x in pi_out) else
            "; density' NEEDS REVISION if r behaves well (Pi/(c0 T) outside [0.9, 1.1] at theta >= 100)")
    out["classification"] = verdict + note
    out["g_by_n"] = gs
    L_.append("")
    L_.append(f"g by n: {', '.join(f'{x:+.3f}' for x in gs)}; g CI excludes 0 for n = "
              f"{[n for n, e in zip(EXT['n'], excl) if e]}; r rising in theta for every n: {rising}")
    L_.append(f"Classification (the author's rules of 26 October, solver validation first): {out['classification']}")
    (RESULTS / "verify_tightness_extended_summary.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "verify_tightness_extended_summary.txt").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


GN = {"n": (10, 15, 20, 25, 30), "theta": (100, 200, 400), "seeds": 20, "time_limit": 10800.0}


def gn_records():
    """Records of the g(n) grid: the gn files of every machine, plus the extended run's identical instances
    (n <= 20, theta = 100, 200, same seeds). The last ok record per instance wins."""
    R = []
    for path in sorted(RESULTS.glob("verify_tightness_gn*.jsonl")):
        if "summary" not in path.name:
            R += [dict(json.loads(l), file=path.name) for l in open(path)]
    ext = RESULTS / "verify_tightness_extended.jsonl"
    if ext.exists():
        R += [dict(json.loads(l), file=ext.name) for l in open(ext)]
    last = {}
    for r in R:
        if r["n"] not in GN["n"] or r["theta"] not in GN["theta"]:
            continue
        key = (r["n"], r["theta"], r["rep"])
        if r.get("ok") or key not in last:
            last[key] = r
    return list(last.values())


def _fit_g(S):
    th = np.array([r["theta"] for r in S], float)
    gap = np.array([1 - r["r_uncapped"] for r in S])
    beta, se = ols(th ** -0.5, gap)
    return beta, se, th, gap


def summary_gn():
    A = gn_records()
    G = [r for r in A if r.get("ok") and np.isfinite(r.get("r_uncapped", float("nan")))]
    k = constants(SIGMAS[0])
    out = {"status": "PROVISIONAL", "cells": [], "fits": {}, "log_fit": {}}
    L_ = ["Tightness' g(n) diagnostic. STATUS: PROVISIONAL until the HiGHS cut-bug recheck of the stored data is complete.",
          f"sigma = 0.25, price gap 1, c0 = {k['c0']:.5f}, C* = {k['Cstar']:.4f}. Seeds [20261012, 13, n, theta, 0, rep];"
          " n <= 20 at theta = 100, 200 are the extended run's instances. Bootstrap seeds [20261012, 13, 4, ...].", ""]
    L_.append("Table 1. Per cell: median [5%, 95% of instances] (sd); 90% bootstrap CI of the median; done = completion; "
              "cap = share with 2 Pi / L >= 1; disc = share of solver discrepancies > 1e-8")
    L_.append(f"{'n':>3s} {'th':>4s} {'done':>9s} {'cap':>4s} {'disc':>5s} {'F':>27s} {'r':>24s} {'r CI':>14s} "
              f"{'r_cap':>6s} {'nF':>22s} {'nF/C*':>6s} {'Pi/c0T':>6s} {'sec F':>7s}")
    for n in GN["n"]:
        for th in GN["theta"]:
            C = [r for r in A if r["n"] == n and r["theta"] == th]
            if not C:
                continue
            Gc = [r for r in C if r.get("ok")]
            rng = np.random.default_rng([SEED, 13, 4, n, th])
            disc = [r for r in Gc if ("F_brute_diff" in r or "F_second_diff" in r)]
            c = dict(n=n, theta=th, instances=len(C), ok=len(Gc), completion=len(Gc) / GN["seeds"],
                     capped_share=float(np.mean([r["capped"] for r in Gc])) if Gc else float("nan"),
                     discrepancy_rate=float(np.mean([r.get("flag", False) for r in disc])) if disc else float("nan"),
                     max_discrepancy=max((r.get("F_brute_diff", r.get("F_second_diff", 0.0)) for r in disc), default=None))
            for key in ("F", "Pi", "L", "V", "r_uncapped", "r_capped", "nF", "nF_over_Cstar", "Pi_over_c0T", "seconds_F"):
                c[key] = stats([r.get(key, float("nan")) for r in Gc], rng)
            out["cells"].append(c)
            f = lambda key, d=4: f"{c[key]['median']:.{d}f} [{c[key]['p05']:.{d}f}, {c[key]['p95']:.{d}f}] ({c[key]['sd']:.{d}f})"
            ci = c["r_uncapped"]["median_ci"]
            L_.append(f"{n:3d} {th:4d} {c['ok']:3d}/{GN['seeds']:<2d}({c['completion']:.2f}) {c['capped_share']:4.2f} "
                      f"{c['discrepancy_rate']:5.2f} {f('F'):>27s} {f('r_uncapped', 3):>24s} [{ci[0]:.3f},{ci[1]:.3f}] "
                      f"{c['r_capped']['median']:6.3f} {f('nF', 2):>22s} {c['nF_over_Cstar']['median']:6.3f} "
                      f"{c['Pi_over_c0T']['median']:6.3f} {c['seconds_F']['median']:7.1f}")
    L_.append("")
    L_.append("Table 2. Means (sd)")
    for c in out["cells"]:
        L_.append(f"  n={c['n']:2d} theta={c['theta']:3d}: " + "  ".join(
            f"{key} {c[key]['mean']:.4g} ({c[key]['sd']:.3g})" for key in ("F", "Pi", "L", "V", "r_uncapped", "nF")))
    flagged = [r for r in G if r.get("flag")]
    n10 = [r for r in G if "F_brute_diff" in r]
    sec = [r for r in G if "F_second_diff" in r]
    enum = [r for r in G if "F_exact" in r]
    val = dict(n10=len(n10), n10_max=max((r["F_brute_diff"] for r in n10), default=None), second=len(sec),
               second_disc=sum(r["F_second_diff"] > EXT_TOL for r in sec),
               second_max=max((r["F_second_diff"] for r in sec), default=None), enum=len(enum),
               enum_not_exact=sum(not r["F_exact"] for r in enum), flagged=len(flagged),
               failed=sum(not r.get("ok") for r in A))
    out["validation"] = val
    L_.append("")
    L_.append(f"Solver validation: n = 10 MIP vs brute-force LP, max |diff| {val['n10_max']:.1e} over {val['n10']}; "
              f"second needs_budget with presolve on (n >= 15): {val['second_disc']} discrepancies > 1e-8 over "
              f"{val['second']} (max {val['second_max']:.1e}); enumeration proofs (n <= 20): "
              f"{val['enum'] - val['enum_not_exact']} of {val['enum']}; flagged {val['flagged']}; failed runs {val['failed']}")
    L_.append("")
    L_.append("Table 3. Fit per n of 1 - r = g(n) + b(n) theta^(-1/2) on theta = 100, 200, 400 (OLS, classical SE, 90% "
              "bootstrap CI within cells)")
    ns_fit, boot_g = [], {}
    for n in GN["n"]:
        S = [r for r in G if r["n"] == n]
        if len({r["theta"] for r in S}) < 3:
            L_.append(f"  n={n:2d}: not all three theta cells present ({sorted({r['theta'] for r in S})}); no fit")
            continue
        beta, se, th, gap = _fit_g(S)
        idx = [np.flatnonzero(th == t) for t in GN["theta"]]
        rng = np.random.default_rng([SEED, 13, 4, n, 0])
        bs = []
        for _ in range(2000):
            ix = np.concatenate([g_[rng.integers(0, len(g_), len(g_))] for g_ in idx])
            bs.append(ols(th[ix] ** -0.5, gap[ix])[0])
        bs = np.array(bs)
        boot_g[n] = bs[:, 0]
        g_, b_ = float(beta[0]), float(beta[1])
        ci = lambda j: [float(np.percentile(bs[:, j], 5)), float(np.percentile(bs[:, j], 95))]
        fit = dict(n=n, g=g_, g_se=float(se[0]), g_ci=ci(0), b=b_, b_se=float(se[1]), b_ci=ci(1),
                   ng=n * g_, ng_ci=[n * x for x in ci(0)], r_1000=1 - g_ - b_ / math.sqrt(1000), limit_r=1 - g_)
        out["fits"][str(n)] = fit
        ns_fit.append(n)
        L_.append(f"  n={n:2d}: g {g_:+.4f} (se {fit['g_se']:.4f}) [{fit['g_ci'][0]:+.4f}, {fit['g_ci'][1]:+.4f}];  b "
                  f"{b_:.3f} (se {fit['b_se']:.3f}) [{fit['b_ci'][0]:.3f}, {fit['b_ci'][1]:.3f}];  n g {fit['ng']:.2f} "
                  f"[{fit['ng_ci'][0]:.2f}, {fit['ng_ci'][1]:.2f}];  r(1000) {fit['r_1000']:.3f};  limit 1 - g {fit['limit_r']:.3f}")
    def logfit(ns):
        ns = [n for n in ns if out["fits"][str(n)]["g"] > 0]
        if len(ns) < 2:
            return None
        x = np.log(ns)
        y = np.log([out["fits"][str(n)]["g"] for n in ns])
        a, slope = np.polyfit(x, y, 1)[::-1] if False else (np.polyfit(x, y, 1)[1], np.polyfit(x, y, 1)[0])
        bb = []
        for j in range(2000):
            gj = np.array([boot_g[n][j] for n in ns])
            if np.all(gj > 0):
                bb.append(-np.polyfit(x, np.log(gj), 1)[0])
        return dict(sizes=ns, alpha=float(a), beta=float(-slope), beta_ci=[float(np.percentile(bb, 5)),
                    float(np.percentile(bb, 95))], boot_used=len(bb),
                    g_50=float(math.exp(a) * 50 ** slope), g_100=float(math.exp(a) * 100 ** slope))
    L_.append("")
    L_.append("Table 4. log g(n) = alpha - beta log n (beta near 1: g = Theta(1/n); near 0: a constant gap); 90% CI from "
              "the bootstrap refits of every g(n)")
    for label, ns in (("all sizes", ns_fit), ("n = 10 to 20", [n for n in ns_fit if n <= 20])):
        lf = logfit(ns)
        if lf:
            out["log_fit"][label] = lf
            L_.append(f"  {label} {lf['sizes']}: beta {lf['beta']:.3f} [{lf['beta_ci'][0]:.3f}, {lf['beta_ci'][1]:.3f}], "
                      f"alpha {lf['alpha']:.3f}; extrapolated g(50) {lf['g_50']:.4f}, g(100) {lf['g_100']:.4f}")
    verdict = "NOT CLASSIFIED (fits incomplete)"
    if val["n10_max"] and val["n10_max"] > EXT_TOL or val["second_disc"] or val["enum_not_exact"]:
        verdict = "SOLVER VALIDATION FAILED; RESULTS NOT INTERPRETABLE"
    elif "all sizes" in out["log_fit"] and len(ns_fit) >= 3:
        lf = out["log_fit"]["all sizes"]
        ng = [out["fits"][str(n)]["ng"] for n in ns_fit]
        lo = max(out["fits"][str(n)]["ng_ci"][0] for n in ns_fit)
        hi = min(out["fits"][str(n)]["ng_ci"][1] for n in ns_fit)
        stable = lo <= hi and (max(ng) - min(ng)) <= 0.25 * np.mean(ng)
        has1 = lf["beta_ci"][0] <= 1 <= lf["beta_ci"][1]
        g_last = [out["fits"][str(n)]["g"] for n in ns_fit[-2:]]
        level = lf["beta_ci"][1] < 1 and (lf["beta_ci"][0] <= 0 or g_last[-1] >= g_last[0])
        if stable and has1:
            verdict = "SUPPORTS tightness': g(n) = Theta(1/n), JOINT LIMIT r -> 1"
        elif level:
            verdict = "EVIDENCE AGAINST tightness AND tightness': LIMITING RATIO BELOW 1"
        else:
            verdict = "INCONCLUSIVE; NEEDS LARGER n"
        out["n_g_stable"], out["beta_ci_contains_1"], out["levels_off"] = bool(stable), bool(has1), bool(level)
    pis = [c["Pi_over_c0T"]["median"] for c in out["cells"]]
    note = "" if all(0.9 <= x <= 1.1 for x in pis) else "; density' NEEDS REVISION (Pi/(c0 T) outside [0.9, 1.1] in some cell)"
    out["classification"] = verdict + note
    L_.append("")
    L_.append(f"Classification (the author's rules of 26 October; solver validation first): {out['classification']}")
    (RESULTS / "verify_tightness_gn_summary.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "verify_tightness_gn_summary.txt").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


def data_file(mode):
    """The core and full modes share one file: the full grid contains the core grid with the same seeds."""
    return RESULTS / ("verify_tightness_pilot.jsonl" if mode == "pilot" else "verify_tightness_main.jsonl")


def main():
    args = sys.argv[1:]
    mode = next((m for m in ("pilot", "core", "full", "extended", "gn") if f"--{m}" in args), None)
    if mode is None:
        print(__doc__)
        return
    num = [a for i, a in enumerate(args) if a.isdigit() and not any(f in args[:i] for f in ("--n", "--theta"))]
    workers = int(num[0]) if num else max(1, (os.cpu_count() or 2) - 1)

    def listarg(flag):
        if flag not in args:
            return None
        i, out = args.index(flag) + 1, []
        while i < len(args) and not args[i].startswith("--"):
            out.append(int(args[i]))
            i += 1
        return out

    if mode == "gn":
        if "--summary" not in args:
            ns = listarg("--n") or list(GN["n"])
            label = args[args.index("--out") + 1] if "--out" in args else None
            tasks = [(n, th, 0, rep, GN["time_limit"]) for n in ns for th in GN["theta"] for rep in range(GN["seeds"])
                     if not (n <= 20 and th <= 200)]
            run(tasks, workers, RESULTS / (f"verify_tightness_gn_{label}.jsonl" if label else "verify_tightness_gn.jsonl"),
                task_extended)
        return summary_gn()
    if mode == "extended":
        if "--summary" not in args:
            tasks = [(n, th, 0, rep) for n in EXT["n"] for th in EXT["theta"] for rep in range(EXT["seeds"])]
            run(tasks, workers, RESULTS / "verify_tightness_extended.jsonl", task_extended)
        return summary_extended()
    if "--summary" in args:
        return summary(mode)
    if "--verify" in args:
        return verify(mode, workers)
    tasks = grid(mode, listarg("--n"), listarg("--theta"))
    if "--plan" in args:
        tot = sum(estimate(t) for t in tasks)
        print(f"{mode}: {len(tasks)} instances, about {tot / 3600:.0f} CPU-hours by the runtime model, about "
              f"{2 * tot / 3600 / workers:.1f} hours on {workers} workers with a safety factor of 2")
        return
    run(tasks, workers, data_file(mode), task)
    if mode == "full":
        pt = [(n, th, 0, rep) for n in (50, 100, 200) for th in THETAS for rep in range(100) if th * n ** 2.5 <= 2e8]
        run(pt, workers, RESULTS / "verify_tightness_full_pi.jsonl", task_pi)
    summary(mode)


if __name__ == "__main__":
    mp.freeze_support()
    main()
