r"""jointregime_scaling.py: the size of the square-root term, for a working note. Not pre-registered.

Part 0  Post hoc, from stored_ventures.jsonl (the registered run): per n, central ventures with theta >= 100 pooled,
        the mean of m, the mean of lin and their ratio; a power fit of the pooled means in n.
Part 1  Fresh ventures (weights uniform on {1, 2}, tau = 1/16, central profiles with both classes of at most 22
        members), n = 10 to 40, theta = 100 and 400. Per venture:
            lin   = sqrt(T) A [(1 - F_inf) delta_L + delta_H]/T                      (the main term of Theorem 3),
            lin0  = A [(1 - F_inf) Delta_L(G_T) + Delta_H(G_T)]                      (the same with centred costs),
            drift = sqrt(T) A [(1 - F_inf) Gamma_l + Gamma_k],  Gamma_q = q phi(1) - phi(q),  phi(a) = cbar(n - a).
        The sandwich lin0 - drift <= lin <= lin0 of Lemma G is checked venture by venture.
Part 2  The decline at large T: n = 10, k = 5, T = 1e4 to 1e7 (markets generated in chunks), lin, lin0 and drift.

Seeds: default_rng([MASTER, 2, part, n, theta or T, rep]), MASTER = 20261117. Output: scaling.txt, scaling.json.
Run: python jointregime_scaling.py [workers]
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool

import numpy as np

import jointregime_common as c

TAU = c.TAU_SIM


def centred(f, q, n, T):
    """G_T(A) = (f(A) - T phi(|A|))/sqrt(T) for every subset A (bitmask order)."""
    size = np.zeros(1 << q)
    for j in range(q):
        size[1 << j:1 << (j + 1)] = size[:1 << j] + 1
    phi = np.zeros(1 << q)
    phi[1:] = c.cbar(n - size[1:], n, TAU)
    return (f - T * phi) / math.sqrt(T)


def terms(fL, fH, n, k, T):
    """lin, lin0, drift and the pieces, from the pivot-cost tables of the light class and of the heavy class."""
    l = n - k
    lp = c.limit_profile(n, k, TAU)
    A = lp["L"] / (2.0 * lp["Pi"] * (lp["dH"] + lp["cH"]))
    s = math.sqrt(T)
    ML, _ = c.cover_min(fL, l)
    MH, _ = c.cover_min(fH, k)
    dL, dH_ = fL[-1] - ML, fH[-1] - MH
    gL, gH = centred(fL, l, n, T), centred(fH, k, n, T)
    DL = gL[-1] - c.cover_min(gL, l)[0]
    DH = gH[-1] - c.cover_min(gH, k)[0]
    phi = lambda a: float(c.cbar(n - a, n, TAU))
    GamL = l * phi(1) - phi(l)
    GamH = k * phi(1) - phi(k)
    lin = A * ((1 - lp["F_inf"]) * dL + dH_) / s
    lin0 = A * ((1 - lp["F_inf"]) * DL + DH)
    drift = s * A * ((1 - lp["F_inf"]) * GamL + GamH)
    return dict(lin=lin, lin0=lin0, drift=drift, DL=DL, DH=DH, dL=dL / s, dH=dH_ / s, A=A, F_inf=lp["F_inf"],
                r_inf=lp["r_inf"], ok=bool(lin <= lin0 + 1e-7 * (1 + abs(lin0)) and
                                           lin >= lin0 - drift - 1e-7 * (1 + abs(lin0))))


def one_fresh(args):
    n, theta, rep = args
    rng = np.random.default_rng([c.MASTER, 2, 1, n, theta, rep])
    T = int(round(theta * n ** 1.5))
    while True:
        w = rng.choice([1.0, 2.0], n)
        k = int((w == 2.0).sum())
        if 1 <= k <= n - 3 and max(k, n - k) <= 22:
            break
    Z = rng.standard_normal((1, T)) + math.sqrt(TAU) * rng.standard_normal((n, T))
    H = [i for i in range(n) if w[i] == 2.0]
    Lt = [i for i in range(n) if w[i] == 1.0]
    out = terms(c.pivot_costs(Z, Lt), c.pivot_costs(Z, H), n, k, T)
    out.update(n=n, theta=theta, T=T, k=k, rep=rep)
    return out


def one_long(args):
    n, k, T, rep = args
    rng = np.random.default_rng([c.MASTER, 2, 2, n, T, rep])
    H = list(range(k))
    Lt = list(range(k, n))
    fL = np.zeros(1 << (n - k))
    fH = np.zeros(1 << k)
    done = 0
    while done < T:
        m = min(500000, T - done)
        Z = rng.standard_normal((1, m)) + math.sqrt(TAU) * rng.standard_normal((n, m))
        fL += c.pivot_costs(Z, Lt)
        fH += c.pivot_costs(Z, H)
        done += m
    out = terms(fL, fH, n, k, T)
    out.update(n=n, k=k, T=T, rep=rep)
    return out


def mse(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    lines = [f"jointregime_scaling.py, master seed {c.MASTER}, {c.utc_now()}", ""]
    out = {}
    rows = [json.loads(x) for x in open(c.RECORD / "stored_ventures.jsonl", encoding="utf-8")]
    rows = [r for r in rows if "e" in r and r["central"] and r["theta"] >= 100]
    lines += ["Part 0 (post hoc). Stored central ventures with theta >= 100, pooled by n.",
              "| n | ventures | mean m (se) | mean lin (se) | lin/m | mean of m - lin (se) |", "|---|---|---|---|---|---|"]
    p0 = []
    for n in sorted({r["n"] for r in rows}):
        rs = [r for r in rows if r["n"] == n]
        m, ms = mse([r["m"] for r in rs])
        li, ls = mse([r["lin"] for r in rs])
        D, Ds = mse([r["m"] - r["lin"] for r in rs])
        p0.append(dict(n=n, ventures=len(rs), m=m, m_se=ms, lin=li, lin_se=ls, D=D, D_se=Ds))
        lines.append(f"| {n} | {len(rs)} | {m:.2f} ({ms:.2f}) | {li:.2f} ({ls:.2f}) | {li / m:.3f} | {D:+.2f} ({Ds:.2f}) |")
    ns = np.array([p["n"] for p in p0], dtype=float)
    for key in ("m", "lin"):
        y = np.array([p[key] for p in p0])
        wgt = np.array([p[key] / p[key + "_se"] for p in p0])
        co = np.polyfit(np.log(ns), np.log(y), 1, w=wgt)
        lines.append(f"Power fit of the pooled mean of {key}: {math.exp(co[1]):.3f} n^{co[0]:.3f}")
        out[f"fit_stored_{key}"] = dict(const=math.exp(co[1]), exponent=float(co[0]))
    out["part0"] = p0
    plan = [(10, 100, 200), (10, 400, 200), (15, 100, 200), (15, 400, 200), (20, 100, 120), (20, 400, 120),
            (25, 100, 80), (25, 400, 80), (30, 100, 60), (40, 100, 32)]
    tasks = [(n, th, rep) for n, th, N in plan for rep in range(N)]
    with Pool(workers) as pool:
        res = pool.map(one_fresh, tasks, chunksize=1)
    lines += ["", "Part 1. Fresh central ventures.",
              "| n | theta | T | ventures | mean lin (se) | mean lin0 (se) | mean drift | sandwich holds | "
              "mean Delta_L (se) | mean Delta_H (se) |", "|---|---|---|---|---|---|---|---|---|---|"]
    p1 = []
    for n, th, N in plan:
        rs = [r for r in res if r["n"] == n and r["theta"] == th]
        li, ls = mse([r["lin"] for r in rs])
        l0, l0s = mse([r["lin0"] for r in rs])
        dr = float(np.mean([r["drift"] for r in rs]))
        DL, DLs = mse([r["DL"] for r in rs])
        DH, DHs = mse([r["DH"] for r in rs])
        ok = sum(r["ok"] for r in rs)
        p1.append(dict(n=n, theta=th, T=rs[0]["T"], ventures=len(rs), lin=li, lin_se=ls, lin0=l0, lin0_se=l0s,
                       drift=dr, sandwich_ok=ok, DL=DL, DL_se=DLs, DH=DH, DH_se=DHs))
        lines.append(f"| {n} | {th} | {rs[0]['T']} | {len(rs)} | {li:.2f} ({ls:.2f}) | {l0:.2f} ({l0s:.2f}) | {dr:.3f} | "
                     f"{ok} of {len(rs)} | {DL:.4f} ({DLs:.4f}) | {DH:.4f} ({DHs:.4f}) |")
    sel = [p for p in p1 if p["theta"] == 100]
    ns = np.array([p["n"] for p in sel], dtype=float)
    y = np.array([p["lin"] for p in sel])
    co = np.polyfit(np.log(ns), np.log(y), 1, w=np.array([p["lin"] / p["lin_se"] for p in sel]))
    lines.append(f"Power fit of the mean of lin at theta = 100: {math.exp(co[1]):.3f} n^{co[0]:.3f}")
    out["fit_fresh_lin"] = dict(const=math.exp(co[1]), exponent=float(co[0]))
    lines += ["", "Part 1b. Centred cover deficits by class size q (theta = 100, both classes pooled), divided by "
              "sqrt(2 phi_U(0)) tau^(3/4) with phi_U(0) = 1/sqrt(2 pi (n^2 + n tau)).",
              "| n | q | count | normalised mean (se) |", "|---|---|---|---|"]
    p1b = []
    for n in sorted({r["n"] for r in res}):
        norm = math.sqrt(2.0 / math.sqrt(2 * math.pi * (n * n + n * TAU))) * TAU ** 0.75
        byq = {}
        for r in res:
            if r["n"] == n and r["theta"] == 100:
                byq.setdefault(n - r["k"], []).append(r["DL"] / norm)
                byq.setdefault(r["k"], []).append(r["DH"] / norm)
        for q in sorted(byq):
            if len(byq[q]) >= 8:
                mq, sq = mse(byq[q])
                p1b.append(dict(n=n, q=q, count=len(byq[q]), W=mq, W_se=sq))
                lines.append(f"| {n} | {q} | {len(byq[q])} | {mq:.3f} ({sq:.3f}) |")
    qq = np.array([p["q"] for p in p1b if p["q"] >= 3], dtype=float)
    ww = np.array([p["W"] for p in p1b if p["q"] >= 3])
    wt = np.array([p["W"] / p["W_se"] for p in p1b if p["q"] >= 3])
    co = np.polyfit(np.log(qq), np.log(ww), 1, w=wt)
    lines.append(f"Power fit of the normalised deficit in q (q >= 3, all n pooled): {math.exp(co[1]):.3f} q^{co[0]:.3f}")
    out["fit_W"] = dict(const=math.exp(co[1]), exponent=float(co[0]))
    out["part1"] = p1
    out["part1b"] = p1b
    plan2 = [(10, 5, 10 ** 4, 64), (10, 5, 10 ** 5, 64), (10, 5, 10 ** 6, 48), (10, 5, 10 ** 7, 24)]
    tasks = [(n, k, T, rep) for n, k, T, N in plan2 for rep in range(N)]
    with Pool(workers) as pool:
        res2 = pool.map(one_long, tasks, chunksize=1)
    lines += ["", "Part 2. n = 10, k = 5: the square-root term as T grows.",
              "| T | ventures | mean lin (se) | mean lin0 (se) | drift | lin0 - drift | sandwich holds |",
              "|---|---|---|---|---|---|---|"]
    p2 = []
    for n, k, T, N in plan2:
        rs = [r for r in res2 if r["T"] == T]
        li, ls = mse([r["lin"] for r in rs])
        l0, l0s = mse([r["lin0"] for r in rs])
        dr = rs[0]["drift"]
        ok = sum(r["ok"] for r in rs)
        p2.append(dict(T=T, ventures=len(rs), lin=li, lin_se=ls, lin0=l0, lin0_se=l0s, drift=dr, sandwich_ok=ok))
        lines.append(f"| {T} | {len(rs)} | {li:.3f} ({ls:.3f}) | {l0:.3f} ({l0s:.3f}) | {dr:.3f} | {l0 - dr:.3f} | "
                     f"{ok} of {len(rs)} |")
    W = np.mean([p["lin0"] for p in p2])
    T1 = (W / (p2[0]["drift"] / math.sqrt(p2[0]["T"]))) ** 2
    lines.append(f"Mean of lin0 over the four rows: {W:.3f}. The T at which drift equals it: {T1:.3e}")
    out["part2"] = p2
    out["T1_n10_k5"] = T1
    with open(c.RECORD / "scaling.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    c.write_json(c.RECORD / "scaling.json", dict(master=c.MASTER, **out))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
