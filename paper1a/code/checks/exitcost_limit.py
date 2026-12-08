"""exitcost_limit.py: the limit game of the one-type Gaussian model with exit costs. Exploration, not pre-registered.

  python checks/exitcost_limit.py            # about 1 minute, master seed 20261116 (random weight profiles only)

The limit game gives a group of s members the value h(s) per market (Lemma 134(a) (lem:gn(a))). With a cost gamma(s) per market on a
group of s members the cost game is h(s) - gamma(s) for 1 <= s <= n - 1 and h(n) for the grand coalition.

Part A (Theorem 5 of the note, the exact formula). For n = 3 to 12, noise variances tau in {1/16, 1/4, 1, 4}, four
weight profiles and a grid of costs, the budget of the cost game is computed by linear programming over all groups
(every constraint for n <= 10, constraint generation with exact separation for n = 11 and 12) and compared with the
two-bloc formula limit_budget_formula. Forms G (gamma = kappa) and M (gamma = kappa s), and the concave schedule
S (gamma = kappa sqrt(s)) of the remark after Theorem 5. The script also checks that
h - gamma is convex, and the cap thresholds kappa*_G = max_s [h(s) - P^bot_s] and kappa*_M = max_s [h(s) - P^bot_s]/s.
For form P (a cost on the groups N minus one member only) and for the floored form GF, (h(s) - kappa)^+, the LP value
is recorded beside the two-bloc minimum U of the same game: convexity fails for P, holds for GF.

Part B (Theorem 6 of the note, the closed forms). For n from 10 to 5000 the exact formula is compared with the
two-sided bounds
  G: min{1, (F0 (Lbar/2 + c0) + 2 kappa)/(Lbar/2 + c0 + kappa)} <= F <= min{1, (c0 + 2 kappa)/(Lbar/2 + kappa)},
  M: min{1, F0 + kappa n (1 - F0)/(S_kappa + c0)}             <= F <= min{1, (c0 + kappa n)/S_kappa},
with F0 the budget without costs, Lbar = h(n) MAD_n, c0 = tau/(2 sqrt(2 pi)), S_kappa = sum_i (pbar_i - xbar + kappa)^+,
and with the closed forms X_G = (Pibar + 2 kappa)/(Lbar/2 + kappa) and X_M = (Pibar + n kappa)/S_kappa. It also
checks the threshold bounds of Theorem 6(d): Lbar/2 - c0 <= kappa*_G <= Lbar/2 and
xbar - pbar_min - c0/m <= kappa*_M <= xbar - pbar_min.
Part B also evaluates the planned conjecture 2(Pibar + n kappa)/(Lbar + 2 kappa n_+) for form G.

A failed check exits with status 1. Outputs in results/exit-costs/: limit_game.json (counts and failed
checks), limit_game_partA.jsonl and limit_game_partB.jsonl (one row per game), limit_game_summary.md (the printed summary).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import exitcost_lib as L

MASTER = 20261116
OUT = Path(__file__).resolve().parents[2] / "results" / "exit-costs"
TAUS = [1.0 / 16.0, 0.25, 1.0, 4.0]
XS = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 300.0]
YS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]


def weights(profile, n):
    if profile == "two-level":
        return np.array([2.0] * (n // 2) + [1.0] * (n - n // 2))
    if profile == "random":
        return np.random.default_rng([MASTER, 3, n]).uniform(1.0, 3.0, n)
    if profile == "one-needy":
        return np.array([5.0] + [1.0] * (n - 1))
    if profile == "ladder":
        return 1.0 + np.arange(n) / n
    raise ValueError(profile)


def quantities(n, w, tau):
    hs = L.h_limit(np.arange(n + 1), tau)
    c0 = tau / (2 * L.SQ2PI)
    xbar = hs[n] / n
    pbar = hs[n] * w / w.sum()
    d = pbar - xbar
    Lbar = float(np.abs(d).sum())
    Pibar = float(n * ((n - 1) * xbar - hs[n - 1]))
    ws = np.sort(w)
    Pbot = hs[n] * np.cumsum(ws) / ws.sum()
    exc = hs[1:n] - Pbot[:n - 1]
    kG = float(exc.max())
    kM = float((exc / np.arange(1, n)).max())
    return hs, c0, xbar, pbar, d, Lbar, Pibar, kG, kM


def kappa_grid(form, n, c0, beta_t):
    if form in ("G", "P", "GF", "S"):
        return [x * c0 for x in XS] + [y * beta_t * n for y in (0.05, 0.1, 0.2, 0.4)]
    return [x * c0 / n for x in XS] + [y * beta_t for y in YS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fails, partA, partB = [], [], []
    for n in range(3, 13):
        for tau in TAUS:
            beta_t = (math.sqrt(1 + tau) - 1) / L.SQ2PI
            for profile in ("two-level", "random", "one-needy", "ladder"):
                w = weights(profile, n)
                hs, c0, xbar, pbar, d, Lbar, Pibar, kG, kM = quantities(n, w, tau)
                for form in ("G", "M", "S", "P", "GF"):
                    for kappa in kappa_grid(form, n, c0, beta_t):
                        if form == "S":
                            gam = np.zeros(n + 1); gam[1:n] = kappa * np.sqrt(np.arange(1, n))
                            f = hs - gam
                            val = L.limit_values(n, tau, gam)
                        elif form == "GF":
                            f = np.maximum(hs - kappa, 0.0); f[0] = 0.0; f[n] = hs[n]
                            val = f[L.popcounts(n)]
                            gam = None
                        else:
                            gam = L.gamma_cost(n, form, kappa)
                            f = hs - gam
                            val = L.limit_values(n, tau, gam)
                        res = L.budget_full(n, val, pbar) if n <= 10 else L.budget_cg(n, val, pbar)
                        F = res["F"]
                        U, _ = L.single_group_bound(n, val, pbar)
                        conv = L.is_convex_sizes(f)
                        row = dict(n=n, tau=tau, profile=profile, form=form, kappa=kappa, F_lp=F, U=U, convex=conv,
                                   label=res["label"], primal_violation=res["primal_violation"], dual_ratio=res["dual_ratio"])
                        if res["primal_violation"] > 1e-9 or abs(res["dual_ratio"] - F) > 1e-7:
                            fails.append(dict(check="certificate", **row))
                        if form in ("G", "M", "S"):
                            Ff, targ = L.limit_budget_formula(n, w, tau, gam)
                            row.update(F_formula=Ff, t_binding=targ)
                            if not conv:
                                fails.append(dict(check="convexity", **row))
                            if abs(Ff - F) > 1e-7:
                                fails.append(dict(check="Theorem 5 formula", **row))
                        if form in ("G", "M"):
                            ks = kG if form == "G" else kM
                            if (kappa >= ks + 1e-12 and F < 1 - 1e-7) or (kappa < ks - 1e-9 and F > 1 - 1e-12):
                                fails.append(dict(check="cap threshold", kstar=ks, **row))
                        if form == "GF":
                            if not conv:
                                fails.append(dict(check="convexity (floored)", **row))
                            if abs(U - F) > 1e-7:
                                fails.append(dict(check="floored F = U", **row))
                            FG, _ = L.limit_budget_formula(n, w, tau, L.gamma_cost(n, "G", kappa))
                            row["F_unfloored"] = FG
                            if F > FG + 1e-9:
                                fails.append(dict(check="floored <= unfloored", **row))
                        partA.append(row)
    for n in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        for tau in TAUS:
            beta_t = (math.sqrt(1 + tau) - 1) / L.SQ2PI
            for profile in ("two-level", "random", "one-needy", "ladder"):
                w = weights(profile, n)
                hs, c0, xbar, pbar, d, Lbar, Pibar, kG, kM = quantities(n, w, tau)
                F0, _ = L.limit_budget_formula(n, w, tau, np.zeros(n + 1))
                nplus = int((d <= 0).sum())
                m_min = int((w == w.min()).sum())
                gap = float(-d.min())
                if not (Lbar / 2 - c0 - 1e-12 <= kG <= Lbar / 2 + 1e-12 and gap - c0 / m_min - 1e-12 <= kM <= gap + 1e-12):
                    fails.append(dict(check="Theorem 6(d) thresholds", n=n, tau=tau, profile=profile, kG=kG, kM=kM,
                                      Lbar=Lbar, c0=c0, gap=gap, m=m_min))
                for form in ("G", "M"):
                    for kappa in kappa_grid(form, n, c0, beta_t):
                        gam = L.gamma_cost(n, form, kappa)
                        F, targ = L.limit_budget_formula(n, w, tau, gam)
                        if form == "G":
                            lo = min(1.0, (F0 * (Lbar / 2 + c0) + 2 * kappa) / (Lbar / 2 + c0 + kappa))
                            hi = min(1.0, (c0 + 2 * kappa) / (Lbar / 2 + kappa))
                            X = (Pibar + 2 * kappa) / (Lbar / 2 + kappa)
                            planned = 2 * (Pibar + n * kappa) / (Lbar + 2 * kappa * nplus)
                            ks = kG
                        else:
                            S = float(np.maximum(d + kappa, 0).sum())
                            lo = min(1.0, F0 + kappa * n * (1 - F0) / (S + c0))
                            hi = min(1.0, (c0 + kappa * n) / S) if (d + kappa > 0).sum() < n else 1.0
                            X = (Pibar + n * kappa) / S
                            kN = kappa * (n - 1)
                            planned = 2 * (Pibar + n * kN) / (Lbar + 2 * kN * nplus)
                            ks = kM
                        row = dict(n=n, tau=tau, profile=profile, form=form, kappa=kappa, F=F, t_binding=targ, lower=lo,
                                   upper=hi, X=X, F_over_minX=F / min(1.0, X), planned=planned,
                                   F_over_planned=F / min(1.0, planned), F0=F0, kstar=ks, Lbar=Lbar, Pibar=Pibar, c0=c0)
                        if F < lo - 1e-12 or F > hi + 1e-12:
                            fails.append(dict(check="Theorem 6 bounds", **row))
                        if (kappa >= ks and F < 1 - 1e-12) or (kappa < ks * (1 - 1e-12) - 1e-15 and F >= 1.0):
                            fails.append(dict(check="cap threshold (formula)", **row))
                        partB.append(row)
    out = dict(master_seed=MASTER, runtime_s=round(time.time() - t0, 1), failures=fails)
    with open(OUT / "limit_game.json", "w", newline="\n") as f:
        f.write(json.dumps(L.compact(dict(master_seed=MASTER, failures=fails, counts=dict(part_A=len(partA), part_B=len(partB))))) + "\n")
    for name, part in (("limit_game_partA.jsonl", partA), ("limit_game_partB.jsonl", partB)):
        with open(OUT / name, "w", newline="\n") as f:
            for r in part:
                f.write(json.dumps(L.compact(r)) + "\n")
    lines = ["# Limit game with exit costs: summary of exitcost_limit.py", ""]
    a = [r for r in partA if r["form"] in ("G", "M", "S")]
    lines.append(f"Part A. {len(a)} cost games of forms G and M and of the concave schedule kappa sqrt(s), with n = 3 to 12: largest |F_lp - F_formula| = "
                 f"{max(abs(r['F_lp'] - r['F_formula']) for r in a):.2e}; h - gamma convex in all: {all(r['convex'] for r in a)}.")
    for form in ("P", "GF"):
        b = [r for r in partA if r["form"] == form]
        lines.append(f"Form {form}: {len(b)} games, convex in {sum(r['convex'] for r in b)}, F = U in "
                     f"{sum(abs(r['F_lp'] - r['U']) <= 1e-7 for r in b)}, largest U - F = {max(r['U'] - r['F_lp'] for r in b):.3e}.")
    bP = [r for r in partA if r["form"] == "P" and r["n"] >= 8 and r["profile"] != "one-needy"]
    base = {(r["n"], r["tau"], r["profile"]): r["F_lp"] for r in partA if r["form"] == "P" and r["kappa"] == 0.0}
    gain = [r["F_lp"] / base[(r["n"], r["tau"], r["profile"])] for r in bP]
    lines.append(f"Form P, n = 8 to 12, profiles two-level, random and ladder: F_k / F_0 between {min(gain):.4f} and {max(gain):.4f} "
                 f"over all costs (the largest cost is 0.4 beta n per market, about 40 per cent of the surplus).")
    lines += ["", f"Part B. {len(partB)} cells with n = 10 to 5000; the two-sided bounds of Theorem 6 are violated in "
              f"{sum(1 for f in fails if f['check'] == 'Theorem 6 bounds')} cells, and the threshold bounds of Theorem 6(d) in "
              f"{sum(1 for f in fails if f['check'] == 'Theorem 6(d) thresholds')} of {9 * len(TAUS) * 4} games.", "",
              "| profile | form | n | cells below the cap | largest abs(F/min(1,X) - 1) | times n | smallest F/planned, kappa > 0 |",
              "|---|---|---|---|---|---|---|"]
    for profile in ("two-level", "random", "ladder", "one-needy"):
        for form in ("G", "M"):
            for n in (10, 100, 1000, 5000):
                sel = [r for r in partB if r["n"] == n and r["form"] == form and r["profile"] == profile and r["F"] < 1 - 1e-9]
                dev = max(abs(r["F_over_minX"] - 1) for r in sel)
                sel2 = [r for r in sel if r["kappa"] > 0]
                lines.append(f"| {profile} | {form} | {n} | {len(sel)} | {dev:.4f} | {dev * n:.2f} | {min(r['F_over_planned'] for r in sel2):.4f} |")
    lines += ["", "The profile one-needy (one member of weight five, the others of weight one) has MAD_n of order 1/n. It is",
              "outside the assumption MAD_n >= MAD_star of Theorem 6(c), and the closed form X fails for it, as the table shows.",
              "", f"{len(fails)} failed checks."]
    text = "\n".join(lines) + "\n"
    with open(OUT / "limit_game_summary.md", "w", newline="\n") as f:
        f.write(text)
    print(text)
    print(f"runtime {out['runtime_s']} s")
    for fl in fails[:10]:
        print("FAIL", fl)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
