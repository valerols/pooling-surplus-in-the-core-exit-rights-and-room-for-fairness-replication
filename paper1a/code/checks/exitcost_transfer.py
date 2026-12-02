"""exitcost_transfer.py: a falsification test of Theorem 7 of the note (comparison with the limit game, with costs).

  python checks/exitcost_transfer.py            # about 3 minutes on one core, seeds [20261116, 5, n, T, replication]

Theorem 7 is stated on the event of Proposition 43 (prop:tight), whose constants delta and eta are far from small at any size that can
be enumerated. Its proof, however, uses only three properties of the realised venture:
  (I)  |iota(S) - T phi(|S|)| <= delta T phi(|S|) for every proper group,
  (II) |sum_{i in S} e_i| <= eta T side(S) for every proper group, e_i = (x*_i - p_i) - T (xbar - pbar_i),
  (III) phi(s) >= c side(s)/n with c = c0 / sqrt(1 + tau).
So for each simulated venture the script computes the smallest delta and eta for which (I) and (II) hold, by
enumeration of all groups, and then tests the three conclusions with these realised constants:
  (a) if Fbar < 1 and delta + eps <= 1, eps = Fbar (delta + eta n / c_gamma) / (1 - Fbar):  F >= (1 - delta - eps) Fbar;
  (b) for every size t with a positive denominator:
      F <= ((1 + delta) Ebar(t) + gamma(t) + gamma(n - t)) / (Dbar(t) + gamma(t) - delta phi(t) - eta side(t));
  (c) gamma(s) >= h(s) - Pbot_s + delta phi(s) + eta side(s) for all s  implies F = 1, and
      gamma(s) <  h(s) - Pbot_s - delta phi(s) - eta side(s) for some s implies F < 1.
F is the exact budget of the realised cost game (linear program over all groups) and Fbar the exact limit budget
(the two-bloc formula of Theorem 5, cross-checked by a linear program on the limit cost game). Cost schedules: form G,
form M and a concave schedule gamma(s) = x c0 sqrt(s / n), which Theorem 5 covers by the remark on concave
nondecreasing schedules. A sign error or a wrong direction in Steps 1 to 4 of the proof would show as a violation.
The test of (a) is vacuous when delta + eps > 1; the counts of vacuous and of informative cases are reported.
Outputs: results/exit-costs/transfer_check.json. A violation exits with status 1.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import exitcost_lib as L

MASTER = 20261116
TAU = 1.0 / 16.0
OUT = Path(__file__).resolve().parents[2] / "results" / "exit-costs"
CELLS = [(6, 100_000), (6, 1_000_000), (8, 100_000), (8, 1_000_000), (8, 4_000_000), (10, 1_000_000)]
REPS = 3
XS = [0.0, 0.25, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
TOL = 1e-7


def weights(profile, n):
    return np.array(([2.0] * (n // 2) + [1.0] * (n - n // 2)) if profile == "half" else ([3.0] * (n // 4) + [1.0] * (n - n // 4)))


def schedule(form, n, x, c0):
    g = np.zeros(n + 1)
    s = np.arange(1, n)
    g[1:n] = x * c0 if form == "G" else (x * c0 / n * s if form == "M" else x * c0 * np.sqrt(s / n))
    return g


def main():
    t0 = time.time()
    c0 = TAU / (2 * L.SQ2PI)
    cc = c0 / math.sqrt(1 + TAU)
    rows, fails = [], []
    stats = dict(a_informative=0, a_vacuous=0, a_cap=0, b_tests=0, c_cap_implied=0, c_below_implied=0, c_undecided=0)
    for n, T in CELLS:
        full = (1 << n) - 1
        pc = L.popcounts(n)
        hs = L.h_limit(np.arange(n + 1), TAU)
        xbar = hs[n] / n
        sizes = np.arange(n + 1)
        phi = sizes * xbar - hs
        side = np.minimum(sizes, n - sizes)
        assert np.all(phi[1:n] >= cc * side[1:n] / n - 1e-15), "(III) fails"
        for rep in range(REPS):
            seed = [MASTER, 5, n, T, rep]
            rng = np.random.default_rng(seed)
            val = np.zeros(1 << n)
            xs = np.zeros(n)
            blk = 250_000
            for a in range(0, T, blk):
                Z = L.gaussian_positions(rng, n, min(blk, T - a), TAU)
                val += L.values_twosided(Z, chunk=max(16, (1 << 21) >> n))
                xs += L.market_split(Z)
            V = val[full]
            iota = L.subset_sums(xs) - val
            prop = np.arange(1, full)
            delta = float(np.max(np.abs(iota[prop] - T * phi[pc[prop]]) / (T * phi[pc[prop]])))
            for profile in ("half", "quarter"):
                w = weights(profile, n)
                p = V * w / w.sum()
                pbar = hs[n] * w / w.sum()
                e = (xs - p) - T * (xbar - pbar)
                eS = L.subset_sums(e)
                eta = float(np.max(np.abs(eS[prop]) / (T * side[pc[prop]])))
                wd = np.sort(w)[::-1]
                P = hs[n] * np.cumsum(wd) / wd.sum()
                Pbot = hs[n] * np.cumsum(wd[::-1]) / wd.sum()
                for form in ("G", "M", "S"):
                    for x in XS:
                        gam = schedule(form, n, x, c0)
                        assert L.is_convex_sizes(hs - gam), "h - gamma is not convex"
                        F = L.budget_full(n, val - T * gam[pc], p)["F"]
                        Fbar, _ = L.limit_budget_formula(n, w, TAU, gam)
                        Flp = L.budget_full(n, L.limit_values(n, TAU, gam), pbar)["F"]
                        row = dict(n=n, T=T, rep=rep, seed=seed, profile=profile, form=form, x=x, delta=delta, eta=eta,
                                   F=F, Fbar=Fbar)
                        if abs(Flp - Fbar) > TOL:
                            fails.append(dict(check="limit formula against LP", Flp=Flp, **row))
                        if Fbar >= 1 - 1e-12:
                            stats["a_cap"] += 1
                        else:
                            cg = cc + n * float(np.min(gam[1:n] / side[1:n]))
                            eps = Fbar * (delta + eta * n / cg) / (1 - Fbar)
                            row["eps"] = eps
                            if delta <= 1 and delta + eps <= 1:
                                stats["a_informative"] += 1
                                row["a_lower"] = (1 - delta - eps) * Fbar
                                if F < row["a_lower"] - TOL:
                                    fails.append(dict(check="(a)", **row))
                            else:
                                stats["a_vacuous"] += 1
                        best = np.inf
                        for t in range(1, n):
                            Eb = hs[n] - hs[t] - hs[n - t]
                            Db = P[t - 1] - hs[t]
                            den = Db + gam[t] - delta * phi[t] - eta * side[t]
                            if den > 1e-12:
                                stats["b_tests"] += 1
                                bound = ((1 + delta) * Eb + gam[t] + gam[n - t]) / den
                                best = min(best, bound)
                                if F > bound + TOL:
                                    fails.append(dict(check="(b)", t=t, bound=bound, **row))
                        row["b_upper"] = float(min(best, 1.0))
                        s = np.arange(1, n)
                        base = hs[1:n] - Pbot[:n - 1]
                        margin = delta * phi[1:n] + eta * side[1:n]
                        if np.all(gam[1:n] >= base + margin):
                            stats["c_cap_implied"] += 1
                            if F < 1 - TOL:
                                fails.append(dict(check="(c) cap", **row))
                        elif np.any(gam[1:n] < base - margin):
                            stats["c_below_implied"] += 1
                            if F >= 1 - 1e-12:
                                fails.append(dict(check="(c) below", **row))
                        else:
                            stats["c_undecided"] += 1
                        rows.append(row)
    inf = [r for r in rows if "a_lower" in r]
    out = dict(master_seed=MASTER, tau=TAU, cells=CELLS, reps=REPS, runtime_s=round(time.time() - t0, 1), counts=stats,
               budgets=len(rows), failures=fails,
               delta_range=[min(r["delta"] for r in rows), max(r["delta"] for r in rows)],
               eta_range=[min(r["eta"] for r in rows), max(r["eta"] for r in rows)],
               a_tightest=(max(r["a_lower"] / r["F"] for r in inf) if inf else None),
               b_tightest=min(r["b_upper"] / r["F"] for r in rows if r["F"] > 0),
               rows=rows)
    with open(OUT / "transfer_check.json", "w", newline="\n") as f:
        f.write(json.dumps(L.compact(out)) + "\n")
    print(f"{len(rows)} budgets; delta between {out['delta_range'][0]:.4f} and {out['delta_range'][1]:.4f}, "
          f"eta between {out['eta_range'][0]:.5f} and {out['eta_range'][1]:.5f}")
    print(f"counts: {stats}")
    print(f"tightest (a): lower bound / F = {out['a_tightest']}; tightest (b): upper bound / F = {out['b_tightest']:.4f}")
    print(f"{len(fails)} violations, {out['runtime_s']} s")
    for fl in fails[:10]:
        print("FAIL", fl)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
