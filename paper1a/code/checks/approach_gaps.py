r"""approach_gaps.py: exploratory. How many markets before the binding cut of the limit game stands clear of its competitors?

Not pre-registered and not a proof (note: a working note, Section 8.5).

Setting: the law of the stored simulations, tau = 1/16, weights two for k members and one for the others,
n = 10, 15, 20, 25 and every k with F_inf < 1. The binding cut is {H, N minus H} (Lemma B). For a competitor,
  gap   = its ratio E/D at the limit game, minus F_inf (closed form or linear program);
  sd    = the standard deviation, over one market, of the difference between the first-order form of its ratio and
          that of the binding cut (Monte Carlo, 10^5 markets);
  T_1   = (sd / gap)^2, the number of markets at which the gap equals one standard deviation of the noise in the
          difference of the two ratios.
Three kinds of competitor are examined:
  cuts      every two-group cut {A, B}, by type (j, l): A holds j heavy and l light members, and the bound F <= 1
            (approach_common.separation_profile, seed [20261116, 7, n, k]);
  patterns  two families of overlapping collections (approach_common.pattern_collection): A, the groups "H plus one light
            member" with the light members, and B, the groups "light members plus one heavy member" with H
            (seed [20261116, 7, n, k, 2 or 3]);
  program   for n <= 15, the minimal balanced collection with the smallest ratio after the binding cut, over all
            balanced collections (approach_common.second_best_collection, a linear program on 2^n - 2 groups;
            seed [20261116, 7, n, k, 1]). The script records whether it is pattern A or B.
For n = 20 and 25 the program is not run, so the largest T_1 reported there is a lower bound on the T_1 over all
collections. Per n the script prints the profile with k nearest n/2 and the average over k with the binomial
weights of the uniform law, next to the largest T of the stored cells of that n and the separation index
kappa = sqrt(T / T_1) there.

Output: paper1a/results/fixed-n-approach/gaps.json and gaps.txt.
Run from the repository root:  python paper1a/code/checks/approach_gaps.py      (about 3 minutes)
"""
from __future__ import annotations

import math
import sys

import approach_common as c
import numpy as np

TAU = 1.0 / 16
N_GRID = (10, 15, 20, 25)
PROGRAM_MAX_N = 15
MARKETS = 100000
STORED_T_MAX = {10: 50596, 15: 92952, 20: 71554, 25: 50000}


def one_profile(n, k):
    seed = [c.MASTER, 7, n, k]
    r = c.separation_profile(n, k, TAU, MARKETS, seed)
    if r["capped"]:
        return None
    cut = r["nearest"][0]
    out = dict(n=n, k=k, F_inf=r["F_inf"], seed=seed,
               cut=dict(kind="the bound F <= 1" if cut.get("cap") else f"cut of type ({cut['j']}, {cut['l']})",
                        gap=cut["gap"], sd=cut["sd"], T_1=cut["T_1"]))
    best = None
    for which, tag in (("A", 2), ("B", 3)):
        supp = c.pattern_collection(n, k, which)
        if supp is None:
            continue
        st = c.collection_stats(n, k, TAU, supp, MARKETS, seed + [tag])
        out["pattern_" + which] = dict(gap=st["gap"], sd=st["sd"], T_1=st["T_1"], groups=len(supp))
        if best is None or st["T_1"] > best[1]:
            best = (which, st["T_1"], st["gap"])
    if n <= PROGRAM_MAX_N:
        lp = c.collection_competitor(n, k, TAU, MARKETS, seed + [1])
        match = [w for w in "AB" if "pattern_" + w in out and abs(out["pattern_" + w]["gap"] - lp["gap"]) <= 1e-9]
        out["program"] = dict(gap=lp["gap"], sd=lp["sd"], T_1=lp["T_1"], groups=len(lp["support"]),
                              is_pattern=match[0] if match else None, support=lp["support"])
    cands = [out["cut"]["T_1"]] + [out[key]["T_1"] for key in ("pattern_A", "pattern_B", "program") if key in out]
    out["T_1"] = max(cands)
    return out


def main():
    sw = c.Stopwatch()
    rows, summary = [], []
    for n in N_GRID:
        per_n = [r for r in (one_profile(n, k) for k in range(1, n)) if r is not None]
        rows += per_n
        wts = np.array([math.comb(n, r["k"]) * 0.5 ** n for r in per_n])
        T1 = np.array([r["T_1"] for r in per_n])
        mid = min(per_n, key=lambda r: abs(r["k"] - n / 2))
        prog = [r for r in per_n if "program" in r]
        summary.append(dict(n=n, profiles_with_F_below_one=len(per_n), probability_of_these_profiles=float(wts.sum()),
                            k_half=mid["k"], T1_at_k_half=mid["T_1"], T1_cuts_at_k_half=mid["cut"]["T_1"],
                            smallest_T1=float(T1.min()), mean_log10_T1=float((wts * np.log10(T1)).sum() / wts.sum()),
                            stored_T_max=STORED_T_MAX[n],
                            kappa_at_stored_T_max_k_half=c.separation_index(STORED_T_MAX[n], mid["T_1"]),
                            kappa_cuts_only=c.separation_index(STORED_T_MAX[n], mid["cut"]["T_1"]),
                            largest_kappa_over_k=c.separation_index(STORED_T_MAX[n], float(T1.min())),
                            program_run=bool(prog),
                            program_is_a_pattern_in=sum(1 for r in prog if r["program"]["is_pattern"]),
                            program_profiles=len(prog)))
    out = dict(script="approach_gaps.py", status="exploratory, not pre-registered", master_seed=c.MASTER, tau=TAU,
               markets=MARKETS, summary=summary, profiles=rows, timing=sw.done(), versions=c.versions(),
               git_commit=c.git_commit())
    c.write_json(c.RECORD / "gaps.json", out)
    L = ["approach_gaps.py. Exploratory. Not pre-registered, not a proof.", "",
         "  n | profiles with F_inf < 1 | k nearest n/2 | T_1 there, all competitors examined | T_1 there, two-group cuts only | "
         "largest stored T | kappa at that T | kappa with two-group cuts only | largest kappa over k | "
         "mean of log10 T_1 over k | program run | program's collection is pattern A or B"]
    for s in summary:
        L.append(f"  {s['n']} | {s['profiles_with_F_below_one']} | {s['k_half']} | {s['T1_at_k_half']:.3e} | "
                 f"{s['T1_cuts_at_k_half']:.3e} | {s['stored_T_max']} | {s['kappa_at_stored_T_max_k_half']:.3f} | "
                 f"{s['kappa_cuts_only']:.2f} | {s['largest_kappa_over_k']:.3f} | {s['mean_log10_T1']:.2f} | "
                 f"{s['program_run']} | {s['program_is_a_pattern_in']} of {s['program_profiles']}")
    L += ["", "Per profile: gap and T_1 of the nearest two-group cut, of patterns A and B, and of the program's collection.",
          "  n | k | F_inf | cut: kind, gap, T_1 | pattern A: gap, T_1 | pattern B: gap, T_1 | program: gap, T_1, pattern"]
    f = lambda d: "none" if d is None else f"{d['gap']:.3e}, {d['T_1']:.3e}"
    for r in rows:
        pg = r.get("program")
        L.append(f"  {r['n']} | {r['k']} | {r['F_inf']:.4f} | {r['cut']['kind']}, {r['cut']['gap']:.3e}, {r['cut']['T_1']:.3e} | "
                 f"{f(r.get('pattern_A'))} | {f(r.get('pattern_B'))} | "
                 + ("not run" if pg is None else f"{pg['gap']:.3e}, {pg['T_1']:.3e}, {pg['is_pattern']}"))
    L += ["", f"Runtime {out['timing']['seconds']} s."]
    (c.RECORD / "gaps.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
