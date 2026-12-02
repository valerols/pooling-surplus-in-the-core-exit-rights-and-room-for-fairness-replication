"""costfloor_small.py: exact budgets of small ventures in the floored and the unfloored cost game (exploration).

, Section 7.1. Record: paper1a/results/floored-exit-costs/.
Run from paper1a/code:  python checks/costfloor_small.py
Writes small_exact.jsonl (one line per budget pair) and small_exact_summary.json. Runtime: about two minutes.

Ventures, n = 3 to 8.
  family 'gauss':  the one-type Gaussian model, tau in {1/16, 1}, theta in {5, 50}, T = ceil(theta n^1.5),
                   needs profiles half2, q4, one8, unif3, 5 replications each.
  family 'random': two-sided ventures with integer positions uniform on {-3, ..., 3}, T uniform on {3, ..., 8},
                   a target proportional to independent uniform weights on [0.2, 3], 40 replications per n.
Seeds: default_rng([MASTER_SEED, 1, family index, n, cell, replication]), MASTER_SEED = 20261117, written in each line.

Costs. Form G: k on every proper group. Form M: k |S|. Levels k = x * cap with
x in {0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1, 1.25}, where cap = max_S (v(S) - p(S)) for G and
max_S (v(S) - p(S)) / |S| for M (Lemma 1(b) of the earlier note). Ventures with cap <= 1e-9 V are skipped (the target
is already stable) and counted.

For every (venture, form, x) three budgets are solved by a linear program over all groups, each with a primal and a
dual certificate: the unfloored game v - c, the floored game (v - c)^+, and the game v - c' with c' = c except
c' = 0 on single members. Checks (tolerance 1e-7 unless said):
  cert      both certificates of all three budgets: violations <= 1e-7 of V, the feasibility tolerance of HiGHS (the anchor's in the scale of the program,
            see costfloor_lib.py), |dual ratio - F| <= 1e-7
  order     F_floored <= F_unfloored                                  (Proposition 1 of the note)
  identity  F_floored = F(v - c')                                     (Proposition 1: same core)
  anchor    the anchor of the floored program is nonnegative (>= -1e-8 V)
  zbound    F_floored <= Z = min_Q (V - (v(N-Q) - c_{N-Q})^+)/p(Q)    (Proposition 2 of the note)
  cap       F_floored = 1 exactly when F_unfloored = 1
Two further comparisons are recorded but are NOT results of the note for general ventures (they are proved there for
the limit game only): 'half' is F_floored >= F_unfloored/(2 - F_unfloored), and 'minform' is
F_floored = min{F_unfloored, Z}.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costfloor_lib as L  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "floored-exit-costs")
XS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.25]
TOL = 1e-7


def ventures():
    for n in range(3, 9):
        cell = 0
        for tau in (1.0 / 16.0, 1.0):
            for theta in (5, 50):
                for prof in ("half2", "q4", "one8", "unif3"):
                    for rep in range(5):
                        seed = [L.MASTER_SEED, 1, 0, n, cell, rep]
                        rng = np.random.default_rng(seed)
                        T = math.ceil(theta * n ** 1.5)
                        Z = L.gaussian_positions(rng, n, T, tau)
                        w = L.weights(prof, n, rng)
                        yield {"family": "gauss", "n": n, "tau": tau, "theta": theta, "profile": prof, "rep": rep,
                               "seed": seed, "T": T}, Z, w
                    cell += 1
        for rep in range(40):
            seed = [L.MASTER_SEED, 1, 1, n, 0, rep]
            rng = np.random.default_rng(seed)
            T = int(rng.integers(3, 9))
            Z = rng.integers(-3, 4, size=(n, T)).astype(float)
            w = rng.uniform(0.2, 3.0, size=n)
            yield {"family": "random", "n": n, "rep": rep, "seed": seed, "T": T}, Z, w


def zbound(n, val, c, p):
    full = (1 << n) - 1
    pS = L.subset_sums(p)
    masks = np.arange(1, full)
    rest = np.maximum(val[full ^ masks] - c[full ^ masks], 0.0)
    ok = pS[masks] > 1e-14 * max(val[full], 1.0)
    r = np.where(ok, (val[full] - rest) / np.where(ok, pS[masks], 1.0), np.inf)
    j = int(np.argmin(r))
    return float(r[j]), int(masks[j])


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    lines, skipped, nvent = [], 0, 0
    fails = {k: 0 for k in ("cert", "order", "identity", "anchor", "zbound", "cap")}
    for meta, Z, w in ventures():
        n = meta["n"]
        full = (1 << n) - 1
        val = L.venture_values(Z)
        V = float(val[full])
        if V <= 0:
            skipped += 1
            continue
        p = V * w / w.sum()
        pS = L.subset_sums(p)
        sz = L.sizes(n)
        exc = val[1:full] - pS[1:full]
        caps = {"G": float(exc.max()), "M": float((exc / sz[1:full]).max())}
        nvent += 1
        for form in ("G", "M"):
            if caps[form] <= 1e-9 * V:
                skipped += 1
                continue
            for x in XS:
                k = x * caps[form]
                c = L.cost_array(n, form, k)
                c1 = c.copy()
                c1[[1 << i for i in range(n)]] = 0.0
                bu = L.budget_lp(n, L.cost_game(val, c, False), p)
                bf = L.budget_lp(n, L.cost_game(val, c, True), p)
                b1 = L.budget_lp(n, L.cost_game(val, c1, False), p)
                zb, zmask = zbound(n, val, c, p)
                below = (val[1:full] < c[1:full])
                supp = bf.get("support", [])
                rec = dict(meta)
                rec.update({
                    "form": form, "x": x, "k_over_V": k / V, "F_unfl": bu["F"], "F_fl": bf["F"], "F_single": b1["F"],
                    "Z": zb, "Z_size": int(sz[zmask]), "gap": bu["F"] - bf["F"],
                    "class_fl": L.classify_support(n, supp), "class_unfl": L.classify_support(n, bu.get("support", [])),
                    "support_sizes_fl": sorted(int(sz[m]) for m, _ in supp),
                    "support_below_cost_fl": int(sum(1 for m, _ in supp if val[m] < c[m])),
                    "n_groups_below_cost": int(below.sum()),
                    "largest_group_below_cost": int(sz[1:full][below].max()) if below.any() else 0,
                    "min_anchor_unfl_over_V": float(np.min(bu["anchor"])) / V,
                    "min_anchor_fl_over_V": float(np.min(bf["anchor"])) / V,
                })
                ck = {}
                ck["cert"] = all(b["viol_anchor_scaled"] <= 1e-7 and b["viol_mix"] <= 1e-7 and b["eff"] <= 1e-7
                                 and (b["F"] >= 1 - 1e-9 or abs(b["dual_ratio"] - b["F"]) <= TOL)
                                 and b["balance_defect"] <= 1e-7 for b in (bu, bf, b1))
                ck["order"] = bf["F"] <= bu["F"] + TOL
                ck["identity"] = abs(bf["F"] - b1["F"]) <= TOL
                ck["anchor"] = rec["min_anchor_fl_over_V"] >= -1e-8
                ck["zbound"] = bf["F"] <= zb + TOL
                ck["cap"] = (bf["F"] >= 1 - TOL) == (bu["F"] >= 1 - TOL)
                for key, ok in ck.items():
                    if not ok:
                        fails[key] += 1
                rec["checks"] = ck
                rec["cert_max_violation"] = max(max(b["viol_anchor_scaled"], b["viol_mix"], b["eff"]) for b in (bu, bf, b1))
                rec["cert_max_dual_error"] = max((abs(b["dual_ratio"] - b["F"]) if b["F"] < 1 - 1e-9 else 0.0)
                                                 for b in (bu, bf, b1))
                rec["half_ratio"] = (bu["F"] / (2.0 - bu["F"])) / bf["F"]
                rec["half_holds"] = bool(bf["F"] >= bu["F"] / (2.0 - bu["F"]) - TOL)
                rec["minform_holds"] = bool(abs(bf["F"] - min(bu["F"], zb, 1.0)) <= 1e-6)
                lines.append(rec)
    with open(os.path.join(OUT, "small_exact.jsonl"), "w", newline="\n") as f:
        for rec in lines:
            f.write(json.dumps(L.jsonable(rec)) + "\n")

    def agg(rows):
        g = [r for r in rows if r["gap"] > 1e-6]
        cls = {}
        for r in g:
            cls[r["class_fl"]] = cls.get(r["class_fl"], 0) + 1
        return {"budgets": len(rows), "floor_binds": len(g), "max_gap": max([r["gap"] for r in rows], default=0.0),
                "mean_gap_when_binding": float(np.mean([r["gap"] for r in g])) if g else 0.0,
                "class_of_binding_floored_collection_when_floor_binds": cls,
                "floor_binds_with_a_below_cost_group_in_support": sum(1 for r in g if r["support_below_cost_fl"] > 0),
                "unfloored_anchor_negative_somewhere": sum(1 for r in rows if r["min_anchor_unfl_over_V"] < -1e-8),
                "half_fails": sum(1 for r in rows if not r["half_holds"]),
                "minform_fails": sum(1 for r in rows if not r["minform_holds"]),
                "max_minform_error": max([abs(r["F_fl"] - min(r["F_unfl"], r["Z"], 1.0)) for r in rows], default=0.0)}
    summary = {"master_seed": L.MASTER_SEED, "ventures": nvent, "skipped": skipped, "budget_pairs": len(lines),
               "failed_checks": fails,
               "cert_max_violation": max(r["cert_max_violation"] for r in lines),
               "cert_max_dual_error": max(r["cert_max_dual_error"] for r in lines),
               "half_bound_attained_within_1e-6": sum(1 for r in lines if r["gap"] > 1e-6 and r["half_ratio"] > 1 - 1e-6),
               "runtime_s": round(time.time() - t0, 1), "by_family_form": {}, "by_x": {}}
    for fam in ("gauss", "random"):
        for form in ("G", "M"):
            summary["by_family_form"][f"{fam},{form}"] = agg([r for r in lines if r["family"] == fam and r["form"] == form])
    for form in ("G", "M"):
        for x in XS:
            summary["by_x"][f"{form},{x}"] = agg([r for r in lines if r["form"] == form and r["x"] == x])
    with open(os.path.join(OUT, "small_exact_summary.json"), "w", newline="\n") as f:
        json.dump(L.jsonable(summary), f, indent=1)
        f.write("\n")
    print(json.dumps(L.jsonable({k: summary[k] for k in ("ventures", "skipped", "budget_pairs", "failed_checks",
                                                          "runtime_s", "by_family_form")}), indent=1))


if __name__ == "__main__":
    main()
