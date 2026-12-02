"""costfloor_limit.py: the limit game of the one-type Gaussian model, floored against unfloored (exploration and tests).

, Sections 4 and 7.2. Record: paper1a/results/floored-exit-costs/.
Run from paper1a/code:  python checks/costfloor_limit.py
Writes limit_partA.jsonl, limit_partB.jsonl, limit_summary.json. Runtime: about three minutes.

Part A (linear programs, n = 3 to 10; at n = 2 every target is stable). tau in {1/16, 1, 4}; needs profiles half2, half4, q4, q10, one8, low8, unif3,
unif10 (the two random ones seeded with default_rng([MASTER_SEED, 2, n, index of the profile])); forms G and M;
cost levels kappa = x * cap, x in {0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1, 1.2}, with cap the threshold
of Theorem 5(c) of the earlier note. For every cell the unfloored and the floored budget are solved by the linear
program over all groups (two certificates each) and compared with
  (T1) Theorem 3 of the note: F_floored = min{F_unfloored, Z}, Z = min_t (h(n) - (h(n-t) - gamma(n-t))^+)/P_t,
       and with the cut formula of Theorem 5(a) for the schedule min(gamma, h), computed by a second routine;
  (T2) Theorem 4: F/(2 - F) <= F_floored <= F, and F - F_floored <= 3 - 2 sqrt 2;
  (T3) Theorem 5(a): form G, kappa <= kappa_fl = (Lbar/2 - omega' c0)/(omega' - 1) implies no gap;
  (T4) Theorem 5(b): form M, n >= n_M = (c0/pbar_min)(1 + 2 omega'/MAD) implies no gap;
  (T5) Theorem 3: when the floor binds, the binding cut has a needy bloc worth less than the cost and another bloc
       worth at least the cost;
  (T6) the cap: F_floored = 1 exactly when F_unfloored = 1.
Part B (formulas only, n in {20, 50, 200, 1000, 4000}), 61 levels x = 0, 0.025, ..., 1.5: T2 to T6, the region where
the floor binds, and the closed form min{1, Xbar, Z} of Theorem 6 with its constant.
Part C. The family of Theorem 4(c): one member of weight one, the others of weight 1/n^2, form G,
kappa = (sqrt 2 - 1) h(n): the gap tends to 3 - 2 sqrt 2.
Part D. The example of Proposition 7: a venture with one seller, one buyer and m idle members with large needs, a fee
per member. The floored budget is far below F/(2 - F).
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
PROFILES = ["half2", "half4", "q4", "q10", "one8", "low8", "unif3", "unif10"]
TAUS = [1.0 / 16.0, 1.0, 4.0]
XA = [0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1, 1.2]
XB = [0.025 * j for j in range(61)]
GAPMAX = 3.0 - 2.0 * math.sqrt(2.0)
TOL = 1e-7


def vec_formulas(n, w, tau, form, kappa):
    """Second implementation (vectorised, written apart from costfloor_lib.limit_formula)."""
    ws = np.sort(np.asarray(w, dtype=float))[::-1]
    s = np.arange(n + 1)
    hs = L.h(s, tau)
    g = L.gamma_schedule(n, form, kappa)
    gf = np.minimum(g, hs)
    P = np.concatenate([[0.0], np.cumsum(hs[n] * ws / ws.sum())])
    t = np.arange(1, n)
    E = hs[n] - hs[t] - hs[n - t]
    D = P[t] - hs[t]

    def cutmin(gg):
        num, den = E + gg[t] + gg[n - t], D + gg[t]
        r = np.where(den > num, num / np.where(den > 0, den, 1.0), np.inf)
        j = int(np.argmin(r))
        return (float(r[j]), int(t[j])) if np.isfinite(r[j]) and r[j] < 1 else (1.0, None)

    Fu, tu = cutmin(g)
    Ff, tf = cutmin(gf)
    zr = (hs[n] - np.maximum(hs[n - t] - g[n - t], 0.0)) / P[t]
    jz = int(np.argmin(zr))
    out = {"F_unfl": Fu, "t_unfl": tu, "F_fl": Ff, "t_fl": tf, "Z": float(zr[jz]), "t_Z": int(t[jz])}
    if tf is not None:
        out["top_floored"] = bool(hs[tf] < g[tf])
        out["bottom_floored"] = bool(hs[n - tf] < g[n - tf])
    return out


def cell(n, tau, prof, w, form, x, q, with_lp):
    cap = q["capG"] if form == "G" else q["capM"]
    kappa = x * cap
    v = vec_formulas(n, w, tau, form, kappa)
    rec = {"n": n, "tau": tau, "profile": prof, "form": form, "x": x, "kappa": kappa, "cap": cap}
    rec.update(v)
    rec["gap"] = v["F_unfl"] - v["F_fl"]
    ck = {}
    ck["T1_minform"] = abs(v["F_fl"] - min(v["F_unfl"], v["Z"])) <= 1e-12
    ck["T2_order"] = v["F_fl"] <= v["F_unfl"] + 1e-12
    ck["T2_half"] = v["F_fl"] >= v["F_unfl"] / (2.0 - v["F_unfl"]) - 1e-12
    ck["T2_gap"] = rec["gap"] <= GAPMAX + 1e-12
    if form == "G" and q["omega_prime"] > 1 + 1e-12:
        kfl = (q["Lbar"] / 2.0 - q["omega_prime"] * q["c0"]) / (q["omega_prime"] - 1.0)
        rec["kappa_fl"] = kfl
        ck["T3_kappa_fl"] = (kappa > kfl) or (rec["gap"] <= 1e-12)
    if form == "M" and q["MAD"] > 1e-12:
        nM = (q["c0"] / q["pmin"]) * (1.0 + 2.0 * q["omega_prime"] / q["MAD"])
        rec["n_M"] = nM
        ck["T4_n_M"] = (n < nM) or (rec["gap"] <= 1e-12)
    if rec["gap"] > 1e-12:
        ck["T5_blocs"] = bool(v.get("top_floored", False)) and not bool(v.get("bottom_floored", True))
    one = 1.0 - 1e-9
    ck["T6_cap"] = (v["F_fl"] >= one) == (v["F_unfl"] >= one) and (x == 1.0 or (x > 1.0) == (v["F_unfl"] >= one))
    if with_lp:
        g = L.gamma_schedule(n, form, kappa)
        p = L.h(n, tau) * w / w.sum()
        bu = L.budget_lp(n, L.limit_game(n, tau, g, False), p)
        bf = L.budget_lp(n, L.limit_game(n, tau, g, True), p)
        f1 = L.limit_formula(n, w, tau, g, True)
        f0 = L.limit_formula(n, w, tau, g, False)
        rec.update({"lp_unfl": bu["F"], "lp_fl": bf["F"], "class_fl": L.classify_support(n, bf["support"]),
                    "lp_err_unfl": abs(bu["F"] - v["F_unfl"]), "lp_err_fl": abs(bf["F"] - v["F_fl"]),
                    "two_routines_err": max(abs(f1["F"] - v["F_fl"]), abs(f0["F"] - v["F_unfl"])),
                    "cert_violation": max(bu["viol_anchor_scaled"], bu["viol_mix"], bf["viol_anchor_scaled"],
                                          bf["viol_mix"]),
                    "cert_dual_err": max(abs(b["dual_ratio"] - b["F"]) if b["F"] < 1 - 1e-9 else 0.0
                                         for b in (bu, bf))})
        ck["lp_unfl"] = rec["lp_err_unfl"] <= TOL
        ck["lp_fl"] = rec["lp_err_fl"] <= TOL
        ck["two_routines"] = rec["two_routines_err"] <= 1e-12
        ck["cert"] = rec["cert_violation"] <= 1e-7 and rec["cert_dual_err"] <= TOL
    rec["checks"] = ck
    return rec


def run_part(ns, xs, with_lp, tag):
    rows = []
    for tau in TAUS:
        for n in ns:
            for ip, prof in enumerate(PROFILES):
                rng = np.random.default_rng([L.MASTER_SEED, 2, n, ip])
                w = L.weights(prof, n, rng)
                if np.ptp(w) == 0:
                    continue
                q = L.limit_quantities(n, w, tau)
                if min(q["capG"], q["capM"]) <= 0:
                    continue
                for form in ("G", "M"):
                    for x in xs:
                        rows.append(cell(n, tau, prof, w, form, float(x), q, with_lp))
    with open(os.path.join(OUT, f"limit_part{tag}.jsonl"), "w", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(L.jsonable(r)) + "\n")
    return rows


def summarise(rows):
    fails = {}
    for r in rows:
        for k, ok in r["checks"].items():
            fails.setdefault(k, [0, 0])
            fails[k][1] += 1
            fails[k][0] += 0 if ok else 1
    out = {"cells": len(rows), "checks_failed_of_run": {k: f"{a} of {b}" for k, (a, b) in sorted(fails.items())}}
    for form in ("G", "M"):
        rr = [r for r in rows if r["form"] == form]
        g = [r for r in rr if r["gap"] > 1e-9]
        out[f"form_{form}"] = {
            "cells": len(rr), "floor_binds": len(g), "max_gap": max(r["gap"] for r in rr),
            "max_gap_at": next(({k: r[k] for k in ("n", "tau", "profile", "x", "F_unfl", "F_fl", "t_fl")}
                                for r in rr if r["gap"] == max(q["gap"] for q in rr)), None),
            "binding_floored_cut_sizes_when_floor_binds": {str(k): v for k, v in sorted(
                __import__("collections").Counter(r["t_fl"] for r in g).items())},
            "largest_n_with_a_gap": max([r["n"] for r in g], default=None),
            "floor_binds_by_profile": {p: sum(1 for r in g if r["profile"] == p) for p in PROFILES},
        }
    return out


def part_c():
    rows = []
    tau = 1.0 / 16.0
    for n in (10, 100, 1000, 10000, 100000):
        w = np.full(n, 1.0 / n ** 2)
        w[0] = 1.0
        kappa = (math.sqrt(2.0) - 1.0) * float(L.h(n, tau))
        v = vec_formulas(n, w, tau, "G", kappa)
        rows.append({"n": n, "tau": tau, "kappa_over_hn": math.sqrt(2.0) - 1.0, "F_unfl": v["F_unfl"],
                     "F_fl": v["F_fl"], "gap": v["F_unfl"] - v["F_fl"], "t_fl": v["t_fl"], "limit": GAPMAX})
    return rows


def part_d():
    rows = []
    for m in (2, 4, 6, 8, 10):
        n = m + 2
        Z = np.zeros((n, 1))
        Z[0, 0], Z[1, 0] = 10.0, -10.0
        val = L.venture_values(Z)
        V = float(val[-1])
        p = np.array([0.5, 0.5] + [9.0 / m] * m)
        for k in (0.5, 1.0, 2.5):
            c = L.cost_array(n, "M", k)
            bu = L.budget_lp(n, L.cost_game(val, c, False), p)
            bf = L.budget_lp(n, L.cost_game(val, c, True), p)
            rows.append({"m_idle": m, "n": n, "V": V, "k": k, "F_unfl": bu["F"], "F_fl": bf["F"],
                         "half_bound": bu["F"] / (2.0 - bu["F"]), "half_holds": bool(bf["F"] >= bu["F"] / (2 - bu["F"]) - TOL),
                         "predicted_unfl_cut": min(1.0, (2 * k + k * m) / (9.0 + k * m)), "predicted_fl": min(1.0, 2 * k / 9.0),
                         "cert_dual_err": max(abs(b["dual_ratio"] - b["F"]) if b["F"] < 1 - 1e-9 else 0.0 for b in (bu, bf))})
    return rows


def closed_form_constant(rows):
    """Smallest C with min{1, X(1 - C/n), Z} <= F_floored <= min{1, X(1 + C/n), Z}, per n, form G and M."""
    out = {}
    for r in rows:
        if r["n"] < 20 or r["profile"] in ("one8", "low8"):
            continue
        key = f'{r["form"]},n={r["n"]}'
        out.setdefault(key, 0.0)
        X = r["Xbar"]
        F, Zv = r["F_fl"], r["Z"]
        if F < min(1.0, Zv) - 1e-13:
            out[key] = max(out[key], abs(F / X - 1.0) * r["n"])
        elif F >= 1.0 and X < 1.0:
            out[key] = max(out[key], (1.0 / X - 1.0) * r["n"])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    A = run_part(range(3, 11), XA, True, "A")
    tA = time.time() - t0
    B = run_part([20, 50, 200, 1000, 4000], XB, False, "B")
    for r in B:
        rng = np.random.default_rng([L.MASTER_SEED, 2, r["n"], PROFILES.index(r["profile"])])
        w = L.weights(r["profile"], r["n"], rng)
        q = L.limit_quantities(r["n"], w, r["tau"])
        hs_n = float(L.h(r["n"], r["tau"]))
        d = hs_n * w / w.sum() - hs_n / r["n"]
        if r["form"] == "G":
            r["Xbar"] = (q["Pibar"] + 2 * r["kappa"]) / (q["Lbar"] / 2 + r["kappa"])
        else:
            r["Xbar"] = (q["Pibar"] + r["n"] * r["kappa"]) / float(np.maximum(d + r["kappa"], 0.0).sum())
    summary = {"master_seed": L.MASTER_SEED, "partA": summarise(A), "partB": summarise(B),
               "partA_max_lp_error": max(max(r["lp_err_unfl"], r["lp_err_fl"]) for r in A),
               "partA_max_two_routines_error": max(r["two_routines_err"] for r in A),
               "partA_max_cert_violation": max(r["cert_violation"] for r in A),
               "partA_max_cert_dual_error": max(r["cert_dual_err"] for r in A),
               "partA_class_of_lp_collection_floored": {k: v for k, v in __import__("collections").Counter(
                   r["class_fl"] for r in A).items()},
               "partB_closed_form_constant": closed_form_constant(B),
               "partC": part_c(), "partD": part_d(),
               "runtime_s": round(time.time() - t0, 1), "runtime_partA_s": round(tA, 1)}
    with open(os.path.join(OUT, "limit_summary.json"), "w", newline="\n") as f:
        json.dump(L.jsonable(summary), f, indent=1)
        f.write("\n")
    print(json.dumps(L.jsonable(summary), indent=1))


if __name__ == "__main__":
    main()
