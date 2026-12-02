"""costfloor_model.py: the pre-registered comparison of the study of realised ventures of the one-type Gaussian model.

, Section 7.3.
Record and pre-registration: paper1a/results/floored-exit-costs/ (PREREGISTRATION.md).
Run from paper1a/code:
    python checks/costfloor_model.py --mode table     the limit values and the class of every cell (no simulation)
    python checks/costfloor_model.py --mode run       the simulation, 4 processes, about five minutes
    python checks/costfloor_model.py --mode analyze   the statistics and the decision rules
Files written: prereg_cells.json (table), model_prereg.jsonl (run), prereg_summary.json and prereg_table.md (analyze).

Model. z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau), tau = 1/16, price gap one, no storage,
T = ceil(theta n^1.5). Needs profiles one8 (one member of weight eight), q8 (n // 4 members of weight eight) and
half2 (n // 2 members of weight two), the others weight one, all three on the same positions. Target: the needs-based
split. Costs: form G is k on every proper group, form M is k |S|, with k = x * cap * T, where cap is the cap of the
limit game for that form (Theorem 5(c) of the earlier note) and x in {0.1, 0.25, 0.4, 0.55, 0.7, 0.85}.
Seeds: default_rng([MASTER_SEED, 4, n, theta, replication]), MASTER_SEED = 20261117, written in every line.

For every (replication, profile, form, x): the unfloored and the floored budget, each by the linear program over all
groups with both certificates (costfloor_lib.budget_lp), and the bound Z_k of Proposition 2 of the note.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import costfloor_lib as L  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "floored-exit-costs")
TAU = 1.0 / 16.0
PROFILES = ["one8", "q8", "half2"]
FORMS = ["G", "M"]
XS = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
NS = [8, 11, 14]
THETAS = [25, 100, 400]
REPS = {8: 24, 11: 24, 14: 16}


def limit_cell(n, prof, form, x):
    w = L.weights(prof, n)
    q = L.limit_quantities(n, w, TAU)
    cap = q["capG"] if form == "G" else q["capM"]
    g = L.gamma_schedule(n, form, x * cap)
    fu = L.limit_formula(n, w, TAU, g, False)
    ff = L.limit_formula(n, w, TAU, g, True)
    gap = fu["F"] - ff["F"]
    cls = "discriminating" if gap >= 0.02 else ("null" if gap <= 1e-9 else "weak")
    return {"n": n, "profile": prof, "form": form, "x": x, "kappa": x * cap, "cap": cap, "F_lim_unfl": fu["F"],
            "F_lim_fl": ff["F"], "gap_lim": gap, "t_lim_fl": ff["t"], "class": cls,
            "omega_prime": q["omega_prime"]}


def all_limit_cells():
    return [limit_cell(n, prof, form, x) for n in NS for prof in PROFILES for form in FORMS for x in XS]


def zbound(n, val, c, p):
    full = (1 << n) - 1
    pS = L.subset_sums(p)
    masks = np.arange(1, full)
    rest = np.maximum(val[full ^ masks] - c[full ^ masks], 0.0)
    return float(np.min((val[full] - rest) / pS[masks]))


def one(args):
    n, theta, rep = args
    seed = [L.MASTER_SEED, 4, n, theta, rep]
    rng = np.random.default_rng(seed)
    T = math.ceil(theta * n ** 1.5)
    t0 = time.time()
    Z = L.gaussian_positions(rng, n, T, TAU)
    val = L.venture_values(Z)
    V = float(val[-1])
    sz = L.sizes(n)
    out = []
    for prof in PROFILES:
        w = L.weights(prof, n)
        p = V * w / w.sum()
        for form in FORMS:
            for x in XS:
                lc = limit_cell(n, prof, form, x)
                k = lc["kappa"] * T
                c = L.cost_array(n, form, k)
                bu = L.budget_lp(n, L.cost_game(val, c, False), p)
                bf = L.budget_lp(n, L.cost_game(val, c, True), p)
                supp = bf.get("support", [])
                rec = {"n": n, "theta": theta, "rep": rep, "seed": seed, "T": T, "profile": prof, "form": form, "x": x,
                       "k_over_T": lc["kappa"], "F_unfl": bu["F"], "F_fl": bf["F"], "Z": zbound(n, val, c, p),
                       "class_fl": L.classify_support(n, supp),
                       "support_sizes_fl": sorted(int(sz[m]) for m, _ in supp),
                       "cert_violation": max(bu["viol_anchor_scaled"], bu["viol_mix"], bu["eff"],
                                             bf["viol_anchor_scaled"], bf["viol_mix"], bf["eff"]),
                       "cert_dual_err": max(abs(b["dual_ratio"] - b["F"]) if b["F"] < 1 - 1e-9 else 0.0
                                            for b in (bu, bf)),
                       "status": [bu["status"], bf["status"]]}
                out.append(rec)
    return out, time.time() - t0


def run():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, th, rep) for n in NS for th in THETAS for rep in range(REPS[n])]
    jobs.sort(key=lambda j: -j[0] ** 1.5 * j[1] * (2 ** j[0]))
    t0 = time.time()
    path = os.path.join(OUT, "model_prereg.jsonl")
    n_lines = 0
    with open(path, "w", newline="\n") as f, Pool(4) as pool:
        for recs, dt in pool.imap_unordered(one, jobs):
            for r in recs:
                f.write(json.dumps(L.jsonable(r)) + "\n")
                n_lines += 1
            f.flush()
    print(f"wrote {n_lines} lines for {len(jobs)} replications in {time.time() - t0:.0f} s")


def table():
    cells = all_limit_cells()
    with open(os.path.join(OUT, "prereg_cells.json"), "w", newline="\n") as f:
        json.dump(L.jsonable(cells), f, indent=1)
        f.write("\n")
    print("| profile | form | n | omega' | " + " | ".join(f"x = {x}" for x in XS) + " |")
    print("|---|---|---|---|" + "---|" * len(XS))
    for prof in PROFILES:
        for form in FORMS:
            for n in NS:
                row = [c for c in cells if c["profile"] == prof and c["form"] == form and c["n"] == n]
                tag = {"discriminating": "D", "weak": "w", "null": "0"}
                print(f"| {prof} | {form} | {n} | {row[0]['omega_prime']:.2f} | " + " | ".join(
                    f"{c['F_lim_unfl']:.3f}, {c['F_lim_fl']:.3f}, {tag[c['class']]}" for c in row) + " |")
    print("classes:", {k: sum(1 for c in cells if c["class"] == k) for k in ("discriminating", "weak", "null")})


def analyze():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "model_prereg.jsonl"))]
    cells = {(c["n"], c["profile"], c["form"], c["x"]): c for c in all_limit_cells()}
    stats = {}
    for r in rows:
        key = (r["n"], r["theta"], r["profile"], r["form"], r["x"])
        stats.setdefault(key, []).append(r)
    table_rows, exact = [], {"order": 0, "zbound": 0, "half_G": 0, "cert": 0, "status": 0}
    for r in rows:
        exact["order"] += 0 if r["F_fl"] <= r["F_unfl"] + 1e-7 else 1
        exact["zbound"] += 0 if r["F_fl"] <= r["Z"] + 1e-7 else 1
        if r["form"] == "G":
            exact["half_G"] += 0 if r["F_fl"] >= r["F_unfl"] / (2 - r["F_unfl"]) - 1e-7 else 1
        exact["cert"] += 0 if (r["cert_violation"] <= 1e-7 and r["cert_dual_err"] <= 1e-7) else 1
        exact["status"] += 0 if r["status"] == [0, 0] else 1
    for key in sorted(stats):
        n, theta, prof, form, x = key
        c = cells[(n, prof, form, x)]
        rr = stats[key]
        fa = np.array([r["F_fl"] for r in rr])
        fu = np.array([r["F_unfl"] for r in rr])
        rhoA, rhoB = fa / c["F_lim_fl"], fa / c["F_lim_unfl"]
        m = len(rr)
        table_rows.append({
            "n": n, "theta": theta, "profile": prof, "form": form, "x": x, "class": c["class"], "reps": m,
            "F_lim_unfl": c["F_lim_unfl"], "F_lim_fl": c["F_lim_fl"], "gap_lim": c["gap_lim"],
            "mean_F_unfl": float(fu.mean()), "mean_F_fl": float(fa.mean()),
            "mean_rhoA": float(rhoA.mean()), "se_rhoA": float(rhoA.std(ddof=1) / math.sqrt(m)),
            "mean_rhoB": float(rhoB.mean()), "se_rhoB": float(rhoB.std(ddof=1) / math.sqrt(m)),
            "errA": float(np.abs(rhoA - 1).mean()), "errB": float(np.abs(rhoB - 1).mean()),
            "mean_gap": float((fu - fa).mean()), "se_gap": float((fu - fa).std(ddof=1) / math.sqrt(m)),
            "share_cut": float(np.mean([r["class_fl"] == "cut" for r in rr])),
            "share_cut_with_single": float(np.mean([r["class_fl"] == "cut" and r["support_sizes_fl"][0] == 1
                                                    for r in rr])),
        })
    top = [t for t in table_rows if t["theta"] == 400]
    disc = [t for t in top if t["class"] == "discriminating"]
    a_wins = sum(1 for t in disc if t["errA"] < t["errB"])
    share = a_wins / len(disc) if disc else float("nan")
    r1 = "A (floored limit)" if share >= 0.9 else ("B (unfloored limit)" if share <= 0.1 else "undecided")
    med = {}
    for theta in THETAS:
        sel = [t["errA"] for t in table_rows if t["n"] == 14 and t["theta"] == theta and t["F_lim_fl"] <= 0.95]
        med[theta] = float(np.median(sel))
    r2 = bool(med[400] < med[25] and med[400] <= 0.05)
    in_band = sum(1 for t in disc if 0.5 * t["gap_lim"] <= t["mean_gap"] <= 1.5 * t["gap_lim"])
    null = [t for t in top if t["class"] == "null"]
    null_ok = sum(1 for t in null if t["mean_gap"] <= 0.01)
    r3a = bool(disc and in_band / len(disc) >= 0.8)
    r3b = bool(null and null_ok / len(null) >= 0.8)
    r4 = all(v == 0 for v in exact.values())
    summary = {
        "budget_pairs": len(rows), "replications": len({(r["n"], r["theta"], r["rep"]) for r in rows}),
        "cells": len(table_rows),
        "R1": {"discriminating_cells_at_theta_400": len(disc), "A_wins": a_wins, "share": share, "verdict": r1},
        "R2": {"median_errA_n14_by_theta": med, "pass": r2},
        "R3": {"disc_cells_gap_in_band": in_band, "of": len(disc), "pass_a": r3a,
               "null_cells_gap_at_most_0.01": null_ok, "of_null": len(null), "pass_b": r3b},
        "R4": {"violations": exact, "pass": r4},
        "max_cert_violation": max(r["cert_violation"] for r in rows),
        "max_cert_dual_err": max(r["cert_dual_err"] for r in rows),
        "cells_table": table_rows,
    }
    with open(os.path.join(OUT, "prereg_summary.json"), "w", newline="\n") as f:
        json.dump(L.jsonable(summary), f, indent=1)
        f.write("\n")
    with open(os.path.join(OUT, "prereg_table.md"), "w", newline="\n") as f:
        f.write("# Pre-registered comparison: every cell\n\n")
        f.write("rho_A = realised floored budget over the floored limit budget. rho_B = the same over the unfloored "
                "limit budget. err = mean over replications of |rho - 1|. gap = unfloored minus floored budget. "
                "Class: D discriminating, w weak, 0 null.\n\n")
        f.write("| profile | form | n | theta | x | class | reps | limit unfl | limit fl | mean rho_A (se) | "
                "mean rho_B (se) | errA | errB | limit gap | mean gap (se) | share cut | share cut with a single |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        tag = {"discriminating": "D", "weak": "w", "null": "0"}
        for t in sorted(table_rows, key=lambda t: (t["profile"], t["form"], t["n"], t["theta"], t["x"])):
            f.write(f"| {t['profile']} | {t['form']} | {t['n']} | {t['theta']} | {t['x']} | {tag[t['class']]} | "
                    f"{t['reps']} | {t['F_lim_unfl']:.4f} | {t['F_lim_fl']:.4f} | {t['mean_rhoA']:.4f} "
                    f"({t['se_rhoA']:.4f}) | {t['mean_rhoB']:.4f} ({t['se_rhoB']:.4f}) | {t['errA']:.4f} | "
                    f"{t['errB']:.4f} | {t['gap_lim']:.4f} | {t['mean_gap']:.4f} ({t['se_gap']:.4f}) | "
                    f"{t['share_cut']:.2f} | {t['share_cut_with_single']:.2f} |\n")
    print(json.dumps(L.jsonable({k: v for k, v in summary.items() if k != "cells_table"}), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["table", "run", "analyze"], required=True)
    a = ap.parse_args()
    {"table": table, "run": run, "analyze": analyze}[a.mode]()
