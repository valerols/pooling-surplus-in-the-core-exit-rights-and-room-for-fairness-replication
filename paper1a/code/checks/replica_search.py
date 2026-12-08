"""Replica: exact search for a counterexample to F(v^{k+1}, p^{k+1}) <= F(v^k, p^k) in production replicas.

Master seed: MASTER = 20261122. The game with index idx of the cell (family f, n members, target kind t) is drawn
from numpy.random.default_rng([MASTER, f, n, t, idx]); the seed list is written into every record.

What is computed, all in exact rational arithmetic (replica_common.py):
  * F_k = F(v^k, p^k) for k = 1..K, from Program 3 (prog:budget) on member types, with an exact primal solution (anchor
    part y and beta = 1 - F_k) and an exact dual solution, both checked against every profile;
  * where n k <= --literal-max (default 15), and for n k = 18 in the first --literal18 games of a cell, the same two
    solutions lifted to the replica and checked against every coalition of the replica, one bitmask at a time, with
    the worth of each coalition computed from the pooled resources of its members (replica_common.literal_certificate);
  * the budget F(D, p) of the set D of dual-price splits, and the criterion for it to be positive;
  * cross-checks: the program solved on all members and all coalitions with no use of symmetry for n k <= 8 in the
    first --full games of a cell, and the same program in floating point by HiGHS for every (game, k).

What a failure would look like:
  * `violations`: pairs j > k with F_j > F_k. One such pair with its certificates would be a counterexample to
    monotonicity. The search can find one: the budgets are computed independently for each k.
  * `below_limit`: a k with F_k < F(D, p), against Theorem 1(c) of the note.
  * `criterion_fail`: F(D, p) > 0 disagreeing with the criterion of Theorem 1(d).
  * an AssertionError or LPError stops the run: a certificate that fails is never skipped.

Usage:  python replica_search.py --plan main        (writes paper1a/results/replication/search_main.jsonl and .json)
        python replica_search.py --plan wide        (profile-level only, more games, n up to 4)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replica_common as rc  # noqa: E402

MASTER = 20261122
FAMILIES = {"ts": 1, "tsb": 2, "lp": 3, "lpt": 4, "tsw": 5}
TARGETS = {"needs": 1, "skew": 2, "aff": 3}
OUT = Path(__file__).resolve().parents[2] / "results" / "replication"


def draw_blocks(family, n, rng):
    """One draw of the technology and the resources. Returns blocks, or None when the draw is rejected."""
    if family in ("ts", "tsb", "tsw"):
        if family == "tsw":
            T = int(rng.integers(1, 3))
            z = rng.integers(-12, 13, size=(n, T))
        else:
            T = int(rng.integers(1, 4))
            z = rng.integers(-4, 5, size=(n, T))
        g = rng.integers(1, 4, size=T)
        if family == "tsb":
            z[n - 1, 0] = -int(z[: n - 1, 0].sum())
            if abs(int(z[n - 1, 0])) > 8 or int(np.maximum(z[:, 0], 0).sum()) == 0:
                return None
        blocks = []
        for t in range(T):
            A = np.stack([np.maximum(z[:, t], 0), np.maximum(-z[:, t], 0)], axis=1)
            Psi = np.array([[int(g[t]), 0], [0, int(g[t])]])
            blocks.append((A, Psi))
        meta = {"z": z.tolist(), "g": g.tolist()}
    else:
        R = int(rng.integers(2, 4))
        K = int(rng.integers(2, 5))
        Psi = rng.integers(0, 5, size=(K, R))
        A = rng.integers(0, 5, size=(n, R))
        blocks = [(A, Psi)]
        meta = {}
    return blocks, meta


def draw_game(family, n, target, idx):
    seed = [MASTER, FAMILIES[family], n, TARGETS[target], idx]
    rng = np.random.default_rng(seed)
    rejected = 0
    while True:
        got = draw_blocks(family, n, rng)
        if got is not None:
            blocks, meta = got
            g = rc.Game(blocks)
            ok = g.V > 0
            gens = g.dual_price_splits() if ok else []
            if ok and family == "lpt" and len(gens) < 2:
                ok = False
            if ok:
                break
        rejected += 1
        if rejected > 10000:
            raise RuntimeError("no admissible draw")
    kind = target
    p = None
    weights = None
    if target == "aff":
        if len(gens) >= 2:
            a, b = rng.choice(len(gens), size=2, replace=False)
            centre = [Fr(sum(d[i] for d in gens), len(gens)) for i in range(n)]
            steps = [Fr(s) * sg for s in (Fr(1, 2), Fr(3, 4), 1, Fr(3, 2), 2, 3) for sg in (1, -1)]
            for j in rng.permutation(len(steps)):
                cand = [centre[i] + steps[j] * (gens[b][i] - gens[a][i]) for i in range(n)]
                if min(cand) >= 0 and rc.polytope_budget(gens, cand) < 1:
                    p = cand
                    break
        if p is None:
            kind = "needs(fallback)"
    if p is None:
        if target == "skew":
            weights = [60] + [int(x) for x in rng.integers(1, 4, size=n - 1)]
        else:
            weights = [int(x) for x in rng.integers(1, 7, size=n)]
    game = rc.Game(blocks, p=p, weights=weights, meta=meta)
    game.meta.update({"family": family, "target": kind, "seed": seed, "rejected_draws": rejected})
    return game, gens


def float_budget(game, k):
    """Program 3 (prog:budget) on types in floating point (HiGHS), for the cross-check."""
    n, V = game.n, game.V
    p = [float(x) for x in game.p]
    A_ub, b_ub = [], []
    for q in rc.profiles(n, k):
        hq = game.hc(q)
        qp = sum(a * c for a, c in zip(q, p))
        A_ub.append([hq] + [-a for a in q])
        b_ub.append(0.0)
        A_ub.append([qp] + [-a for a in q])
        b_ub.append(qp - hq)
    res = linprog([1.0] + [0.0] * n, A_ub=A_ub, b_ub=b_ub, A_eq=[[-V] + [1.0] * n], b_eq=[0.0],
                  bounds=[(0, 1)] + [(None, None)] * n, method="highs")
    return 1.0 - res.fun if res.status == 0 else float("nan")


def frs(x):
    return str(Fr(x))


def run_game(game, gens, K, literal_max, literal18, full_check):
    n = game.n
    rec = game.describe()
    Fs, per_k = [], []
    for k in range(1, K + 1):
        sol = rc.replica_budget(game, k)
        Fs.append(sol["F"])
        entry = {
            "k": k,
            "F": frs(sol["F"]),
            "y": [frs(t) for t in sol["y"]],
            "mu_a": {" ".join(map(str, q)): frs(w) for q, w in sol["ma"].items()},
            "mu_m": {" ".join(map(str, q)): frs(w) for q, w in sol["mm"].items()},
            "mu_N": frs(sol["muN"]),
            "tau": frs(sol["tau"]),
            "profiles_checked": len(rc.profiles(n, k)),
        }
        bc = rc.balanced_collection(game, sol)
        if bc is not None and bc["D"] > 0:
            assert bc["E"] >= sol["F"] * bc["D"]
            entry["E_over_D"] = frs(bc["E"] / bc["D"])
            entry["E_over_D_equals_F"] = bool(bc["E"] / bc["D"] == sol["F"])
        nk = n * k
        if nk <= literal_max or (nk == 18 and literal18):
            entry["coalitions_checked"] = rc.literal_certificate(game, sol)
        if full_check and nk <= 8:
            Ff = rc.full_budget(game, k)
            assert Ff == sol["F"], ("full program differs", k, Ff, sol["F"])
            entry["full_program_agrees"] = True
        fl = float_budget(game, k)
        entry["highs_minus_exact"] = fl - float(sol["F"])
        per_k.append(entry)
    FD = rc.polytope_budget(gens, game.p)
    dim, in_aff = rc.positivity_criterion(gens, game.p)
    crit = (FD == 1) or (dim >= 1 and in_aff)
    rec.update({
        "F": [frs(f) for f in Fs],
        "per_k": per_k,
        "D_generators": [list(d) for d in gens],
        "F_D": frs(FD),
        "dim_D": dim,
        "p_in_aff_D": bool(in_aff),
        "violations": [[k + 1, j + 1] for k in range(K) for j in range(k + 1, K) if Fs[j] > Fs[k]],
        "below_limit": [k + 1 for k in range(K) if Fs[k] < FD],
        "criterion_fail": bool((FD > 0) != crit),
        "strict_drops": [k + 1 for k in range(K - 1) if Fs[k + 1] < Fs[k]],
        "F_K_equals_F_D": bool(Fs[-1] == FD),
    })
    return rec


PLANS = {
    "main": {
        "K": 6,
        "literal_max": 15,
        "literal18": 12,
        "full": 5,
        "cells": [(f, n, t, 60) for f in ("ts", "tsb", "tsw", "lp", "lpt") for n in (2, 3)
                  for t in ("needs", "skew", "aff")],
    },
    "wide": {
        "K": 8,
        "literal_max": 0,
        "literal18": 0,
        "full": 0,
        "cells": [(f, n, t, 150) for f in ("ts", "tsb", "tsw", "lp", "lpt") for n in (2, 3)
                  for t in ("needs", "skew", "aff")]
        + [(f, 4, t, 25) for f in ("ts", "tsb", "tsw", "lp", "lpt") for t in ("needs", "aff")],
    },
    "smoke": {
        "K": 4,
        "literal_max": 12,
        "literal18": 0,
        "full": 2,
        "cells": [(f, n, t, 3) for f in ("ts", "tsb", "tsw", "lp", "lpt") for n in (2, 3) for t in ("needs", "aff")],
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="main", choices=sorted(PLANS))
    ap.add_argument("--offset", type=int, default=0, help="first game index in every cell (wide plan uses 1000)")
    args = ap.parse_args()
    plan = PLANS[args.plan]
    offset = args.offset if args.offset else (1000 if args.plan == "wide" else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"search_{args.plan}.jsonl"
    t0 = time.time()
    last = t0
    planned = sum(c[3] for c in plan["cells"])
    done = 0
    tot = {"games": 0, "budgets": 0, "violations": 0, "below_limit": 0, "criterion_fail": 0,
           "coalitions_checked": 0, "budgets_with_literal_certificate": 0, "profiles_checked": 0,
           "full_program_checks": 0, "max_abs_highs_minus_exact": 0.0, "highs_failures": 0,
           "games_with_strict_drop": 0, "strict_drops_by_k": {}, "games_F1_zero": 0, "games_F1_one": 0,
           "games_FD_positive": 0, "games_FD_strictly_between": 0, "games_FK_equals_FD": 0,
           "games_nonconstant": 0, "rejected_draws": 0, "E_over_D_equal": 0, "E_over_D_available": 0}
    cells = []
    with path.open("w", newline="\n") as fh:
        for family, n, target, G in plan["cells"]:
            cell = {"family": family, "n": n, "target": target, "planned": G, "completed": 0, "violations": 0,
                    "games_with_strict_drop": 0, "games_FD_positive": 0, "fallback_targets": 0}
            for idx in range(offset, offset + G):
                game, gens = draw_game(family, n, target, idx)
                rec = run_game(game, gens, plan["K"], plan["literal_max"], idx - offset < plan["literal18"],
                               idx - offset < plan["full"])
                rec["idx"] = idx
                fh.write(json.dumps(rec) + "\n")
                done += 1
                cell["completed"] += 1
                cell["violations"] += len(rec["violations"])
                cell["games_with_strict_drop"] += bool(rec["strict_drops"])
                cell["games_FD_positive"] += rec["F_D"] != "0"
                cell["fallback_targets"] += rec["target"].endswith("(fallback)")
                tot["games"] += 1
                tot["budgets"] += len(rec["F"])
                tot["violations"] += len(rec["violations"])
                tot["below_limit"] += len(rec["below_limit"])
                tot["criterion_fail"] += rec["criterion_fail"]
                tot["rejected_draws"] += rec["rejected_draws"]
                tot["games_with_strict_drop"] += bool(rec["strict_drops"])
                for k in rec["strict_drops"]:
                    key = f"{k}->{k + 1}"
                    tot["strict_drops_by_k"][key] = tot["strict_drops_by_k"].get(key, 0) + 1
                tot["games_F1_zero"] += rec["F"][0] == "0"
                tot["games_F1_one"] += rec["F"][0] == "1"
                tot["games_FD_positive"] += rec["F_D"] != "0"
                tot["games_FD_strictly_between"] += rec["F_D"] not in ("0", "1")
                tot["games_FK_equals_FD"] += rec["F_K_equals_F_D"]
                tot["games_nonconstant"] += len(set(rec["F"])) > 1
                for e in rec["per_k"]:
                    tot["profiles_checked"] += e["profiles_checked"]
                    if "coalitions_checked" in e:
                        tot["coalitions_checked"] += e["coalitions_checked"]
                        tot["budgets_with_literal_certificate"] += 1
                    tot["full_program_checks"] += bool(e.get("full_program_agrees"))
                    if "E_over_D" in e:
                        tot["E_over_D_available"] += 1
                        tot["E_over_D_equal"] += e["E_over_D_equals_F"]
                    d = e["highs_minus_exact"]
                    if d != d:
                        tot["highs_failures"] += 1
                    else:
                        tot["max_abs_highs_minus_exact"] = max(tot["max_abs_highs_minus_exact"], abs(d))
                if time.time() - last >= 60:
                    last = time.time()
                    print(f"heartbeat {time.strftime('%H:%M:%S')} minutes={(last - t0) / 60:.1f} "
                          f"done={done}/{planned} violations={tot['violations']}", flush=True)
            cells.append(cell)
    summary = {
        "script": "paper1a/code/checks/replica_search.py",
        "plan": args.plan,
        "master_seed": MASTER,
        "seed_rule": "numpy.random.default_rng([MASTER, family id, n, target id, idx])",
        "family_ids": FAMILIES,
        "target_ids": TARGETS,
        "first_idx": offset,
        "K": plan["K"],
        "literal_max_nk": plan["literal_max"],
        "literal_nk18_games_per_cell": plan["literal18"],
        "full_program_games_per_cell": plan["full"],
        "planned_games": planned,
        "completed_games": done,
        "failed_games": planned - done,
        "totals": tot,
        "cells": cells,
        "runtime_seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "arithmetic": "exact rationals (fractions.Fraction, integers); HiGHS only in the cross-check column",
    }
    (OUT / f"search_{args.plan}.json").write_text(json.dumps(summary, indent=1) + "\n", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=1))
    for c in cells:
        print(c)


if __name__ == "__main__":
    main()
