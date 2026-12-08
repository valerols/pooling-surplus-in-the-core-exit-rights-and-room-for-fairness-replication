"""exitcost_model.py: exact budgets with exit costs in the one-type Gaussian model at a finite number of markets.

  python checks/exitcost_model.py --mode pilot       # exploration, about 2 minutes on 4 cores, seeds [20261116, 7, ...]
  python checks/exitcost_model.py --mode prereg      # the pre-registered comparison, seeds [20261116, 8, ...]
  python checks/exitcost_model.py --mode pc          # the larger cells for a desktop computer, seeds [20261116, 9, ...]
  options: --workers W (default: all cores), --out FILE (default: results/exit-costs/model_<mode>.jsonl),
           --only-n N [N ...] (run only the cells with these numbers of members; a rerun skips finished replications)

The model is that of Proposition 60 (prop:tight): positions z_it = a_t + eps_it with a_t ~ N(0, 1) and eps_it ~ N(0, tau), tau = 1/16,
price gap one, no storage, T = ceil(theta n^1.5) markets. Two needs profiles are evaluated on the same positions:
'half' (the first n/2 members have needs weight two, the others one) and 'quarter' (the first n/4 members have needs
weight three, the others one). Members are exchangeable, so the assignment does not matter. The target is the
needs-based split.

Costs, in units of the expected pivotal surplus of the limit, c0 T with c0 = tau / (2 sqrt(2 pi)):
  form G: k = x c0 T on every proper group;   form M: a fee k = x c0 T / n per departing member, c_S = k |S|.
The cells (n, theta, replications) and the grids of x of each mode are the constants CELLS and XGRID below. The
pre-registered ones are fixed in results/exit-costs/PREREGISTRATION.md, committed before the run.

For each replication the values of all 2^n groups are enumerated once (exitcost_lib.values_twosided). For each form
and cost the budget F_k is computed by constraint generation with exact separation by enumeration
(exitcost_lib.budget_cg, tolerance 1e-9 of V), with the primal and dual certificates recorded. Beside F_k the row
records Pi, L, the market split statistics, and
  F_limit      the exact limit budget with costs (Theorem 5 of the note, limit_budget_formula) at kappa = k / T,
  X            the closed form with realised quantities: G: 2(Pi + 2k)/(L + 2k); M: (Pi + nk)/sum_i (p_i - x*_i + k)^+,
  planned      the planned conjecture 2(Pi + n k')/(L + 2 k' n_+), k' the cost of a group N minus one member
               (k for G, (n - 1) k for M),
  cut          the realised dual ratio E^c/D^c of the two-bloc collection {Q, N - Q}, where Q holds the t members
               with the largest needs weights and t is the size that attains the limit formula (so Q is fixed by the
               weights and the cost before the positions are drawn; no cut is recorded when the limit budget is one),
  kstar_limit  the limit threshold of the cost, in the units of x, at which the limit budget reaches one,
  label        the kind of the binding collection read from the multipliers.
One line is written per replication as it finishes (its fields, the column names and one list per profile, form
and cost), and a rerun skips the replications already in the output file. Every line carries its seed. A certificate failure exits with status 1.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import exitcost_lib as L

MASTER = 20261116
TAU = 1.0 / 16.0
OUT = Path(__file__).resolve().parents[2] / "results" / "exit-costs"
MODE_CODE = {"pilot": 7, "prereg": 8, "pc": 9}
XGRID = {"G": [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], "M": [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]}
PROFILES = ("half", "quarter")
COLUMNS = ["profile", "form", "x", "k", "L", "n_plus", "F", "F_limit", "t_limit", "kstar_limit", "X", "planned", "cut",
           "label", "n_groups", "primal_violation", "dual_ratio", "dual_balance_dev", "cg_iters"]


def expand(record):
    """The rows of one replication as dicts (one per profile, form and cost), with the replication's fields."""
    head = {k: v for k, v in record.items() if k not in ("columns", "results")}
    return [dict(head, **dict(zip(record["columns"], r))) for r in record["results"]]
CELLS = {
    "pilot": [(8, 25, 6), (8, 400, 6), (12, 25, 6), (12, 100, 6), (12, 400, 6), (16, 25, 6), (16, 100, 6)],
    "prereg": [(n, th, 24) for n in (8, 12, 16) for th in (25, 100, 400)] + [(20, 25, 8), (20, 100, 8)],
    "pc": [(20, 400, 24), (20, 1600, 12), (22, 100, 12), (22, 400, 12)],
}


def weights(profile, n):
    if profile == "half":
        return np.array([2.0] * (n // 2) + [1.0] * (n - n // 2))
    if profile == "quarter":
        return np.array([3.0] * (n // 4) + [1.0] * (n - n // 4))
    raise ValueError(profile)


def limit_thresholds(n, w, tau):
    """(kappa*_G, kappa*_M): the per-market costs at which the limit budget reaches one (Theorem 5(c) of the note)."""
    hs = L.h_limit(np.arange(n + 1), tau)
    ws = np.sort(w)
    exc = hs[1:n] - (hs[n] * np.cumsum(ws) / ws.sum())[:n - 1]
    return float(exc.max()), float((exc / np.arange(1, n)).max())


def one(mode, n, theta, rep):
    t0 = time.time()
    seed = [MASTER, MODE_CODE[mode], n, theta, rep]
    rng = np.random.default_rng(seed)
    T = int(math.ceil(theta * n ** 1.5))
    Z = L.gaussian_positions(rng, n, T, TAU)
    val = L.values_twosided(Z, chunk=max(2, min(16, (1 << 24) >> n)))
    full = (1 << n) - 1
    V = float(val[full])
    xs = L.market_split(Z)
    Mi = np.array([V - val[full ^ (1 << i)] for i in range(n)])
    Pi = float(Mi.sum() - V)
    c0 = TAU / (2 * L.SQ2PI)
    t_val = time.time() - t0
    rows = []
    for profile in PROFILES:
        w = weights(profile, n)
        p = V * w / w.sum()
        pS = L.subset_sums(p)
        Lr = float(np.abs(p - xs).sum())
        npos = int((xs >= p).sum())
        kG, kM = limit_thresholds(n, w, TAU)
        order = np.argsort(-w, kind="stable")
        for form in ("G", "M"):
            for x in XGRID[form]:
                k = x * c0 * T if form == "G" else x * c0 * T / n
                c = L.cost_vector(n, form, k)
                vc = val - c
                res = L.budget_cg(n, vc, p)
                F = res["F"]
                gam = L.gamma_cost(n, form, k / T)
                Flim, tlim = L.limit_budget_formula(n, w, TAU, gam)
                if form == "G":
                    X = 2 * (Pi + 2 * k) / (Lr + 2 * k)
                    kN = k
                    xstar = kG / c0
                else:
                    X = (Pi + n * k) / float(np.maximum(p - xs + k, 0).sum())
                    kN = (n - 1) * k
                    xstar = n * kM / c0
                planned = 2 * (Pi + n * kN) / (Lr + 2 * kN * npos)
                cut = None
                if tlim > 0:
                    Q = sum(1 << int(i) for i in order[:tlim])
                    Ec = V - vc[Q] - vc[full ^ Q]
                    Dc = max(pS[Q] - vc[Q], 0.0) + max(pS[full ^ Q] - vc[full ^ Q], 0.0)
                    cut = float(Ec / Dc) if Dc > 0 else None
                rows.append([profile, form, x, k, Lr, npos, F, Flim, tlim, xstar, X, planned, cut, res["label"],
                             len(res["collection"]), res["primal_violation"], res["dual_ratio"],
                             res["dual_balance_dev"], res["iters"]])
    return dict(mode=mode, n=n, theta=theta, T=T, tau=TAU, rep=rep, seed=seed, V=V, Pi=Pi,
                seconds_values=round(t_val, 2), seconds_total=round(time.time() - t0, 2), columns=COLUMNS, results=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(CELLS), required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-n", type=int, nargs="*", default=None, help="run only the cells with these n")
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT / f"model_{a.mode}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done.add((r["n"], r["theta"], r["rep"]))
    jobs = [(n, th, rep) for (n, th, reps) in CELLS[a.mode] for rep in range(reps)
            if (n, th, rep) not in done and (a.only_n is None or n in a.only_n)]
    jobs.sort(key=lambda j: -(2 ** j[0]) * j[1] * j[0] ** 1.5)
    t0 = time.time()
    bad = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out, "a", newline="\n") as f:
        futs = {ex.submit(one, a.mode, *j): j for j in jobs}
        for fu in as_completed(futs):
            rec = fu.result()
            for r in expand(rec):
                if r["primal_violation"] > 1e-8 or abs(r["dual_ratio"] - r["F"]) > 1e-6 or r["dual_balance_dev"] > 1e-6:
                    bad += 1
                    print("CERTIFICATE FAILURE", r, file=sys.stderr)
            f.write(json.dumps(L.compact(rec)) + "\n")
            f.flush()
    print(f"mode {a.mode}: {len(jobs)} replications run, {len(done)} already present, {bad} certificate failures, "
          f"{time.time() - t0:.1f} s, output {out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
