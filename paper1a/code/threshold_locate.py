"""Where the budget turns positive: the probability that no proper group is held, in the smooth model of
Proposition 27 (prop:bracket) (equal types, standard normal shocks and noise), as a function of theta = T / n^{3/2}.

For each venture we compute the fatness of its core,
    t* = max t  s.t.  x(S) >= v(S) + t for every proper group S,  x(N) = V,
by constraint generation: a master linear program over the groups found so far, local search to propose groups that
violate it, and the exact mixed-integer program of nbcore.ExactOracle to certify that none is left. When the solver's
bound stays above the tolerance with no violated group found, the gap is recorded in `mip_gap` (the result is then
exact only up to that gap, relative to V). By Proposition
Proposition 13 (prop:aff) some proper group is held exactly when t* = 0, and then F = 0 for every target outside a hyperplane. We record
t*/V and call the core flat when t*/V <= TOL.

Design: n in N_LIST, theta in THETAS, REPS ventures per cell. Seeds: default_rng([20261019, 13, n, round(100*theta),
rep]), written into each output row. Output: ../results/threshold_locate.jsonl (one JSON object per venture; reruns
skip cells already present, so the run can be stopped and resumed).

Run in the cloud (pilot):  python threshold_locate.py --n 12 18 24 --reps 40          (about 20 minutes)
Run on the PC (full):      python threshold_locate.py --n 12 18 24 30 36 42 --reps 100 --jobs 8
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from nbcore import ExactOracle, Game, local_search, objective

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "threshold_locate.jsonl"
MASTER = 20261019
THETAS = [0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.4, 1.6, 1.9, 2.2, 2.6, 3.0]
TOL = 1e-9


def venture(n, theta, rep):
    seed = [MASTER, 13, n, round(100 * theta), rep]
    rng = np.random.default_rng(seed)
    T = max(1, int(round(theta * n ** 1.5)))
    Z = rng.standard_normal(T)[None, :] + rng.standard_normal((n, T))
    return Game(Z, g=1.0), seed, T


def fatness(game: Game, max_rounds: int = 5000):
    n, V = game.n, game.V
    if V <= 0:
        return 0.0, 0, 0, 0.0
    eye = np.eye(n, dtype=bool)
    groups = {m.tobytes(): m.copy() for i in range(n) for m in (eye[i], ~eye[i])}
    oracle = ExactOracle(game)
    rng = np.random.default_rng(0)
    pool = []
    uncertain = 0.0
    for rounds in range(1, max_rounds + 1):
        masks = list(groups.values())
        A = np.array([np.r_[-m.astype(float), 1.0] for m in masks])
        b = np.array([-game.value(m) for m in masks])
        res = linprog(np.r_[np.zeros(n), -1.0], A_ub=A / V, b_ub=b / V,
                      A_eq=np.r_[np.ones(n), 0.0][None, :] / V, b_eq=[1.0],
                      bounds=[(None, None)] * (n + 1), method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        x, t = res.x[:n], res.x[n]
        starts = [~eye[i] for i in range(n)] + [eye[i] for i in range(n)] + pool[-2 * n:] + \
            [rng.random(n) < rng.uniform(0.2, 0.9) for _ in range(6)]
        added = 0
        for val, m in local_search(game, game.g, x, starts)[: max(4, n // 2)]:
            if val > -t + TOL * V and m.tobytes() not in groups:
                groups[m.tobytes()] = m.copy(); pool.append(m.copy()); added += 1
        if added == 0:
            m, _val, bound = oracle.maximize(game.g, x)
            val = objective(game, game.g, x, m)
            if val > -t + TOL * V and m.tobytes() not in groups:
                groups[m.tobytes()] = m.copy(); pool.append(m.copy()); added += 1
            elif bound > -t + 10 * TOL * V:
                uncertain = max(uncertain, (bound + t) / V)
        if added == 0:
            return max(t, 0.0) / V, rounds, len(groups), uncertain
    raise RuntimeError("too many rounds")


def one(args):
    n, theta, rep = args
    game, seed, T = venture(n, theta, rep)
    t0 = time.perf_counter()
    try:
        fat, rounds, cuts, unc = fatness(game)
    except Exception as e:
        return dict(n=n, theta=theta, rep=rep, seed=seed, T=T, error=str(e))
    return dict(n=n, theta=theta, rep=rep, seed=seed, T=T, fat=fat, flat=bool(fat <= TOL), rounds=rounds, cuts=cuts,
                mip_gap=unc, seconds=round(time.perf_counter() - t0, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[12, 18, 24])
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    done = set()
    if OUT.exists():
        for line in open(OUT):
            r = json.loads(line)
            done.add((r["n"], r["theta"], r["rep"]))
    todo = [(n, th, rep) for n in a.n for th in THETAS for rep in range(a.reps) if (n, th, rep) not in done]
    print(f"{len(todo)} ventures to solve", flush=True)
    with open(OUT, "a") as fh:
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                for r in ex.map(one, todo, chunksize=4):
                    fh.write(json.dumps(r) + "\n"); fh.flush()
        else:
            for job in todo:
                r = one(job)
                fh.write(json.dumps(r) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
