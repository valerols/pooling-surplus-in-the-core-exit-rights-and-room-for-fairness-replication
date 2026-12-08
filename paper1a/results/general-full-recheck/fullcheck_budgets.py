"""fullcheck_budgets.py: exact budgets by linear program over all coalitions in small production games drawn under
Assumption 6 (ass:general) (recheck part 1 (i), Theorem A).

Master seed 20261201; game g of cell (model, hb, n, T) uses default_rng([MASTER, 1, model index, hb index, n, T, g]),
and its needs weights are uniform on [1, omega] from the same generator. Models and constants: fullcheck_models.py.
For every game it records:
  F (one LP, fullcheck_common.budget_lp) and F by bisection with a feasibility LP (a second route), their difference;
  the secession threshold of the recovered anchor (a primal certificate: it must be >= F up to tolerance);
  alpha-bar(x*), varrho(x*), dbar(x*) at the dual-price split, and the band min{1, varrho/dbar} <= alpha-bar <= F;
  Pi, L and 2 Pi/L >= F (Theorem 4(b) (thm:pivot(b)));
  Step 1 of the proof: min over coalitions of iota(S) - sum_t Ytilde_t(S) (must be >= 0);
  Step 5: min over proper coalitions of sum_t Ytilde_t(S)/(T L_min(s)/2), with L_min(s) = f_0 sigma_0^2 (n - s)/(4n)
  (the event of Step 5 holds when this is >= 1), and varrho(x*)/(c T/n);
  the floor: n F against c/C with the explicit C of the proof at bounded valuations, C = omega y_max (the factor of
  Step 7 before the conditions on T, the most favourable reading) and the T that Step 5 needs.
What it would detect: a game with F < alpha-bar(x*) or alpha-bar(x*) < min{1, varrho/dbar} (a wrong band), F > 2 Pi/L,
a coalition with iota(S) < sum_t Ytilde_t(S) (a wrong Step 1), and F below c/(omega y_max n) (no T condition is met
at these sizes, so such a game would contradict nothing proved, but it would be reported).
Usage: python3 fullcheck_budgets.py <output.jsonl> [--quick]
"""
import json
import sys
import time

import numpy as np

from fullcheck_common import (MASTER, budget_bisect, budget_lp, coalitions, cut_constant, game_data, holds_optimum,
                          pair_terms, pivotal_surplus, secession_threshold)
from fullcheck_models import T_needed, constants, draw_game

MODELS = ["K3", "K3low", "K2prod", "twosided"]
HBS = [0.0, 0.02]
OMEGA = 2.0


def one_game(model, hb, n, T, g):
    seed = [MASTER, 1, MODELS.index(model), HBS.index(hb), n, T, g]
    rng = np.random.default_rng(seed)
    shift = 0.8 if model == "K3low" else 0.0
    cst = constants(model, hb=hb, shift=shift, omega=OMEGA)
    y = draw_game(rng, model, n, T, hb=hb, shift=shift)
    w = rng.uniform(1.0, OMEGA, size=n)
    A = coalitions(n)
    d = game_data(y, A)
    p = d["V"] * w / w.sum()
    if d["V"] <= 0:
        return dict(model=model, hb=hb, n=n, T=T, g=g, seed=seed, V_zero=True, F=0.0, nF=0.0,
                    floor_coef=cst["floor_coef"], T_needed_delta01=T_needed(cst, n, 0.1))
    F, r, status, obj = budget_lp(d["v"], d["V"], A, p)
    Fb = budget_bisect(d["v"], d["V"], A, p)
    alpha_r = secession_threshold(r, d["v"], d["V"], A, p) if r is not None else 1.0
    x = d["x"]
    abar = secession_threshold(x, d["v"], d["V"], A, p)
    rho = cut_constant(x, d["v"], A, p)
    dbar = float(np.abs(p - x).max())
    band = min(1.0, rho / dbar)
    Pi = pivotal_surplus(y)
    L = float(np.abs(p - x).sum())
    hold = holds_optimum(d["yN"], 0, 1)
    Yt = pair_terms(y, A, 0, 1, hold).sum(axis=1)
    s = A.sum(axis=1)
    Lmin = cst["f0"] * cst["sigma0"] ** 2 * (n - s) / (4 * n)
    step5 = float((Yt / (0.5 * T * Lmin)).min()) if cst["f0"] > 0 else None
    side = np.minimum(s, n - s)
    rho_all = float((d["iota"] / side).min())
    return dict(model=model, hb=hb, n=n, T=T, g=g, seed=seed, V_zero=False, status=status, F=F, F_bisect=Fb,
                F_diff=None if Fb is None else abs(F - Fb), alpha_anchor=alpha_r, abar_x=abar, rho_x=rho,
                rho_all=rho_all, dbar=dbar, band=band, Pi=Pi, L=L, pivot_bound=2 * Pi / L if L > 0 else None,
                step1_min=float((d["iota"] - Yt).min()), step5_ratio=step5,
                rho_over_cTn=rho_all / (cst["c"] * T / n) if cst["c"] > 0 else None,
                H_share=float(hold.mean()), nF=n * F,
                floor_coef=cst["floor_coef"], nF_over_floor=n * F / cst["floor_coef"] if cst["floor_coef"] > 0 else None,
                T_needed_delta01=T_needed(cst, n, 0.1))


def main():
    quick = "--quick" in sys.argv
    out = open(sys.argv[1], "w")
    ns = (4, 6, 8)
    Ts = (50, 200, 400)
    reps = 2 if quick else 8
    t0 = time.time()
    for model in MODELS:
        for hb in HBS:
            for n in ns:
                for T in Ts:
                    for g in range(reps):
                        rec = one_game(model, hb, n, T, g)
                        out.write(json.dumps(rec) + "\n")
                        out.flush()
        print(model, round(time.time() - t0, 1), flush=True)
    out.close()


if __name__ == "__main__":
    main()
