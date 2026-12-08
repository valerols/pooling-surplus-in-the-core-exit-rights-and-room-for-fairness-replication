"""Recheck recheck, part G5 (registered in the independent check file before it was run, after G3 cell 1 deviated by 2.5
standard errors): the conditional mean (11.1) tested from the primitives over independent games at the size of the
author's P3 cell 1 (n = 100, theta = 4, tau = 1, pi = 0.2, k = 50, all of B sorted). For each game: positions (a, eps)
and chi from default_rng([20261208, 5, game]); G~ (coupled gain, slacks from (10.1)-(10.2), tested in G1) minus its
conditional mean by (11.1). Registered decision rule: (11.1) is called inconsistent with the simulation if the mean
residual is more than 3 standard errors from zero. Output: conditional_mean.json.
"""
import json, math, os, time
import numpy as np
from scipy.special import ndtr
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recheck_games.py")).read()
ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "recheck_games.py")}
exec(src[:src.index('out = {"master_seed"')], ns)
src2 = src[src.index("def one_game"):src.index("cells2 = ")]
exec(src2, ns)
n, k, theta, tau = 100, 50, 4.0, 1.0
T = int(round(theta * n ** 1.5)); b = n - k; q = int(round(0.2 * b))
games = 2000; t0 = time.time(); R, M = [], []
for g_ in range(games):
    r = ns["one_game"](ns["rng"](5, g_), n, k, T, tau, b, q, 0)
    R.append(r["Gt"] - r["M"]); M.append(r["M"])
R = np.array(R); se = R.std(ddof=1) / math.sqrt(games)
out = dict(n=n, k=k, theta=theta, tau=tau, q=q, T=T, games=games, seed_rule="default_rng([20261208, 5, game])",
           residual_mean=float(R.mean()), residual_se=float(se), residual_mean_in_se=float(R.mean() / se),
           corr_residual_formula=float(np.corrcoef(R, M)[0, 1]), mean_formula=float(np.mean(M)),
           decision="consistent" if abs(R.mean() / se) <= 3 else "inconsistent", seconds=round(time.time() - t0, 1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "conditional_mean.json"), "w"), indent=1)
print(out)
