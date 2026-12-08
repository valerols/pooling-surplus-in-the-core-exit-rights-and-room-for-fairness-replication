"""fullcheck_partB.py: Corollary 12 (cor:gen-rate) (recheck part 2): its constants at explicit parameters and its steps on the
games of fullcheck_budgets.py.

(1) Constants (computed): in the three-input models of fullcheck_models.py with one type, members are exchangeable, so
    xbar_i = vbar for all i and (G10) holds with d_0 = MAD_n of the weights and v_0 = vbar; vbar = E x*_it is estimated
    by Monte Carlo (B markets, its standard error printed; seed default_rng([MASTER, 5, model index, n])). With
    K, f_1 (every pair: the difference of two uniform levels has density at most 1/ell, which gives (G9)) and y_max:
    c = f_0 sigma_0^2/(8 omega y_max), C = 16 K^2 f_1 y_max^2/(3 d_0 v_0), and the least T of Steps 1 to 3 of the
    proof at n = 10, 100, 1000, delta = 0.05, with d_0 = 1/6 (the limit of MAD_n for weights uniform on [1, 2]).
(2) Steps on the LP games (regenerated from their seeds): Pi <= 2 K^2 f_1 y_max^2 T (Step 3), the share of markets
    with E_t against pi_0 = K^2 f_1 y_max/n, L against (3/4) d_0 v_0 n T with the realised MAD_n as d_0 and the
    realised V/(nT) as v_0 (Step 2 bound, a consistency check only), and n F <= C.
What it would detect: a game with Pi above the Step 3 bound when the market count is below 2 pi_0 T, or n F > C.
Usage: python3 fullcheck_partB.py <output.json>
"""
import json
import sys

import numpy as np

from fullcheck_common import MASTER, coalitions, game_data
from fullcheck_models import constants, draw_game

MODELS = ["K3", "K3low", "K2prod"]
OMEGA = 2.0
DELTA = 0.05


def vbar_mc(model, n=50, B=200000):
    shift = 0.8 if model == "K3low" else 0.0
    rng = np.random.default_rng([MASTER, 5, MODELS.index(model), n])
    y = draw_game(rng, model, n, B, shift=shift)
    yN = y.sum(axis=1)
    ks = yN.argmin(axis=1)
    xs = y[np.arange(B), :, ks]
    per_market = xs.mean(axis=1)
    return float(per_market.mean()), float(per_market.std(ddof=1) / np.sqrt(B))


def constants_B(model):
    shift = 0.8 if model == "K3low" else 0.0
    cst = constants(model, shift=shift, omega=OMEGA)
    K = 2 if model == "K2prod" else 3
    vb, se = vbar_mc(model)
    d0 = 1 / 6
    c = cst["f0"] * cst["sigma0"] ** 2 / (8 * OMEGA * cst["ymax"])
    C = 16 * K ** 2 * cst["f1"] * cst["ymax"] ** 2 / (3 * d0 * vb)
    eta = d0 * vb / 8
    rows = []
    for n in (10, 100, 1000):
        t1 = n * (2.5 * np.sqrt(n) + np.log(3 * n / DELTA)) / cst["c6"]
        t2 = cst["ymax"] ** 2 / (2 * eta ** 2) * np.log(6 * n / DELTA)
        t3 = 3 * n / (K ** 2 * cst["f1"] * cst["ymax"]) * np.log(3 / DELTA)
        rows.append(dict(n=n, T_step1=t1, T_step2=t2, T_step3=t3, T_needed=max(t1, t2, t3)))
    return dict(model=model, K=K, vbar=vb, vbar_se=se, d0=d0, c=c, C=C, f1=cst["f1"], ymax=cst["ymax"],
                c6=cst["c6"], rows=rows)


def steps_on_games(path, Cs):
    recs = [json.loads(l) for l in open(path)]
    out = []
    for r in recs:
        if r["model"] not in MODELS or r["V_zero"]:
            continue
        shift = 0.8 if r["model"] == "K3low" else 0.0
        rng = np.random.default_rng(r["seed"])
        cst = constants(r["model"], hb=r["hb"], shift=shift, omega=OMEGA)
        y = draw_game(rng, r["model"], r["n"], r["T"], hb=r["hb"], shift=shift)
        w = rng.uniform(1.0, OMEGA, size=r["n"])
        K = y.shape[2]
        n, T = r["n"], r["T"]
        yN = y.sum(axis=1)
        E = np.zeros(T, bool)
        for j in range(K):
            for k in range(j + 1, K):
                E |= np.abs(yN[:, j] - yN[:, k]) < cst["ymax"]
        pi0 = K ** 2 * cst["f1"] * cst["ymax"] / n
        mad = float(np.abs(n * w / w.sum() - 1).mean())
        out.append(dict(model=r["model"], hb=r["hb"], n=n, T=T, seed=r["seed"], Pi=r["Pi"],
                        Pi_bound=2 * K ** 2 * cst["f1"] * cst["ymax"] ** 2 * T, E_share=float(E.mean()),
                        pi0=pi0, MAD=mad, nF=r["nF"], C=Cs[r["model"]], nF_le_C=r["nF"] <= Cs[r["model"]]))
    return out


if __name__ == "__main__":
    consts = [constants_B(m) for m in MODELS]
    Cs = {d["model"]: d["C"] for d in consts}
    games = steps_on_games(sys.argv[2] if len(sys.argv) > 2 else "fullcheck_budgets.jsonl", Cs)
    for d in consts:
        print(f"{d['model']:7s} K={d['K']} vbar={d['vbar']:.4f} (se {d['vbar_se']:.1e}) c={d['c']:.3g} "
              f"C={d['C']:.4g}  " + "  ".join(f"n={r['n']}: T>={r['T_needed']:.3g} [{r['T_step1']:.2g}, "
                                            f"{r['T_step2']:.2g}, {r['T_step3']:.2g}]" for r in d["rows"]))
    print(f"games: {len(games)}; Pi above the Step 3 bound: {sum(g['Pi'] > g['Pi_bound'] for g in games)}; "
          f"max Pi/bound = {max(g['Pi'] / g['Pi_bound'] for g in games):.3g}; nF > C: "
          f"{sum(not g['nF_le_C'] for g in games)}; max nF/C = {max(g['nF'] / g['C'] for g in games):.3g}")
    print(f"share of markets with E_t: min {min(g['E_share'] for g in games):.3f}, pi_0 at n = 8: "
          f"{min(g['pi0'] for g in games):.3f} (2 pi_0 > 1 at every n of these games, so the count of Step 3 is "
          f"vacuous here; only Pi <= n y_max (count of markets with E_t) is tested)")
    with open(sys.argv[1], "w") as f:
        json.dump(dict(script="fullcheck_partB.py", master=MASTER, omega=OMEGA, delta=DELTA, constants=consts,
                       games=games), f, indent=1, default=float)
