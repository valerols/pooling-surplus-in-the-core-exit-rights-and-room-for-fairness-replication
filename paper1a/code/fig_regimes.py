"""Figure 'regimes' (Theorem 10 (thm:G)): E[Pi/V] against the number of members in three kinds of random venture.

  degenerate     one production game with three resources and three products whose average resource vector ties two
                 optimal shadow-price systems (Theorem 10(c) (thm:G(c)): E[Pi/V] falls like n^(-1/2))
  nondegenerate  the same technology with an average at which one shadow-price system is strictly optimal
                 (Theorem 10(b) (thm:G(b)): Pi/V vanishes exponentially fast; no draw has Pi > 0 from about n = 50 on)
  markets        400 separate two-sided markets whose mean imbalances are spread around zero, as the hours of an
                 energy community (Theorem 10(e) (thm:G(e)): E[Pi/V] falls like 1/n)

The design is the one of tools/verify_rate.py (checks 2 and 3): technology A3, prices C3, members' resources drawn
uniformly around the mean, producers and consumers with bias uniform on [-0.6, 0.6] per market. Pi and V come from
the shadow-price formula of Lemma 2 (lem:vertex).

Seeds: every cell (regime, n) uses numpy.random.default_rng([20261012, regime, n]) with regime 0, 1, 2 as listed above,
and the market biases use default_rng([20261012, 9]). They are written into results/fig_regimes.json.

Run: python fig_regimes.py              (a few minutes)
     python fig_regimes.py --aggregate  (seconds: no simulation; reads results/fig_regimes.json, adds the summary of
                                         Monte Carlo standard errors and rewrites both outputs; the stored means and
                                         the constants degc and mktc must come out unchanged, or it stops)
Out: ../theory/fig-regimes-data.tex and ../results/fig_regimes.json

Standard errors. Every point stores its mean, its Monte Carlo standard error (sample standard
deviation over the square root of the draws) and its number of draws. The summary block adds, per regime, the largest
standard error relative to its mean over the plotted points; the standard error of mktc (a mean of n E[Pi/V] over the
sizes, so the square root of the sum of (n s.e.)^2 over the number of sizes); and a bootstrap standard error of degc
(a median of sqrt(n) E[Pi/V] over n >= 50): a parametric bootstrap that redraws each mean from a normal law with its
stored standard error, 2,000 replicates, seed default_rng([20261012, 10]) (master seed 20261012), written into the
summary.

Rewritten: the original fig_regimes.py was missing and its seeds were not recorded, so the numbers
differ from the first version by Monte Carlo noise. compare_old() prints the old and new values side by side.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

MASTER = 20261012
SIZES = [5, 10, 20, 50, 100, 200, 500, 1000, 2000]
DRAWS_GAME = 8000
DRAWS_MARKETS, T = 80, 400
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TEX = os.path.join(HERE, "..", "theory", "fig-regimes-data.tex")
OUT_JSON = os.path.join(HERE, "..", "results", "fig_regimes.json")

A3 = np.array([[1.0, 0.4, 0.7], [0.3, 1.0, 0.5], [0.6, 0.2, 1.0]])
C3 = np.array([1.0, 0.9, 1.1])


def dual_vertices(A, c):
    """Vertices of {y >= 0 : y^T A >= c} by enumerating bases."""
    m, k = A.shape
    rows = [(A[:, j], c[j]) for j in range(k)] + [(np.eye(m)[i], 0.0) for i in range(m)]
    out = []
    for comb in itertools.combinations(range(len(rows)), m):
        M = np.array([rows[q][0] for q in comb])
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        y = np.linalg.solve(M, np.array([rows[q][1] for q in comb]))
        if (y >= -1e-9).all() and (y @ A >= c - 1e-9).all() and not any(np.allclose(y, z) for z in out):
            out.append(np.maximum(y, 0))
    return np.array(out)


Y3 = dual_vertices(A3, C3)


def degenerate_mean():
    mu0 = np.array([0.5, 0.5, 0.5])
    o = np.argsort(Y3 @ mu0)
    u = Y3[o[1]] - Y3[o[0]]
    return np.clip(mu0 - (u @ mu0) / (u @ u) * u, 0.05, None)


MEANS = {"degenerate": degenerate_mean(), "nondegenerate": np.array([0.5, 0.65, 0.4])}


def pi_over_v(b):
    """Pi / V from Lemma 2 (lem:vertex) for members' resource vectors b (n x 3)."""
    B = b.sum(0)
    vals = Y3 @ B
    ys = Y3[vals.argmin()]
    D = Y3 - ys
    Pi = np.maximum(0.0, (b @ D.T - D @ B).max(1)).sum()
    return Pi / vals.min()


def game_cell(name, regime, n):
    rng = np.random.default_rng([MASTER, regime, n])
    mu = MEANS[name]
    r = np.array([pi_over_v(np.clip(mu + rng.uniform(-0.3, 0.3, (n, 3)) * mu.mean(), 0, None))
                  for _ in range(DRAWS_GAME)])
    return dict(mean=float(r.mean()), se=float(r.std(ddof=1) / np.sqrt(r.size)), positive=int((r > 1e-12).sum()),
                draws=DRAWS_GAME, seed=[MASTER, regime, n])


def market_cell(n, bias):
    rng = np.random.default_rng([MASTER, 2, n])
    vals = []
    for _ in range(DRAWS_MARKETS):
        prod = rng.random((n, T)) < 0.5
        size = rng.uniform(0.5, 1.5, (n, T))
        s = np.where(prod, size * (1 + bias), 0.0)
        d = np.where(~prod, size * (1 - bias), 0.0)
        S, Dm = s.sum(0), d.sum(0)
        V = np.minimum(S, Dm).sum()
        M = np.minimum(S, Dm)[None, :] - np.minimum(S[None, :] - s, Dm[None, :] - d)
        vals.append((M.sum() - V) / V)
    r = np.array(vals)
    return dict(mean=float(r.mean()), se=float(r.std(ddof=1) / np.sqrt(r.size)), positive=int((r > 1e-12).sum()),
                draws=DRAWS_MARKETS, seed=[MASTER, 2, n])


def run():
    bias = np.random.default_rng([MASTER, 9]).uniform(-0.6, 0.6, T)
    res = {"degenerate": {}, "nondegenerate": {}, "markets": {}, "bias_seed": [MASTER, 9], "T": T}
    for n in SIZES:
        res["degenerate"][n] = game_cell("degenerate", 0, n)
        res["nondegenerate"][n] = game_cell("nondegenerate", 1, n)
        res["markets"][n] = market_cell(n, bias)
        print(f"n={n:5d}  deg {res['degenerate'][n]['mean']:.3e}  nondeg {res['nondegenerate'][n]['mean']:.3e} "
              f"({res['nondegenerate'][n]['positive']} draws > 0)  markets {res['markets'][n]['mean']:.3e}", flush=True)
    big = [n for n in SIZES if n >= 50]
    res["degc"] = float(np.median([np.sqrt(n) * res["degenerate"][n]["mean"] for n in big]))
    res["mktc"] = float(np.mean([n * res["markets"][n]["mean"] for n in SIZES]))
    return res


DEGC_BOOT, DEGC_SEED = 2000, [MASTER, 10]


def summary(res):
    """Monte Carlo standard errors of what the figure prints, from the stored points (no simulation)."""
    big = [n for n in SIZES if n >= 50]
    rel = {name: max(res[name][n]["se"] / res[name][n]["mean"] for n in SIZES if res[name][n]["mean"] > 0)
           for name in ("degenerate", "nondegenerate", "markets")}
    mktc_se = float(np.sqrt(sum((n * res["markets"][n]["se"]) ** 2 for n in SIZES)) / len(SIZES))
    rng = np.random.default_rng(DEGC_SEED)
    m = np.array([res["degenerate"][n]["mean"] for n in big]); se = np.array([res["degenerate"][n]["se"] for n in big])
    boot = np.median(np.sqrt(big) * (m + se * rng.standard_normal((DEGC_BOOT, len(big)))), axis=1)
    return dict(max_rel_se={k: float(v) for k, v in rel.items()}, mktc_se=mktc_se, degc_se=float(boot.std(ddof=1)),
                degc_boot=DEGC_BOOT, degc_seed=DEGC_SEED, draws_game=DRAWS_GAME, draws_markets=DRAWS_MARKETS,
                se_rule="mean: sample standard deviation / sqrt(draws); mktc: propagated; degc: parametric bootstrap")


def tex(res):
    pts = lambda d: " ".join(f"({n},{d[n]['mean']:.6g})" for n in SIZES if d[n]["mean"] > 0)
    zero_from = next(n for i, n in enumerate(SIZES) if all(res["nondegenerate"][m]["positive"] == 0 for m in SIZES[i:]))
    return "\n".join([
        "% generated by fig_regimes.py; do not edit",
        f"\\newcommand{{\\figregdeg}}{{{pts(res['degenerate'])}}}",
        f"\\newcommand{{\\figregnondeg}}{{{pts(res['nondegenerate'])}}}",
        f"\\newcommand{{\\figregmkt}}{{{pts(res['markets'])}}}",
        f"\\newcommand{{\\figregdegc}}{{{res['degc']:.4g}}}",
        f"\\newcommand{{\\figregmktc}}{{{res['mktc']:.4g}}}",
        f"\\newcommand{{\\figregdraws}}{{{DRAWS_GAME:,}}}".replace(",", "{,}"),
        f"\\newcommand{{\\figregmktdraws}}{{{DRAWS_MARKETS}}}",
        f"\\newcommand{{\\figregT}}{{{T}}}",
        f"\\newcommand{{\\figregnondegzero}}{{{zero_from}}}",
        *[f"\\newcommand{{\\figreg{k}serel}}{{{100 * res['summary']['max_rel_se'][name]:.1f}}}"
          for k, name in (("deg", "degenerate"), ("nondeg", "nondegenerate"), ("mkt", "markets"))],
        f"\\newcommand{{\\figregdegcse}}{{{res['summary']['degc_se']:.2g}}}",
        f"\\newcommand{{\\figregmktcse}}{{{res['summary']['mktc_se']:.2g}}}"]) + "\n"


def compare_old(res, old_tex):
    """Print the stored figure data next to the new run, with Monte Carlo standard errors."""
    import re
    old = {k: dict((int(a), float(b)) for a, b in re.findall(r"\((\d+),([0-9.e+-]+)\)", v))
           for k, v in re.findall(r"\\newcommand\{\\figreg(deg|nondeg|mkt)\}\{([^}]*)\}", old_tex)}
    consts = dict(re.findall(r"\\newcommand\{\\figreg(degc|mktc)\}\{([^}]*)\}", old_tex))
    names = {"deg": "degenerate", "nondeg": "nondegenerate", "mkt": "markets"}
    for key, name in names.items():
        print(f"\n{name}:   n   old value     new value   (new s.e.)   difference in s.e.")
        for n in SIZES:
            new = res[name][n]
            o = old.get(key, {}).get(n)
            if o is None and new["mean"] == 0:
                continue
            z = (new["mean"] - o) / new["se"] if (o is not None and new["se"] > 0) else float("nan")
            print(f"   {n:5d}   {o if o is not None else float('nan'):11.4e}   {new['mean']:11.4e}   ({new['se']:.1e})   {z:+.1f}")
    print(f"\nconstants: degc old {consts.get('degc')} new {res['degc']:.4g};  mktc old {consts.get('mktc')} new {res['mktc']:.4g}")


def load_stored():
    """results/fig_regimes.json with the sizes as integers again."""
    res = json.load(open(OUT_JSON))
    for name in ("degenerate", "nondegenerate", "markets"):
        res[name] = {int(n): v for n, v in res[name].items()}
    return res


def main():
    if "--aggregate" in sys.argv:
        res = load_stored()
        big = [n for n in SIZES if n >= 50]
        degc = float(np.median([np.sqrt(n) * res["degenerate"][n]["mean"] for n in big]))
        mktc = float(np.mean([n * res["markets"][n]["mean"] for n in SIZES]))
        if (degc, mktc) != (res["degc"], res["mktc"]):
            sys.exit(f"stored constants not reproduced: degc {res['degc']!r} -> {degc!r}, mktc {res['mktc']!r} -> {mktc!r}")
    else:
        res = run()
        if "--compare" in sys.argv:
            compare_old(res, open(OUT_TEX).read())
            return
    res["summary"] = summary(res)
    print(json.dumps(res["summary"], indent=1))
    with open(OUT_TEX, "w", newline="\n") as fh:
        fh.write(tex(res))
    with open(OUT_JSON, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
