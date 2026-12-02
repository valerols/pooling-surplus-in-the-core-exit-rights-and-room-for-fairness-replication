r"""lower_band_check.py: numerical root of the lower-bound approach of Paper 1 (status item).

    python lower_band_check.py --table   threshold tables from results\glove_scan.jsonl (no solving, seconds)
                                          -> results\lower_band_threshold.txt
    python lower_band_check.py           small brute-force check of the band (n = 6, 8, 12, about a minute)
                                          -> results\lower_band_check.jsonl and results\lower_band_check.txt

The check computes, for each instance of the scan's generators (glove_scan.instance), with equal needs:
  F       the needs budget (brute force over all groups, nbcore.needs_budget_bruteforce)
  bound   min(1, 2 Pi / L), the upper bound of Theorem pivot
  a_xs    the secession threshold of the market split x*: min over groups S with x*(S) > p(S) of
          (x*(S) - v(S)) / (x*(S) - p(S)), a lower bound on F
  low     min(1, rho / max_i |p_i - x*_i|), with rho the minimum over the same groups of
          (x*(S) - v(S)) / min(|S|, n - |S|), the closed-form lower bound

Seeds: the ventures of glove_scan.instance, master seed 20261012; each line carries its seed. Version 2 (17 November
2026): each line also carries the run_id of its run, documented in results\lower_band_check.run.json (runmeta.py).
"""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"


def table():
    best = {}
    for line in open(RES / "glove_scan.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ok"):
            best[(r["model"], r["het"], r["T"], r["n"], r["k"])] = r
    recs = [r for r in best.values() if r["n"] >= 8]
    out = [f"Solved instances with n >= 8: {len(recs)}", ""]
    bins = [0, 1, 2, 4, 8, 16, 32, np.inf]
    for model in ("glove", "smooth"):
        out.append(f"{model}: by T/n^1.5   count  share F=0  median F/bound")
        for lo, hi in zip(bins[:-1], bins[1:]):
            g = [r for r in recs if r["model"] == model and lo <= r["T"] / r["n"] ** 1.5 < hi]
            if g:
                F = np.array([r["F"] for r in g]); b = np.array([r["bound_L"] for r in g])
                out.append(f"   [{lo:g}, {hi:g})   {len(g):5d}   {np.mean(F < 1e-9):6.2f}   {np.median(F / np.maximum(b, 1e-12)):6.2f}")
        out.append(f"{model}: share F=0 by n (rows) and T (columns), T/n^1.5 in brackets")
        for n in sorted({r["n"] for r in recs}):
            row = []
            for T in sorted({r["T"] for r in recs}):
                g = [r for r in recs if r["model"] == model and r["n"] == n and r["T"] == T]
                if g:
                    row.append(f"{np.mean([r['F'] < 1e-9 for r in g]):4.2f} ({T / n ** 1.5:5.1f})")
            out.append(f"   n={n:2d}  " + "   ".join(row))
        out.append("")
    (RES / "lower_band_threshold.txt").write_text("\n".join(out), newline="\n")
    print("\n".join(out))


VERSION = 2


def check():
    sys.path.insert(0, str(HERE))
    import runmeta
    from glove_scan import instance, instance_seed, SEED
    from nbcore import Game, all_values, needs_budget_bruteforce
    meta = runmeta.start(__file__, VERSION, master_seed=SEED,
                         seeds="glove_scan.instance: default_rng([SEED, model index, round(100 het), T, n, k])",
                         repetitions={"models": ["glove", "smooth"], "het": [0.6, 0.9], "T": [40, 160, 640, 2560],
                                      "n": [6, 8, 12], "reps": 3},
                         settings={"budget": "nbcore.needs_budget_bruteforce (all groups), HiGHS LP"})
    recs = []
    with open(RES / "lower_band_check.jsonl", "w", newline="\n") as f:
        for model, het, T, n, k in itertools.product(("glove", "smooth"), (0.6, 0.9), (40, 160, 640, 2560), (6, 8, 12), range(3)):
            g = Game(instance(model, het, T, n, k), g=1.0)
            if g.n < n:
                continue
            V = g.V; p = np.full(n, V / n); M, vals = all_values(g); xs = g.market_split()
            F = needs_budget_bruteforce(g, np.ones(n))
            Pi = g.marginal_contributions().sum() - V; L = np.abs(p - xs).sum()
            xS, pS = M @ xs, M @ p; iota = xS - vals; size = M.sum(1); kS = np.minimum(size, n - size)
            rich = xS > pS + 1e-9 * V
            a_xs = min(1.0, float((iota[rich] / (xS - pS)[rich]).min())) if rich.any() else 1.0
            rho = float((iota[rich] / kS[rich]).min()) if rich.any() else np.inf
            rec = dict(model=model, het=het, T=T, n=n, k=k, seed=instance_seed(model, het, T, n, k),
                       run_id=meta["run_id"], F=F, bound=min(1.0, 2 * Pi / L), a_xs=a_xs,
                       low=min(1.0, rho / np.abs(p - xs).max()))
            recs.append(rec); f.write(json.dumps(rec) + "\n"); f.flush()
    out = ["model     T   n  T/n^1.5  F=0  med F/bound  med a_xs/F  med low/F"]
    for key in sorted({(r["model"], r["T"], r["n"]) for r in recs}):
        g = [r for r in recs if (r["model"], r["T"], r["n"]) == key]
        F = np.array([r["F"] for r in g]); pos = F > 1e-9
        med = lambda x: f"{np.median(x):6.2f}" if len(x) else "     -"
        out.append(f"{key[0]:6s} {key[1]:5d} {key[2]:3d} {key[1] / key[2] ** 1.5:7.1f} {int((~pos).sum())}/{len(g)}"
                   f"   {med(F[pos] / np.array([r['bound'] for r in g])[pos])}     {med(np.array([r['a_xs'] for r in g])[pos] / F[pos])}"
                   f"     {med(np.array([r['low'] for r in g])[pos] / F[pos])}")
    (RES / "lower_band_check.txt").write_text("\n".join(out), newline="\n")
    runmeta.write_json(runmeta.sidecar(RES / "lower_band_check.jsonl"), runmeta.public(runmeta.finish(meta)))
    print("\n".join(out))


if __name__ == "__main__":
    table() if "--table" in sys.argv else check()
