"""usable_cut.py: numerical test of Theorem 2 of the note (the cut-constant certificate) on the ventures of usable_truth.py.

For each venture of truth.jsonl with n <= 15 (and n = 20 with --all) the script redraws it from its seed, enumerates
all groups and computes
  rho      = min over proper S of iota(S)/(n - |S|)                (the cut constant at the market split)
  F_cut    = n rho / (n rho + sum_i (g_i - rho)^+)                 (Theorem 2)
  r_cut    = F_cut L/(2 Pi),   r_simple = (n rho/Pi)/(1 + 2 n rho/L)   (the weaker closed form of Theorem 2)
  gamma    = rho/(T phi_n(n - 1))
and it builds the anchor and the mix of the proof and checks their stability against every group.
What the test would detect: a wrong sign or a wrong sum in the construction shows as a negative slack or as
F_cut > F in some venture. Writes cut.jsonl and cut_summary.txt. Deterministic given truth.jsonl.
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usable_core as c
from usable_truth import weights, TAUS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "tightness-usable-constants")


def one(d):
    n, T, tau = d["n"], d["T"], d["tau"]
    z = c.draw(n, T, tau, d["seed"])
    iota, xstar, V = c.tables(z)
    w = weights(n)
    g = V * w / w.sum() - xstar
    L = float(np.abs(g).sum())
    full = 2 ** n - 1
    sz = c.sizes(n)
    idx = np.arange(2 ** n)
    proper = (idx > 0) & (idx < full)
    rho = float((iota[proper] / (n - sz[proper])).min())
    Pi = float(sum(iota[full ^ (1 << i)] for i in range(n)))
    G = float(np.maximum(g - rho, 0).sum())
    F_cut = n * rho / (n * rho + G) if G > 0 else 1.0
    H = g >= rho
    if F_cut < 1:
        dy = np.where(H, rho, (1 - F_cut) * rho + F_cut * g)
        dr = np.where(H, (rho - F_cut * g) / (1 - F_cut), rho)
        slack_r = float((iota + c.subset_sums(dr))[proper].min())
        slack_y = float((iota + c.subset_sums(dy))[proper].min())
        sums = (float(dr.sum()), float(dy.sum()))
        mixerr = float(np.abs((1 - F_cut) * dr + F_cut * g - dy).max())
    else:
        slack_r = slack_y = 0.0; sums = (0.0, 0.0); mixerr = 0.0
    return dict(n=n, T=T, tau=tau, rep=d["rep"], seed=d["seed"], rho=rho, gamma=rho / (T * c.phi(n, n - 1, tau)),
                F_cut=F_cut, F=d["F"], r=d["r"], r_cut=F_cut * L / (2 * Pi), r_simple=(n * rho / Pi) / (1 + 2 * n * rho / L),
                n_rho_over_Pi=n * rho / Pi, Pi_over_mean=Pi / (T * n * c.phi(n, n - 1, tau)),
                L_over_mean=L / (T * c.hval(n, tau) * float(np.abs(w / w.sum() - 1 / n).sum())),
                min_slack_anchor=slack_r, min_slack_mix=slack_y, sum_dr=sums[0], sum_dy=sums[1], mix_identity_error=mixerr,
                scale=float(iota.max()))


def main():
    nmax = 20 if "--all" in sys.argv else 15
    recs = [json.loads(l) for l in open(os.path.join(OUT, "truth.jsonl"))]
    recs = [d for d in recs if d["n"] <= nmax]
    out = [one(d) for d in recs]
    with open(os.path.join(OUT, "cut.jsonl"), "w", newline="\n") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    worst_slack = min(min(o["min_slack_anchor"], o["min_slack_mix"]) / o["scale"] for o in out)
    worst_gap = max(o["F_cut"] - o["F"] for o in out)
    lines = ["usable_cut.py: test of Theorem 2 on %d ventures (n <= %d)." % (len(out), nmax),
             "least slack of the constructed anchor and mix over all groups and ventures, relative to max iota: %.3e" % worst_slack,
             "largest F_cut - F over the ventures: %.3e (must be <= 0 up to the solver tolerance)" % worst_gap,
             "largest |sum of displacements|: %.3e, largest error of the mix identity: %.3e" % (
                 max(max(abs(o["sum_dr"]), abs(o["sum_dy"])) for o in out), max(o["mix_identity_error"] for o in out)),
             "", "Means (standard errors):",
             "  tau   n     T reps |   r true        r_cut         r_simple      gamma=rho/(T phi(n-1))  n rho/Pi      Pi/mean        L/mean"]
    for tau in TAUS:
        for n in (10, 15, 20):
            for T in (2000, 4000, 8760):
                rs = [o for o in out if o["n"] == n and o["T"] == T and o["tau"] == tau]
                if not rs:
                    continue

                def ms(k):
                    x = np.array([o[k] for o in rs])
                    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))

                lines.append("%6.4f %3d %5d %4d | " % (tau, n, T, len(rs)) + "  ".join(
                    "%.3f (%.3f)" % ms(k) for k in ("r", "r_cut", "r_simple", "gamma", "n_rho_over_Pi", "Pi_over_mean", "L_over_mean")))
    with open(os.path.join(OUT, "cut_summary.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
