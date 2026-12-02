"""Check of Proposition 23 (prop:blocks) (markets that depend on each other within blocks, Section 4.3).

Ventures of n = 10 members run D days of H = 8 hours. Within a day the hours share a day shock and an hour shock
(a_t = 0.8 day_d + 0.6 hour_t, standard normal parts, so each hour has a standard normal shock), and each member's
noise has a day part and an hour part (eps_it = 0.6 u_id + 0.8 e_it), so hours of one day depend strongly on each
other and days are independent. Types are uniform on [-0.3, 0.3].

For each venture it computes exactly, over all 2^n groups, the slack of every group at the market split
(Lemma 3 (lem:slack)), the cut constant rho(x*) = min slack / side over all proper groups, and reports
rho(x*) n / T. The proposition predicts that this ratio stays bounded below once D is of the order of n^{3/2},
whatever the dependence within a day. For contrast, the same is computed with H = 1 (independent markets, T = D), and for fading dependence
(Proposition 24 (prop:mixing)): shocks and every member's noise follow AR(1) processes across markets with coefficient
0.9 (standard normal marginals), so dependence decays geometrically with a memory of about ten markets.
Seeds: numpy.random.default_rng([20261019, 7, D, H, rep]) and, for AR(1), ([20261019, 8, T, rep]).
It also writes the medians over ten ventures for T = 40 to 5,120 markets in each setting to
../results/dependence.json and the macros of Figure R4 (fig:dependence) to ../theory/dependence-data.tex.
In the current version dependence.json also stores, per setting and T, the ten per-venture values ("ventures") and
a bootstrap standard error of each median ("median_se": 2,000 resamples of the ten ventures, seed
numpy.random.default_rng([20261019, 99, setting, T]) with setting 0 = independent, 1 = days, 2 = ar1, written into
"boot_seeds"). A median of ten ventures is a rough estimate; the standard error says how rough.
Version 2: VENTURES = 100 ventures per point (reps 0 to
99 of the same seed rule; the first ten are those of version 1, which reproduce), the bootstrap resamples the hundred,
and dependence.json carries the run's documentation under "run" (runmeta.py).
Run: python checks/check_blocks.py               (about two minutes)
     python checks/check_blocks.py --figure-only (only the figure data, about 90 seconds)
"""
import json
from pathlib import Path

import numpy as np

MASTER = 20261019
PHI = 0.9
ROOT = Path(__file__).resolve().parents[2]
N = 10
VERSION = 2
VENTURES = 100


def venture(D, H, rep):
    rng = np.random.default_rng([MASTER, 7, D, H, rep])
    T = D * H
    day = np.repeat(rng.standard_normal(D), H)
    a = 0.8 * day + 0.6 * rng.standard_normal(T) if H > 1 else rng.standard_normal(T)
    u = np.repeat(rng.standard_normal((D, N)), H, axis=0)
    eps = 0.6 * u + 0.8 * rng.standard_normal((T, N)) if H > 1 else rng.standard_normal((T, N))
    b = rng.uniform(-0.3, 0.3, N)
    return a[:, None] + b[None, :] + eps


def venture_ar(T, rep, phi=PHI):
    rng = np.random.default_rng([MASTER, 8, T, rep])
    s = np.sqrt(1 - phi ** 2)
    a = np.empty(T); e = np.empty((T, N))
    a[0] = rng.standard_normal(); e[0] = rng.standard_normal(N)
    for t in range(1, T):
        a[t] = phi * a[t - 1] + s * rng.standard_normal()
        e[t] = phi * e[t - 1] + s * rng.standard_normal(N)
    b = rng.uniform(-0.3, 0.3, N)
    return a[:, None] + b[None, :] + e


def rho_ratio(z):
    T, n = z.shape
    masks = np.arange(1, 2 ** n - 1)
    member = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
    ZS = member @ z.T
    ZN = z.sum(1)
    slack = (np.abs(ZS) * (ZS * ZN[None, :] < 0)).sum(1)
    size = member.sum(1)
    side = np.minimum(size, n - size)
    return (slack / side).min() * n / T


def main():
    for H in (8, 1):
        print(f"H = {H} hours per block" + (" (dependent within a day)" if H > 1 else " (independent markets)"))
        for D in (10, 40, 160, 640):
            r = [rho_ratio(venture(D, H, rep)) for rep in range(5)]
            print(f"  D = {D:4d} blocks, T = {D * H:5d}: rho(x*) n / T  min {min(r):.3f}  median {np.median(r):.3f}")
    print("AR(1) shocks and noises with coefficient 0.9 (fading dependence)")
    for T in (80, 320, 1280, 5120):
        r = [rho_ratio(venture_ar(T, rep)) for rep in range(5)]
        print(f"  T = {T:5d}: rho(x*) n / T  min {min(r):.3f}  median {np.median(r):.3f}")


def sig2(se):
    """Decimals that print a standard error with two significant digits."""
    import math
    if not se > 0:
        return 2
    d = 1 - math.floor(math.log10(abs(se)))
    if abs(float(f"{se:.{d}f}")) >= 10.0 ** (2 - d):
        d -= 1
    return max(0, d)


def figure_data():
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="venture rep of setting independent (D = T, H = 1) and days (D = T/8, H = 8): "
                               "default_rng([20261019, 7, D, H, rep]); ar1: default_rng([20261019, 8, T, rep]); "
                               "bootstrap of a median: default_rng([20261019, 99, setting, T]) (boot_seeds)",
                         repetitions=dict(ventures_per_point=VENTURES, settings=3, T_values=8, bootstrap=2000),
                         settings=dict(n=N, phi=PHI, method="exact over all 2^n groups"))
    Ts = (40, 80, 160, 320, 640, 1280, 2560, 5120)
    rows = {"independent": [], "days": [], "ar1": []}
    vals = {k: [] for k in rows}
    for T in Ts:
        vals["independent"].append([rho_ratio(venture(T, 1, rep)) for rep in range(VENTURES)])
        vals["days"].append([rho_ratio(venture(T // 8, 8, rep)) for rep in range(VENTURES)])
        vals["ar1"].append([rho_ratio(venture_ar(T, rep)) for rep in range(VENTURES)])
    for k in rows:
        rows[k] = [float(np.median(v)) for v in vals[k]]
    se, seeds = {}, {}
    for i, k in enumerate(rows):
        se[k], seeds[k] = [], []
        for T, v in zip(Ts, vals[k]):
            seed = [MASTER, 99, i, T]
            v = np.array(v)
            boot = np.median(v[np.random.default_rng(seed).integers(0, len(v), (2000, len(v)))], axis=1)
            se[k].append(float(boot.std(ddof=1)))
            seeds[k].append(seed)
    rec = {"n": N, "T": Ts, **rows, "ventures": {k: [[float(x) for x in v] for v in vals[k]] for k in rows},
           "ventures_per_point": VENTURES, "median_se": se, "boot": 2000, "boot_seeds": seeds,
           "se_rule": f"bootstrap standard error of the median of the {VENTURES} ventures, 2,000 resamples",
           "run": runmeta.public(runmeta.finish(meta))}
    with open(ROOT / "results" / "dependence.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    semax = max(max(v) for v in se.values())
    coords = lambda ys: " ".join(f"({T},{y:.4f})" for T, y in zip(Ts, ys))
    lines = ["% generated by code/checks/check_blocks.py -- do not edit by hand",
             f"\\newcommand{{\\depn}}{{{N}}}",
             f"\\newcommand{{\\depphi}}{{{PHI}}}",
             f"\\newcommand{{\\depindep}}{{{coords(rows['independent'])}}}",
             f"\\newcommand{{\\depdays}}{{{coords(rows['days'])}}}",
             f"\\newcommand{{\\depar}}{{{coords(rows['ar1'])}}}",
             f"\\newcommand{{\\depventures}}{{{VENTURES}}}",
             f"\\newcommand{{\\depsemax}}{{{semax:.{sig2(semax)}f}}}"]
    with open(ROOT / "theory" / "dependence-data.tex", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    if "--figure-only" not in sys.argv:
        main()
    figure_data()
