"""Pivot-limit check: the pivotal surplus per market, Pi/T, in large two-sided ventures (a simulation, not a proof).

  python checks/check_pivotlimit_pi.py              # about ten minutes; writes results/pivotlimit_pi_over_t.json and .txt
  python checks/check_pivotlimit_pi.py --aggregate  # seconds, no simulation: adds the repetitions and standard errors below
                                             # to the stored results/pivotlimit_pi_over_t.json; the stored means are kept

Model (Assumption 2 (ass:markets), gap one, no storage): z_it = a_t + b_i + eps_it, balance point a*_n = -mean(b).
Pi_t = sum_i iota_t(N - i) with iota_t(S) = |Z_t(S)| 1{Z_t(S) Z_t(N) < 0} (Lemma 3 (lem:slack)).

Part 1, equal types, Gaussian shocks and noise: Proposition 19 (prop:isolation-exact) gives E Pi_t = c0 kappa_{n-1} exactly, with
  c0 = f(a*) sigma^2 / 2 and kappa_s = 2 / (sqrt(1 + r/s) + sqrt(1 + r/n)), r = sigma^2 / tau^2.
Part 2, heterogeneous types and non-Gaussian noise and shocks: the claimed limit is
  E Pi_t -> f(a*) (sigma_bar^2 + s_b^2) / 2, s_b^2 = mean (b_i - mean b)^2, sigma_bar^2 = mean sigma_i^2.
Means use the conditional expectation over the shock given the noises (Lemma 4 (lem:shock)), computed in closed form from the
shock's cdf F and partial mean G(x) = int_{-inf}^x a f(a) da, averaged over noise draws (Rao-Blackwell). The variance
of Pi_t is estimated from raw simulation (shock and noise drawn), with standard errors from batches, and its growth in
n is summarized by a log-log slope (the author's check: the Y_i share the shock, so O(n) must be seen, not assumed).

Repetitions and standard errors. Every row stores the Monte Carlo standard error of its mean (sample
standard deviation of the conditional means over the square root of the noise draws), of its variance (from 20
batches) and of the slope (weighted least squares). The record also holds the repetitions (DRAWS noise draws per n
for the mean, RAW_MARKETS raw markets per n in BATCHES batches for the variance), the ratio mean/target with its
standard error (the target is exact, so s.e./target), Var/n with its standard error, and a summary of the ranges the
paper's remark prints. All draws come from one generator default_rng(20261028), in the order of the code.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

SEED = 20261028
DRAWS, RAW_MARKETS, BATCHES = 200_000, 400_000, 20
OUT = Path(__file__).resolve().parents[2] / "results"


def gauss_shock(tau):
    F = lambda x: norm.cdf(x / tau)
    G = lambda x: -tau * norm.pdf(x / tau)
    return (lambda rng, m: rng.normal(0, tau, m)), F, G, norm.pdf(0) / tau


def laplace_shock(scale, loc):
    """Laplace(loc, scale), so a* = 0 is off its centre and f is continuous but not symmetric about a*."""
    def F(x):
        y = (x - loc) / scale
        return np.where(y < 0, 0.5 * np.exp(np.minimum(y, 0)), 1 - 0.5 * np.exp(-np.maximum(y, 0)))
    def G(x):
        y = (x - loc) / scale
        neg = 0.5 * np.exp(np.minimum(y, 0)) * (x - scale)
        pos_total = loc
        pos = pos_total - 0.5 * np.exp(-np.maximum(y, 0)) * (x + scale)
        return np.where(y < 0, neg, pos)
    f0 = math.exp(-abs(0 - loc) / scale) / (2 * scale)
    return (lambda rng, m: rng.laplace(loc, scale, m)), F, G, f0


NOISES = {
    "gauss": lambda rng, shape: rng.normal(size=shape),
    "laplace": lambda rng, shape: rng.laplace(0, 1 / math.sqrt(2), shape),
    "uniform": lambda rng, shape: rng.uniform(-math.sqrt(3), math.sqrt(3), shape),
    "skewed": lambda rng, shape: rng.exponential(1.0, shape) - 1.0,
}


def cond_mean_pi(w, F, G):
    """E[Pi_t | noises] = sum_i (n-1) int_{I_i} |a - a_{-i}| f(a) da, I_i between a_{-i} and a_N (rows = draws)."""
    m, n = w.shape
    W = w.sum(1, keepdims=True)
    aN = -W / n
    ami = -(W - w) / (n - 1)
    lo, hi = np.minimum(ami, aN), np.maximum(ami, aN)
    mass = F(hi) - F(lo)
    first = G(hi) - G(lo)
    val = np.where(ami <= aN, first - ami * mass, ami * mass - first)
    return (n - 1) * val.sum(1)


def raw_pi(a, w):
    n = w.shape[1]
    z = a[:, None] + w
    ZN = z.sum(1, keepdims=True)
    Zmi = ZN - z
    return (np.abs(Zmi) * (Zmi * ZN < 0)).sum(1)


def run(rng, n, shock, noise, sigmas, b, draws, raw_markets):
    sample, F, G, f0 = shock
    eps = NOISES[noise](rng, (draws, n)) * sigmas[None, :]
    cm = cond_mean_pi(b[None, :] + eps, F, G)
    mean, se = cm.mean(), cm.std(ddof=1) / math.sqrt(draws)
    batches = []
    for _ in range(BATCHES):
        mb = raw_markets // BATCHES
        a = sample(rng, mb)
        w = b[None, :] + NOISES[noise](rng, (mb, n)) * sigmas[None, :]
        batches.append(raw_pi(a, w))
    allp = np.concatenate(batches)
    var = allp.var(ddof=1)
    var_se = np.array([x.var(ddof=1) for x in batches]).std(ddof=1) / math.sqrt(len(batches))
    sb2 = ((b - b.mean()) ** 2).mean()
    target = f0 * ((sigmas ** 2).mean() + sb2) / 2
    return dict(n=n, mean=mean, se=se, target=target, var=var, var_se=var_se)


def slope(rows):
    x = np.log([r["n"] for r in rows]); y = np.log([r["var"] for r in rows])
    wts = np.array([(r["var"] / max(r["var_se"], 1e-12)) ** 2 for r in rows])
    X = np.c_[np.ones_like(x), x]
    Wm = np.diag(wts)
    cov = np.linalg.inv(X.T @ Wm @ X)
    beta = cov @ X.T @ Wm @ y
    return float(beta[1]), float(math.sqrt(cov[1, 1]))


def main():
    rng = np.random.default_rng(SEED)
    sizes = [5, 10, 20, 40, 80, 160]
    draws, raw_markets = DRAWS, RAW_MARKETS
    out, lines = {}, []

    tau, sigma = 1.0, 0.5
    shock = gauss_shock(tau)
    r = sigma ** 2 / tau ** 2
    c0 = shock[3] * sigma ** 2 / 2
    rows = []
    for n in sizes:
        res = run(rng, n, shock, "gauss", np.full(n, sigma), np.zeros(n), draws, raw_markets)
        kappa = 2 / (math.sqrt(1 + r / (n - 1)) + math.sqrt(1 + r / n))
        res["exact"] = c0 * kappa
        rows.append(res)
    out["part1"] = dict(c0=c0, rows=rows, slope=slope(rows))
    lines.append(f"Part 1: equal types, Gaussian (tau = {tau}, sigma = {sigma}); exact E Pi_t = c0 kappa_(n-1), c0 = {c0:.5f}")
    lines.append(f"{'n':>5} {'E Pi_t (sim)':>14} {'se':>8} {'exact':>9} {'z':>6} {'Var Pi_t':>10} {'Var/n':>8}")
    for x in rows:
        lines.append(f"{x['n']:5d} {x['mean']:14.5f} {x['se']:8.5f} {x['exact']:9.5f} {(x['mean'] - x['exact']) / x['se']:6.2f} {x['var']:10.4f} {x['var'] / x['n']:8.4f}")
    s, sse = out["part1"]["slope"]
    lines.append(f"  log-log slope of Var Pi_t in n: {s:.3f} (se {sse:.3f})")

    cases = [("gauss", gauss_shock(1.0)), ("laplace", laplace_shock(0.8, 0.3)),
             ("uniform", laplace_shock(0.8, 0.3)), ("skewed", gauss_shock(1.0))]
    out["part2"] = {}
    for noise, shock in cases:
        rows = []
        for n in sizes:
            u = (np.arange(n) + 0.5) / n
            b = 0.6 * (2 * u - 1)
            sigmas = 0.3 + 0.4 * np.sin(np.pi * u)
            rows.append(run(rng, n, shock, noise, sigmas, b, draws, raw_markets))
        key = f"{noise}-noise"
        out["part2"][key] = dict(rows=rows, slope=slope(rows))
        lines.append("")
        lines.append(f"Part 2: noise {noise}, heterogeneous types and variances; target f(a*)(sigma_bar^2 + s_b^2)/2 (finite-n moments)")
        lines.append(f"{'n':>5} {'E Pi_t (sim)':>14} {'se':>8} {'target':>9} {'ratio':>7} {'Var Pi_t':>10} {'Var/n':>8}")
        for x in rows:
            lines.append(f"{x['n']:5d} {x['mean']:14.5f} {x['se']:8.5f} {x['target']:9.5f} {x['mean'] / x['target']:7.4f} {x['var']:10.4f} {x['var'] / x['n']:8.4f}")
        s, sse = out["part2"][key]["slope"]
        lines.append(f"  log-log slope of Var Pi_t in n: {s:.3f} (se {sse:.3f})")
    lines.append("")
    lines.append(f"seed {SEED}; {draws} noise draws per n for the mean (conditional expectation over the shock), "
                 f"{raw_markets} raw markets per n for the variance. A simulation: evidence, not proof.")
    OUT.mkdir(exist_ok=True)
    add_standard_errors(out)
    with open(OUT / "pivotlimit_pi_over_t.json", "w", newline="\n") as fh:
        fh.write(json.dumps(out, indent=1))
    with open(OUT / "pivotlimit_pi_over_t.txt", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def add_standard_errors(out):
    """Repetitions, ratio to the target and Var/n with their standard errors, and the ranges the remark prints."""
    allrows = [("part1", r) for r in out["part1"]["rows"]] + \
              [(k, r) for k, v in out["part2"].items() for r in v["rows"]]
    for _, r in allrows:
        tgt = r.get("exact", r["target"])
        r.update(draws=DRAWS, raw_markets=RAW_MARKETS, batches=BATCHES, ratio=r["mean"] / tgt, ratio_se=r["se"] / tgt,
                 z=(r["mean"] - tgt) / r["se"], var_over_n=r["var"] / r["n"], var_over_n_se=r["var_se"] / r["n"])
    p2 = [r for _, r in allrows if _ != "part1"]
    at = lambda n: [r for r in p2 if r["n"] == n]
    rng_of = lambda rows, key: [min(r[key] for r in rows), max(r[key] for r in rows)]
    slopes = [out["part1"]["slope"]] + [v["slope"] for v in out["part2"].values()]
    out["summary"] = dict(
        seed=SEED, draws=DRAWS, raw_markets=RAW_MARKETS, batches=BATCHES,
        part1_max_abs_z=max(abs(r["z"]) for _, r in allrows if _ == "part1"),
        ratio_n5=rng_of(at(5), "ratio"), ratio_n5_max_se=max(r["ratio_se"] for r in at(5)),
        ratio_n160=rng_of(at(160), "ratio"), ratio_n160_max_se=max(r["ratio_se"] for r in at(160)),
        var_over_n=rng_of([r for _, r in allrows], "var_over_n"),
        var_over_n_max_se=max(r["var_over_n_se"] for _, r in allrows),
        slope_range=[min(s for s, _ in slopes), max(s for s, _ in slopes)], slope_max_se=max(se for _, se in slopes),
        rule="mean: s.d. of conditional means / sqrt(draws); variance: s.d. over batches / sqrt(batches); ratio: "
             "s.e. / exact target; slope: weighted least squares")
    return out


if __name__ == "__main__":
    if "--aggregate" in sys.argv:
        path = OUT / "pivotlimit_pi_over_t.json"
        stored = json.loads(path.read_text())
        means = [r["mean"] for r in stored["part1"]["rows"]] + [r["mean"] for v in stored["part2"].values() for r in v["rows"]]
        out = add_standard_errors(stored)
        assert means == [r["mean"] for r in out["part1"]["rows"]] + [r["mean"] for v in out["part2"].values() for r in v["rows"]]
        with open(path, "w", newline="\n") as fh:
            fh.write(json.dumps(out, indent=1))
        print(json.dumps(out["summary"], indent=1))
    else:
        main()
