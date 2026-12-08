"""Checks for Proposition 31 (prop:mirrorhet), case (i) (uneven variances in the converse), Section 4.3 and Appendix
Section D.2.1 (app:mirror). Case (ii), normal variance mixtures, and the other new inequalities are checked in check_mixture.py.

Model: z_it = a_t + b_i + s_t eps_it, eps_it ~ N(0, sigma_i^2) with sigma_i^2 in [S0, S1], market scales s_t > 0,
types b_i in [-BETA, BETA]. Members are paired by type, U is the family of cuts that split every pair, and
U' = {u in U : |eta_u| <= 1/2} with eta_u = sum_i u_i sigma_i^2 / sum_i sigma_i^2, the same in every market here.

1. The inequalities behind the third bound of Step 3 of the proof, on random grids:
   (a) P2(lam k, r) <= lam^2 P2(k, r) for lam >= 1 (scaling of a unimodal density);
   (b) d/dk P2(k, r) <= 4 phi(k);
   (c) P2(k, r) >= P(k)^2 (Sidak).
2. The second moment over U' given the shocks, the scales and the grand coalition's noise sums, by Monte Carlo over pairs of
   sampled cuts with exact bivariate normal probabilities (shifted, unequal intervals), at T/n^{3/2} = 0.1 and 0.2 for
   n = 100 and 200, below 0.30, where the family of cuts that split every pair has its first-moment threshold. It is
   compared with the same Monte Carlo for equal variances, no scales and equal types, and with the exact ratio for that
   case over the overlaps of the family.

Seeds: default_rng([20261019, 7, part, n, round(100 * T/n^1.5), rep]); written into the output. Part 2 draws
repetitions rep = 0, ..., DRAWS - 1 per cell and per column (the uneven-noise and the equal-noise Monte Carlo share the
seed of a repetition, as before).
Run: python checks/check_mirror_het.py [--workers K] [--tex-out FILE]   (about 18 CPU-minutes; 5 minutes on 4 workers)
     python checks/check_mirror_het.py --tex-only [--tex-out FILE]   (the macros from the existing record, no draws;
    , the draws and the macros unchanged)
Out: ../results/mirror_het.json (with the run's documentation under "run", runmeta.py) and
     ../theory/mirror-het-data.tex (macros, do not edit by hand; --tex-out writes them elsewhere)

Version 2: DRAWS = 20 draws per cell (reps 0 to 19; the
first four are the draws of version 1, which reproduce), and the table gives per cell and column the mean of 1/Q over
the draws with its Monte Carlo standard error (sample standard deviation over the square root of the draws, two
significant digits, the mean to the same decimal) and the number of draws, in place of the median of four. The run is
resumable: every finished draw is appended at once to ../results/mirror_het.partial.jsonl, a restart of the same
command skips the draws already there, and the file is removed once mirror_het.json is written.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import special

ROOT = Path(__file__).resolve().parents[2]
MASTER = 20261019
VERSION = 2
DRAWS = 20
CELLS = [(n, ratio) for n in (100, 200) for ratio in (0.1, 0.2)]
KINDS = ("het", "equal_mc", "equal")
S0, S1, BETA, SCALE_SD, SCALE_MIN = 0.5, 1.5, 0.3, 0.4, 0.3
XG, WG = np.polynomial.legendre.leggauss(96)
phi = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
Pabs = lambda k: special.erf(np.asarray(k) / math.sqrt(2))


def p2(k1, k2, r, d1=0.0, d2=0.0):
    """P(|X1 + d1| <= k1, |X2 + d2| <= k2) for standard normals with correlation r (vectorized over markets)."""
    k1, k2, d1, d2 = np.broadcast_arrays(*map(np.asarray, (k1, k2, d1, d2)))
    s = math.sqrt(max(1 - r * r, 1e-300))
    lo, hi = np.maximum(-k1 - d1, -12.0), np.minimum(k1 - d1, 12.0)
    hi = np.maximum(hi, lo)
    x = 0.5 * (hi - lo)[..., None] * (XG + 1) + lo[..., None]
    w = 0.5 * (hi - lo)[..., None] * WG
    inner = special.ndtr((k2[..., None] - d2[..., None] - r * x) / s) - special.ndtr((-k2[..., None] - d2[..., None] - r * x) / s)
    return np.sum(w * phi(x) * inner, axis=-1)


def inequalities():
    rng = np.random.default_rng([MASTER, 7, 1])
    worst = dict(scaling=-np.inf, deriv=-np.inf, sidak=-np.inf)
    for _ in range(3000):
        k, r, lam = rng.uniform(0.01, 5), rng.uniform(-0.99, 0.99), rng.uniform(1, 1.5)
        a, b = p2(k * lam, k * lam, r), lam ** 2 * p2(k, k, r)
        worst["scaling"] = max(worst["scaling"], float(a - b))
        h = 1e-6
        dk = (p2(k + h, k + h, r) - p2(k - h, k - h, r)) / (2 * h)
        worst["deriv"] = max(worst["deriv"], float(dk - 4 * phi(k)))
        worst["sidak"] = max(worst["sidak"], float(Pabs(k) ** 2 - p2(k, k, r)))
    return worst


def het_ratio(n, ratio, rep, M=110, uneven=True):
    rng = np.random.default_rng([MASTER, 7, 2, n, round(100 * ratio), rep])
    s0, s1, beta, ssd = (S0, S1, BETA, SCALE_SD) if uneven else (1.0, 1.0, 0.0, 0.0)
    T = int(round(ratio * n ** 1.5))
    b = np.sort(rng.uniform(-beta, beta, n))
    sig2 = rng.uniform(s0, s1, n)
    sbar = math.sqrt(sig2.mean())
    a = rng.standard_normal(T)
    s = np.maximum(np.exp(ssd * rng.standard_normal(T)), SCALE_MIN)
    x = rng.standard_normal(T)
    R = n * a + b.sum() + s * sbar * math.sqrt(n) * x
    kap = np.abs(R) / (s * sbar * math.sqrt(n))
    dif, w = sig2[1::2] - sig2[0::2], sig2[0::2] + sig2[1::2]
    cuts = []
    while len(cuts) < M:
        uk = rng.choice([-1, 1], n // 2)
        if abs(uk @ dif) <= 0.5 * sig2.sum():
            cuts.append(uk)
    cuts = np.array(cuts)
    nb = sig2.sum()
    eta = cuts @ dif / nb
    delta = cuts @ (b[1::2] - b[0::2])
    lnP, kk, dd = [], [], []
    for m in range(M):
        k_u = kap / math.sqrt(1 - eta[m] ** 2)
        d_u = (delta[m] / (s * sbar * math.sqrt(n)) + eta[m] * x) / math.sqrt(1 - eta[m] ** 2)
        lo, hi = special.ndtr(-k_u - d_u), special.ndtr(k_u - d_u)
        lnP.append(float(np.sum(np.log(hi - lo))))
        kk.append(k_u)
        dd.append(d_u)
    lnP = np.array(lnP)
    ln_first = special.logsumexp(lnP) - math.log(M)
    pair_terms = []
    for m1 in range(M):
        for m2 in range(m1 + 1, M):
            rw = float((cuts[m1] * cuts[m2]) @ w) / nb
            r = (rw - eta[m1] * eta[m2]) / math.sqrt((1 - eta[m1] ** 2) * (1 - eta[m2] ** 2))
            pair_terms.append(float(np.sum(np.log(p2(kk[m1], kk[m2], r, dd[m1], dd[m2])))))
    ln_second = special.logsumexp(pair_terms) - math.log(len(pair_terms))
    return dict(n=n, ratio=ratio, rep=rep, T=T, M=M, seed=[MASTER, 7, 2, n, round(100 * ratio), rep],
                lnQ=float(ln_second - 2 * ln_first))


def equal_ratio(n, ratio, rep):
    """The same ratio with equal variances, no scales and equal types, exact over the overlaps of halvings of pairs."""
    rng = np.random.default_rng([MASTER, 7, 3, n, round(100 * ratio), rep])
    T = int(round(ratio * n ** 1.5))
    R = n * rng.standard_normal(T) + math.sqrt(n) * rng.standard_normal(T)
    kap = np.abs(R) / math.sqrt(n)
    lnp = np.log(Pabs(kap))
    h = n // 2
    js = np.arange(h + 1)
    lnPj = special.gammaln(h + 1) - special.gammaln(js + 1) - special.gammaln(h - js + 1) - h * math.log(2)
    rho = (2 * js - h) / h
    Psi = np.array([float(np.sum(np.log(p2(kap, kap, rr)) - 2 * lnp)) if abs(rr) < 1 else float(-np.sum(lnp))
                    for rr in rho])
    return float(special.logsumexp(lnPj + Psi))


def draw(task):
    """One repetition of one column of one cell (run in a worker process)."""
    import time
    kind, n, ratio, rep = task
    t0 = time.perf_counter()
    if kind == "het":
        r = het_ratio(n, ratio, rep)
    elif kind == "equal_mc":
        r = het_ratio(n, ratio, rep, uneven=False)
    else:
        r = dict(n=n, ratio=ratio, rep=rep, T=int(round(ratio * n ** 1.5)),
                 seed=[MASTER, 7, 3, n, round(100 * ratio), rep], lnQ=equal_ratio(n, ratio, rep))
    r["kind"] = kind
    r["seconds"] = round(time.perf_counter() - t0, 3)
    return r


def sig2(se):
    """Decimals that print a standard error with two significant digits."""
    if not se > 0:
        return 2
    d = 1 - math.floor(math.log10(abs(se)))
    if abs(float(f"{se:.{d}f}")) >= 10.0 ** (2 - d):
        d -= 1
    return max(0, d)


def macros(rows):
    """The macros of mirror-het-data.tex from the rows of a version-2 record."""
    mac = {}
    for r in rows:
        tag = {100: "a", 200: "b"}[r["n"]] + {0.1: "low", 0.2: "high"}[r["ratio"]]
        for name, k in (("hetpz", "het"), ("eqpz", "equal"), ("mcpz", "equal_mc")):
            d = sig2(r["invQ_se"][k])
            mac[name + tag] = f"{r['invQ_mean'][k]:.{d}f}"
            mac[name + tag + "se"] = f"{r['invQ_se'][k]:.{d}f}"
    mac["hetpzdraws"] = str(min(r["draws"] for r in rows))
    mac["hetvarlo"], mac["hetvarhi"] = "%.1f" % S0, "%.1f" % S1
    mac["hetscalesd"] = "%.1f" % SCALE_SD
    mac["hetbeta"] = "%.1f" % BETA
    mac["hetscalemin"] = "%.1f" % SCALE_MIN
    from scipy import integrate
    J1 = 2 * (integrate.quad(lambda y: -math.log(float(Pabs(y))), 0, 1, points=[1e-8, 1e-4, 1e-2])[0]
              + integrate.quad(lambda y: -math.log(float(Pabs(y))), 1, 40)[0])
    mac["pairthr"] = "%.2f" % (math.log(2) / (2 * J1 / math.sqrt(2 * math.pi)))
    return mac


def write_tex(mac, path):
    with open(path, "w", newline="\n") as fh:
        fh.write("% generated by code/checks/check_mirror_het.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print("macros:", mac)


def main():
    import multiprocessing as mp
    import os
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    import runmeta
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else (os.cpu_count() or 1)
    tex = Path(args[args.index("--tex-out") + 1]) if "--tex-out" in args else ROOT / "theory" / "mirror-het-data.tex"
    if "--tex-only" in args:
        write_tex(macros(json.loads((ROOT / "results" / "mirror_het.json").read_text(encoding="utf-8"))["ratios"]), tex)
        return
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="part 1: default_rng([20261019, 7, 1]); part 2, draw rep of cell (n, T/n^1.5): uneven "
                               "noise and equal-noise Monte Carlo default_rng([20261019, 7, 2, n, round(100 T/n^1.5), "
                               "rep]), equal noise exact default_rng([20261019, 7, 3, n, round(100 T/n^1.5), rep]); "
                               "each draw's field seed",
                         repetitions=dict(draws_per_cell=DRAWS, cells=[f"n={n} T/n^1.5={r}" for n, r in CELLS],
                                          columns=list(KINDS), pairs_of_cuts_M=110, inequality_grid=3000),
                         settings=dict(workers=workers, quadrature="Gauss-Legendre, 96 nodes"))
    worst = inequalities()
    print(f"1. (a) scaling {worst['scaling']:.2e} (<= 0), (b) derivative {worst['deriv']:.2e} (<= 0), "
          f"(c) Sidak {worst['sidak']:.2e} (<= 0)")
    assert worst["scaling"] <= 1e-9 and worst["deriv"] <= 1e-6 and worst["sidak"] <= 1e-9
    part = ROOT / "results" / "mirror_het.partial.jsonl"
    done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done[(r["kind"], r["n"], r["ratio"], r["rep"])] = r
    tasks = [(k, n, ratio, rep) for n, ratio in CELLS for rep in range(DRAWS) for k in KINDS
             if (k, n, ratio, rep) not in done]
    tasks.sort(key=lambda t: -t[1] * t[2])
    print(f"2. {len(tasks)} draws to compute ({len(done)} already in {part.name}), {workers} workers", flush=True)
    with mp.Pool(workers) as pool, open(part, "a", newline="\n", encoding="utf-8") as fh:
        for i, r in enumerate(pool.imap_unordered(draw, tasks), 1):
            r["run_id"] = meta["run_id"]
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            done[(r["kind"], r["n"], r["ratio"], r["rep"])] = r
            print(f"   [{i}/{len(tasks)}] {r['kind']} n = {r['n']} T/n^1.5 = {r['ratio']} rep {r['rep']}: "
                  f"1/Q = {math.exp(-r['lnQ']):.3f} ({r['seconds']:.1f} s)", flush=True)
    rows = []
    for n, ratio in CELLS:
        get = lambda k: [done[(k, n, ratio, rep)] for rep in range(DRAWS)]
        row = dict(n=n, ratio=ratio, draws=DRAWS, het=[d["lnQ"] for d in get("het")],
                   equal_mc=[d["lnQ"] for d in get("equal_mc")], equal=[d["lnQ"] for d in get("equal")],
                   het_rows=[{k: d[k] for k in ("n", "ratio", "rep", "T", "M", "seed", "lnQ")} for d in get("het")],
                   equal_mc_seeds=[d["seed"] for d in get("equal_mc")], equal_seeds=[d["seed"] for d in get("equal")])
        row["invQ_mean"], row["invQ_se"] = {}, {}
        for k in KINDS:
            v = np.exp(-np.array(row[k]))
            row["invQ_mean"][k] = float(v.mean())
            row["invQ_se"][k] = float(v.std(ddof=1) / math.sqrt(len(v)))
        rows.append(row)
        print(f"2. n = {n}, T/n^1.5 = {ratio}: mean 1/Q (s.e.) over {DRAWS} draws: uneven noise "
              f"{row['invQ_mean']['het']:.3f} ({row['invQ_se']['het']:.3f}), equal noise by the same Monte Carlo "
              f"{row['invQ_mean']['equal_mc']:.3f} ({row['invQ_se']['equal_mc']:.3f}), equal noise exact "
              f"{row['invQ_mean']['equal']:.3f} ({row['invQ_se']['equal']:.3f})", flush=True)
    runmeta.finish(meta, sessions=sorted({d.get("run_id") for d in done.values()} - {None}),
                   draw_seconds_total=round(sum(d["seconds"] for d in done.values()), 1))
    out = dict(inequalities=worst, ratios=rows,
               model=dict(S0=S0, S1=S1, BETA=BETA, SCALE_SD=SCALE_SD, SCALE_MIN=SCALE_MIN),
               se_rule="mean of 1/Q over the draws; standard error = sample standard deviation / sqrt(draws)",
               run=runmeta.public(meta))
    runmeta.write_json(ROOT / "results" / "mirror_het.json", out)
    part.unlink()
    write_tex(macros(rows), tex)


if __name__ == "__main__":
    main()
