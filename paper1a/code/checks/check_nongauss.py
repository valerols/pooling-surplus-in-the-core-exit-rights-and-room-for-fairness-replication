"""Checks for Proposition 32 (prop:mirrorgen) (the converse for noise of any shape), Section 4.3 and Appendix D.3 (app:mirror).

Model: equal types, z_it = a_t + eps_it with a_t standard normal and eps_it independent with mean 0 and variance 1,
either uniform on [-sqrt 3, sqrt 3] (bounded support) or centred exponential, eps = X - 1 with X ~ Exp(1) (skewed).
Members are paired, M_k = eps_{2k-1} + eps_{2k} and D_k = eps_{2k} - eps_{2k-1}. For both laws, D_k given M_k is
uniform on [-h_k, h_k], with h_k = 2 sqrt 3 - |M_k| (uniform) and h_k = M_k + 2 (exponential), so everything given the
pair sums is computed exactly from the characteristic functions prod_k sin(h_k t)/(h_k t) by numerical inversion.
Given the pair sums and the shocks, one cut that splits every pair mirrors the venture in market t when |P + Q| <= |R_t|
and two such cuts do when |P| + |Q| <= |R_t|, where P and Q sum the differences over the pairs on which the two cuts
agree and disagree (Step 2 of the proof).

1. Numerics and the lemma.
   (a) The inversion formulas reproduce the normal values P(kappa) and P2(kappa, rho) to machine precision when the
       characteristic functions are normal.
   (b) |lambda| <= 2 L^(2/3) (Lemma 42 (lem:edgeworth)) on the pair sums of random markets.
   (c) The symmetric Edgeworth expansion: sup_x |Pr(Y <= x) - Phi(x) + lambda He_3(x) phi(x)/24| divided by L stays
       bounded as n grows (Lemma 42(a) (lem:edgeworth(a))), and is compared with the plain normal error sup_x |F - Phi|.
2. The error of the normal approximation summed over the markets, sum_t [ln pi_t - ln P(kappa_t)] and the average over
   pairs of cuts of sum_t [ln pi2_t - 2 ln pi_t - psi(kappa_t, rho_t)], with rho_t the overlap weighted by the
   conditional variances, for n = 50, 100, 200 and 400 at T = 0.2 n^{3/2}. The proof bounds both by O(tau), uniformly
   in n, although the number of markets near balance grows like n.
3. The Paley-Zygmund bound 1/Q given the shocks and the pair sums, by Monte Carlo over 400 pairs of cuts, for
   n = 100 and 200 at T/n^{3/2} = 0.1 and 0.2, PZ_DRAWS = 20 draws per cell (Table R7 (tab:mirrorhet)).

Seeds: default_rng([20261019, 12, part, law, n, round(100 * T/n^1.5), rep]); written into the output.
Run: python checks/check_nongauss.py [--workers K] [--tex-out FILE]   (about 75 CPU-minutes; 20 minutes on 4 workers)
     python checks/check_nongauss.py --tex-only [--tex-out FILE]   (the macros from the existing record, no draws)
Out: ../results/nongauss.json (with the run's documentation under "run", runmeta.py) and ../theory/nongauss-data.tex
     (macros, do not edit by hand; --tex-out writes them elsewhere)

Version 2: part 2 draws DRAWS = 20 repetitions per entry
(rep = 0 to 19 of the same seed rule; rep 0 is the one draw of version 1, which reproduces), and the table gives per
entry the mean over the draws of the markets with kappa <= 8 and of the two summed errors, each with its Monte Carlo
standard error (sample standard deviation over the square root of the draws, two significant digits, the mean to the
same decimal) and the number of draws, in place of one draw. Part 3 (Table R7 (tab:mirrorhet)) keeps one draw per cell.
The run is resumable: every finished draw is appended at once to ../results/nongauss.partial.jsonl, a restart of the
same command skips the draws already there, and the file is removed once nongauss.json is written.

Version 3: part 3 draws
PZ_DRAWS = 20 repetitions per cell (rep = 0 to 19 of the same seed rule; rep 0 is the one draw of versions 1 and 2,
which reproduces), and the table gives per cell the mean of 1/Q over the draws with its Monte Carlo standard error
(two significant digits, the mean to the same decimal) and the number of draws, as the table's other rows do. Part 2
is unchanged. The record's "pz" keeps one entry per cell, now with the mean, the standard error and the draws.
"""
import json
import math
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import special

ROOT = Path(__file__).resolve().parents[2]
MASTER = 20261019
VERSION = 3
DRAWS = 20
PZ_DRAWS = 20
NS = (50, 100, 200, 400)
LAWS = ("unif", "exp")
XG, WG = np.polynomial.legendre.leggauss(96)
XH, WH = (XG + 1) / 2, WG / 2
PHI0 = 1 / math.sqrt(2 * math.pi)
Pabs = lambda k: special.erf(np.asarray(k, dtype=float) / math.sqrt(2))


def P2gauss(k, r):
    """P(|X1| <= k, |X2| <= k) for standard normals with correlation r (scalar k, vector r)."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    s = np.sqrt(np.maximum(1 - r * r, 1e-300))
    x = k * XG
    inner = special.ndtr((k - r[:, None] * x) / s[:, None]) - special.ndtr((-k - r[:, None] * x) / s[:, None])
    return np.sum(k * WG * np.exp(-x * x / 2) * PHI0 * inner, axis=1)


def pair_sums(law, m, rng):
    """Half-widths h_k of the uniform law of D_k given M_k, and the pair sums M_k."""
    if law == "unif":
        e = rng.uniform(-math.sqrt(3), math.sqrt(3), (2, m))
        M = e.sum(0)
        return 2 * math.sqrt(3) - np.abs(M), M
    x = rng.exponential(1.0, (2, m))
    return x.sum(0), x.sum(0) - 2


def cf_parts(h, t):
    x = np.outer(h, t)
    sn = np.sinc(x / math.pi)
    return np.log(np.abs(sn) + 1e-300), (sn < 0).astype(float)


def cf(L, Neg, mask):
    """Characteristic functions of the sums over the rows of mask (one row per class), on the grid t."""
    return np.exp(mask @ L) * np.where((mask @ Neg) % 2 == 1, -1.0, 1.0)


def prob_abs_le(r, phi, t, dt):
    """P(|Y| <= r) = (2/pi) int_0^inf sin(r t)/t phi(t) dt, trapezoid with the t = 0 node added."""
    return 2 / math.pi * ((np.sin(r * t) / t) @ phi * dt - np.sin(r * t[-1]) / t[-1] * phi[..., -1] * dt / 2
                          + r * dt / 2)


def prob_diamond(r, phiA, phiB, t, dt):
    """P(|P| + |Q| <= r) = 2 int_0^r f_P(p) P(|Q| <= r - p) dp, for each row of phiA, phiB."""
    p = r * XH
    w = r * WH * 2
    fP = (np.cos(np.outer(p, t)) @ phiA.T) * dt / math.pi + dt / (2 * math.pi)
    y = r - p
    GQ = 2 / math.pi * ((np.sin(np.outer(y, t)) / t) @ phiB.T * dt + y[:, None] * dt / 2)
    return np.sum(w[:, None] * fP * GQ, axis=0)


def validation():
    worst = 0.0
    for s, kap, rho in [(100, 0.01, 0.1), (100, 0.5, 0.3), (400, 2.0, -0.2), (50, 5.0, 0.0), (100, 0.001, 0.5),
                        (200, 3.0, 0.45)]:
        sA = s * (1 + rho) / 2
        t = np.linspace(0, 14 / math.sqrt(min(sA, s - sA)), 4001)[1:]
        dt = t[1] - t[0]
        r = kap * math.sqrt(s)
        one = prob_abs_le(r, np.exp(-s * t * t / 2), t, dt) / Pabs(kap) - 1
        two = prob_diamond(r, np.exp(-sA * t * t / 2)[None], np.exp(-(s - sA) * t * t / 2)[None], t, dt)[0] \
            / P2gauss(kap, rho)[0] - 1
        worst = max(worst, abs(one), abs(two))
    return worst


def edgeworth(law, n, reps=12):
    """sup_x |F - G| / L and sup_x |F - Phi| for the normalized sum of the m differences of random markets."""
    rng = np.random.default_rng([MASTER, 12, 1, LAWS.index(law), n, 0, 0])
    m = n // 2
    x = np.linspace(0.0, 6.0, 241)
    out = []
    for _ in range(reps):
        h, _M = pair_sums(law, m, rng)
        v = h * h / 3
        s = v.sum()
        L5 = np.sum(h ** 5 / 6) / s ** 2.5
        lam = -(2 / 15) * np.sum(h ** 4) / s ** 2
        t = np.linspace(0, 16, 8001)[1:]
        dt = t[1] - t[0]
        Lg, Ng = cf_parts(h / math.sqrt(s), t)
        phi = cf(Lg, Ng, np.ones((1, m)))[0]
        F = 0.5 + (np.sin(np.outer(x, t)) / t) @ phi * dt / math.pi + x * dt / (2 * math.pi)
        G = special.ndtr(x) - lam / 24 * (x ** 3 - 3 * x) * np.exp(-x * x / 2) * PHI0
        out.append((float(np.max(np.abs(F - G)) / L5), float(np.max(np.abs(F - special.ndtr(x)))),
                    float(abs(lam) / (2 * L5 ** (2 / 3)))))
    return out


def market_run(law, n, ratio, pairs, rep=0, part=2):
    """Summed errors and the Paley-Zygmund bound for one draw of the shocks and the pair sums."""
    rng = np.random.default_rng([MASTER, 12, part, LAWS.index(law), n, round(100 * ratio), rep])
    m = n // 2
    T = int(round(ratio * n ** 1.5))
    Xi = rng.choice([0.0, 1.0], (pairs, m))
    err1, err2, lnpi2 = 0.0, np.zeros(pairs), np.zeros(pairs)
    used = 0
    for _ in range(T):
        h, M = pair_sums(law, m, rng)
        v = h * h / 3
        s = v.sum()
        R = n * rng.standard_normal() + M.sum()
        kap = abs(R) / math.sqrt(s)
        if kap > 8.0:
            continue
        used += 1
        sA = Xi @ v
        smin = min(sA.min(), (s - sA).min())
        t = np.linspace(0, 13 / math.sqrt(smin), 4001)[1:]
        dt = t[1] - t[0]
        Lg, Ng = cf_parts(h, t)
        pi = float(prob_abs_le(abs(R), cf(Lg, Ng, np.ones((1, m)))[0], t, dt))
        p2 = prob_diamond(abs(R), cf(Lg, Ng, Xi), cf(Lg, Ng, 1 - Xi), t, dt)
        rho = (2 * sA - s) / s
        err1 += math.log(pi) - math.log(float(Pabs(kap)))
        err2 += np.log(p2) - 2 * math.log(pi) - (np.log(P2gauss(kap, rho)) - 2 * math.log(float(Pabs(kap))))
        lnpi2 += np.log(p2) - 2 * math.log(pi)
    lnQ = float(special.logsumexp(lnpi2) - math.log(pairs))
    return dict(law=law, n=n, ratio=ratio, T=T, used=used, pairs=pairs, err1=err1, err2_mean=float(err2.mean()),
                err2_maxabs=float(np.abs(err2).max()), lnQ=lnQ, invQ=math.exp(-lnQ))


def draw(task):
    """One draw of part 2 (kind "sums") or part 3 (kind "pz"), in a worker process."""
    import time
    kind, law, n, ratio, rep = task
    t0 = time.perf_counter()
    part, pairs = (2, 40) if kind == "sums" else (3, 400)
    r = market_run(law, n, ratio, pairs=pairs, rep=rep, part=part)
    r.update(kind=kind, rep=rep, seed=[MASTER, 12, part, LAWS.index(law), n, round(100 * ratio), rep],
             seconds=round(time.perf_counter() - t0, 3))
    return r


def sig2(se):
    """Decimals that print a standard error with two significant digits."""
    if not se > 0:
        return 2
    d = 1 - math.floor(math.log10(abs(se)))
    if abs(float(f"{se:.{d}f}")) >= 10.0 ** (2 - d):
        d -= 1
    return max(0, d)


def macros(out):
    """The macros of nongauss-data.tex from a version-3 record."""
    gap, edge, sums, pz = out["validation_gap"], out["edgeworth"], out["sums"], out["pz"]
    mac = {"ngvalgap": "%.0e" % max(gap, 1e-16),
           "ngedgemax": "%.3f" % max(r[0] for v in edge.values() for r in v),
           "ngnormrate": "%.2f" % max(int(k.lstrip("unifexp")) * np.mean([r[1] for r in v]) for k, v in edge.items()),
           "nglammax": "%.2f" % max(r[2] for v in edge.values() for r in v)}
    for r in sums:
        tag = r["law"] + {50: "a", 100: "b", 200: "c", 400: "d"}[r["n"]]
        for name, k in (("ngone", "err1"), ("ngtwo", "err2"), ("ngused", "used")):
            d = sig2(r[k + "_se"])
            mac[name + tag] = f"{r[k + '_mean']:.{d}f}".replace("-", "\\ensuremath{-}")
            mac[name + tag + "se"] = f"{r[k + '_se']:.{d}f}"
    mac["ngsumdraws"] = str(min(r["draws"] for r in sums))
    big = max(sums, key=lambda r: max(abs(r["err1_mean"]), abs(r["err2_mean"])))
    k = "err1" if abs(big["err1_mean"]) >= abs(big["err2_mean"]) else "err2"
    mac["ngerrmax"] = f"{abs(big[k + '_mean']):.{sig2(big[k + '_se'])}f}"
    for r in pz:
        tag = r["law"] + {100: "a", 200: "b"}[r["n"]] + {0.1: "low", 0.2: "high"}[r["ratio"]]
        d = sig2(r["invQ_se"])
        mac["ng" + tag] = f"{r['invQ_mean']:.{d}f}"
        mac["ng" + tag + "se"] = f"{r['invQ_se']:.{d}f}"
    mac["ngpzdraws"] = str(min(r["draws"] for r in pz))
    return mac


def write_tex(mac, path):
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("% generated by code/checks/check_nongauss.py -- do not edit by hand\n")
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
    tex = Path(args[args.index("--tex-out") + 1]) if "--tex-out" in args else ROOT / "theory" / "nongauss-data.tex"
    record = ROOT / "results" / "nongauss.json"
    if "--tex-only" in args:
        write_tex(macros(json.loads(record.read_text(encoding="utf-8"))), tex)
        return
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="default_rng([20261019, 12, part, law, n, round(100 T/n^1.5), rep]) with law 0 = "
                               "uniform, 1 = exponential; part 1 (expansions) rep 0 and ratio 0; part 2 reps 0 to "
                               f"{DRAWS - 1} at T/n^1.5 = 0.2; part 3 reps 0 to {PZ_DRAWS - 1}; each draw's field "
                               "seed",
                         repetitions=dict(part2_draws_per_entry=DRAWS, part2_pairs_of_cuts=40,
                                          part3_draws_per_cell=PZ_DRAWS,
                                          part3_pairs_of_cuts=400, part1_markets_per_expansion=12),
                         settings=dict(workers=workers, quadrature="Gauss-Legendre, 96 nodes; trapezoid inversion "
                                                                   "of the characteristic functions, 4,000 nodes"))
    gap = validation()
    print(f"1(a). inversion against the normal values: largest relative gap {gap:.1e}")
    assert gap < 1e-9
    edge = {}
    for law in LAWS:
        for n in NS:
            res = edgeworth(law, n)
            edge[f"{law}{n}"] = res
            print(f"1(b,c). {law} n = {n}: max |lambda|/(2 L^2/3) = {max(r[2] for r in res):.3f}, "
                  f"max sup|F - G|/L = {max(r[0] for r in res):.3f}, mean sup|F - Phi| = "
                  f"{np.mean([r[1] for r in res]):.2e}", flush=True)
    assert max(r[2] for v in edge.values() for r in v) <= 1
    part = ROOT / "results" / "nongauss.partial.jsonl"
    key = lambda r: (r["kind"], r["law"], r["n"], r["ratio"], r["rep"])
    done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done[key(r)] = r
    tasks = ([("sums", law, n, 0.2, rep) for law in LAWS for n in NS for rep in range(DRAWS)]
             + [("pz", law, n, ratio, rep) for law in LAWS for n in (100, 200) for ratio in (0.1, 0.2)
                for rep in range(PZ_DRAWS)])
    tasks = [t for t in tasks if t not in done]
    tasks.sort(key=lambda t: -t[2] * (5 if t[0] == "pz" else 1))
    print(f"2, 3. {len(tasks)} draws to compute ({len(done)} already in {part.name}), {workers} workers", flush=True)
    with mp.Pool(workers) as pool, open(part, "a", newline="\n", encoding="utf-8") as fh:
        for i, r in enumerate(pool.imap_unordered(draw, tasks), 1):
            r["run_id"] = meta["run_id"]
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            done[key(r)] = r
            print(f"   [{i}/{len(tasks)}] {r['kind']} {r['law']} n = {r['n']} T/n^1.5 = {r['ratio']} rep {r['rep']} "
                  f"({r['seconds']:.1f} s)", flush=True)
    mean_se = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))))
    sums = []
    for law in LAWS:
        for n in NS:
            ds = [done[("sums", law, n, 0.2, rep)] for rep in range(DRAWS)]
            e = dict(law=law, n=n, ratio=0.2, T=ds[0]["T"], pairs=40, draws=DRAWS)
            for name, field in (("used", "used"), ("err1", "err1"), ("err2", "err2_mean")):
                e[name + "_mean"], e[name + "_se"] = mean_se([d[field] for d in ds])
            e["err2_maxabs_max"] = max(d["err2_maxabs"] for d in ds)
            e["per_draw"] = [{k: d[k] for k in ("rep", "seed", "used", "err1", "err2_mean", "err2_maxabs", "seconds")}
                             for d in ds]
            sums.append(e)
            print(f"2. {law} n = {n}, {DRAWS} draws: markets with kappa <= 8 {e['used_mean']:.1f} ({e['used_se']:.1f}), "
                  f"summed first-moment error {e['err1_mean']:.4f} ({e['err1_se']:.4f}), summed second-moment error "
                  f"{e['err2_mean']:.4f} ({e['err2_se']:.4f})", flush=True)
    pz = []
    for law in LAWS:
        for n in (100, 200):
            for ratio in (0.1, 0.2):
                ds = [done[("pz", law, n, ratio, rep)] for rep in range(PZ_DRAWS)]
                e = dict(law=law, n=n, ratio=ratio, T=ds[0]["T"], pairs=400, draws=PZ_DRAWS)
                e["invQ_mean"], e["invQ_se"] = mean_se([d["invQ"] for d in ds])
                e["per_draw"] = [{k: v for k, v in d.items() if k not in ("kind", "run_id")} for d in ds]
                pz.append(e)
                print(f"3. {law} n = {n}, T/n^1.5 = {ratio}: mean 1/Q {e['invQ_mean']:.3f} ({e['invQ_se']:.3f}) over "
                      f"{PZ_DRAWS} draws", flush=True)
    runmeta.finish(meta, sessions=sorted({d.get("run_id") for d in done.values()} - {None}),
                   draw_seconds_total=round(sum(d["seconds"] for d in done.values()), 1))
    out = dict(validation_gap=gap, edgeworth=edge, sums=sums, pz=pz,
               se_rule="parts 2 and 3: mean over the draws; standard error = sample standard deviation / "
                       "sqrt(draws)",
               run=runmeta.public(meta))
    runmeta.write_json(record, out)
    part.unlink()
    write_tex(macros(out), tex)


if __name__ == "__main__":
    main()
