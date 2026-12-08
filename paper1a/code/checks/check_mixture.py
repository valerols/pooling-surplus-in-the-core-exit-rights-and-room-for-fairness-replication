"""Checks for Proposition 31 (prop:mirrorhet) in its general form (uneven and mixed noise), Appendix D.2.1 (app:mirror).

Model: z_it = a_t + b_i + eps_it where, given an array of variances V = (V_it), the eps_it are independent N(0, V_it).
Members are paired by type, U is the family of cuts that split every pair, and U' keeps the cuts with
|eta_ut| <= 1/2 in every market, eta_ut = sum_i u_i V_it / S_t, S_t = sum_i V_it.

1. The inequalities the proof uses, on grids or exactly:
   (a) psi(k, r) <= r^2 abar(k), abar = a + 0.81 sqrt(b), from ln(1 + y^2) <= 0.81 y;
   (b) the tilt bound for every shift: ln P(k) - ln P(k; d) <= omega(k) d^2 + w(k) d^4 (up to rounding of order
       1e-12 where it is an equality in the limit k -> 0), with
       w(k) = min(1 / (2 d0^2), max(ln(1/P(k/2)) / d0^4, 2 / k^2)) and d0^2 = P(1)/1.8;
   (c) Gaussian linearisation: E exp(xi' M xi) <= det(I - 2M)^{-1/2} <= exp(tr M / (1 - 2||M||)) for random signs,
       exactly by enumeration for random positive semidefinite M;
   (d) 1/sqrt(1 - x) <= 1 + x on [0, 1/2], and r^2 <= 4 rho^2 + (eta^2 + eta'^2)/2 when eta^2, eta'^2 <= 1/4;
   (e) the integrals Jbar = int abar, J_w = int w, J_g = int g are finite (computed);
   (f) in the three mixture models below, condition (*) max_t D_t <= 1 / (8 ln 4T) and the share of cuts of U that
       lie in U' (Monte Carlo over 4,000 cuts).
2. The Paley-Zygmund bound 1/Q given the shocks, the variances and the grand coalition's noise, as in check_mirror_het.py, by
   Monte Carlo over pairs of 110 cuts of U' with exact bivariate normal probabilities, for three normal variance
   mixtures with mean variance one: Laplace noise (V exponential), Student t noise with 8 degrees of freedom
   (V = 6 / chi2_8), and contaminated normal noise (V = 1/1.8 or 9/1.8 with probabilities 0.9 and 0.1). Types up to
   0.3 in absolute value, n = 100 and 200, T/n^{3/2} = 0.1 and 0.2, DRAWS = 20 seeded draws per cell.

Seeds: default_rng([20261019, 8, part, law, n, round(100 * T/n^1.5), rep]) with law 0 = Laplace, 1 = Student t,
2 = contaminated normal; written into the output.
Run: python checks/check_mixture.py [--workers K] [--tex-out FILE]   (about 23 CPU-minutes; 6 minutes on 4 workers)
     python checks/check_mixture.py --tex-only [--tex-out FILE]   (the macros from the existing record, no draws)
Out: ../results/mixture.json (with the run's documentation under "run", runmeta.py) and ../theory/mixture-data.tex
     (macros, do not edit by hand; --tex-out writes them elsewhere)

Version 2: DRAWS = 20 draws per
cell (reps 0 to 19 of the same seed rule; the first four are the draws of version 1, which reproduce), and the table
gives per cell the mean of 1/Q over the draws with its Monte Carlo standard error (sample standard deviation over the
square root of the draws, two significant digits, the mean to the same decimal) and the number of draws, in place of
the median of four, as the table's other rows now do. \\mixshare and \\mixstarmax keep their definitions (the
smallest share of U in U', rounded down, and the largest ratio of condition (*), over all draws). The run is
resumable: every finished draw is appended at once to ../results/mixture.partial.jsonl, a restart of the same command
skips the draws already there, and the file is removed once mixture.json is written.
"""
import itertools
import json
import math
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import integrate, special

ROOT = Path(__file__).resolve().parents[2]
MASTER = 20261019
VERSION = 2
DRAWS = 20
CELLS = [(n, ratio) for n in (100, 200) for ratio in (0.1, 0.2)]
BETA, M_CUTS = 0.3, 110
LAWS = ("lap", "t", "cn")
XG, WG = np.polynomial.legendre.leggauss(64)
phi = lambda x: np.exp(-np.asarray(x) ** 2 / 2) / math.sqrt(2 * math.pi)
Pabs = lambda k: special.erf(np.asarray(k, dtype=float) / math.sqrt(2))
P1 = float(Pabs(1.0))
D0SQ = P1 / 1.8


def p2(k1, k2, r, d1=0.0, d2=0.0):
    """P(|X1 + d1| <= k1, |X2 + d2| <= k2) for standard normals with correlation r (all arguments broadcast)."""
    k1, k2, r, d1, d2 = np.broadcast_arrays(*map(lambda v: np.asarray(v, dtype=float), (k1, k2, r, d1, d2)))
    s = np.sqrt(np.maximum(1 - r * r, 1e-300))
    lo, hi = np.maximum(-k1 - d1, -12.0), np.minimum(k1 - d1, 12.0)
    hi = np.maximum(hi, lo)
    x = 0.5 * (hi - lo)[..., None] * (XG + 1) + lo[..., None]
    w = 0.5 * (hi - lo)[..., None] * WG
    rr, ss = r[..., None], s[..., None]
    inner = special.ndtr((k2[..., None] - d2[..., None] - rr * x) / ss) - \
        special.ndtr((-k2[..., None] - d2[..., None] - rr * x) / ss)
    return np.sum(w * phi(x) * inner, axis=-1)


def a_fun(k):
    return 2 * k * k * phi(k) ** 2 / Pabs(k) ** 2


def b_fun(k):
    return special.erfc(np.asarray(k) / math.sqrt(2)) / Pabs(k)


def abar(k):
    return a_fun(k) + 0.81 * np.sqrt(b_fun(k))


def omega(k):
    k = np.asarray(k, dtype=float)
    return np.where(k < 1, 0.5, 2 * (k + 1) * phi(k - 1) / P1)


def w_fun(k):
    k = np.asarray(k, dtype=float)
    return np.minimum(1 / (2 * D0SQ), np.maximum(-np.log(Pabs(k / 2)) / D0SQ ** 2, 2 / np.maximum(k, 1e-300) ** 2))


def g_fun(k):
    k = np.asarray(k, dtype=float)
    return np.where(k < 1, 2.0, 4 * k * phi(k) / P1 ** 2)


def log_P_shift(k, d):
    """Ln P(|X + d| <= k), accurate when the probability is tiny (it is even in d)."""
    d = np.abs(d)
    hi, lo = special.log_ndtr(k - d), special.log_ndtr(-k - d)
    return hi + np.log1p(-np.exp(lo - hi))


def integral(f):
    """Int over the real line of f(|y|), split where the integrands change scale."""
    pts = [0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1, 2, 4, 8, 16, 40]
    tot = sum(integrate.quad(lambda y: float(f(y)), a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
    return 2 * (tot + integrate.quad(lambda y: float(f(y)), 40, np.inf)[0])


def inequalities():
    rng = np.random.default_rng([MASTER, 8, 1])
    out = {}
    y = np.linspace(1e-6, 20, 200001)
    out["max_log_ratio"] = float(np.max(np.log1p(y * y) / y))
    ks = np.concatenate([np.logspace(-4, 0, 60), np.linspace(1, 9, 81)])
    worst = -np.inf
    for r in np.concatenate([np.linspace(0, 0.99, 34), [0.995, 0.999]]):
        psi = np.log(p2(ks, ks, r)) - 2 * np.log(Pabs(ks))
        worst = max(worst, float(np.max(psi - r * r * abar(ks))))
    worst = max(worst, float(np.max(-np.log(Pabs(ks)) - abar(ks))))
    out["psi_minus_bound"] = worst
    kk, dd = np.meshgrid(np.concatenate([np.logspace(-4, 0, 80), np.linspace(1, 14, 261)]),
                         np.concatenate([-np.logspace(-4, 1.2, 150), np.logspace(-4, 1.2, 150)]))
    L = np.log(Pabs(kk)) - log_P_shift(kk, dd)
    out["tilt_minus_bound"] = float(np.max(L - omega(kk) * dd ** 2 - w_fun(kk) * dd ** 4))
    gap = -np.inf
    for m in (4, 8, 12, 14):
        signs = np.array(list(itertools.product([-1, 1], repeat=m)), dtype=float)
        for _ in range(40):
            G = rng.standard_normal((m, m)) * rng.uniform(0.02, 0.2)
            M = G @ G.T / m
            M *= rng.uniform(0.05, 0.45) / max(np.linalg.eigvalsh(M).max(), 1e-12)
            exact = float(np.mean(np.exp(np.einsum("ij,jk,ik->i", signs, M, signs))))
            det = float(np.linalg.det(np.eye(m) - 2 * M) ** -0.5)
            ev = np.linalg.eigvalsh(M)
            tr_bd = math.exp(ev.sum() / (1 - 2 * ev.max()))
            gap = max(gap, exact / det - 1, det / tr_bd - 1)
    out["linearisation_gap"] = gap
    x = np.linspace(0, 0.5, 10001)
    out["lambda_gap"] = float(np.max(1 / np.sqrt(1 - x) - 1 - x))
    e1, e2 = rng.uniform(-0.5, 0.5, (2, 200000))
    rho = rng.uniform(-1, 1, 200000)
    r = (rho - e1 * e2) / np.sqrt((1 - e1 ** 2) * (1 - e2 ** 2))
    r = np.clip(r, -1, 1)
    out["corr_gap"] = float(np.max(r * r - 4 * rho ** 2 - (e1 ** 2 + e2 ** 2) / 2))
    out["Jbar"] = integral(abar)
    out["Jw"] = integral(w_fun)
    out["Jg"] = integral(g_fun)
    out["J2"] = integral(a_fun)
    return out


def draw_V(law, n, T, rng):
    if law == "lap":
        return rng.exponential(1.0, (n, T))
    if law == "t":
        return 6.0 / rng.chisquare(8, (n, T))
    return np.where(rng.uniform(size=(n, T)) < 0.9, 1.0, 9.0) / 1.8


def mixture_ratio(law, n, ratio, rep, M=M_CUTS):
    seed = [MASTER, 8, 2, LAWS.index(law), n, round(100 * ratio), rep]
    rng = np.random.default_rng(seed)
    T = int(round(ratio * n ** 1.5))
    b = np.sort(rng.uniform(-BETA, BETA, n))
    V = draw_V(law, n, T, rng)
    S = V.sum(axis=0)
    a = rng.standard_normal(T)
    x = rng.standard_normal(T)
    R = n * a + b.sum() + np.sqrt(S) * x
    kap = np.abs(R) / np.sqrt(S)
    dif, wsum = V[1::2] - V[0::2], V[0::2] + V[1::2]
    D = (dif ** 2).sum(axis=0) / S ** 2
    star = float(np.max(D) * 8 * math.log(4 * T))
    probe = rng.choice([-1, 1], (4000, n // 2))
    share = float(np.mean(np.max(np.abs(probe @ dif / S), axis=1) <= 0.5))
    cuts = []
    while len(cuts) < M:
        v = rng.choice([-1, 1], n // 2)
        if np.max(np.abs(v @ dif / S)) <= 0.5:
            cuts.append(v)
    cuts = np.array(cuts)
    eta = cuts @ dif / S
    delta = cuts @ (b[1::2] - b[0::2])
    kk = kap / np.sqrt(1 - eta ** 2)
    dd = (delta[:, None] / np.sqrt(S) + eta * x) / np.sqrt(1 - eta ** 2)
    lnP = np.sum(np.log(special.ndtr(kk - dd) - special.ndtr(-kk - dd)), axis=1)
    ln_first = special.logsumexp(lnP) - math.log(M)
    pair_terms = []
    for m1 in range(M):
        for m2 in range(m1 + 1, M):
            rho = ((cuts[m1] * cuts[m2]) @ wsum) / S
            r = (rho - eta[m1] * eta[m2]) / np.sqrt((1 - eta[m1] ** 2) * (1 - eta[m2] ** 2))
            pair_terms.append(float(np.sum(np.log(p2(kk[m1], kk[m2], r, dd[m1], dd[m2])))))
    ln_second = special.logsumexp(pair_terms) - math.log(len(pair_terms))
    return dict(law=law, n=n, ratio=ratio, rep=rep, T=T, M=M, seed=seed, star=star, share=share,
                lnQ=float(ln_second - 2 * ln_first))


def draw(task):
    """One draw of one cell of one law (run in a worker process)."""
    import time
    law, n, ratio, rep = task
    t0 = time.perf_counter()
    r = mixture_ratio(law, n, ratio, rep)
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


def macros(out):
    """The macros of mixture-data.tex from a version-2 record."""
    ineq, rows = out["inequalities"], out["ratios"]
    mac = {"mixJbar": "%.2f" % ineq["Jbar"], "mixJw": "%.2f" % ineq["Jw"], "mixbeta": "%.1f" % BETA}
    for r in rows:
        tag = r["law"] + {100: "a", 200: "b"}[r["n"]] + {0.1: "low", 0.2: "high"}[r["ratio"]]
        d = sig2(r["invQ_se"])
        mac["mix" + tag] = f"{r['invQ_mean']:.{d}f}"
        mac["mix" + tag + "se"] = f"{r['invQ_se']:.{d}f}"
    mac["mixdraws"] = str(min(r["draws"] for r in rows))
    mac["mixshare"] = "%.2f" % (math.floor(100 * min(x["share"] for r in rows for x in r["runs"])) / 100)
    mac["mixstarmax"] = "%.1f" % max(x["star"] for r in rows for x in r["runs"])
    fail = [sum(1 for x in r["runs"] if x["star"] > 1) for r in rows]
    mac["mixstarfaildraws"] = str(sum(fail))
    mac["mixstarfailcells"] = str(sum(1 for f in fail if f))
    mac["mixstarfailall"] = str(max(fail))
    mac["mixstarfailallcells"] = str(sum(1 for f, r in zip(fail, rows) if f == len(r["runs"])))
    mac["mixcells"] = str(len(rows))
    mac["mixdrawsall"] = f"{sum(len(r['runs']) for r in rows)}"
    return mac


def write_tex(mac, path):
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("% generated by code/checks/check_mixture.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print("macros:", mac)


def main():
    import multiprocessing as mp
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    import runmeta
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else (os.cpu_count() or 1)
    tex = Path(args[args.index("--tex-out") + 1]) if "--tex-out" in args else ROOT / "theory" / "mixture-data.tex"
    record = ROOT / "results" / "mixture.json"
    if "--tex-only" in args:
        write_tex(macros(json.loads(record.read_text(encoding="utf-8"))), tex)
        return
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="part 1: default_rng([20261019, 8, 1]); part 2, draw rep of law l (0 Laplace, 1 Student "
                               "t, 2 contaminated normal) and cell (n, T/n^1.5): default_rng([20261019, 8, 2, l, n, "
                               "round(100 T/n^1.5), rep]); each draw's field seed",
                         repetitions=dict(draws_per_cell=DRAWS, laws=list(LAWS),
                                          cells=[f"n={n} T/n^1.5={r}" for n, r in CELLS], pairs_of_cuts_M=M_CUTS,
                                          probe_cuts_for_share=4000),
                         settings=dict(workers=workers, quadrature="Gauss-Legendre, 64 nodes"))
    ineq = inequalities()
    print("1. max ln(1+y^2)/y = %.4f (<= 0.81); psi - r^2 abar <= %.2e; tilt bound gap <= %.2e; linearisation gap "
          "<= %.2e; lambda gap <= %.2e; correlation gap <= %.2e (all <= 0)" %
          (ineq["max_log_ratio"], ineq["psi_minus_bound"], ineq["tilt_minus_bound"], ineq["linearisation_gap"],
           ineq["lambda_gap"], ineq["corr_gap"]))
    print("   Jbar = %.3f, J_w = %.3f, J_g = %.3f (J2 = %.3f)" % (ineq["Jbar"], ineq["Jw"], ineq["Jg"], ineq["J2"]))
    assert ineq["max_log_ratio"] <= 0.81 and ineq["psi_minus_bound"] <= 1e-9 and ineq["tilt_minus_bound"] <= 1e-9
    assert ineq["linearisation_gap"] <= 1e-9 and ineq["lambda_gap"] <= 0 and ineq["corr_gap"] <= 1e-12
    part = ROOT / "results" / "mixture.partial.jsonl"
    key = lambda r: (r["law"], r["n"], r["ratio"], r["rep"])
    done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            done[key(r)] = r
    tasks = [(law, n, ratio, rep) for law in LAWS for n, ratio in CELLS for rep in range(DRAWS)
             if (law, n, ratio, rep) not in done]
    tasks.sort(key=lambda t: -t[1] * t[2])
    print(f"2. {len(tasks)} draws to compute ({len(done)} already in {part.name}), {workers} workers", flush=True)
    with mp.Pool(workers) as pool, open(part, "a", newline="\n", encoding="utf-8") as fh:
        for i, r in enumerate(pool.imap_unordered(draw, tasks), 1):
            r["run_id"] = meta["run_id"]
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            done[key(r)] = r
            print(f"   [{i}/{len(tasks)}] {r['law']} n = {r['n']} T/n^1.5 = {r['ratio']} rep {r['rep']}: "
                  f"1/Q = {math.exp(-r['lnQ']):.3f} ({r['seconds']:.1f} s)", flush=True)
    rows = []
    for law in LAWS:
        for n, ratio in CELLS:
            res = [{k: v for k, v in done[(law, n, ratio, rep)].items() if k != "run_id"} for rep in range(DRAWS)]
            v = np.exp(-np.array([x["lnQ"] for x in res]))
            row = dict(law=law, n=n, ratio=ratio, draws=DRAWS, invQ_mean=float(v.mean()),
                       invQ_se=float(v.std(ddof=1) / math.sqrt(len(v))), runs=res)
            rows.append(row)
            print(f"2. {law}, n = {n}, T/n^1.5 = {ratio}: mean 1/Q {row['invQ_mean']:.3f} ({row['invQ_se']:.3f}) over "
                  f"{DRAWS} draws, (*) ratio max {max(r['star'] for r in res):.3f}, share of U in U' "
                  f"{min(r['share'] for r in res):.3f}", flush=True)
    runmeta.finish(meta, sessions=sorted({d.get("run_id") for d in done.values()} - {None}),
                   draw_seconds_total=round(sum(d["seconds"] for d in done.values()), 1))
    out = dict(inequalities=ineq, ratios=rows, model=dict(BETA=BETA, M=M_CUTS),
               se_rule="mean of 1/Q over the draws; standard error = sample standard deviation / sqrt(draws)",
               run=runmeta.public(meta))
    runmeta.write_json(record, out)
    part.unlink()
    write_tex(macros(out), tex)


if __name__ == "__main__":
    main()
