r"""realized_energy_total.py: the realized total expected number of partition witnesses, summed over all shapes
(Paper 1A; record results/realized-energy-total/).

realized_energy.py and realized_energy_exact.py look at one partition shape at a time (equal k-way parts), but a zero
budget needs only some partition, of any k and any part sizes, whose complements all have zero slack. Here, for every
census venture (results/threshold_census.jsonl), given its realized margins y_t = sum_i z_it / sqrt(n),
    E_tot = sum over k = 2..n and over every profile s_1 >= ... >= s_k >= 1 with sum n of
            N(s) * prod_t p_s(|y_t|),     N(s) = n! / (prod_j s_j! * prod_m c_m!)  (c_m = number of parts of size m),
the exact number of unordered partitions with that profile times the probability, given the margins, that all k
complements of one such partition have zero slack in every market. p_s(y) = P(max_j W_j <= |y|) with
W_j = (sqrt(x_j) G_j - x_j sum_i sqrt(x_i) G_i) / (1 - x_j), x_j = s_j / n, G standard normal (as outlier_check.py and
copartition_unequal.py), computed by the deterministic one-dimensional integral of checks/kway_independent.py
(lninv_spline: exact on 320 log-spaced nodes per profile, cubic spline in ln y between them, error below 1e-6 in ln p).
In an earlier version p_s was estimated by Monte Carlo (default_rng([20261107, 900, n]), 400,000 draws) with a power law
C y^(k-1) below the 2e-4 quantile, fitted on [y0, 3 y0]; that tail biased ln(1/p_s) up near zero and so ln E_tot down
(results/kway-independent/). Sums in log
space (logsumexp). For k = 2 the partitions are the mirroring cuts.

Check against known values (0b7f3f0): restricted to one shape per k, the nearly equal profile with the tables of
realized_energy.py (seeds [20261106, 600 + k], 2,000,000 draws), the per-venture exact ratio
rho_k = sum_t ln(1/p_k) / ln N_k must equal realized_energy_exact.py's value, and the binned table must equal
results/realized_energy_exact.json (pooled and by n).
Second computation: the same E_tot with another quadrature (ray angle 9 pi/16 instead of 5 pi/8, twice the ray nodes,
480 spline nodes); the report gives the largest difference in ln E_tot, a check of the numerical integration. The
single-shape check below still uses realized_energy.py's Monte Carlo tables, because it reproduces a committed result.

Counting conventions. N(s) above counts UNLABELLED partitions: the parts of equal size are not told
apart (division by prod_m c_m!), and a cut {S, N minus S} is counted once (for a halving, binom(n, n/2) / 2). The
LABELLED count, parts numbered 1..k, is N(s) k!; it is reported next to it as lnE_tot_labelled, to measure how much of
the offset of the half point is a counting convention.

Theta scale. ln E_tot grows like n times the distance from the first-moment threshold, so a constant
width in ln E_tot is a width in theta of order 1/n. For each n, ln E_tot is fitted by a quadratic in theta (least
squares over the ventures with 0.5 <= theta <= 1.2). s_n = d ln E_tot / d theta is its slope at theta_half, where the
fitted curve equals the half point. The theta shift is theta_half - theta_zero (theta_zero: fitted ln E_tot = 0), about
half point / s_n; the theta width is the distance between the thetas where the curve meets the 10 and 90 percent
points, about width / s_n. Bootstrap intervals over ventures (default_rng([20261107, 998]), 200 resamples).

Output: results/realized_energy_total.json.gz, gzip with mtime 0 and level 9 (per-venture ln E_tot for both computations, bins with Wilson intervals,
crossings by n with bootstrap intervals). One n at a time, parallel over profiles with all cores; each finished n is
saved to results/realized_energy_total.partial.jsonl (resumable), which the final write folds into the json and removes.
  python checks/realized_energy_total.py --census ../results/threshold_census.jsonl --exact ../results/realized_energy_exact.json --out ../results/realized_energy_total.json.gz
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threshold_census import draw
from realized_energy import table
import kway_independent as KI

MASTER = 20261107
BINS = [-math.inf, -8, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, math.inf]
_G = {}


def profiles(n, k, mx=None):
    mx = n if mx is None else mx
    if k == 1:
        return [[n]] if 1 <= n <= mx else []
    return [[s] + rest for s in range(min(mx, n - k + 1), 0, -1) for rest in profiles(n - s, k - 1, s)]


def ln_count(s):
    n = sum(s); out = math.lgamma(n + 1) - sum(math.lgamma(v + 1) for v in s)
    for m in set(s):
        out -= math.lgamma(s.count(m) + 1)
    return out


def lninv_table(shares, G=None):
    """ln(1/p_s) on a dense grid, from checks/kway_independent.py (G is ignored; kept for the callers' signature)."""
    return KI.lninv_table(shares)


def profile_job(args):
    s, Yabs, splits, variant = args
    n = sum(s); x = [v / n for v in s]
    if variant == 0:
        f = KI.lninv_spline(x)
    else:
        ray = KI._rule(64, 4); f = _spline_variant(x, ray)
    sums = np.add.reduceat(f(Yabs), splits)
    return ln_count(s) - sums


def _spline_variant(x, ray, n_nodes=480):
    from scipy.interpolate import CubicSpline
    x = np.asarray(x, float); k = len(x)
    ys = 0.999e-3 / ((1 - x) / np.sqrt(x)).max(); Y = 9.5 * np.sqrt(x / (1 - x)).max()
    lnC0, m2 = KI.simplex_consts(x); nodes = np.geomspace(ys, Y, n_nodes)
    sp = CubicSpline(np.log(nodes), -KI.ln_p_shares(x, nodes, alpha=9 * math.pi / 16, ray=ray))

    def f(y):
        y = np.abs(np.asarray(y, float)); out = np.zeros_like(y)
        lo = y < ys; mid = (~lo) & (y <= Y); yl = np.maximum(y[lo], 1e-300)
        out[lo] = -(lnC0 + (k - 1) * np.log(yl) - m2 * yl * yl / 2); out[mid] = np.maximum(sp(np.log(y[mid])), 0.0)
        return out
    return f


def wilson(k, m, z=1.96):
    if m == 0: return [None, None]
    p = k / m; d = 1 + z * z / m; c = (p + z * z / (2 * m)) / d; h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def tab(L, F):
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        idx = [i for i, v in enumerate(L) if lo <= v < hi]
        if idx:
            k = int(sum(F[i] for i in idx))
            out.append(dict(lo=lo, hi=hi, count=len(idx), zero_budgets=k, P_F0=k / len(idx), wilson95=wilson(k, len(idx))))
    return out


def logistic(L, F):
    L = np.asarray(L); F = np.asarray(F, float)
    def nll(b):
        z = b[0] + b[1] * L
        return np.sum(np.logaddexp(0, z) - F * z)
    b = minimize(nll, [0.0, 1.0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000}).x
    a, s = b
    return dict(intercept=float(a), slope=float(s), half=float(-a / s), tenth=float((math.log(1 / 9) - a) / s),
                ninetieth=float((math.log(9) - a) / s), width_10_90=float(2 * math.log(9) / s))


def crossings(L, F, rng, B=400):
    est = logistic(L, F); L = np.asarray(L); F = np.asarray(F)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(L), len(L)); bs.append(logistic(L[i], F[i]))
    ci = {k: [float(np.quantile([b[k] for b in bs], 0.025)), float(np.quantile([b[k] for b in bs], 0.975))]
          for k in ("half", "tenth", "width_10_90")}
    return dict(**est, ci95=ci, bootstrap=B)


def run_n(n, rows, ncpu, variant):
    ys = []; splits = []; pos = 0
    for r in rows:
        Z, T = draw(n, r["theta"], r["rep"]); y = np.abs(Z.sum(0) / np.sqrt(n)); splits.append(pos); pos += len(y); ys.append(y)
    Yabs = np.concatenate(ys); splits = np.asarray(splits)
    P = [s for k in range(2, n + 1) for s in profiles(n, k)]
    with Pool(ncpu) as pool:
        M = pool.map(profile_job, [(s, Yabs, splits, variant) for s in P], chunksize=4)
    M = np.vstack(M)
    lnE = logsumexp(M, axis=0)
    lab = np.array([math.lgamma(len(s) + 1) for s in P])[:, None]
    lnE_lab = logsumexp(M + lab, axis=0)
    top = np.argmax(M, axis=0)
    return lnE, [P[t] for t in top], len(P), lnE_lab, splits


def fit_curve(V, key, lo=0.5, hi=1.2):
    """Quadratic least squares of ln E_tot on theta over the ventures with lo <= theta <= hi."""
    th = np.array([v["theta"] for v in V if lo <= v["theta"] <= hi]); y = np.array([v[key] for v in V if lo <= v["theta"] <= hi])
    A = np.vstack([np.ones_like(th), th, th * th]).T
    return np.linalg.lstsq(A, y, rcond=None)[0]


def theta_at(b, level, lo=0.3, hi=2.0):
    """Theta where the fitted curve equals `level` (the fitted curve decreases on [lo, hi] for these data)."""
    f = lambda t: b[0] + b[1] * t + b[2] * t * t - level
    if f(lo) * f(hi) > 0:
        return float("nan")
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(lo) * f(m) > 0 else (lo, m)
    return (lo + hi) / 2


def theta_scale(V, key, rng, B=200):
    def one(W):
        L = [w[key] for w in W]; F = [int(w["F_zero"]) for w in W]
        c = logistic(L, F); b = fit_curve(W, key)
        th_h, th_0 = theta_at(b, c["half"]), theta_at(b, 0.0)
        s = b[1] + 2 * b[2] * th_h
        th_10, th_90 = theta_at(b, c["tenth"]), theta_at(b, c["ninetieth"])
        return dict(half=c["half"], width_10_90=c["width_10_90"], slope=float(s), theta_half=th_h, theta_zero=th_0,
                    theta_shift=th_h - th_0, theta_width=th_10 - th_90, curve=[float(x) for x in b])
    out = one(V)
    bs = [one([V[j] for j in rng.integers(0, len(V), len(V))]) for _ in range(B)]
    out["ci95"] = {k: [float(np.nanquantile([b[k] for b in bs], q)) for q in (0.025, 0.975)]
                   for k in ("slope", "theta_half", "theta_zero", "theta_shift", "theta_width")}
    return out


def check_single_shape(rows, exact_json):
    """Restricted to the nearly equal profile per k with realized_energy.py's tables: reproduce 0b7f3f0."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import realized_energy_exact as rex
    K = range(2, 9); Lt = {k: table(k) for k in K}
    rec = []; maxdiff = 0.0
    for r in rows:
        n = r["n"]; Z, T = draw(n, r["theta"], r["rep"]); y = Z.sum(0) / np.sqrt(n)
        rho = {}
        for k in K:
            q, rr = divmod(n, k); s = [q + 1] * rr + [q] * (k - rr)
            rho[k] = float(Lt[k](y).sum()) / ln_count(s)
            maxdiff = max(maxdiff, abs(ln_count(s) - rex.ln_count(n, k)))
        kk = min(rho, key=rho.get)
        rec.append(dict(n=n, F_zero=r["F_zero"], witness=r["witness"], rho_min_exact=rho[kk]))
    E = json.load(open(exact_json))
    pooled = rex.tab(rec, "rho_min_exact")
    by_n = {str(n): rex.tab([x for x in rec if x["n"] == n], "rho_min_exact") for n in sorted({x["n"] for x in rec})}
    return dict(count_max_abs_diff=maxdiff, pooled_equal=(pooled == E["pooled_exact"]), by_n_equal=(by_n == E["by_n_exact"]))


def main():
    ap = argparse.ArgumentParser()
    for f in ("--census", "--exact", "--out"): ap.add_argument(f)
    a = ap.parse_args(); t0 = time.time(); ncpu = os.cpu_count() or 1
    rows = [json.loads(l) for l in open(a.census) if l.strip()]
    chk = check_single_shape(rows, a.exact)
    print("check against 0b7f3f0:", chk, flush=True)
    part = a.out.replace(".json.gz", ".partial.jsonl")
    done = {}
    if os.path.exists(part):
        for l in open(part):
            d = json.loads(l); done[d["n"]] = d
    for n in sorted({r["n"] for r in rows}):
        if n in done:
            print(f"n = {n}: already saved", flush=True); continue
        R = [r for r in rows if r["n"] == n]; t1 = time.time()
        lnE, top, nprof, lnEl, _ = run_n(n, R, ncpu, 0)
        lnE2, _, _, _, _ = run_n(n, R, ncpu, 1)
        d = dict(n=n, profiles=nprof, ventures=[dict(theta=r["theta"], rep=r["rep"], F_zero=r["F_zero"], witness=r["witness"],
                 lnE_tot=float(e), lnE_tot_labelled=float(el), lnE_tot_second=float(e2), top_profile=tp)
                 for r, e, el, e2, tp in zip(R, lnE, lnEl, lnE2, top)],
                 seconds=time.time() - t1)
        with open(part, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        done[n] = d
        print(f"n = {n}: {nprof} profiles, {len(R)} ventures, {time.time() - t1:.0f} s; "
              f"max |ln E - ln E'| = {max(abs(v['lnE_tot'] - v['lnE_tot_second']) for v in d['ventures']):.3f}", flush=True)
    rng = np.random.default_rng([MASTER, 999])
    allv = [(n, v) for n in sorted(done) for v in done[n]["ventures"]]
    L = [v["lnE_tot"] for _, v in allv]; F = [int(v["F_zero"]) for _, v in allv]
    L2 = [v["lnE_tot_second"] for _, v in allv]
    out = dict(check_single_shape=chk, bins=[str(b) for b in BINS], pooled=tab(L, F), crossings_pooled=crossings(L, F, rng),
               crossings_pooled_second=logistic(L2, F), by_n={}, crossings_by_n={}, crossings_by_n_second={},
               max_abs_diff_lnE=max(abs(x - y) for x, y in zip(L, L2)),
               zero_budgets_witness_other=sum(1 for _, v in allv if v["F_zero"] and v["witness"] == "other"),
               profiles_by_n={str(n): done[n]["profiles"] for n in done}, per_n=[done[n] for n in sorted(done)],
               seconds=time.time() - t0, cpus=ncpu,
               note="Numerical, first moment summed over partition shapes; deterministic agreement probabilities (kway_independent.py). Not a proof.")
    for n in sorted(done):
        Ln = [v["lnE_tot"] for v in done[n]["ventures"]]; Fn = [int(v["F_zero"]) for v in done[n]["ventures"]]
        out["by_n"][str(n)] = tab(Ln, Fn); out["crossings_by_n"][str(n)] = crossings(Ln, Fn, rng)
        out["crossings_by_n_second"][str(n)] = logistic([v["lnE_tot_second"] for v in done[n]["ventures"]], Fn)
    rng2 = np.random.default_rng([MASTER, 998])
    out["theta_scale"] = {conv: {str(n): theta_scale(done[n]["ventures"], key, rng2) for n in sorted(done)}
                          for conv, key in (("unlabelled", "lnE_tot"), ("labelled", "lnE_tot_labelled"))}
    import gzip
    with open(a.out, "wb") as fh:
        with gzip.GzipFile("", "wb", 9, fh, mtime=0) as g:
            g.write(json.dumps(out, indent=1).encode())
    os.remove(part)
    for conv, T in out["theta_scale"].items():
        for n, t in T.items():
            print(f"{conv:10s} n = {n}: half {t['half']:.2f}, width {t['width_10_90']:.2f}, s_n {t['slope']:.1f}, "
                  f"theta_zero {t['theta_zero']:.3f}, theta shift {t['theta_shift']:.3f} {[round(x, 3) for x in t['ci95']['theta_shift']]}, "
                  f"theta width {t['theta_width']:.3f} {[round(x, 3) for x in t['ci95']['theta_width']]}, n * width {int(n) * t['theta_width']:.2f}")
    c = out["crossings_pooled"]
    print(f"pooled: half at ln E_tot = {c['half']:.2f} {c['ci95']['half']}, tenth at {c['tenth']:.2f}, width 10-90 {c['width_10_90']:.2f}")
    for n, c in out["crossings_by_n"].items():
        print(f"n = {n}: half {c['half']:.2f} [{c['ci95']['half'][0]:.2f}, {c['ci95']['half'][1]:.2f}], tenth {c['tenth']:.2f}, "
              f"width 10-90 {c['width_10_90']:.2f} [{c['ci95']['width_10_90'][0]:.2f}, {c['ci95']['width_10_90'][1]:.2f}]")
    print(f"max |ln E_tot - second| = {out['max_abs_diff_lnE']:.3f}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
