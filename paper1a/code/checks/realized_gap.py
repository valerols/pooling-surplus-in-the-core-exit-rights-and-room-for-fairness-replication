r"""realized_gap.py: gap(n) = median realized theta_0 - annealed theta_0, for n = 20 to 640 (Paper 1A; 
record results/realized-gap/).

For a shape set S, a venture with market margins y_1..y_m has the realized total
    ln E(theta) = logsumexp_{s in S} [ ln N(s) - theta n^{3/2} Rbar_s ],   Rbar_s = (1/m) sum_t ln(1/p_s(|y_t|)),
and its realized theta_0 solves ln E = 0. The annealed theta_0 replaces Rbar_s by A_s(n) = E ln(1/p_s(|Y|)),
Y ~ N(0, n + 1) (the census model, as annealed_total.py). The realized values beat the annealed ones because each
venture is free to use the shape that suits its own margins (the option value; logsumexp is convex).
Markets: like realized_energy_total.py, all markets enter (no selection near balance). A venture has
m = round(theta_ann(n) n^{3/2}) markets, its market count at the annealed threshold, with y_t = sqrt(n) a_t + xi_t,
a_t and xi_t standard normal (default_rng([20261107, 980, n]); 2,000 ventures per n).

Agreement probabilities come from checks/kway_independent.py, the deterministic one-dimensional integral (lninv_spline
for ln(1/p_s), lninv_integral for A_s), for equal shares and for unequal profiles alike. Each ln(1/p_s) is tabulated on
6,000 log-spaced points of [1e-7, 40] and interpolated linearly in ln y. In an earlier version the tables were Monte
Carlo (k = 4..12 and the unequal profiles) with a power law C y^(k-1) below the 2e-4 quantile, fitted on [y0, 3 y0];
that tail biased theta_k low for k >= 5 (results/kway-independent/), so the first run measured the gap against wrong
constants. Expectations over Y for the equal shapes (A_s and the theta_k check) use this script's own composite
Gauss-Legendre quadrature on graded intervals, which makes check (i) a test of the tables and not a restatement.

Shape sets.
  S1 (every n): the equal-k shapes, k = 2..12, with their exact unlabelled counts (nearly equal sizes).
  S2 (n = 20, 40): every profile whose term at the annealed root (full enumeration) is within Delta = 10 of the best;
      the omitted remainder is reported as the share of E_tot it carries at that root.
  The near-tied set at Delta = 10 is not enumerable beyond n = 40 (about 1e7 profiles at n = 640), so the gap is
  measured on S1 for every n and on S2 for n = 20, 40 to show how the extra profiles move it.
Checks: (i) one equal-k shape gives theta_k = ln k / (s0 J_k), J_k = 2 int_0^inf ln(1/p_k), which must agree to four
decimals with kway_independent.py's own adaptive-quadrature values (0.5938, 0.7397, 0.8234, 0.8239 for k = 2, 3, 6, 7,
standard normal shocks and noise and zero types); (ii) at n = 20, the realized median against the census value
(results/realized_energy_total.json.gz, theta_zero, 0.876).
Fit: log gap against log n over n >= 80, least squares with the standard error of the slope.
Seeds: ventures default_rng([20261107, 980, n, first index of the block]) in blocks of 250 (the same margins as the
first run, whatever the number of cores); bootstrap of the median default_rng([20261107, 981, n]). Deterministic given
the seeds; resumable per n. One n at a time, parallel over ventures and profiles with all cores.
  python checks/realized_gap.py --out ../results/realized_gap.json
Census statistic (--census-stat FILE, n = 20, shape set S2). The census value theta_zero of realized_energy_total.py is
not a median of per-venture roots: it is the root of a quadratic least-squares fit of ln E_tot on theta, over ventures
drawn at theta = 0.5, 0.6, ..., 1.2 (100 each), each with round(theta n^{3/2}) markets. This mode computes that same
statistic on simulated ventures, (A) in the census design with fresh margins (default_rng([20261107, 982, 20,
round(1000 theta), rep])), and (B) on the 2,000 ventures of the main run (m fixed at the annealed threshold), with a
bootstrap over ventures (default_rng([20261107, 983, 20]), 400 resamples).
  python checks/realized_gap.py --census-stat ../results/realized-gap/census_statistic_n20.json
"""
import argparse, json, math, os, sys, time, gzip
from multiprocessing import Pool
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realized_energy_total import profiles, ln_count
import kway_independent as KI

MASTER = 20261107
NS = [20, 40, 80, 160, 320, 640]
KS = list(range(2, 13))
V = 2000
S0 = 1 / math.sqrt(2 * math.pi)
GRID = np.geomspace(1e-7, 40, 6000)
LNG = np.log(GRID)
BLOCK = 250


def table_of(shares):
    """ln(1/p_s) on GRID, from the deterministic integral of kway_independent.py."""
    return KI.lninv_spline(shares)(GRID)


def lninv(lv, y):
    """ln(1/p) at |y|: linear interpolation in ln y on GRID; below GRID[0] the (k-1) ln(1/y) law; zero beyond 40."""
    y = np.abs(y); ly = np.log(np.maximum(y, 1e-300)); out = np.interp(ly, LNG, lv, right=0.0)
    small = y < GRID[0]
    if small.any():
        slope = (lv[0] - lv[1]) / (LNG[1] - LNG[0])
        out[small] = lv[0] + slope * (LNG[0] - ly[small])
    return out


def gl_nodes():
    """Composite Gauss-Legendre on graded intervals of [0, 40]: geometric near zero, then uniform."""
    br = np.concatenate([[0.0], np.geomspace(1e-8, 1e-1, 36), np.linspace(0.2, 14, 70), [20.0, 40.0]])
    x, w = np.polynomial.legendre.leggauss(24); X = []; Wt = []
    for a, b in zip(br[:-1], br[1:]):
        X.append((b - a) / 2 * x + (a + b) / 2); Wt.append((b - a) / 2 * w)
    return np.concatenate(X), np.concatenate(Wt)


XN, WN = gl_nodes()


def J_of(lv):
    return 2 * float(np.sum(WN * lninv(lv, XN)))


def A_of(lv, n):
    sd = math.sqrt(n + 1)
    dens = 2 * np.exp(-XN ** 2 / (2 * sd * sd)) / (sd * math.sqrt(2 * math.pi))
    return float(np.sum(WN * dens * lninv(lv, XN)))


def root_vec(lnN, R, n, lo=0.05, hi=5.0, it=80):
    """Theta solving logsumexp(lnN - theta n^1.5 R) = 0 for each row of R (ventures x shapes)."""
    lo = np.full(R.shape[0], lo); hi = np.full(R.shape[0], hi)
    for _ in range(it):
        m = (lo + hi) / 2; f = logsumexp(lnN[None, :] - m[:, None] * n ** 1.5 * R, axis=1)
        lo = np.where(f > 0, m, lo); hi = np.where(f > 0, hi, m)
    return (lo + hi) / 2


def profile_L(s):
    n = sum(s)
    return table_of([v / n for v in s])


def profile_A(s):
    n = sum(s)
    return KI.lninv_integral([v / n for v in s], sigma=math.sqrt(n + 1))


def venture_job(args):
    n, m, i0, i1, tabs = args
    rng = np.random.default_rng([MASTER, 980, n, i0]); out = []
    for _ in range(i0, i1):
        y = math.sqrt(n) * rng.standard_normal(m) + rng.standard_normal(m)
        out.append([float(np.mean(lninv(lv, y))) for lv in tabs])
    return out


def realized(n, m, tabs, ncpu):
    B = BLOCK; jobs = [(n, m, i, min(i + B, V), tabs) for i in range(0, V, B)]
    with Pool(ncpu) as pool:
        R = [r for part in pool.map(venture_job, jobs) for r in part]
    return np.array(R)


def summary(th):
    return dict(median=float(np.median(th)), mean=float(np.mean(th)), q10=float(np.quantile(th, 0.1)),
                q90=float(np.quantile(th, 0.9)))


def fit_root(th, y):
    """Root in theta of the quadratic least-squares fit of y on theta (as fit_curve and theta_at of realized_energy_total.py)."""
    b = np.linalg.lstsq(np.vstack([np.ones_like(th), th, th * th]).T, y, rcond=None)[0]
    f = lambda t: b[0] + b[1] * t + b[2] * t * t
    lo, hi = 0.3, 2.0
    if f(lo) * f(hi) > 0:
        return float("nan")
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(lo) * f(m) > 0 else (lo, m)
    return (lo + hi) / 2


def census_statistic(path):
    n = 20; ncpu = os.cpu_count() or 1; t0 = time.time(); grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]; reps = 100
    P = [s for k in range(2, n + 1) for s in profiles(n, k)]
    with Pool(ncpu) as pool:
        Aa = np.array(pool.map(profile_A, P, chunksize=16))
    lnNa = np.array([ln_count(s) for s in P]); th = root_vec(lnNa, Aa[None, :], n)[0]; terms = lnNa - th * n ** 1.5 * Aa
    keep = terms >= terms.max() - 10; shapes = [P[i] for i in np.where(keep)[0]]; lnN = lnNa[keep]
    with Pool(ncpu) as pool:
        tabs = pool.map(profile_L, shapes, chunksize=4)
    th_ann = float(root_vec(lnN, Aa[keep][None, :], n)[0]); m0 = int(round(th_ann * n ** 1.5))
    TH, LE = [], []
    for g in grid:
        m = int(round(g * n ** 1.5))
        for rep in range(reps):
            rng = np.random.default_rng([MASTER, 982, n, int(round(1000 * g)), rep])
            y = math.sqrt(n) * rng.standard_normal(m) + rng.standard_normal(m)
            S = np.array([float(np.sum(lninv(lv, y))) for lv in tabs])
            TH.append(g); LE.append(float(logsumexp(lnN - S)))
    TH = np.array(TH); LE = np.array(LE); brng = np.random.default_rng([MASTER, 983, n])
    a_root = fit_root(TH, LE)
    a_bs = [fit_root(TH[i], LE[i]) for i in (brng.integers(0, len(TH), len(TH)) for _ in range(400))]
    R = realized(n, m0, tabs, ncpu); roots = root_vec(lnN, R, n)
    G = np.array(grid); LEb = np.array([logsumexp(lnN[None, :] - g * n ** 1.5 * R, axis=1) for g in grid])
    b_root = fit_root(np.repeat(G, R.shape[0]), LEb.ravel())
    b_bs = []
    for _ in range(400):
        i = brng.integers(0, R.shape[0], R.shape[0]); b_bs.append(fit_root(np.repeat(G, len(i)), LEb[:, i].ravel()))
    out = dict(n=n, shape_set="S2", shapes=len(shapes), annealed=th_ann, grid=grid, reps_per_theta=reps,
               census_design=dict(root_of_quadratic_fit=a_root, se=float(np.nanstd(a_bs)),
                                  ci95=[float(np.nanquantile(a_bs, 0.025)), float(np.nanquantile(a_bs, 0.975))], ventures=len(TH)),
               main_run_ventures=dict(markets=m0, root_of_quadratic_fit=b_root, se=float(np.nanstd(b_bs)),
                                      ci95=[float(np.nanquantile(b_bs, 0.025)), float(np.nanquantile(b_bs, 0.975))],
                                      median_of_roots=float(np.median(roots)), mean_of_roots=float(np.mean(roots)), ventures=int(R.shape[0])),
               seconds=time.time() - t0, cpus=ncpu,
               note="The census theta_zero is the root of a fitted mean of ln E_tot across ventures, not a median of per-venture roots.")
    with open(path, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--census-stat"); a = ap.parse_args()
    if a.census_stat:
        return census_statistic(a.census_stat)
    t0 = time.time(); ncpu = os.cpu_count() or 1
    tab = {k: table_of([1 / k] * k) for k in KS}
    chk = {str(k): math.log(k) / (S0 * J_of(tab[k])) for k in KS}
    ref = {str(k): KI.theta(k)[1] for k in (2, 3, 6, 7)}
    chk_ok = all(abs(chk[k] - ref[k]) < 5e-5 for k in ref)
    print("check (i), theta_k from the tables:", {k: round(v, 6) for k, v in chk.items()}, "| reference:",
          {k: round(v, 6) for k, v in ref.items()}, "| four decimals:", chk_ok, f"({time.time() - t0:.0f} s)", flush=True)
    assert chk_ok, "check (i) fails: the tables do not reproduce theta_k"
    part = a.out.replace(".json", ".partial.jsonl"); done = {}
    if os.path.exists(part):
        for l in open(part):
            d = json.loads(l); done[(d["n"], d["set"])] = d
    for n in NS:
        sets = [("S1", None)] + ([("S2", None)] if n <= 40 else [])
        for sname, _ in sets:
            if (n, sname) in done:
                continue
            t1 = time.time()
            if sname == "S1":
                shapes = [[n // k + 1] * (n % k) + [n // k] * (k - n % k) for k in KS if k <= n]
                tabs = [tab[len(s)] for s in shapes]; lnN = np.array([ln_count(s) for s in shapes]); rem = None
            else:
                P = [s for k in range(2, n + 1) for s in profiles(n, k)]
                with Pool(ncpu) as pool:
                    Aa = np.array(pool.map(profile_A, P, chunksize=16))
                lnNa = np.array([ln_count(s) for s in P])
                th = root_vec(lnNa, Aa[None, :], n)[0]; terms = lnNa - th * n ** 1.5 * Aa
                keep = terms >= terms.max() - 10
                rem = float(1 - np.exp(logsumexp(terms[keep]) - logsumexp(terms)))
                shapes = [P[i] for i in np.where(keep)[0]]; lnN = lnNa[keep]
                with Pool(ncpu) as pool:
                    tabs = pool.map(profile_L, shapes, chunksize=4)
            A = np.array([A_of(lv, n) for lv in tabs]) if sname == "S1" else Aa[keep]
            th_ann = float(root_vec(lnN, A[None, :], n)[0])
            m = int(round(th_ann * n ** 1.5))
            R = realized(n, m, tabs, ncpu)
            th_real = root_vec(lnN, R, n)
            brng = np.random.default_rng([MASTER, 981, n])
            meds = [np.median(th_real[brng.integers(0, len(th_real), len(th_real))]) for _ in range(500)]
            d = dict(n=n, set=sname, shapes=len(shapes), omitted_share_at_root=rem, markets=m, annealed=th_ann,
                     realized=summary(th_real), gap_median=float(np.median(th_real) - th_ann), gap_median_se=float(np.std(meds)),
                     gap_mean=float(np.mean(th_real) - th_ann), seconds=time.time() - t1)
            with open(part, "a") as fh:
                fh.write(json.dumps(d) + "\n")
            done[(n, sname)] = d
            print(f"n = {n} {sname}: {len(shapes)} shapes, m = {m}, annealed {th_ann:.4f}, realized median "
                  f"{d['realized']['median']:.4f} mean {d['realized']['mean']:.4f} 10-90 [{d['realized']['q10']:.4f}, "
                  f"{d['realized']['q90']:.4f}], gap {d['gap_median']:+.4f}" + (f", omitted {rem:.1e}" if rem is not None else "")
                  + f" ({d['seconds']:.0f} s)", flush=True)
    rows = [done[k] for k in sorted(done)]
    big = [done[(n, "S1")] for n in NS if n >= 80]
    pos = [r for r in big if r["gap_median"] > 0]
    x = np.log([r["n"] for r in pos]); y = np.log([r["gap_median"] for r in pos])
    X = np.vstack([np.ones_like(x), x]).T; b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = float(np.sum((y - X @ b) ** 2) / (len(y) - 2)) if len(y) > 2 else float("nan")
    se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]) if len(y) > 2 else float("nan")
    from scipy.optimize import curve_fit
    try:
        pw, pc = curve_fit(lambda nn, c, e: c * nn ** (-e), np.array([r["n"] for r in big], float),
                           np.array([r["gap_median"] for r in big]), p0=[1.0, 1.0],
                           sigma=np.array([max(r["gap_median_se"], 1e-6) for r in big]), absolute_sigma=True, maxfev=20000)
        power = dict(c=float(pw[0]), exponent=float(pw[1]), se=float(math.sqrt(pc[1, 1])))
    except Exception as ex:
        power = dict(error=str(ex))
    census = json.load(gzip.open(os.path.join(os.path.dirname(a.out), "realized_energy_total.json.gz")))["theta_scale"]["unlabelled"]["20"]["theta_zero"]
    theta_peak = KI.theta(7)[1]
    out = dict(check_theta_k=chk, check_theta_k_reference=ref, check_four_decimals=chk_ok, theta_peak=theta_peak,
               annealed_640_minus_peak=done[(640, "S1")]["annealed"] - theta_peak, census_theta_zero_n20=census,
               census_difference_n20={s: done[(20, s)]["realized"]["median"] - census for s in ("S1", "S2")},
               fit=dict(exponent=float(b[1]), se=se, intercept=float(b[0]), points=len(pos),
                        n_used=[r["n"] for r in pos], note="log-log least squares over n >= 80 with gap > 0"),
               fit_power_weighted=power,
               gap_640=done[(640, "S1")]["gap_median"], gap_640_below_002=bool(done[(640, "S1")]["gap_median"] < 0.02),
               rows=rows, ventures_per_n=V, seconds=time.time() - t0, cpus=ncpu,
               note="Numerical, first moment; option value of the realized shape choice; deterministic agreement probabilities (kway_independent.py). Not a proof.")
    with open(a.out, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")
    os.remove(part)
    print(f"census n = 20: {census:.4f}; differences {out['census_difference_n20']}")
    print(f"fit log gap = c + e log n over n >= 80 with gap > 0 ({[r['n'] for r in pos]}): e = {b[1]:.3f} +- {se:.3f}; "
          f"weighted power fit over n >= 80: {power}; gap(640) = {out['gap_640']:.4f} +- {done[(640, 'S1')]['gap_median_se']:.4f}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
