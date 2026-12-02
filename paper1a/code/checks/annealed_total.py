r"""annealed_total.py: theta_0(n), where the shape-summed expected number of zero-slack partitions equals one at
typical (nominal) margins, for n = 10 to 500 (Paper 1A; record results/annealed-total/).

Definition. The PROGRESS note of results/realized-energy-total/ names the check ("the annealed shape-summed first
moment") without a formula, so the task's default is used, with the margins entering through their nominal law:
    ln E_tot(theta, n) = logsumexp over k = 2..n and profiles s of [ ln N(s) - T A_s(n) ],   T = theta n^{3/2},
    A_s(n) = E ln(1/p_s(|Y|)),  Y ~ N(0, n + 1)  (the census model: y_t = sum_i z_it / sqrt n, z_it = a_t + e_it),
N(s) the exact unlabelled count and p_s the agreement probability, from checks/kway_independent.py (lninv_integral:
the deterministic one-dimensional integral, Gauss-Legendre in ln y against the half-normal density of |Y|). T A_s is the expected
value of the realized sum_t ln(1/p_s(|y_t|)), so E_tot is the realized total at typical margins: averaged over shapes,
not over margins. (Averaging p itself over the margins, E prod_t p = (E p)^T, would give a different constant, with
int (1 - p) in place of int ln(1/p), and would not tend to theta_k.) theta_0(n) is the root of ln E_tot = 0 (bisection;
ln E_tot decreases in theta).

Methods.
 * exact, n = 10, 12, ..., N_EXACT: every profile.
 * pruned, n = 50, 60, 70, 80: only the profiles with k <= 9 parts, all of size >= n/(2k). This is a lower bound on
   E_tot, hence on theta_0. The share of E_tot it misses is measured on the exact range, at the root, and reported.
 * equal, every n up to 500: the nearly equal profile per k <= 16 only, a lower bound on theta_0 (its A is that of
   exactly equal shares, as before).
 In an earlier version p_s came from Monte Carlo tables (seeds [20261107, 950, n] and [20261107, 960, k]) with a power
 law C y^(k-1) below the 2e-4 quantile, fitted on [y0, 3 y0]; that tail biased A_s up and theta_0 down
 (results/kway-independent/). The run is now deterministic and uses no random numbers.
 A quadratic (Laplace) expansion in the shares around equal parts was tried and dropped. Its curvature coefficient,
 from Monte Carlo finite differences, varied by a factor of 4 between seeds (k = 6: alpha sqrt(n) from -1.3 to -5.5),
 so it gives no reliable approximation beyond the pruned range.
Check against known values: (i) restricted to one equal-k shape, theta_0(n) tends to theta_k = ln k / (s0 J_k)
(0.593848, 0.739709, 0.823388, 0.823888 for k = 2, 3, 6, 7), checked at n = 10^4 k, 10^6 k, 10^8 k; (ii) at n = 10 to 20, theta_0(n) compared with
the realized theta_zero of results/realized_energy_total.json.gz.
Fit: theta_0(n) = theta* + a / sqrt(n) + b ln(n) / n, least squares with standard errors from the residuals, over
n >= 50 (pruned values, only 4 points) and, as a check, over n >= 20 (exact and pruned).
Deterministic, no seeds. Resumable per n (results/annealed_total.partial.jsonl). One n at a time, parallel over
profiles with all cores.
  python checks/annealed_total.py --out ../results/annealed_total.json
"""
import argparse, json, math, os, sys, time, gzip
from multiprocessing import Pool
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realized_energy_total import profiles, ln_count
import kway_independent as KI

MASTER = 20261107
N_EXACT = 40
K_MAX = 16
NS = list(range(10, N_EXACT + 1, 2)) + [50, 60, 70, 80]
NS_EQUAL = NS + [100, 150, 200, 300, 500]
K_PRUNE, FRAC_PRUNE = 9, 0.5
S0 = 1 / math.sqrt(2 * math.pi)


def A_of(shares, n):
    """E ln(1/p(|Y|)), Y ~ N(0, n + 1), from checks/kway_independent.py."""
    return KI.lninv_integral(shares, sigma=math.sqrt(n + 1))


def exact_job(s):
    n = sum(s)
    return ln_count(s), A_of([v / n for v in s], n), len(s)


def root(f, lo=0.05, hi=5.0):
    if f(lo) < 0 or f(hi) > 0:
        return float("nan")
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    return (lo + hi) / 2


_AEQ = {}


def A_equal(k, n):
    if (k, n) not in _AEQ:
        _AEQ[(k, n)] = A_of([1 / k] * k, n)
    return _AEQ[(k, n)]


def gen(n, k, lo, mx):
    if k == 1:
        return [[n]] if lo <= n <= mx else []
    out = []
    for v in range(min(mx, n - lo * (k - 1)), lo - 1, -1):
        if v * k < n:
            break
        out += [[v] + r for r in gen(n - v, k - 1, lo, v)]
    return out


def pruned_set(n):
    return [s for k in range(2, K_PRUNE + 1) for s in gen(n, k, math.ceil(FRAC_PRUNE * n / k), n)]


def equal_terms(n, T):
    lnE = []
    for k in range(2, K_MAX + 1):
        if k > n:
            continue
        q, r = divmod(n, k); s = [q + 1] * r + [q] * (k - r)
        lnE.append(ln_count(s) - T * A_equal(k, n))
    return lnE


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args()
    t0 = time.time(); ncpu = os.cpu_count() or 1
    theta_peak = KI.theta_shares([1 / 7] * 7)
    chk = {}
    for k in (2, 3, 6, 7):
        chk[str(k)] = {str(n): root(lambda th: ln_count([n // k] * k) - th * n ** 1.5 * A_equal(k, n))
                       for n in (10 ** 4 * k, 10 ** 6 * k, 10 ** 8 * k)}
        chk[str(k)]["theta_k_from_integral"] = KI.theta_shares([1 / k] * k)
    print("check (i), single equal shape:", json.dumps(chk), flush=True)
    part = a.out.replace(".json", ".partial.jsonl"); done = {}
    if os.path.exists(part):
        for l in open(part):
            d = json.loads(l); done[d["n"]] = d
    for n in NS:
        if n in done:
            continue
        t1 = time.time(); rec = dict(n=n)
        T = lambda th: th * n ** 1.5
        rec["theta0_equal"] = root(lambda th: logsumexp(equal_terms(n, T(th))))
        P = [s for k in range(2, n + 1) for s in profiles(n, k)] if n <= N_EXACT else pruned_set(n)
        rec["method"] = "exact" if n <= N_EXACT else f"pruned (k <= {K_PRUNE}, parts >= {FRAC_PRUNE} n/k)"
        with Pool(ncpu) as pool:
            R = pool.map(exact_job, P, chunksize=16)
        lnN = np.array([r[0] for r in R]); A = np.array([r[1] for r in R]); K = np.array([r[2] for r in R])
        th0 = root(lambda th: logsumexp(lnN - T(th) * A)); rec["theta0"] = th0; rec["profiles"] = len(P)
        terms = lnN - T(th0) * A; tot = logsumexp(terms)
        rec["share_by_k_at_root"] = {str(k): float(np.exp(logsumexp(terms[K == k]) - tot)) for k in sorted(set(K.tolist()))}
        rec["top_profiles"] = [P[i] for i in np.argsort(-terms)[:5]]
        if n <= N_EXACT:
            keep = np.array([len(s) <= K_PRUNE and min(s) >= math.ceil(FRAC_PRUNE * n / len(s)) for s in P])
            rec["pruned_share_missed"] = float(1 - np.exp(logsumexp(terms[keep]) - tot))
            rec["theta0_pruned_rule"] = root(lambda th: logsumexp(lnN[keep] - T(th) * A[keep]))
        rec["seconds"] = time.time() - t1
        with open(part, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        done[n] = rec
        print(f"n = {n}: {rec['method']}: theta0 {th0:.4f} ({len(P)} profiles), equal-only {rec['theta0_equal']:.4f}"
              + (f", pruned rule {rec['theta0_pruned_rule']:.4f}, missed share {rec['pruned_share_missed']:.1e}" if n <= N_EXACT else "")
              + f" ({rec['seconds']:.0f} s)", flush=True)
    eq_only = {}
    for n in NS_EQUAL:
        T = lambda th: th * n ** 1.5
        eq_only[str(n)] = root(lambda th: logsumexp(equal_terms(n, T(th))))
    rows = [done[n] for n in NS]
    real = json.load(gzip.open(os.path.join(os.path.dirname(a.out), "realized_energy_total.json.gz")))["theta_scale"]["unlabelled"]
    chk2 = {str(n): dict(annealed=done[n]["theta0"], realized=real[str(n)]["theta_zero"],
                         difference=done[n]["theta0"] - real[str(n)]["theta_zero"]) for n in range(10, 21, 2)}
    def fit(sel):
        X = np.array([[1, 1 / math.sqrt(r["n"]), math.log(r["n"]) / r["n"]] for r in sel]); y = np.array([r["theta0"] for r in sel])
        b = np.linalg.lstsq(X, y, rcond=None)[0]; dof = len(y) - 3
        s2 = float(np.sum((y - X @ b) ** 2) / dof) if dof > 0 else float("nan")
        se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]) if dof > 0 else float("nan")
        return dict(n_min=min(r["n"] for r in sel), points=len(y), theta_star=float(b[0]), se=se, a=float(b[1]), b=float(b[2]),
                    dof=dof, within_2se_of_peak=(bool(abs(b[0] - theta_peak) <= 2 * se) if dof > 0 else None))
    fits = [fit([r for r in rows if r["n"] >= 50]), fit([r for r in rows if r["n"] >= 20])]
    out = dict(definition="ln E_tot = logsumexp_s [ln N(s) - theta n^{3/2} E ln(1/p_s(|Y|))], Y ~ N(0, n+1)",
               check_single_shape=chk, check_realized=chk2, fits=fits, rows=rows, theta0_equal_only=eq_only,
               theta_peak=theta_peak, theta0_equal_only_500_minus_peak=eq_only["500"] - theta_peak,
               seconds=time.time() - t0, cpus=ncpu, note="Numerical, first moment at typical margins; deterministic (kway_independent.py). Not a proof.")
    json.dump(out, open(a.out, "w"), indent=1)
    os.remove(part)
    print("check (ii):", json.dumps(chk2))
    for f in fits:
        print(f"fit n >= {f['n_min']} ({f['points']} points): theta* = {f['theta_star']:.4f} +- {f['se']:.4f}, a = {f['a']:.3f}, "
              f"b = {f['b']:.3f}; within 2 se of theta_7 = {theta_peak:.4f}: {f['within_2se_of_peak']}")
    print("equal-only lower bound:", json.dumps({k: round(v, 4) for k, v in eq_only.items()}), f"; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
