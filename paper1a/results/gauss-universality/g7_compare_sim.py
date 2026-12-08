"""G7 check 2: simulated games with non-Gaussian shocks and noises; the comparison with the convex reference game.

Master seed 20261123. Game (law l, size n, theta index j, repetition r) uses numpy.random.default_rng([20261123, l, n, j, r]),
and the seed list is written into every output record.

For each simulated game (one type, price gap one, no storage, T = round(theta n^1.5) markets, needs weights two for half
of the members and one for the others) the script computes, over all 2^n - 2 proper coalitions:
  v(S), the market split x*, V, the isolation costs iota(S) = x*(S) - v(S), Pi, L, and the budget F by a linear program
  (HiGHS) with one variable per member and the share alpha, and r = F L / (2 Pi).
It then builds a convex reference game as in Lemma 2 of a working note from the realised size averages
m(s) = mean over |S| = s of iota(S)/T, with a = V/(nT), kappa = min_s m(s)/(c0 (1-s/n)) and s0 = 1, computes its budget
Fbar (single-coalition bound, cross-checked by linear program), and the realised constants of Lemma 136 (lem:compare):
  delta = max_S (1 - iota(S)/(T phibar(|S|)))^+,  eta = max_S |sum_{i in S} e_i| / (T side(S)),  e_i = x*_i - T a,
  c = min_s phibar(s) n / side(s),  eps = Fbar (delta + eta n / c) / (1 - Fbar).
Checks (each can fail):
  D1  Lemma 1(a): xi_it <= |eps_it - mean eps_t| in every market, and sum_i x*_i = V
  D2  F L <= 2 Pi                                                  (Theorem 4(b) (thm:pivot(b)))
  D3  if delta + eps <= 1: F >= (1 - delta - eps) Fbar             (Lemma 136 (lem:compare) with the reference game of Lemma 2)
  D4  (C) of Lemma 2: a >= kappa c0 / 2, and the reference game's single-coalition bound equals its LP budget
D3 is a deterministic inequality, so one violation refutes the way the note applies Lemma 136 (lem:compare) (the choice of x-bar,
p-bar, phibar, the form of (H2)). The estimated means of r are reported with their Monte Carlo standard errors. They
describe these simulated models at these sizes. They are far below the thresholds of Theorems 1 and 2 and test neither.
Output: g7_compare_sim.jsonl (one record per game), g7_compare_sim.txt (summary).
"""
import json, math, os, sys, time
import numpy as np
from scipy.optimize import linprog
from g5_limit_game import lp_budget, U_bound

MASTER = 20261123
TAU = 1.0 / 16
SIG = math.sqrt(TAU)

def shock_normal(rng, T): return rng.standard_normal(T)
def shock_laplace(rng, T): return rng.laplace(0.0, 1.0, T)
def shock_bimodal(rng, T): return rng.standard_normal(T) + 1.5 * rng.choice([-1.0, 1.0], T)
def shock_cauchy(rng, T): return rng.standard_cauchy(T)
def shock_skewed(rng, T):
    pick = rng.random(T) < 0.7
    return np.where(pick, -0.5 + rng.standard_normal(T), 1.5 + 0.5 * rng.standard_normal(T))
def noise_normal(rng, shape): return SIG * rng.standard_normal(shape)
def noise_uniform(rng, shape): return SIG * math.sqrt(3) * (2 * rng.random(shape) - 1)
def noise_rademacher(rng, shape): return SIG * rng.choice([-1.0, 1.0], shape)
def noise_cexp(rng, shape): return SIG * (rng.exponential(1.0, shape) - 1.0)
def noise_t5(rng, shape): return SIG * math.sqrt(3.0 / 5.0) * rng.standard_t(5, shape)
def noise_laplace(rng, shape): return rng.laplace(0.0, SIG / math.sqrt(2), shape)

f0_bimodal = math.exp(-1.5 ** 2 / 2) / math.sqrt(2 * math.pi)
f0_skewed = 0.7 * math.exp(-0.125) / math.sqrt(2 * math.pi) + 0.3 * math.exp(-4.5) / (0.5 * math.sqrt(2 * math.pi))
LAWS = [
    ("normal shock, normal noise [benchmark]", shock_normal, noise_normal, 1 / math.sqrt(2 * math.pi)),
    ("Laplace shock, normal noise", shock_laplace, noise_normal, 0.5),
    ("bimodal shock, normal noise", shock_bimodal, noise_normal, f0_bimodal),
    ("normal shock, uniform noise", shock_normal, noise_uniform, 1 / math.sqrt(2 * math.pi)),
    ("normal shock, Rademacher noise", shock_normal, noise_rademacher, 1 / math.sqrt(2 * math.pi)),
    ("normal shock, centred exponential noise", shock_normal, noise_cexp, 1 / math.sqrt(2 * math.pi)),
    ("Cauchy shock, Student t5 noise", shock_cauchy, noise_t5, 1 / math.pi),
    ("skewed shock, Laplace noise", shock_skewed, noise_laplace, f0_skewed),
]
SIZES = (8, 12)
THETAS = (25, 100, 400)
REPS = 8

def subsets_matrix(n):
    idx = np.arange(1 << n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(float)

def one_game(law_id, n, j, rep, B):
    name, shock, noise, f0 = LAWS[law_id]
    seed = [MASTER, law_id, n, j, rep]
    rng = np.random.default_rng(seed)
    T = int(round(THETAS[j] * n ** 1.5))
    a = shock(rng, T)
    eps = noise(rng, (n, T))
    z = a[None, :] + eps
    ZN = z.sum(axis=0)
    xi = np.abs(z) * (z * ZN[None, :] < 0)
    d1 = float((xi - np.abs(eps - eps.mean(axis=0)[None, :])).max())
    xstar = xi.sum(axis=1)
    v = np.zeros(1 << n)
    for lo in range(0, T, 4096):
        zc = z[:, lo:lo + 4096]
        v += 0.5 * ((B @ np.abs(zc)) - np.abs(B @ zc)).sum(axis=1)
    V = v[-1]
    sizes = B.sum(axis=1).astype(int)
    k = n // 2
    w = np.array([2.0] * k + [1.0] * (n - k)); W = w.sum()
    p = V * w / W
    xS = B @ xstar; pS = B @ p
    iota = xS - v
    proper = (sizes > 0) & (sizes < n)
    Pi = float(sum(iota[(1 << n) - 1 - (1 << i)] for i in range(n)))
    L = float(np.abs(p - xstar).sum())
    Bp = B[proper]; vp = v[proper]
    A_ub = np.vstack([np.column_stack([-Bp, -vp]), np.column_stack([-Bp, -pS[proper]])])
    b_ub = np.concatenate([-vp, -vp])
    res = linprog(c=np.r_[np.zeros(n), -1.0], A_ub=A_ub, b_ub=b_ub, A_eq=np.r_[np.ones(n), V][None, :], b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    if res.status != 0:
        return dict(seed=seed, law=name, n=n, theta=THETAS[j], T=T, failed=res.message)
    F = float(res.x[-1])
    r = F * L / (2 * Pi) if Pi > 0 else None
    c0 = f0 * TAU / 2
    an = V / (n * T)
    m = np.array([iota[sizes == s].mean() / T for s in range(1, n)])
    s_ = np.arange(1, n); q = 1 - s_ / n
    kap = float((m / (c0 * q)).min())
    eps_ref = float(max(0.0, (1 - m / (c0 * q)).max()))
    b = kap / 2.0
    sa = np.arange(0, n + 1)
    phib = c0 * np.minimum(b * sa, (1 - eps_ref) * (1 - sa / n))
    ubar = sa * an - phib
    Fbar = U_bound(ubar, n, k); Fbar_lp = lp_budget(ubar, n, k)
    side = np.minimum(sizes, n - sizes)
    delta = float(np.maximum(0.0, 1 - iota[proper] / (T * phib[sizes[proper]])).max())
    e = xstar - T * an
    eta = float((np.abs(B[proper] @ e) / (T * side[proper])).max())
    cc = float((phib[1:n] * n / np.minimum(s_, n - s_)).min())
    out = dict(seed=seed, law=name, n=n, theta=THETAS[j], T=T, F=F, L=L, Pi=Pi, V=V, r=r, d1=d1,
               sum_check=float(abs(xstar.sum() - V)), kappa=kap, eps_ref=eps_ref, a_n=an, c0=c0, Fbar=Fbar, Fbar_lp=Fbar_lp,
               delta=delta, eta=eta, c=cc)
    out["D1"] = bool(d1 <= 1e-12 and out["sum_check"] <= 1e-8 * max(1.0, V))
    out["D2"] = bool(F * L <= 2 * Pi * (1 + 1e-7) + 1e-9)
    out["D4"] = bool(an >= kap * c0 / 2 and abs(Fbar - Fbar_lp) <= 1e-7)
    if 0 < Fbar < 1 and kap > 0:
        eps_cmp = Fbar * (delta + eta * n / cc) / (1 - Fbar)
        out["eps_cmp"] = eps_cmp
        out["informative"] = bool(delta + eps_cmp <= 1)
        out["D3"] = bool((not out["informative"]) or F >= (1 - delta - eps_cmp) * Fbar - 1e-7)
        out["bound_over_F"] = (1 - delta - eps_cmp) * Fbar / F if (out["informative"] and F > 0) else None
    else:
        out["informative"] = False; out["D3"] = True; out["bound_over_F"] = None
    return out

if __name__ == "__main__":
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    recs = []
    with open(os.path.join(here, "g7_compare_sim.jsonl"), "w") as fh:
        for n in SIZES:
            B = subsets_matrix(n)
            for law_id in range(len(LAWS)):
                for j in range(len(THETAS)):
                    for rep in range(REPS):
                        rec = one_game(law_id, n, j, rep, B)
                        recs.append(rec); fh.write(json.dumps(rec) + "\n"); fh.flush()
                    print("%s n=%d theta=%d done, %.0f s" % (LAWS[law_id][0], n, THETAS[j], time.time() - t0), flush=True)
    lines = ["planned games: %d; completed: %d; failed linear programs: %d" % (
        len(SIZES) * len(LAWS) * len(THETAS) * REPS, sum(1 for r in recs if "failed" not in r),
        sum(1 for r in recs if "failed" in r))]
    ok = [r for r in recs if "failed" not in r]
    for chk in ("D1", "D2", "D3", "D4"):
        lines.append("%s: %d of %d games pass" % (chk, sum(1 for r in ok if r[chk]), len(ok)))
    inf = [r for r in ok if r["informative"]]
    lines.append("games in which lem:compare is informative (delta + eps <= 1): %d of %d; there the bound over F lies between %.4f and %.4f" % (
        len(inf), len(ok), min([r["bound_over_F"] for r in inf] or [float("nan")]), max([r["bound_over_F"] for r in inf] or [float("nan")])))
    lines.append("games with F = 0: %d; with r undefined (Pi = 0): %d" % (sum(1 for r in ok if r["F"] <= 1e-9), sum(1 for r in ok if r["r"] is None)))
    lines.append("")
    lines.append("%-42s %3s %6s %5s %8s %8s %8s %8s %6s" % ("law", "n", "theta", "games", "mean r", "s.e.", "mean dlt", "mean eta", "inform"))
    for law in [l[0] for l in LAWS]:
        for n in SIZES:
            for th in THETAS:
                cell = [r for r in ok if r["law"] == law and r["n"] == n and r["theta"] == th and r["r"] is not None]
                rr = np.array([r["r"] for r in cell])
                lines.append("%-42s %3d %6d %5d %8.4f %8.4f %8.4f %8.4f %6d" % (
                    law, n, th, len(cell), rr.mean(), rr.std(ddof=1) / math.sqrt(len(rr)),
                    np.mean([r["delta"] for r in cell]), np.mean([r["eta"] for r in cell]), sum(1 for r in cell if r["informative"])))
    lines.append("runtime %.0f s; numpy %s" % (time.time() - t0, np.__version__))
    open(os.path.join(here, "g7_compare_sim.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
