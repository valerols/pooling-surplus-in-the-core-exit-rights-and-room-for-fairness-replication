"""Goal 4 checks: the first-moment upper end of the threshold with noise that is not normal.

Master seed 20261123. Part A cell (shock s, noise e, size n, share index j) uses default_rng([20261123, 41, s, e, n, j]),
part B default_rng([20261123, 42, s, e, n]), part C default_rng([20261123, 43, e, n, theta index]). Seeds are written
into the output.

Part A (the step of Theorem 3 of a working note that replaces the exact normal law). One market, one type,
positions z_i = a + eps_i, R = Z(N), kappa = |R|/(sigma sqrt n), a coalition S of k = round(x n) members. The script
estimates p(kappa) = Pr(S has zero slack | R) on bins of kappa in [0, 3] and compares it with the mean of
Phi(c(x) kappa) over the same bin, c(x) = sqrt(x/(1-x)). Sampling: noises from their law, v uniform on [-3, 3],
R = sigma sqrt(n) v, a = (R - sum eps)/n, importance weight f(a) (the density of the shock at a).
Reported: the largest |p_hat - Phi_bar| over the 12 bins, with the largest standard error of a bin, and the
Berry-Esseen term 0.56 rho3 / sqrt(n x (1-x)).
What a failure would detect: a wrong standard deviation of the cut sum or a wrong c(x) would give deviations of order
one that do not shrink with n.

Part B (the annealed bound for small and large coalitions). pi_n(s) = Pr(Z(S) Z(N) < 0) = E|F_a(-ebar_N) - F_a(-ebar_S)|,
estimated over the noises with the exact shock distribution function. Reported: pi_n(s) / (s0 sqrt((n-s)/(ns))) with
s0 = sigma f(0), for s = 1, 2, n/2, n-2, n-1. The proof needs this ratio bounded below by a positive constant.

Part C (illustration at small sizes, not a test of the theorem). For n = 12 and 16 and noise laws with the same s0,
the share of simulated games in which no proper coalition has zero slack at the market split, by theta, with
binomial standard errors. All 2^n - 2 coalitions are checked in every game.
Output: g4_threshold_check.txt, g4_threshold_check.json.
"""
import json, math, os, time
import numpy as np
from scipy import stats

MASTER = 20261123
TAU = 1.0 / 16
SIG = math.sqrt(TAU)

class Mix:
    def __init__(self, name, comps):
        self.name, self.comps = name, comps
        self.f0 = self.pdf(np.array([0.0]))[0]
    def pdf(self, a):
        return sum(p * stats.norm.pdf(a, m, s) for p, m, s in self.comps)
    def cdf(self, a):
        return sum(p * stats.norm.cdf(a, m, s) for p, m, s in self.comps)
    def sample(self, rng, size):
        ps = np.array([c[0] for c in self.comps]); idx = rng.choice(len(ps), size=size, p=ps)
        m = np.array([c[1] for c in self.comps])[idx]; s = np.array([c[2] for c in self.comps])[idx]
        return m + s * rng.standard_normal(size)
SHOCKS = [Mix("normal(0,1)", [(1.0, 0.0, 1.0)]), Mix("skewed 0.7N(-0.5,1)+0.3N(1.5,0.25)", [(0.7, -0.5, 1.0), (0.3, 1.5, 0.5)])]

def n_normal(rng, shape): return SIG * rng.standard_normal(shape)
def n_uniform(rng, shape): return SIG * math.sqrt(3) * (2 * rng.random(shape) - 1)
def n_rademacher(rng, shape): return SIG * rng.choice([-1.0, 1.0], shape)
def n_cexp(rng, shape): return SIG * (rng.exponential(1.0, shape) - 1.0)
def n_t5(rng, shape): return SIG * math.sqrt(0.6) * rng.standard_t(5, shape)
NOISES = [("normal", n_normal, 2 * math.sqrt(2 / math.pi)), ("uniform", n_uniform, 3 * math.sqrt(3) / 4),
          ("Rademacher", n_rademacher, 1.0), ("centred exponential", n_cexp, 12 / math.e - 2),
          ("Student t5", n_t5, None)]

def part_A(out, rows):
    out.append("Part A: conditional zero-slack probability against Phi(c kappa); N = 200000 weighted draws a cell")
    out.append("%-36s %-20s %4s %5s %10s %10s %10s" % ("shock", "noise", "n", "x", "max |dev|", "max s.e.", "BE term"))
    N = 200000
    edges = np.linspace(0, 3, 13)
    for si, sh in enumerate(SHOCKS):
        for ei, (nm, samp, rho3) in enumerate(NOISES):
            for n in (25, 100, 400):
                for j, x in enumerate((0.2, 0.5, 0.84)):
                    seed = [MASTER, 41, si, ei, n, j]
                    rng = np.random.default_rng(seed)
                    k = int(round(x * n)); xx = k / n; c = math.sqrt(xx / (1 - xx))
                    dev_max, se_max = 0.0, 0.0
                    num = np.zeros(12); den = np.zeros(12); num2 = np.zeros(12); phi = np.zeros(12)
                    for _ in range(4):
                        eps = samp(rng, (N // 4, n))
                        v = rng.uniform(-3, 3, N // 4)
                        R = SIG * math.sqrt(n) * v
                        E = eps.sum(axis=1)
                        a = (R - E) / n
                        wgt = sh.pdf(a)
                        ZS = k * a + eps[:, :k].sum(axis=1)
                        zero = (ZS * R >= 0).astype(float)
                        kap = np.abs(v)
                        b = np.minimum((kap / 0.25).astype(int), 11)
                        np.add.at(num, b, wgt * zero); np.add.at(den, b, wgt)
                        np.add.at(num2, b, (wgt * zero) ** 2 + 0.0); np.add.at(phi, b, wgt * stats.norm.cdf(c * kap))
                    p_hat = num / den; phi_bar = phi / den
                    se = np.sqrt(np.maximum(p_hat * (1 - p_hat), 1e-12) / (N / 12.0))
                    dev_max = float(np.abs(p_hat - phi_bar).max()); se_max = float(se.max())
                    be = None if rho3 is None else 0.56 * rho3 / math.sqrt(n * xx * (1 - xx))
                    rows.append(dict(part="A", seed=seed, shock=sh.name, noise=nm, n=n, x=xx, max_dev=dev_max, max_se=se_max, be=be))
                    out.append("%-36s %-20s %4d %5.2f %10.4f %10.4f %10s" % (sh.name[:36], nm, n, xx, dev_max, se_max,
                                                                            "n.a." if be is None else "%.4f" % be))

def part_B(out, rows):
    out.append("")
    out.append("Part B: pi_n(s) / (s0 sqrt((n-s)/(ns))), 400000 noise draws a cell (ratio, with its standard error)")
    out.append("%-36s %-20s %4s %s" % ("shock", "noise", "n", "s = 1, 2, n/2, n-2, n-1"))
    worst = 1e9
    for si, sh in enumerate(SHOCKS):
        for ei, (nm, samp, rho3) in enumerate(NOISES):
            for n in (10, 100):
                seed = [MASTER, 42, si, ei, n]
                rng = np.random.default_rng(seed)
                M = 400000
                acc = {s: [] for s in (1, 2, n // 2, n - 2, n - 1)}
                for _ in range(8):
                    eps = samp(rng, (M // 8, n))
                    tot = eps.sum(axis=1)
                    cs = np.cumsum(eps, axis=1)
                    for s in acc:
                        aS = -cs[:, s - 1] / s; aN = -tot / n
                        acc[s].append(np.abs(sh.cdf(aN) - sh.cdf(aS)))
                cells = []
                for s in sorted(acc):
                    vals = np.concatenate(acc[s])
                    scale = SIG * sh.f0 * math.sqrt((n - s) / (n * s))
                    ratio = float(vals.mean() / scale); se = float(vals.std(ddof=1) / math.sqrt(len(vals)) / scale)
                    worst = min(worst, ratio)
                    cells.append("%.4f (%.4f)" % (ratio, se))
                    rows.append(dict(part="B", seed=seed, shock=sh.name, noise=nm, n=n, s=s, ratio=ratio, se=se))
                out.append("%-36s %-20s %4d %s" % (sh.name[:36], nm, n, "  ".join(cells)))
    out.append("least ratio over all cells: %.4f" % worst)

def part_C(out, rows):
    out.append("")
    out.append("Part C: share of games with no zero-slack proper coalition (normal shock, s0 = sigma f(0) = %.4f), 200 games a cell" % (SIG / math.sqrt(2 * math.pi)))
    thetas = (2.0, 4.0, 6.0, 8.0, 12.0)
    out.append("%-20s %3s  %s" % ("noise", "n", "  ".join("theta=%-4g      " % t for t in thetas)))
    sh = SHOCKS[0]
    for n in (12, 16):
        idx = np.arange(1, (1 << n) - 1)
        B = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float32)
        for ei, (nm, samp, rho3) in enumerate(NOISES):
            cells = []
            for ti, th in enumerate(thetas):
                seed = [MASTER, 43, ei, n, ti]
                rng = np.random.default_rng(seed)
                T = int(round(th * n ** 1.5)); G = 200; good = 0
                for g in range(G):
                    z = (sh.sample(rng, T)[None, :] + samp(rng, (n, T))).astype(np.float32)
                    R = z.sum(axis=0)
                    alive = np.ones(B.shape[0], dtype=bool)
                    for lo in range(0, T, 64):
                        if not alive.any():
                            break
                        ZS = B[alive] @ z[:, lo:lo + 64]
                        ok = (ZS * R[None, lo:lo + 64] >= 0).all(axis=1)
                        ia = np.flatnonzero(alive); alive[ia[~ok]] = False
                    good += int(not alive.any())
                p = good / G; se = math.sqrt(max(p * (1 - p), 1e-9) / G)
                rows.append(dict(part="C", seed=seed, noise=nm, n=n, theta=th, T=T, games=G, share=p, se=se))
                cells.append("%.3f (%.3f)" % (p, se))
            out.append("%-20s %3d  %s" % (nm, n, "  ".join(cells)))

if __name__ == "__main__":
    t0 = time.time(); out = []; rows = []
    part_A(out, rows); print("A done %.0f s" % (time.time() - t0), flush=True)
    part_B(out, rows); print("B done %.0f s" % (time.time() - t0), flush=True)
    part_C(out, rows); print("C done %.0f s" % (time.time() - t0), flush=True)
    out.append("runtime %.0f s; numpy %s" % (time.time() - t0, np.__version__))
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "g4_threshold_check.txt"), "w").write("\n".join(out) + "\n")
    json.dump(rows, open(os.path.join(here, "g4_threshold_check.json"), "w"), indent=1)
    print("\n".join(out))
