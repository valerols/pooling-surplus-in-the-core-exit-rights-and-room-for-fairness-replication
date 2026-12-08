"""Independent check g5g7: independent recomputation of the limit-game numbers of a working note and a working note.

Deterministic, no random draws. Written without reading the author's scripts' numerical method.

Route (independent of the author's heat-kernel and characteristic-function forms):
  v_t(S) = (1/2)(sum_{i in S}|z_i| - |Z(S)|), so h(s) = (s/2)(Psi_1 - Psi_s) with Psi_s = E(|a + mean of s noises| - |a|).
  * Symmetric noise, any shock (Fubini on |x+u| - |x| = int_0^u sign(x+v) dv):
        Psi_s = 2 int_0^inf P(-v <= a <= v) P(mean noise > v) dv.
    Used for normal noise (mean noise ~ N(0, sigma^2/s)).
  * Rademacher noise: the mean of s noises is sigma(2B - s)/s with B ~ Bin(s, 1/2); exact finite sum of
    E|a + c| - E|a|, with E|a + c| in closed form for normal mixtures.
  * Centred exponential noise: the mean is sigma(G/s - 1), G ~ Gamma(s, 1); one-dimensional quadrature.
  vbar = Psi_1 / 2, a_n = (Psi_1 - Psi_n)/2, mu_n(s) = (s/2)(Psi_s - Psi_n), c0 = f(0) sigma^2 / 2.
  The budget of the limit game (and of the reference game of Lemma 2) with two needs levels is a linear program over
  class-symmetric anchors (both games and the target are invariant under permutations within a class, and the
  feasible set of (anchor, share) is convex, so a class-symmetric best anchor exists). Variables y = (1 - alpha) r.
Output: recheck_limit_game.txt
"""
import math, sys, time
import numpy as np
from scipy import integrate, stats
from scipy.optimize import linprog
from scipy.special import ndtr

SQ2PI = math.sqrt(2 * math.pi)
def phi(x): return math.exp(-x * x / 2) / SQ2PI
def m_abs(mu, sd):
    x = mu / sd
    return sd * (x * (2 * ndtr(x) - 1) + 2 * phi(x))

def mix_cdf(comps):
    return lambda x: sum(w * ndtr((x - m) / s) for w, m, s in comps)
SHOCKS = {
    "normal": (mix_cdf([(1, 0, 1)]), 1 / SQ2PI, [(1, 0, 1)]),
    "Laplace": (lambda x: 0.5 * math.exp(x) if x < 0 else 1 - 0.5 * math.exp(-x), 0.5, None),
    "Cauchy": (lambda x: 0.5 + math.atan(x) / math.pi, 1 / math.pi, None),
    "uniform[-2,2]": (lambda x: min(1.0, max(0.0, (x + 2) / 4)), 0.25, None),
    "bimodal": (mix_cdf([(0.5, -1.5, 1), (0.5, 1.5, 1)]), phi(1.5), [(0.5, -1.5, 1), (0.5, 1.5, 1)]),
    "skewed": (mix_cdf([(0.7, -0.5, 1), (0.3, 1.5, 0.5)]),
               0.7 * phi(0.5) + 0.3 * phi(3.0) / 0.5, [(0.7, -0.5, 1), (0.3, 1.5, 0.5)]),
}

def psi_normal_noise(shock, sd):
    """Psi for a mean noise N(0, sd^2): 2 int_0^inf P(|a| <= v) P(N(0,sd^2) > v) dv."""
    F = SHOCKS[shock][0]
    g = lambda v: (F(v) - F(-v)) * ndtr(-v / sd)
    pts = [sd, 2 * sd, 4 * sd] + ([2.0] if shock == "uniform[-2,2]" else [])
    pts = sorted(p for p in pts if p < 12 * sd)
    val, err = integrate.quad(g, 0, 12 * sd, points=pts, limit=400, epsabs=1e-17, epsrel=1e-13)
    tail, _ = integrate.quad(g, 12 * sd, np.inf, limit=200, epsabs=1e-20, epsrel=1e-12)
    return 2 * (val + tail)

def g_mix(comps, c):
    return sum(w * (m_abs(m + c, s) - m_abs(m, s)) for w, m, s in comps)

def psi_rademacher(shock, sigma, s):
    comps = SHOCKS[shock][2]
    k = np.arange(s + 1)
    pmf = stats.binom.pmf(k, s, 0.5)
    c = sigma * (2 * k - s) / s
    return float(sum(p * g_mix(comps, ci) for p, ci in zip(pmf, c)))

def psi_cexp(shock, sigma, s):
    comps = SHOCKS[shock][2]
    dens = lambda x: stats.gamma.pdf(x, s)
    f = lambda x: dens(x) * g_mix(comps, sigma * (x / s - 1))
    lo, hi = max(0.0, s - 12 * math.sqrt(s)), s + 14 * math.sqrt(s) + 20
    val, _ = integrate.quad(f, lo, hi, points=[s], limit=400, epsabs=1e-17, epsrel=1e-12)
    return val

def psi_table(shock, noise, sigma2, nmax):
    sigma = math.sqrt(sigma2)
    out = np.zeros(nmax + 1)
    for s in range(1, nmax + 1):
        if noise == "normal":
            out[s] = psi_normal_noise(shock, sigma / math.sqrt(s))
        elif noise == "Rademacher":
            out[s] = psi_rademacher(shock, sigma, s)
        elif noise == "cexp":
            out[s] = psi_cexp(shock, sigma, s)
    return out

def budget_two_class(val, n, k, target):
    """Budget of the symmetric game with value val[|S|] and a two-level target (pH for k members, pL for n-k)."""
    pH, pL = target
    rows_ub, b_ub = [], []
    for i in range(k + 1):
        for j in range(n - k + 1):
            if (i, j) in ((0, 0), (k, n - k)):
                continue
            vS = val[i + j]; pS = i * pH + j * pL
            rows_ub.append([-i, -j, -vS]); b_ub.append(-vS)
            rows_ub.append([-i, -j, -pS]); b_ub.append(-vS)
    res = linprog([0, 0, -1], A_ub=np.array(rows_ub, float), b_ub=np.array(b_ub), A_eq=[[k, n - k, val[n]]],
                  b_eq=[val[n]], bounds=[(None, None), (None, None), (0, 1)], method="highs")
    assert res.status == 0, res.message
    return float(res.x[2])

def cell(shock, noise, sigma2, n, k, psi):
    f0 = SHOCKS[shock][1]
    c0 = f0 * sigma2 / 2
    s = np.arange(0, n + 1)
    h = s / 2 * (psi[1] - psi[: n + 1]); h[0] = 0.0
    an = (psi[1] - psi[n]) / 2
    mu = s * an - h
    vbar = psi[1] / 2
    w = np.array([2.0] * k + [1.0] * (n - k)); W = w.sum(); wbar = W / n
    mad = float(np.abs(w / wbar - 1).mean())
    pH, pL = h[n] * 2 / W, h[n] * 1 / W
    Finf = budget_two_class(h, n, k, (pH, pL))
    Lbar = h[n] * mad
    Pibar = n * mu[n - 1]
    rinf = Finf * Lbar / (2 * Pibar)
    q = 1 - s[1:n] / n
    ratio = mu[1:n] / (c0 * q)
    d2 = h[2:] - 2 * h[1:-1] + h[:-2]
    return dict(c0=c0, vbar=vbar, an=an, mad=mad, Finf=Finf, rinf=rinf, nFmad=n * Finf * mad, k2=2 * c0 / vbar,
                kmin=float(ratio.min()), eps=float(np.abs(ratio - 1).max()), convex=bool(d2.min() >= -1e-10),
                d2min=float(d2.min()), h=h, mu=mu, ratio=ratio)

def ref_game_check(C, n, k):
    """Lemma 2 with kappa = least ratio, s0 = 1 (b = kappa/2), eps = max relative error over all sizes."""
    c0, an, mad = C["c0"], C["an"], C["mad"]
    kap = min(1.0, C["kmin"]); eps = min(0.5, max(0.0, float((1 - C["ratio"]).max())))
    b = kap / 2
    s = np.arange(0, n + 1)
    phib = c0 * np.minimum(b * s, (1 - eps) * (1 - s / n))
    ok_minor = bool(np.all(phib[1:n] <= C["mu"][1:n] + 1e-15) and np.all(phib >= -1e-15))
    ubar = s * an - phib
    W = 2 * k + (n - k)
    Fbar = budget_two_class(ubar, n, k, (an * n * 2 / W, an * n / W))
    lower = 2 * c0 * (1 - eps) / (n * an * mad + 2 * c0)
    s0ok = 1 <= kap * mad * n / 16
    return dict(Fbar=Fbar, lower=lower, ok_minor=ok_minor, lower_ok=(Fbar >= lower - 1e-12) if s0ok else None,
                cmp_ok=C["Finf"] >= Fbar - 1e-12, s0ok=s0ok)

def main():
    t0 = time.time()
    lines = []
    P = lambda *a: lines.append(" ".join(str(x) for x in a))
    sig2 = 1 / 16
    ps = psi_table("normal", "normal", sig2, 50)
    cf = [0.0] + [2 * (math.sqrt(1 + sig2 / s) - 1) / SQ2PI for s in range(1, 51)]
    P("C0 control: max |Psi_s - closed form| (normal/normal, sigma^2 = 1/16, s <= 50) =",
      "%.2e" % max(abs(a - b) for a, b in zip(ps[1:], cf[1:])))
    ps = psi_table("normal", "Rademacher", 1.0, 1)
    P("C0' control: Rademacher Psi_1 at sigma^2 = 1:", "%.12f" % ps[1], "closed form E|a+1| - E|a| =",
      "%.12f" % (m_abs(1, 1) - m_abs(0, 1)))
    P("")
    P("Part A: 2c0/vbar for the six shock laws of G5 (normal noise)")
    for sh in SHOCKS:
        row = []
        for s2 in (1 / 16, 1.0):
            vb = psi_normal_noise(sh, math.sqrt(s2)) / 2
            row.append(SHOCKS[sh][1] * s2 / vb)
        P("  %-14s sigma^2=1/16: %.4f   sigma^2=1: %.4f" % (sh, row[0], row[1]))
    P("")
    P("Part B: limit game, normal noise, n = 10..320, k = n/2 and n/4")
    P("  %-10s %6s %4s %4s %7s %8s %8s %8s %8s %8s %6s" % ("shock", "sig2", "n", "k", "convex", "nF*MAD", "2c0/vb",
                                                         "r_inf", "kap_min", "Fbar/F", "checks"))
    results = []
    for sh in SHOCKS:
        for s2 in (1 / 16, 1.0):
            psi = psi_table(sh, "normal", s2, 320)
            for n in (10, 20, 40, 80, 160, 320):
                for k in (n // 2, n // 4):
                    C = cell(sh, "normal", s2, n, k, psi)
                    R = ref_game_check(C, n, k)
                    ok = R["ok_minor"] and R["cmp_ok"] and (R["lower_ok"] in (True, None)) and C["rinf"] <= 1 + 1e-9
                    results.append((sh, "normal", s2, n, k, C, R, ok))
                    P("  %-10s %6.4f %4d %4d %7s %8.4f %8.4f %8.5f %8.4f %8.5f %6s" % (sh[:10], s2, n, k, C["convex"],
                      C["nFmad"], C["k2"], C["rinf"], C["kmin"], R["Fbar"] / C["Finf"], "ok" if ok else "FAIL"))
    P("")
    P("Part C: limit game with non-normal noise (exact laws of the noise mean), n = 10..160")
    for sh in ("normal", "bimodal", "skewed"):
        for nz in ("Rademacher", "cexp", "normal"):
            for s2 in (1 / 16, 1.0):
                psi = psi_table(sh, nz, s2, 160)
                for n in (10, 20, 40, 80, 160):
                    for k in (n // 2, n // 4):
                        C = cell(sh, nz, s2, n, k, psi)
                        R = ref_game_check(C, n, k)
                        ok = R["ok_minor"] and R["cmp_ok"] and (R["lower_ok"] in (True, None)) and C["rinf"] <= 1 + 1e-9
                        results.append((sh, nz, s2, n, k, C, R, ok))
                        P("  %-8s %-10s %6.4f %4d %4d convex=%-5s d2min=% .2e nF*MAD=%.4f 2c0/vb=%.4f r_inf=%.5f kap_min=%.4f %s"
                          % (sh, nz, s2, n, k, C["convex"], C["d2min"], C["nFmad"], C["k2"], C["rinf"], C["kmin"],
                             "ok" if ok else "FAIL"))
    P("")
    P("cells:", len(results), "failed:", sum(1 for r in results if not r[7]))
    P("runtime %.1f s" % (time.time() - t0))
    open(sys.argv[1] if len(sys.argv) > 1 else "recheck_limit_game.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))

if __name__ == "__main__":
    main()
