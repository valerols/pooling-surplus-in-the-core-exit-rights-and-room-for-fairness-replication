"""Independent check g5g7: exact evaluation of Proposition N(a) to (c) of a working note for Rademacher noise.

Deterministic. Normal or bimodal shock, Rademacher noise of variance sigma^2 (mu4 = 1, so mu4~ = 3), n members.
The noise means U (of S) and W (of N minus S) are discrete, so E Y and E Y^2 are exact finite sums of
E[Y^k | eps] = s^k int_I |a - a_S|^k f(a) da, computed by Gauss-Legendre quadrature on I (smooth integrand).
Checks: mu_n(s) <= (f1/f0) c0 q; mu_n(s) >= kappa'' c0 q (n >= n_kappa only); |mu_n/(c0 q) - 1| <= eps~(s)
(infimum over a grid of eta); E Y^2 <= (mu4~^{3/4}/3) B_s.  Output: recheck_propN.txt
"""
import math, sys
import numpy as np
from scipy import stats

SQ2PI = math.sqrt(2 * math.pi)
LAWS = {"normal": [(1, 0, 1)], "bimodal": [(0.5, -1.5, 1), (0.5, 1.5, 1)]}
def f(comps, x): return sum(w * np.exp(-((x - m) / s) ** 2 / 2) / (s * SQ2PI) for w, m, s in comps)
XG, WG = np.polynomial.legendre.leggauss(40)

def cond_moments(comps, s, aS, aN):
    lo, hi = min(aS, aN), max(aS, aN)
    x = (hi - lo) / 2 * XG + (hi + lo) / 2
    g = f(comps, x) * (hi - lo) / 2
    d = np.abs(x - aS)
    return s * float((WG * d * g).sum()), s * s * float((WG * d * d * g).sum())

def main():
    out = []
    mu4t = 3.0
    for law, comps in LAWS.items():
        xs = np.linspace(-10, 10, 200001); fx = f(comps, xs); f0 = float(f(comps, 0.0)); f1 = float(fx.max())
        wmod = lambda eta: float(np.abs(fx[np.abs(xs) <= eta] - f0).max())
        eta0 = max(e for e in np.linspace(1e-3, 3, 3000) if wmod(e) <= f0 / 2)
        for sig2 in (1 / 16, 1.0):
            sig = math.sqrt(sig2); c0 = f0 * sig2 / 2
            kap2 = 0.25 * min(1, eta0 / (4 * math.sqrt(mu4t) * sig)); nk = math.ceil(64 * mu4t * sig2 / eta0 ** 2)
            for n in (12, 40):
                for s in sorted({1, 2, n // 4, n // 2, n - 2, n - 1}):
                    q = 1 - s / n
                    kS = np.arange(s + 1); pS = stats.binom.pmf(kS, s, 0.5); U = sig * (2 * kS - s) / s
                    kW = np.arange(n - s + 1); pW = stats.binom.pmf(kW, n - s, 0.5); Wv = sig * (2 * kW - (n - s)) / (n - s)
                    EY = EY2 = 0.0
                    for pu, u in zip(pS, U):
                        for pw, wv in zip(pW, Wv):
                            eN = (s * u + (n - s) * wv) / n
                            m1, m2 = cond_moments(comps, s, -u, -eN)
                            EY += pu * pw * m1; EY2 += pu * pw * m2
                    rel = EY / (c0 * q)
                    etas = np.linspace(0.01, 5, 500)
                    epst = min((wmod(e) + math.sqrt(2) * mu4t * f1 * sig2 / (s * e * e)) / f0 for e in etas)
                    Bs = f1 * sig ** 3 * math.sqrt(s) * q ** 1.5
                    okA = rel <= f1 / f0 + 1e-12 and (n < nk or rel >= kap2)
                    okB = abs(rel - 1) <= epst + 1e-12
                    okC = EY2 <= mu4t ** 0.75 / 3 * Bs * (1 + 1e-12)
                    out.append("%-7s sig2=%.4f n=%3d s=%3d  mu/(c0q)=%.5f  [kappa''=%.4f, n_kappa=%d]  |rel-1|=%.4f <= eps~=%.4f  "
                               "EY^2/bound=%.4f  %s" % (law, sig2, n, s, rel, kap2, nk, abs(rel - 1), epst,
                                                        EY2 / (mu4t ** 0.75 / 3 * Bs), "ok" if okA and okB and okC else "FAIL"))
    out.append("failures: %d of %d" % (sum("FAIL" in l for l in out), len(out)))
    open(sys.argv[1] if len(sys.argv) > 1 else "recheck_propN.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out[-8:]))

if __name__ == "__main__":
    main()
