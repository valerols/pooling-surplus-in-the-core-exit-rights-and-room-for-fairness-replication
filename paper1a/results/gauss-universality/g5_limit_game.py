"""G5 check 1: the limit game and the convex reference game for general shock laws, Gaussian noise.

Deterministic (no random draws). For each shock law and noise variance tau = sigma^2:
  h(s)    = (s/2) (D(tau) - D(tau/s)),  D(v) = E[|a + sqrt(v) N| - |a|] = int_0^v g(u) du,
            g(u) = density at zero of a + sqrt(u) N   (closed form for normal mixtures, quadrature otherwise);
  mu_n(s) = s h(n)/n - h(s)             expected isolation cost per market at the market split;
  F_inf   = budget of the limit game (coalition S worth h(|S|)), target h(n) w/W, by a linear program
            over class-symmetric anchors (two needs levels), HiGHS through scipy.optimize.linprog;
  Fbar    = budget of the convex reference game ubar(S) = |S| h(n)/n - phibar(|S|) of Lemma 2 of
            a working note, (i) from the single-coalition bound U (Lemma 143 (lem:convexU)), (ii) by the same LP;
  LB      = 2 c0 (1 - eps) / (n a_n MAD + 2 c0), the lower bound of Lemma 2.
Checks (each can fail):
  C1  phibar concave, 0 <= phibar <= mu_n            (Lemma 2(a))
  C2  |U(ubar) - LP(ubar)| small                     (Lemma 143 (lem:convexU) on the reference game)
  C3  Fbar >= LB                                     (Lemma 2(c))
  C4  F_inf >= Fbar                                  (Lemma 136 (lem:compare) with delta = eta = 0)
  C5  r_inf = F_inf Lbar/(2 Pibar) <= 1              (Theorem 4 (thm:pivot) in the limit game)
  C6  r_inf -> 1 and n F_inf MAD -> 2 c0 / vbar as n grows (reported, not thresholded)
What a failure would detect: C1 a wrong minorant; C2, C3 an error in the case analysis of Lemma 2; C4 a wrong
use of Lemma 136 (lem:compare); C6 a wrong constant (for example a factor 2 in c0 or vbar) or a limiting shortfall for
shock laws whose h is not convex.
Output: g5_limit_game.json and g5_limit_game.txt in this folder.
"""
import json, math, sys, time
import numpy as np
from scipy import integrate, special, stats
from scipy.optimize import linprog

SQ2PI = math.sqrt(2 * math.pi)

def folded_mean(m, s):
    if s == 0:
        return abs(m)
    return s * math.sqrt(2 / math.pi) * math.exp(-m * m / (2 * s * s)) + m * (1 - 2 * stats.norm.cdf(-m / s))

class Mixture:
    """Normal mixture sum p_k N(m_k, s_k^2)."""
    def __init__(self, name, comps):
        self.name, self.comps = name, comps
        self.f0 = sum(p * stats.norm.pdf(0, m, s) for p, m, s in comps)
    def D(self, v):
        return sum(p * (folded_mean(m, math.sqrt(s * s + v)) - folded_mean(m, s)) for p, m, s in self.comps)

class Quad:
    """Shock with g(u) given in closed form; D by quadrature."""
    def __init__(self, name, f0, g):
        self.name, self.f0, self.g = name, f0, g
    def D(self, v):
        val, err = integrate.quad(self.g, 0, v, epsabs=1e-13, epsrel=1e-12, limit=400)
        return val

def g_laplace(u, b=1.0):
    if u == 0:
        return 1 / (2 * b)
    x = math.sqrt(u) / b
    return (1 / (2 * b)) * special.erfcx(x / math.sqrt(2))

def g_cauchy(u):
    if u == 0:
        return 1 / math.pi
    return special.erfcx(1 / math.sqrt(2 * u)) / math.sqrt(2 * math.pi * u)

def g_uniform(u, c=2.0):
    if u == 0:
        return 1 / (2 * c)
    return (2 * stats.norm.cdf(c / math.sqrt(u)) - 1) / (2 * c)

LAWS = [
    Mixture("normal(0,1) [benchmark]", [(1.0, 0.0, 1.0)]),
    Quad("Laplace(1) [unimodal, kink at 0]", 0.5, g_laplace),
    Quad("Cauchy(1) [no mean]", 1 / math.pi, g_cauchy),
    Quad("uniform[-2,2]", 0.25, g_uniform),
    Mixture("bimodal 0.5N(-1.5,1)+0.5N(1.5,1) [f''(0)>0, h not convex]", [(0.5, -1.5, 1.0), (0.5, 1.5, 1.0)]),
    Mixture("skewed 0.7N(-0.5,1)+0.3N(1.5,0.25)", [(0.7, -0.5, 1.0), (0.3, 1.5, 0.5)]),
]

def h_table(law, tau, n):
    Dt = law.D(tau)
    h = np.zeros(n + 1)
    for s in range(1, n + 1):
        h[s] = 0.5 * s * (Dt - law.D(tau / s))
    h[1] = 0.0
    return h

def lp_budget(val, n, k, wH=2.0, wL=1.0):
    """Budget of the symmetric game S -> val[|S|] with k members of weight wH, n-k of weight wL,
    target val[n] w/W, over class-symmetric anchors. Variables (yH, yL, alpha); y = (1-alpha) r."""
    W = k * wH + (n - k) * wL
    pH, pL = val[n] * wH / W, val[n] * wL / W
    I, J = np.meshgrid(np.arange(k + 1), np.arange(n - k + 1), indexing="ij")
    I, J = I.ravel(), J.ravel()
    keep = ~(((I == 0) & (J == 0)) | ((I == k) & (J == n - k)))
    I, J = I[keep], J[keep]
    hv = val[I + J]
    A1 = np.column_stack([-I, -J, -hv]); b1 = -hv
    A2 = np.column_stack([-I, -J, -(I * pH + J * pL)]); b2 = -hv
    A_eq = np.array([[k, n - k, val[n]]]); b_eq = np.array([val[n]])
    res = linprog(c=[0, 0, -1], A_ub=np.vstack([A1, A2]), b_ub=np.concatenate([b1, b2]), A_eq=A_eq, b_eq=b_eq,
                  bounds=[(None, None), (None, None), (0, 1)], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x[2]

def U_bound(val, n, k, wH=2.0, wL=1.0):
    """Single-coalition bound U of the symmetric game with top-t weights (Lemma 143 (lem:convexU), Proposition 58(a) (prop:gnw(a)))."""
    W = k * wH + (n - k) * wL
    best = 1.0
    for t in range(1, n):
        Wt = min(t, k) * wH + max(t - k, 0) * wL
        P = val[n] * Wt / W
        M = val[n] - val[n - t]
        if P > M:
            best = min(best, (M - val[t]) / (P - val[t]))
    return best

def run(law, tau, n, rho):
    k = max(1, int(round(rho * n)))
    wH, wL = 2.0, 1.0
    W = k * wH + (n - k) * wL
    wbar = W / n
    MAD = (k * abs(wH / wbar - 1) + (n - k) * abs(wL / wbar - 1)) / n
    omega = wH / wL
    c0 = law.f0 * tau / 2
    h = h_table(law, tau, n)
    a_n = h[n] / n
    vbar = 0.5 * law.D(tau)
    s = np.arange(1, n)
    q = 1 - s / n
    mu = s * a_n - h[1:n]
    ratio = mu / (c0 * q)
    kap = float(ratio.min())
    s0 = max(1, int(math.floor(kap * MAD * n / (8 * omega))))
    eps = float(max(0.0, (1 - ratio[s0 - 1:]).max()))
    b = kap / (2 * s0)
    sa = np.arange(0, n + 1)
    phib = c0 * np.minimum(b * sa, (1 - eps) * (1 - sa / n))
    second = phib[2:] - 2 * phib[1:-1] + phib[:-2]
    c1 = bool(second.max() <= 1e-13 and (phib[1:n] <= mu + 1e-13).all() and phib.min() >= -1e-15)
    ubar = sa * a_n - phib
    conv_h = bool((h[2:] - 2 * h[1:-1] + h[:-2]).min() >= -1e-13)
    Fbar_U = U_bound(ubar, n, k)
    Fbar_LP = lp_budget(ubar, n, k)
    LB = 2 * c0 * (1 - eps) / (n * a_n * MAD + 2 * c0)
    Finf = lp_budget(h, n, k)
    Lbar = n * a_n * MAD
    Pibar = n * mu[-1]
    r_inf = Finf * Lbar / (2 * Pibar)
    return dict(law=law.name, tau=tau, n=n, k=k, MAD=MAD, c0=c0, a_n=a_n, vbar=vbar, h_convex=conv_h,
                kappa_min=kap, s0=s0, eps=eps, Pibar_over_c0=Pibar / c0,
                nF_inf_MAD=n * Finf * MAD, two_c0_over_an=2 * c0 / a_n, two_c0_over_vbar=2 * c0 / vbar,
                r_inf=r_inf, Fbar_U=Fbar_U, Fbar_LP=Fbar_LP, LB=LB, F_inf=Finf,
                C1=c1, C2=bool(abs(Fbar_U - Fbar_LP) <= 1e-7 * max(1, Fbar_U)), C3=bool(Fbar_U >= LB * (1 - 1e-9)),
                C4=bool(Finf >= Fbar_LP * (1 - 1e-7)), C5=bool(r_inf <= 1 + 1e-7))

if __name__ == "__main__":
    t0 = time.time()
    rows = []
    out = []
    hdr = "%-58s %5s %5s %4s %7s %9s %9s %9s %8s %8s %7s %s" % (
        "shock law", "tau", "n", "k", "convex", "nF*MAD", "2c0/a_n", "2c0/vbar", "r_inf", "Fbar/F", "eps", "C1..C5")
    out.append(hdr)
    for law in LAWS:
        for tau in (1 / 16, 1.0):
            for rho in (0.5, 0.25):
                for n in (10, 20, 40, 80, 160, 320):
                    r = run(law, tau, n, rho)
                    rows.append(r)
                    out.append("%-58s %5.3f %5d %4d %7s %9.5f %9.5f %9.5f %8.5f %8.5f %7.4f %s" % (
                        r["law"][:58], tau, n, r["k"], r["h_convex"], r["nF_inf_MAD"], r["two_c0_over_an"],
                        r["two_c0_over_vbar"], r["r_inf"], r["Fbar_U"] / r["F_inf"], r["eps"],
                        "".join("Y" if r[c] else "N" for c in ("C1", "C2", "C3", "C4", "C5"))))
                    print(out[-1], flush=True)
    fails = [(r["law"], r["tau"], r["n"], r["k"], c) for r in rows for c in ("C1", "C2", "C3", "C4", "C5") if not r[c]]
    out.append("")
    out.append("cells: %d; failed checks: %d %s" % (len(rows), len(fails), fails[:10]))
    out.append("runtime %.1f s; numpy %s" % (time.time() - t0, np.__version__))
    print("\n".join(out[-2:]))
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "g5_limit_game.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    with open(os.path.join(here, "g5_limit_game.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
