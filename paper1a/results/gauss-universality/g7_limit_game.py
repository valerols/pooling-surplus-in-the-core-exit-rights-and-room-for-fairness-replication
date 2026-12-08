"""G7 check 1: the limit game and the convex reference game for non-Gaussian noise.

Deterministic (no random draws). Shock a with characteristic function phi_a, i.i.d. noise with characteristic
function phi_e (mean zero, variance tau). For a coalition of size s, with ebar_s the mean of s noises,
  Psi_s = E(|a + ebar_s| - |a|) = (2/pi) int_0^inf Re[ phi_a(t) (1 - phi_e(t/s)^s) ] / t^2 dt
(from E|X| = (2/pi) int_0^inf (1 - Re phi_X(t))/t^2 dt), evaluated by composite Gauss-Legendre quadrature (20 points on each of 600 panels of [0, tmax], where the
shock's characteristic function is below 1e-30 beyond tmax). Then
  h(s) = (s/2)(Psi_1 - Psi_s),  a_n = (Psi_1 - Psi_n)/2,  mu_n(s) = (s/2)(Psi_s - Psi_n),  vbar = Psi_1/2.
The limit game, the reference game of Lemma 2 of a working note and the linear programs are those of
g5_limit_game.py. Checks C1 to C5 as there, plus
  C0  normal shock and normal noise reproduce the closed form of Lemma 134(a) (lem:gn(a)) to 1e-13
  C7  Lemma 3' of a working note: s |mu_n(s)/(c0 (1-s/n)) - 1| <= (mu4t K tau/sqrt2 + |f'(0)| |m3|/tau)/f(0)
      with mu4t = max(kurtosis, 3), K = sup|f''|, m3 the third moment of the noise
  C8  kappa_min = min_s mu_n(s)/(c0 (1-s/n)) > 0 (reported)
The column "convex" says whether every second difference of h is above -1e-10, a tolerance above the quadrature error,
so it flags only clear failures of convexity.
What a failure would detect: as in g5_limit_game.py, and for non-Gaussian noise a limiting shortfall of the iterated
limit, a wrong constant 2 c0/vbar, or a term of order s^(-1/2) in the mean for skewed noise.
Output: g7_limit_game.json, g7_limit_game.txt.
"""
import json, math, os, time
import numpy as np
from scipy import integrate, stats
from g5_limit_game import lp_budget, U_bound

class Shock:
    def __init__(self, name, comps):
        self.name, self.comps = name, comps
        self.f0 = sum(p * stats.norm.pdf(0, m, s) for p, m, s in comps)
        self.fp0 = sum(p * stats.norm.pdf(0, m, s) * (m / s ** 2) for p, m, s in comps)
        x = np.arange(-12, 12, 1e-4)
        f2 = np.zeros_like(x)
        for p, m, s in comps:
            u = (x - m) / s
            f2 += p * (u * u - 1) * stats.norm.pdf(u) / s ** 3
        self.K = float(np.abs(f2).max())
        self.tmax = 12.0 / min(s for _, _, s in comps)
    def cf(self, t):
        return sum(p * np.exp(1j * m * t - 0.5 * (s * t) ** 2) for p, m, s in self.comps)

SHOCKS = [
    Shock("normal(0,1)", [(1.0, 0.0, 1.0)]),
    Shock("bimodal 0.5N(-1.5,1)+0.5N(1.5,1)", [(0.5, -1.5, 1.0), (0.5, 1.5, 1.0)]),
    Shock("skewed 0.7N(-0.5,1)+0.3N(1.5,0.25)", [(0.7, -0.5, 1.0), (0.3, 1.5, 0.5)]),
]

_FACT = [math.factorial(k) for k in range(24)]
def _series(u, coef):
    acc = np.zeros_like(u) + coef[-1]
    for k in range(len(coef) - 2, -1, -1):
        acc = acc * u + coef[k]
    return acc
def d_normal(x): return np.expm1(-0.5 * x * x)
def d_laplace(x):
    y = 0.5 * x * x
    return -y / (1.0 + y)
def d_uniform(x):
    u = math.sqrt(3) * x
    small = np.abs(u) < 0.5
    us = np.where(small, 1.0, u)
    ser = _series(np.where(small, u * u, 0.0), [0.0] + [(-1) ** k / _FACT[2 * k + 1] for k in range(1, 9)])
    return np.where(small, ser, np.sin(us) / us - 1.0)
def d_rademacher(x): return -2.0 * np.sin(0.5 * x) ** 2
def d_cexp(x):
    small = np.abs(x) < 0.5
    ser = _series(np.where(small, -1j * x, 0.0), [0.0, 0.0] + [1.0 / _FACT[k] for k in range(2, 22)])
    num = np.where(small, ser, np.exp(-1j * x) - 1.0 + 1j * x)
    return num / (1.0 - 1j * x)
def d_t5(x):
    u = math.sqrt(3.0) * np.abs(x)
    small = u < 0.5
    coef = [0.0, 0.0] + [(-1) ** k / _FACT[k] + (-1) ** (k - 1) / _FACT[k - 1] + (-1) ** k / (3.0 * _FACT[k - 2])
                         for k in range(2, 22)]
    ser = _series(np.where(small, u, 0.0), coef)
    return np.where(small, ser, np.exp(-u) * (1 + u + u * u / 3.0) - 1.0)
NOISES = [("normal", d_normal, 3.0, 0.0), ("Laplace", d_laplace, 6.0, 0.0), ("uniform", d_uniform, 1.8, 0.0),
          ("Rademacher", d_rademacher, 1.0, 0.0), ("centred exponential", d_cexp, 9.0, 2.0),
          ("Student t5", d_t5, 9.0, 0.0)]

def c_log1p(z):
    """log(1 + z) for complex z, accurate for small |z| (numpy's complex log1p is not)."""
    a, b = z.real, z.imag
    return 0.5 * np.log1p(2 * a + a * a + b * b) + 1j * np.arctan2(b, 1.0 + a)

def c_expm1(z):
    """exp(z) - 1 for complex z, accurate for small |z|."""
    a, b = z.real, z.imag
    return np.expm1(a) * np.cos(b) - 2.0 * np.sin(0.5 * b) ** 2 + 1j * np.exp(a) * np.sin(b)

def one_minus_power(d, s):
    """1 - (1 + d)^s without cancellation when d is small (vectorized; s broadcasts)."""
    d = d.astype(complex)
    small = np.abs(d) < 0.5
    a = -c_expm1(s * c_log1p(np.where(small, d, 0.0)))
    bdir = 1.0 - np.power(1.0 + np.where(small, 0.0, d), s)
    return np.where(small, a, bdir)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(20)
def gl_nodes(tmax, panels):
    edges = np.linspace(0.0, tmax, panels + 1)
    mid = 0.5 * (edges[1:] + edges[:-1]); half = 0.5 * (edges[1:] - edges[:-1])
    t = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    w = (half[:, None] * _GL_W[None, :]).ravel()
    return t, w

def Psi_all(shock, d_e, sig, nmax, panels=600):
    """Psi_s for s = 1..nmax by composite Gauss-Legendre quadrature (20 points on each of `panels` panels)."""
    t, w = gl_nodes(shock.tmax, panels)
    ss = np.arange(1, nmax + 1, dtype=float)
    out = np.zeros(nmax + 1)
    ca = shock.cf(t)
    for lo in range(0, nmax, 20):
        sb = ss[lo:lo + 20]
        x = sig * t[:, None] / sb[None, :]
        val = (ca[:, None] * one_minus_power(d_e(x), sb[None, :])).real / (t * t)[:, None]
        out[1 + lo:1 + lo + len(sb)] = 2.0 / math.pi * (w[:, None] * val).sum(axis=0)
    return out

def run_combo(shock, noise, tau, nmax, sizes, rho_list):
    name, d_e, kurt, m3n = noise
    sig = math.sqrt(tau)
    psi = Psi_all(shock, d_e, sig, nmax)
    rows = []
    c0 = shock.f0 * tau / 2
    vbar = psi[1] / 2
    for n in sizes:
        s = np.arange(1, n)
        h = np.zeros(n + 1)
        h[1:] = 0.5 * np.arange(1, n + 1) * (psi[1] - psi[1:n + 1])
        h[1] = 0.0
        a_n = h[n] / n
        mu = 0.5 * s * (psi[1:n] - psi[n])
        q = 1 - s / n
        ratio = mu / (c0 * q)
        kap = float(ratio.min())
        srel = float((s * np.abs(ratio - 1)).max())
        bound3 = (max(kurt, 3.0) * shock.K * tau / math.sqrt(2) + abs(shock.fp0) * abs(m3n) * sig ** 3 / tau) / shock.f0
        for rho in rho_list:
            k = max(1, int(round(rho * n)))
            W = 2.0 * k + (n - k)
            wbar = W / n
            MAD = (k * abs(2 / wbar - 1) + (n - k) * abs(1 / wbar - 1)) / n
            row = dict(shock=shock.name, noise=name, tau=tau, n=n, k=k, MAD=MAD, c0=c0, a_n=a_n, vbar=vbar,
                       kappa_min=kap, s_rel_max=srel, lemma3_bound=bound3,
                       h_convex=bool((h[2:] - 2 * h[1:-1] + h[:-2]).min() >= -1e-10),
                       h_min_second_difference=float((h[2:] - 2 * h[1:-1] + h[:-2]).min()))
            if kap > 0:
                s0 = max(1, int(math.floor(kap * MAD * n / 16)))
                eps = float(max(0.0, (1 - ratio[s0 - 1:]).max()))
                b = kap / (2 * s0)
                sa = np.arange(0, n + 1)
                phib = c0 * np.minimum(b * sa, (1 - eps) * (1 - sa / n))
                ubar = sa * a_n - phib
                second = phib[2:] - 2 * phib[1:-1] + phib[:-2]
                Fbar_U = U_bound(ubar, n, k); Fbar_LP = lp_budget(ubar, n, k)
                LB = 2 * c0 * (1 - eps) / (n * a_n * MAD + 2 * c0)
                Finf = lp_budget(h, n, k)
                Pibar = n * mu[-1]
                r_inf = Finf * n * a_n * MAD / (2 * Pibar)
                row.update(s0=s0, eps=eps, F_inf=Finf, Fbar_U=Fbar_U, Fbar_LP=Fbar_LP, LB=LB, r_inf=r_inf,
                           nF_inf_MAD=n * Finf * MAD, two_c0_over_vbar=2 * c0 / vbar, Pibar_over_c0=Pibar / c0,
                           C1=bool(second.max() <= 1e-12 and (phib[1:n] <= mu + 1e-11).all()),
                           C2=bool(abs(Fbar_U - Fbar_LP) <= 1e-7), C3=bool(Fbar_U >= LB * (1 - 1e-8)),
                           C4=bool(Finf >= Fbar_LP * (1 - 1e-6)), C5=bool(r_inf <= 1 + 1e-6),
                           C7=bool(srel <= bound3))
            rows.append(row)
    return rows

if __name__ == "__main__":
    t0 = time.time()
    sh = SHOCKS[0]
    worst = 0.0
    for tau in (1 / 16, 1.0):
        for s in (1, 2, 5, 40, 160):
            exact = (math.sqrt(1 + tau / s) - 1) * math.sqrt(2 / math.pi)
            worst = max(worst, abs(Psi_all(sh, d_normal, math.sqrt(tau), 160)[s] - exact))
            worst = max(worst, abs(Psi_all(sh, d_normal, math.sqrt(tau), 160, panels=1200)[s] - exact))
    out = ["C0: largest |Psi_s - closed form| for normal shock and noise: %.2e (must be below 1e-13)" % worst]
    print(out[0], flush=True)
    rows = []
    out.append("%-36s %-20s %6s %4s %4s %6s %8s %8s %8s %8s %8s %7s %s" % (
        "shock", "noise", "tau", "n", "k", "convex", "kap_min", "nF*MAD", "2c0/vbar", "r_inf", "Fbar/F", "eps", "C1-5,7"))
    for shock in SHOCKS:
        for noise in NOISES:
            for tau in (1 / 16, 1.0):
                rr = run_combo(shock, noise, tau, 160, (10, 20, 40, 80, 160), (0.5, 0.25))
                rows += rr
                for r in rr:
                    if "F_inf" in r:
                        out.append("%-36s %-20s %6.3f %4d %4d %6s %8.4f %8.4f %8.4f %8.5f %8.5f %7.4f %s" % (
                            r["shock"][:36], r["noise"], r["tau"], r["n"], r["k"], r["h_convex"], r["kappa_min"],
                            r["nF_inf_MAD"], r["two_c0_over_vbar"], r["r_inf"], r["Fbar_U"] / r["F_inf"], r["eps"],
                            "".join("Y" if r[c] else "N" for c in ("C1", "C2", "C3", "C4", "C5", "C7"))))
                    else:
                        out.append("%-36s %-20s %6.3f %4d %4d kappa_min = %.4f <= 0: no reference game" % (
                            r["shock"][:36], r["noise"], r["tau"], r["n"], r["k"], r["kappa_min"]))
                    print(out[-1], flush=True)
    done = [r for r in rows if "F_inf" in r]
    fails = [(r["shock"], r["noise"], r["tau"], r["n"], r["k"], c) for r in done
             for c in ("C1", "C2", "C3", "C4", "C5", "C7") if not r[c]]
    out.append("")
    out.append("cells: %d; with a reference game: %d; failed checks: %d %s" % (len(rows), len(done), len(fails), fails[:12]))
    out.append("C0 %s; runtime %.1f s" % ("passed" if worst < 1e-13 else "FAILED", time.time() - t0))
    print("\n".join(out[-2:]))
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "g7_limit_game.txt"), "w").write("\n".join(out) + "\n")
    json.dump(rows, open(os.path.join(here, "g7_limit_game.json"), "w"), indent=1)
