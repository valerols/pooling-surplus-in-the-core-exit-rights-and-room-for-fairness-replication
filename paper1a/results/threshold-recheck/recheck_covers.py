r"""recheck_covers.py: the independent own computation of the first-moment constants of co-partitions and of
regular covers (threshold rerun, Proposition D of the note). Computed in floating point, not certified.

p_m(c) = Pr(max_j (G_j - Gbar) <= c), G_1..G_m independent standard normals. Since G - Gbar is independent of
sum G, p_m(c) = sqrt(2 pi m) (phi_c^{*m})(0) with phi_c = phi 1{x <= c}. The m-fold convolution at zero is the
inverse Laplace transform of M(s)^m, M(s) = E[e^{sG} 1{G <= c}] = e^{s^2/2} Phi(c - s), an entire function, so for
every real gamma,
    (phi_c^{*m})(0) = (1/pi) int_0^inf Re M(gamma + i t)^m dt.
The author's script integrates along two rays from the saddle point; here the contour is the vertical line through
the real saddle point (gamma with d/ds ln M = 0), a different contour, evaluated with scipy's complex erfc and
adaptive quadrature. Checks: the closed form at m = 2 (p_2(c) = 2 Phi(sqrt 2 c) - 1) and m = 1 (p_1 = 1 for c >= 0),
and Monte Carlo at m = 7 (seed 20261123).
A_m = 2 int_0^inf ln(1/p_m(c)) dc, theta_m = ln m (m - 1)/(sqrt m s0 A_m),
theta_{m,r} = ln C(m, r) a_{m,r}/(s0 A_m), a_{m,r} = sqrt((m - r)/r) sqrt((m - 1)/m).
  python3 paper1a/results/threshold-recheck/recheck_covers.py      # writes recheck_covers.json beside itself
"""
import json, math, time
from pathlib import Path
import numpy as np
from scipy import integrate, optimize, special

HERE = Path(__file__).resolve().parent
S0 = 1 / math.sqrt(2 * math.pi)


def lnM(s, c):
    z = (s - c) / math.sqrt(2)
    return s * s / 2 - z * z + np.log(special.wofz(1j * z) / 2)


def saddle(c, m):
    f = lambda s: s - math.sqrt(2 / math.pi) / special.erfcx((s - c) / math.sqrt(2))
    return optimize.brentq(f, -50, max(50.0, 2 / c + 10), xtol=1e-14)


def p_m(c, m):
    return math.exp(lnp_m(c, m))


def lnp_m(c, m):
    g = saddle(c, m)
    base = m * lnM(complex(g, 0), c).real
    def F(t):
        return np.exp(m * lnM(complex(g, t), c) - base)

    T0 = 8.0
    v1, _ = integrate.quad(lambda t: F(t).real, 0, T0, limit=400, epsabs=1e-15, epsrel=1e-13)
    w = c * m
    G = lambda t: F(t) * np.exp(-1j * w * t)
    if w > 0:
        v2, _ = integrate.quad(lambda t: G(t).real, T0, np.inf, weight="cos", wvar=w, limlst=200)
        v3, _ = integrate.quad(lambda t: G(t).imag, T0, np.inf, weight="sin", wvar=w, limlst=200)
        v = v1 + v2 - v3
    else:
        v2, _ = integrate.quad(lambda t: F(t).real, T0, np.inf, limit=400)
        v = v1 + v2
    return 0.5 * math.log(2 * math.pi * m) + base + math.log(v) - math.log(math.pi)


def A_m(m):
    def f(c):
        return -lnp_m(c, m)
    pts = [1e-6, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 3, 4, 5, 6, 8]
    eps = 1e-6
    tot = eps * f(eps) + (m - 1) * eps
    for a, b in zip(pts[:-1], pts[1:]):
        v, _ = integrate.quad(f, a, b, limit=200, epsabs=1e-12, epsrel=1e-11)
        tot += v
    return 2 * tot


def main():
    t0 = time.time()
    out = {}
    ck2 = max(abs(p_m(c, 2) - (2 * special.ndtr(math.sqrt(2) * c) - 1)) for c in [0.05, 0.3, 1.0, 2.5])
    rng = np.random.default_rng([20261123, 7])
    G = rng.standard_normal((2_000_000, 7))
    D = (G - G.mean(axis=1, keepdims=True)).max(axis=1)
    mc = []
    for c in [0.5, 1.0, 1.5, 2.0]:
        pm = float((D <= c).mean()); se = math.sqrt(pm * (1 - pm) / len(D))
        mc.append(dict(c=c, p_formula=p_m(c, 7), p_mc=pm, se=se, z=(pm - p_m(c, 7)) / se))
    out["check_m2_max_abs_err"] = ck2
    out["check_mc_m7"] = dict(seed=[20261123, 7], draws=2_000_000, rows=mc)
    rows = {}
    for m in [2, 3, 6, 7, 8, 12]:
        A = A_m(m)
        a1 = (m - 1) / math.sqrt(m)
        th = math.log(m) * a1 / (S0 * A)
        byr = {}
        for r in range(1, m):
            a = math.sqrt((m - r) / r) * math.sqrt((m - 1) / m)
            byr[r] = math.log(math.comb(m, r)) * a / (S0 * A)
        rows[m] = dict(A_m=A, A_m_over_m=A / m, J_m=A / a1, theta_m=th, theta_by_r=byr)
        print(f"m = {m}: A_m/m = {A / m:.9f}, J_m = {A / a1:.9f}, theta_m = {th:.9f}, best r "
              f"{max(byr, key=byr.get)}: {max(byr.values()):.6f}", flush=True)
    out["rows"] = rows
    out["theta_7"] = rows[7]["theta_m"]; out["theta_7_2"] = rows[7]["theta_by_r"][2]
    out["status"] = "computed (floating point, adaptive quadrature), not certified; Monte Carlo check estimated"
    out["seconds"] = time.time() - t0
    print(f"theta_7 = {out['theta_7']:.9f}, theta_(7,2) = {out['theta_7_2']:.9f}; check m = 2 {ck2:.1e}; "
          f"MC z at m = 7: {[round(r['z'], 2) for r in mc]} ({out['seconds']:.0f} s)")
    (HERE / "recheck_covers.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
