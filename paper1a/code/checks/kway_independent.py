r"""kway_independent.py: an independent computation of the first-moment constants theta_k of equal k-way co-partitions
(Paper 1A, Section 4.3; sharp-form to partition). It settles the disagreement between results/copartition-constants/ and kway_bounds
in make_threshold_tex.py for k >= 6.

Definition (as in both scripts). With G_1..G_k iid N(0, 1) and Gbar their mean,
  p_k(y) = P(max_j (G_j - Gbar) <= c),  c = (k - 1) y / sqrt(k),
  J_k = int ln(1/p_k(|y|)) dy = 2 int_0^inf ln(1/p_k(y)) dy,   theta_k = ln k / (s0 J_k),  s0 = 1/sqrt(2 pi).

Method: a one-dimensional formula for p_k, deterministic, with no Monte Carlo.
  G - Gbar is independent of Gbar, so p_k(c) = P(all G_j <= c | sum G = 0) = sqrt(2 pi k) f^{*k}(0), where
  f(y) = phi(y) 1{y <= c} and f^{*k} is its k-fold convolution. With M(s) = int f(y) e^{s y} dy = e^{s^2/2} Phi(c - s),
  an entire function, Laplace inversion gives f^{*k}(0) = (1/2 pi i) int M(s)^k ds along any vertical line. The line
  is taken through the saddle point lambda (where the tilted law has mean zero, lambda = phi(c - lambda)/Phi(c - lambda))
  and bent into the two rays lambda + rho e^{+-i alpha}, alpha = 5 pi/8, along which M decays exponentially. By
  symmetry f^{*k}(0) = (1/pi) Im int_0^inf M(lambda + rho e^{i alpha})^k e^{i alpha} d rho, computed by composite
  Gauss-Legendre quadrature in log form (M through the Faddeeva function w, scipy.special.wofz). For c < 1e-3 the series
  ln p_k = ln(vol(cS) phi_{k-1}(0)) - k (k - 1) c^2 / (2 (k + 1)) + O(c^4) is used, vol(cS) = c^{k-1} k^{k-1/2}/(k-1)!.
  J_k by adaptive quadrature (scipy.integrate.quad, relative tolerance 1e-10) over [y_s, 10/a] with breakpoints
  (a = (k - 1)/sqrt(k)); the series is integrated in closed form on [0, y_s]; beyond c = 10, ln(1/p_k) < 1e-20.

Checks (all written to the output):
  1. k = 2: p_2(c) = erf(c) in closed form; largest |error in ln p| over c in [1e-9, 6].
  2. k = 3: p_3 against the triangle formula of checks/certify_threeway_constant.py (scipy quad), and theta_3 against
     the Arb enclosure of results/threeway_constant_certified.json.
  3. Convergence: alpha = 9 pi/16 instead of 5 pi/8, and twice the quadrature nodes and panels; largest change in theta_k.
  4. Monte Carlo, k = 5..8: 40,000,000 draws per k (seed numpy default_rng([20261107, 800 + k])); the integral of
     ln(1/p_k) over the region p_k > 1e-3 against the exact one, with a jackknife standard error over 40 batches.
  6. Unequal shares (ln_p_shares): equal shares against ln_p (k = 2..8, 40 values of y each); and
     Monte Carlo for six share profiles (2,000,000 draws each, seed [20261108, 1000 + i]) at six quantiles of max_j W_j,
     z-scores; and continuity of the small-y series at its switch point.
  5. Importance sampling near zero, k = 5..8: p_k = vol(cS) phi_{k-1}(0) E_U exp(-|x|^2/2), x uniform on the simplex cS
     (Dirichlet weights over the vertices, 1,000,000 draws, seed [20261107, 700 + k]), at six values of c below the
     Monte Carlo region; z-scores against the exact ln p_k.
Status: numerical (deterministic floating point), not certified; for k = 3 it lies inside the Arb enclosure.
Run (from paper1a/code): python checks/kway_independent.py   (a few minutes, mostly the Monte Carlo check)
Out: ../results/kway_independent.json
"""
import json, math, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy import special, optimize, integrate

RES = Path(__file__).resolve().parents[2] / "results"
warnings.filterwarnings("ignore", category=integrate.IntegrationWarning)
S0 = 1 / math.sqrt(2 * math.pi)
KS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 24, 32, 48]


def ln_M(s, c):
    """Ln M(s) = s^2/2 + ln Phi(c - s) for complex s, in the form that neither overflows nor cancels."""
    s = np.asarray(s, complex); z = c - s
    a = (s.real >= c) | ((z * z).real <= 0)
    out = np.empty_like(s)
    sa = s[a]; out[a] = sa * c - c * c / 2 + np.log(0.5 * special.wofz(1j * (sa - c) / math.sqrt(2)))
    zb, sb = z[~a], s[~a]
    out[~a] = sb * sb / 2 + np.log1p(-0.5 * np.exp(-zb * zb / 2) * special.wofz(1j * zb / math.sqrt(2)))
    return out


def ln_M_vec(s, c):
    """Ln M(s; c) = s^2/2 + ln Phi(c - s), elementwise for complex s and real c of broadcastable shapes."""
    s, c = np.broadcast_arrays(np.asarray(s, complex), np.asarray(c, float))
    z = c - s; a = (s.real >= c) | ((z * z).real <= 0); out = np.empty(s.shape, complex)
    out[a] = s[a] * c[a] - c[a] ** 2 / 2 + np.log(0.5 * special.wofz(1j * (s[a] - c[a]) / math.sqrt(2)))
    zb, sb = z[~a], s[~a]
    out[~a] = sb * sb / 2 + np.log1p(-0.5 * np.exp(-zb * zb / 2) * special.wofz(1j * zb / math.sqrt(2)))
    return out


def saddle(c):
    """Lambda with lambda = phi(c - lambda)/Phi(c - lambda), K = ln M(lambda), and the tilted variance."""
    r = lambda lam: math.sqrt(2 / math.pi) / special.erfcx((lam - c) / math.sqrt(2))
    hi = c + 2 / c + 2
    while hi - r(hi) < 0:
        hi *= 2
    lam = optimize.brentq(lambda l: l - r(l), -1.0, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
    var = 1 - c * lam if lam < 5 else 1 / (lam * lam)
    K = (lam * c - c * c / 2 + math.log(0.5 * special.erfcx((lam - c) / math.sqrt(2)))) if lam >= c \
        else lam * lam / 2 + special.log_ndtr(c - lam)
    return lam, K, var


def lnvolphi(k):
    """ln(k^{k-1/2}/(k-1)! (2 pi)^{-(k-1)/2}): volume of the simplex S (c = 1) times the largest density on it."""
    return (k - 0.5) * math.log(k) - special.gammaln(k) - (k - 1) / 2 * math.log(2 * math.pi)


def ln_p(k, c, alpha=5 * math.pi / 8, nodes=400, panels=8):
    if c < 1e-3:
        return lnvolphi(k) + (k - 1) * math.log(c) - k * (k - 1) * c * c / (2 * (k + 1))
    lam, K, var = saddle(c); sd = math.sqrt(var); ea = complex(math.cos(alpha), math.sin(alpha))
    V = min(max(12 / math.sqrt(k), 60 * sd / (abs(math.cos(alpha)) * k * c)), 400.0)
    xg, wg = np.polynomial.legendre.leggauss(nodes); e = np.linspace(0, V, panels + 1)
    v = np.concatenate([0.5 * (b - a) * xg + 0.5 * (a + b) for a, b in zip(e[:-1], e[1:])])
    w = np.concatenate([0.5 * (b - a) * wg for a, b in zip(e[:-1], e[1:])])
    I = np.sum(w * np.exp(k * (ln_M(lam + (v / sd) * ea, c) - K))) * ea / sd
    return 0.5 * math.log(2 * math.pi * k) + k * K + math.log(I.imag / math.pi)



def _r(t, c):
    return math.sqrt(2 / math.pi) / special.erfcx((t - c) / math.sqrt(2))


def _K_real(t, c):
    """Ln M(t; c) for real t (arrays), stable."""
    return np.where(t >= c, t * c - c * c / 2 + np.log(0.5 * special.erfcx((np.maximum(t, c) - c) / math.sqrt(2))),
                    t * t / 2 + special.log_ndtr(c - t))


def _K2_real(t, c):
    """Variance of N(t, 1) cut at c from above (the second derivative of ln M), with its asymptote far below c."""
    b = c - t; r = _r(t, c); bb = np.minimum(b, -1.0)
    return np.where(b < -8, 1 / bb ** 2 - 6 / bb ** 4, 1 - b * r - r * r)


def simplex_consts(x):
    """Ln C0 and m2 with p_x(y) = C0 y^(k-1) (1 - m2 y^2/2 + O(y^4)) as y -> 0."""
    x = np.asarray(x, float); k = len(x); u = np.sqrt(x)
    Qm = np.linalg.qr(np.column_stack([u, np.eye(k)[:, :k - 1]]))[0][:, 1:]
    B = ((np.diag(u) - np.outer(x, u)) / (1 - x)[:, None]) @ Qm
    V = []
    for j in range(k):
        keep = np.arange(k) != j
        V.append(np.linalg.solve(B[keep], np.ones(k - 1)))
    V = np.array(V)
    lnC0 = math.log(abs(np.linalg.det(V[1:] - V[0]))) - special.gammaln(k) - (k - 1) / 2 * math.log(2 * math.pi)
    m2 = (np.sum(V * V) + np.sum(V.sum(0) ** 2)) / (k * (k + 1))
    return lnC0, m2


def _rule(n, panels):
    xg, wg = np.polynomial.legendre.leggauss(n); e = np.linspace(0, 1, panels + 1)
    v = np.concatenate([0.5 * (b - a) * xg + 0.5 * (a + b) for a, b in zip(e[:-1], e[1:])])
    w = np.concatenate([0.5 * (b - a) * wg for a, b in zip(e[:-1], e[1:])])
    return v, w


RAY = _rule(32, 4)


def ln_p_shares(x, y, alpha=5 * math.pi / 8, ray=None):
    """Ln p_x(y) for shares x (sum 1) and an array of y >= 0. Deterministic; vectorized over y."""
    x = np.asarray(x, float); k = len(x); sx = np.sqrt(x); ray = RAY if ray is None else ray
    y = np.atleast_1d(np.asarray(y, float)); out = np.empty_like(y)
    C = (1 - x)[None, :] * y[:, None] / sx[None, :]
    sm = C.max(1) < 1e-3
    if sm.any():
        lnC0, m2 = simplex_consts(x); ys = y[sm]
        out[sm] = lnC0 + (k - 1) * np.log(ys) - m2 * ys * ys / 2
    big = ~sm
    if big.any():
        Cb, yb = C[big], y[big]
        g = lambda lam: (sx[None, :] * (sx[None, :] * lam[:, None] - _r(sx[None, :] * lam[:, None], Cb))).sum(1)
        lo = np.zeros(len(yb)); hi = np.ones(len(yb))
        for _ in range(200):
            m = g(hi) < 0
            if not m.any():
                break
            hi[m] *= 2
        for _ in range(110):
            mid = (lo + hi) / 2; m = g(mid) > 0
            hi = np.where(m, mid, hi); lo = np.where(m, lo, mid)
        lam = (lo + hi) / 2; T = sx[None, :] * lam[:, None]
        K = _K_real(T, Cb).sum(1); sd = np.sqrt((x[None, :] * _K2_real(T, Cb)).sum(1))
        ea = complex(math.cos(alpha), math.sin(alpha))
        V = np.minimum(np.maximum(12.0, 60 * sd / (abs(math.cos(alpha)) * (k - 1) * yb)), 400.0)
        v = ray[0][None, :] * V[:, None]; w = ray[1][None, :] * V[:, None]
        s = lam[:, None] + (v / sd[:, None]) * ea
        L = np.zeros(s.shape, complex)
        for j in range(k):
            L += ln_M_vec(sx[j] * s, Cb[:, j:j + 1])
        I = np.sum(w * np.exp(L - K[:, None]), 1) * ea / sd
        out[big] = 0.5 * math.log(2 * math.pi) + K + np.log(I.imag / math.pi)
    return out


YRULE = _rule(16, 6)


def lninv_integral(x, sigma=None, yrule=None, ray=None):
    """int_0^inf ln(1/p_x(y)) dy (sigma None), or the same against the half-normal density 2 phi(y/sigma)/sigma.
    Gauss-Legendre in ln y between y_s (max c_j = 1e-3) and Y (every W_j beyond 9.5 standard deviations), the small-y
    series in closed form on [0, y_s]. Equal shares reproduce theta_k of J(k) to about 1e-9."""
    x = np.asarray(x, float); k = len(x); yrule = YRULE if yrule is None else yrule
    ys = 0.999e-3 / ((1 - x) / np.sqrt(x)).max(); Y = 9.5 * np.sqrt(x / (1 - x)).max()
    lnC0, m2 = simplex_consts(x)
    a, b = math.log(ys), math.log(Y); yv = np.exp(a + (b - a) * yrule[0]); wy = (b - a) * yrule[1] * yv
    f = -ln_p_shares(x, yv, ray=ray)
    near = -(lnC0 * ys + (k - 1) * (ys * math.log(ys) - ys) - m2 * ys ** 3 / 6)
    if sigma is None:
        return float(near + np.sum(wy * f))
    d0 = 2 / (sigma * math.sqrt(2 * math.pi)); wd = d0 * np.exp(-yv ** 2 / (2 * sigma ** 2))
    return float(near * d0 + np.sum(wy * f * wd))


def theta_shares(x, **kw):
    """theta(x) = H(x) / (s0 J(x)), J(x) = 2 int_0^inf ln(1/p_x(y)) dy; H the entropy of x."""
    x = np.asarray(x, float)
    return float(-np.sum(x * np.log(x)) / (S0 * 2 * lninv_integral(x, **kw)))


def lninv_table(x, n_nodes=160):
    """ln(1/p_x) on a dense grid for interpolation: (grid, values, value at grid[0]), as the old Monte Carlo tables.
    Exact on n_nodes log-spaced nodes, cubic spline in ln y between them (spline error below 1e-8 in ln p)."""
    from scipy.interpolate import CubicSpline
    x = np.asarray(x, float)
    ys = 0.999e-3 / ((1 - x) / np.sqrt(x)).max(); Y = 9.5 * np.sqrt(x / (1 - x)).max()
    nodes = np.geomspace(min(ys, 1e-4), max(Y, 14.0), n_nodes)
    sp = CubicSpline(np.log(nodes), -ln_p_shares(x, nodes))
    grid = np.concatenate([np.geomspace(1e-6, 1e-2, 400, endpoint=False), np.linspace(1e-2, 14, 14000)])
    lv = np.where(grid > Y, 0.0, sp(np.log(grid))); lv = np.maximum(lv, 0.0)
    return grid, lv, float(lv[0])


def lninv_spline(x, n_nodes=320):
    """A callable y -> ln(1/p_x(|y|)) for arrays: the small-y series below y_s, a cubic spline in ln y on n_nodes exact
    log-spaced nodes in [y_s, Y], and zero beyond Y (where ln(1/p_x) < 1e-20)."""
    from scipy.interpolate import CubicSpline
    x = np.asarray(x, float); k = len(x)
    ys = 0.999e-3 / ((1 - x) / np.sqrt(x)).max(); Y = 9.5 * np.sqrt(x / (1 - x)).max()
    lnC0, m2 = simplex_consts(x); nodes = np.geomspace(ys, Y, n_nodes)
    sp = CubicSpline(np.log(nodes), -ln_p_shares(x, nodes))

    def f(y):
        y = np.abs(np.asarray(y, float)); out = np.zeros_like(y)
        lo = y < ys; mid = (~lo) & (y <= Y)
        yl = np.maximum(y[lo], 1e-300); out[lo] = -(lnC0 + (k - 1) * np.log(yl) - m2 * yl * yl / 2)
        out[mid] = np.maximum(sp(np.log(y[mid])), 0.0)
        return out
    return f


def J(k, **kw):
    a = (k - 1) / math.sqrt(k); ys = 1e-3 / a
    A = lnvolphi(k) + (k - 1) * math.log(a); b = k * (k - 1) * a * a / (2 * (k + 1))
    near = -(A * ys + (k - 1) * (ys * math.log(ys) - ys) - b * ys ** 3 / 3)
    pts = [ys, 0.01 / a, 0.1 / a, 0.5 / a, 1 / a, 2 / a, 4 / a, 10 / a]
    core = sum(integrate.quad(lambda y: -ln_p(k, a * y, **kw), lo, hi, epsabs=1e-13, epsrel=1e-10, limit=200)[0]
               for lo, hi in zip(pts[:-1], pts[1:]))
    return 2 * (near + core)


def theta(k, **kw):
    Jk = J(k, **kw)
    return Jk, math.log(k) / (S0 * Jk)


def p3_triangle(kap):
    r = math.sqrt(2) * kap
    f = lambda y: math.exp(-y * y / 2) / math.sqrt(2 * math.pi) * special.erf(2 * kap / math.sqrt(3) - y / math.sqrt(6))
    return integrate.quad(f, -r, 2 * r, epsabs=0, epsrel=1e-13, limit=200)[0]


def c_at(k, p):
    return optimize.brentq(lambda c: ln_p(k, c) - math.log(p), 1e-3, 10)


def mc_check(k, B=40, per=1_000_000):
    a = (k - 1) / math.sqrt(k); y = np.linspace(0.02, 10 / a, 2000); c = a * y
    ex = np.array([ln_p(k, x) for x in c]); sel = ex > math.log(1e-3)
    rng = np.random.default_rng([20261107, 800 + k]); cnt = np.zeros((B, len(c)))
    for b in range(B):
        G = rng.standard_normal((per, k)); Mx = (G - G.mean(1, keepdims=True)).max(1); Mx.sort()
        cnt[b] = np.searchsorted(Mx, c, side="right")
    tot = cnt.sum(0); f = lambda q: 2 * np.trapezoid(-np.log(q[sel]), y[sel])
    Jmc = f(tot / (B * per)); jk = np.array([f((tot - cnt[b]) / ((B - 1) * per)) for b in range(B)])
    se = math.sqrt((B - 1) / B * np.sum((jk - jk.mean()) ** 2)); Jex = 2 * np.trapezoid(-ex[sel], y[sel])
    return dict(draws=B * per, seed=[20261107, 800 + k], region="p_k > 1e-3", J_region_mc=float(Jmc),
                J_region_mc_se=se, J_region_exact=float(Jex), z=float((Jmc - Jex) / se))


def is_check(k, n=1_000_000):
    rng = np.random.default_rng([20261107, 700 + k])
    V = np.ones((k, k)) - k * np.eye(k)
    L = rng.dirichlet(np.ones(k), n); Q = ((L @ V) ** 2).sum(1)
    out = []
    for c in np.geomspace(1e-2, c_at(k, 1e-3), 6):
        w = np.exp(-0.5 * c * c * Q); est = math.log(w.mean()) + lnvolphi(k) + (k - 1) * math.log(c)
        se = w.std() / w.mean() / math.sqrt(n); out.append(dict(c=float(c), z=float((est - ln_p(k, c)) / se)))
    return dict(draws=n, seed=[20261107, 700 + k], points=out)


SHARE_CASES = [[0.5, 0.3, 0.2], [0.7, 0.1, 0.1, 0.1], [s / 40 for s in (10, 8, 6, 5, 4, 3, 2, 1, 1)], [1 / 40] * 40,
               [39 / 40, 1 / 40], [0.21, 0.198, 0.198, 0.198, 0.196]]


def shares_check():
    out = dict(equal_vs_ln_p={}, monte_carlo=[], series_switch=[])
    for k in range(2, 9):
        a = (k - 1) / math.sqrt(k); ys = np.geomspace(1e-6, 8 / a, 40)
        out["equal_vs_ln_p"][str(k)] = float(np.abs(ln_p_shares(np.full(k, 1 / k), ys)
                                                    - np.array([ln_p(k, a * y) for y in ys])).max())
    for i, x in enumerate(SHARE_CASES):
        x = np.asarray(x); k = len(x); G = np.random.default_rng([20261108, 1000 + i]).standard_normal((2_000_000, k))
        S = G @ np.sqrt(x); W = np.sort(((np.sqrt(x) * G - x * S[:, None]) / (1 - x)).max(1)); del G
        ys = np.quantile(W, [0.001, 0.01, 0.1, 0.5, 0.9, 0.99]); pm = np.searchsorted(W, ys, side="right") / len(W)
        pe = np.exp(ln_p_shares(x, ys)); z = (pm - pe) / np.sqrt(pe * (1 - pe) / len(W))
        out["monte_carlo"].append(dict(shares=x.tolist(), seed=[20261108, 1000 + i], z=z.tolist()))
        lnC0, m2 = simplex_consts(x); cm = ((1 - x) / np.sqrt(x)).max(); y2 = 1.01e-3 / cm
        out["series_switch"].append(float(abs(ln_p_shares(x, [y2])[0] - (lnC0 + (k - 1) * math.log(y2) - m2 * y2 * y2 / 2))))
    return out


def main():
    t0 = time.time()
    out = dict(status="numerical (deterministic floating point), not certified; see the script's docstring")
    cs = np.concatenate([np.geomspace(1e-9, 1e-3, 7), np.linspace(0.002, 6, 300)])
    out["check_k2_max_abs_err_lnp"] = float(max(abs(ln_p(2, c) - math.log(special.erf(c))) for c in cs))
    out["check_k3_max_abs_err_lnp_vs_triangle"] = float(max(abs(ln_p(3, 2 * x / math.sqrt(3)) - math.log(p3_triangle(x)))
                                                            for x in np.geomspace(1e-4, 3, 40)))
    print(f"check k = 2: {out['check_k2_max_abs_err_lnp']:.1e}; k = 3 triangle: "
          f"{out['check_k3_max_abs_err_lnp_vs_triangle']:.1e}", flush=True)
    rows = {}
    for k in KS:
        Jk, th = theta(k)
        th_a = theta(k, alpha=9 * math.pi / 16)[1]
        th_n = theta(k, nodes=800, panels=16)[1]
        rows[str(k)] = dict(J_k=Jk, theta_k=th, theta_alpha_9pi16=th_a, theta_double_nodes=th_n,
                            conv_err=max(abs(th - th_a), abs(th - th_n)))
        print(f"k = {k:2d}: J_k = {Jk:.10f}, theta_k = {th:.9f} (convergence {rows[str(k)]['conv_err']:.1e})", flush=True)
    out["theta"] = rows
    cert = json.load(open(RES / "threeway_constant_certified.json"))
    out["check_k3_arb"] = dict(theta_3=rows["3"]["theta_k"], arb_lower=cert["theta_first_lower"],
                               arb_upper=cert["theta_first_upper"],
                               inside=bool(cert["theta_first_lower"] <= rows["3"]["theta_k"] <= cert["theta_first_upper"]))
    print("k = 3 inside the Arb enclosure:", out["check_k3_arb"]["inside"], flush=True)
    out["check_mc"], out["check_is"] = {}, {}
    for k in (5, 6, 7, 8):
        out["check_mc"][str(k)] = mc_check(k); out["check_is"][str(k)] = is_check(k)
        print(f"k = {k}: Monte Carlo z = {out['check_mc'][str(k)]['z']:.2f}, importance sampling max |z| = "
              f"{max(abs(p['z']) for p in out['check_is'][str(k)]['points']):.2f}", flush=True)
    out["check_shares"] = sh = shares_check()
    print(f"unequal shares: equal vs ln_p max {max(sh['equal_vs_ln_p'].values()):.1e}; Monte Carlo max |z| "
          f"{max(abs(z) for c in sh['monte_carlo'] for z in c['z']):.2f}; series switch max {max(sh['series_switch']):.1e}", flush=True)
    eq = {k: v["theta_k"] for k, v in rows.items()}
    order = sorted(eq.items(), key=lambda kv: -kv[1])
    out["peak"] = dict(k=int(order[0][0]), theta=order[0][1], runner_up_k=int(order[1][0]), runner_up_theta=order[1][1])
    out["seconds"] = time.time() - t0
    with open(RES / "kway_independent.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")
    print(f"peak: k = {order[0][0]}, theta = {order[0][1]:.9f}; runner-up k = {order[1][0]}, "
          f"{order[1][1]:.9f}; {out['seconds']:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
