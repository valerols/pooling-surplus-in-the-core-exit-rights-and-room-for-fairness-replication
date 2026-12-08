r"""threshold_rate_refinements.py: numerical checks of the refinements of the rates for the lower end of the
core-thickening threshold: a faster rate for the cuts into two sides, a rate for partitions into three parts, a bound
in the number of markets from independent blocks of markets, and the comparison of the count of mirroring cuts with
the surface measure of a random polytope on the sphere. The checks look for errors in the proofs. They are evidence,
not proof. The script reads no file and writes the record results/threshold-rate-refinements/checks.json.

Model of the simulated blocks: positions a_t + eps_it with standard normal shocks and noise and zero types
(s0 = 1/sqrt(2 pi), sigma = 1), R_t = sum_i z_it, kappa_t = |R_t|/sqrt n, T = ceil(theta n^1.5).
P(k) = Pr(|X| <= k), w(k) = -2 k phi(k)/P(k), psi(k, r) = ln(P2(k, r)/P(k)^2) with P2(k, r) the probability that two
standard normals of correlation r both lie in [-k, k], Psi(r) = sum_t psi(kappa_t, r), x = (1/n) sum_t w(kappa_t)^2.

 A1. Constants (mpmath, 30 digits, two splittings of the range): J_1 = int ln(1/P(|y|)) dy, J_2 = int w(|y|)^2/2 dy,
     theta_low = ln 2/(s0 J_1), the largest dispersion below theta_low, x_max = 2 ln 2 J_2/J_1, and the constant
     c(x) = (1/8) sqrt(2 x ln(1/x)/(e ln(1/(1 - x)))) of the faster rate for x = 2 theta s0 J_2.
 A2. The parameters of the faster rate, exp(-c sqrt(ln n/ln ln n)): for theta in {0.1, 0.2, 0.3}, x_- = 0.9 x and
     x_+ = 1.1 x, on a grid of ln ln n the condition (Q1) of the polynomial test function (evaluated in log space),
     m <= J, the total cycle length s* = 2 K J against a y^4 (the smallest y from which s* <= a y^4 on the grid), the
     logarithm of each term of the bound, and the smallest ln ln n at which the sum of the explicit terms is below
     1/2 (the constant of the ratio of moments is set to one, which does not matter at these sizes; Lambda_0 is
     taken for odd n and max(1, omega-bar) = 1). Detects a wrong parameter choice.
 A3. Independent blocks of markets, by brute force over all halvings: n = 10, m = 4 blocks of T' = 3 markets. In every
     simulated game a cut that mirrors in all m T' markets mirrors in every block (counted: violations), and the
     frequency of "no mirroring cut in the first block" is compared with -ln(1 - phi(m T'))/m, phi the frequency of
     "no mirroring cut in all m T' markets". Detects a wrong direction of the block inequality.
 A4. The count against the measure on the sphere, exact sums: on simulated margins, R = sum over the overlaps of two
     halvings of pi_m exp(Psi(rho_m)) and Q = int exp(Psi(rho)) f_n(rho) d rho, f_n the density of the inner product of
     two independent uniform points of the unit sphere of R^n (Simpson's rule with two step sizes), both restricted to
     |rho| <= min(1/2, 12/sqrt n) (twelve standard deviations of the overlap, or more). Reported: sqrt(n)(R - Q), n (R - Q), and Q against
     the lower bound (1 - x)^(-1/2) - 3 (1 - x)^(-5/2)/n - (1 - x)^(-1/2) exp(-(1 - x) n/4). n in {100, 400, 1600},
     theta in {0.2, 0.4}, 5 draws of the margins each. Detects a wrong lower bound or a wrong density.
 A5. The same identity by simulation at a small size: n = 12, margins of one simulated game with theta = 0.5, 600
     arrays. X = Z/E Z by enumeration of the 924 halvings, Y = (measure on the sphere of the polytope)/prod P(kappa_t)
     by Monte Carlo with two independent halves of 200,000 points each (the product of the two halves is unbiased
     for Y^2). Reported: the means of X, Y, X Y, Y^2, X^2 with standard errors, z scores of E[XY] - E[Y^2] against 0,
     of E[X^2] against R and of E[Y^2] against Q, and the mean and variance of ln Y. Detects a failure of
     E[XY] = E[Y^2] (a wrong normalisation, or frames that are not unit vectors).
 A6. Three parts. (a) phi(L) = L ln L - L + 1 >= (L-1)^2/2 - (L-1)^3/6 on a grid, and sum_{m>=3} (m+1) s^m <= 10 s^3
     for s <= 1/2. (b) The exact law of the overlap of two partitions into three equal parts, n in {30, 60, 90, 120}:
     sum over all overlaps of Pr(mu) exp(lam n ||K(mu)||_F^2) against (1 - 2 lam)^(-2), lam in {0.1, 0.2, 0.3};
     reported as sqrt(n) times the excess. (c) The bound p_2/p_3^2 <= 1 + (w_3^2/2)||K||_F^2 + e_3 sigma_1^3 with
     e_3 = 10 e^4 for k <= 1 and (1 - p_3)/p_3 for k > 1, at k in {0.1, 0.5, 1, 1.5, 2} and 4 cross covariances each
     (Gauss-Legendre quadrature on the triangle, 4 dimensions), with the ratio (p_2/p_3^2 - 1)/((w_3^2/2)||K||_F^2).
     Detects a wrong quadratic coefficient or a wrong constant of the overlap law.

Seeds: numpy default_rng([20261207, check, ...]), master seed 20261207, written into the record.
  python checks/threshold_rate_refinements.py           # all checks, about four minutes
  python checks/threshold_rate_refinements.py A4 A6     # only the named checks
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools, json, math, sys, time, platform
from importlib import metadata as _md
from pathlib import Path
import numpy as np
from scipy import special
import mpmath as mp

MASTER = 20261207
HERE = Path(__file__).resolve()
OUT = HERE.parents[2] / "results" / "threshold-rate-refinements" / "checks.json"
SQ2PI = math.sqrt(2 * math.pi)
S0 = 1 / SQ2PI
J2 = 1.0543840768


def libs():
    out = {}
    for name in ("numpy", "scipy", "mpmath"):
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            pass
    return out


def Pk(k):
    return special.erf(np.asarray(k, float) / math.sqrt(2))


def wfun(k):
    k = np.asarray(k, float)
    return -2 * k * np.exp(-k * k / 2) / SQ2PI / Pk(k)


GLX, GLW = np.polynomial.legendre.leggauss(48)


def P2(k, r):
    """Pr(|X1| <= k, |X2| <= k), correlation r, for an array k and a scalar r (Gauss-Legendre in X1)."""
    k = np.asarray(k, float)
    y = k[:, None] * GLX[None, :]
    wts = k[:, None] * GLW[None, :]
    s = math.sqrt(1 - r * r)
    inner = special.ndtr((k[:, None] - r * y) / s) - special.ndtr((-k[:, None] - r * y) / s)
    return np.sum(wts * np.exp(-y * y / 2) / SQ2PI * inner, axis=1)


def margins(n, theta, rng):
    T = math.ceil(theta * n ** 1.5)
    return np.abs(math.sqrt(n) * rng.standard_normal(T) + rng.standard_normal(T))


def a1():
    mp.mp.dps = 30
    P = lambda k: mp.erf(k / mp.sqrt(2))
    phi = lambda k: mp.exp(-k * k / 2) / mp.sqrt(2 * mp.pi)
    w = lambda k: -2 * k * phi(k) / P(k)
    out = {}
    vals = []
    for pts in ([0, 0.5, 1, 2, 5, 10, 40], [0, 0.25, 0.75, 1.5, 3, 6, 12, 40]):
        j1 = 2 * mp.quad(lambda k: -mp.log(P(k)), pts)
        j2 = 2 * mp.quad(lambda k: w(k) ** 2 / 2, pts)
        vals.append((j1, j2))
    j1, j2 = vals[0]
    out["J1"] = float(j1); out["J2"] = float(j2)
    out["J1_two_splittings_differ_by"] = float(abs(vals[0][0] - vals[1][0]))
    out["J2_two_splittings_differ_by"] = float(abs(vals[0][1] - vals[1][1]))
    s0 = 1 / mp.sqrt(2 * mp.pi)
    out["theta_low"] = float(mp.log(2) / (s0 * j1))
    out["x_max"] = float(2 * mp.log(2) * j2 / j1)
    out["one_half_minus_x_max"] = float(mp.mpf(1) / 2 - 2 * mp.log(2) * j2 / j1)
    cs = []
    for theta in (0.1, 0.2, 0.3, 0.4, 0.5, 0.59):
        x = 2 * theta * float(s0) * float(j2)
        cs.append(dict(theta=theta, x=x, c=math.sqrt(2 * x * math.log(1 / x) / (math.e * math.log(1 / (1 - x)))) / 8))
    out["rate_constant"] = cs
    return out


def a2():
    out = []
    d = 1
    Lam = 8 * 4 * 1.4
    for theta in (0.1, 0.2, 0.3):
        x = 2 * theta * S0 * J2
        xm, xp = 0.9 * x, 1.1 * x
        Vbar = -0.5 * d * d * math.log(1 - xp)
        Vmin = d * d * xm / 2
        a = 1 / (math.e * Vbar * d * d * xm * math.log(1 / xp))
        cstar = d / 8 * math.sqrt(xm * math.log(1 / xp) / (math.e * Vbar))
        first = None; rows = []; q1_ok = True; mJ_ok = True; y0 = None
        for lnln in np.arange(2.0, 60.0, 0.25):
            L = math.exp(lnln)
            y = (L / (16 * a * math.log(L))) ** 0.25
            if y < 1:
                continue
            m = math.floor(y * y / (2 * math.e * Vbar))
            if m < 1:
                continue
            K = math.ceil((y * y / (2 * math.e * Vbar) + 2 * y) / math.log(1 / xp))
            J = math.ceil(max(math.e ** 3 * Vbar, y * y / (4 * Vmin) + y + Vbar + math.log(4)))
            s = 2 * K * J
            worst = -1e300
            for V in np.linspace(Vmin, Vbar, 25):
                js = np.arange(J + 1, J + 4000)
                lt = js / 2 * math.log(V) - 0.5 * special.gammaln(js + 1)
                lhs = y * y / (4 * V) + special.logsumexp(lt)
                worst = max(worst, lhs - (-y - V / 2 - math.log(2)))
            q1_ok = q1_ok and worst <= 0
            mJ_ok = mJ_ok and m <= J
            if s <= a * y ** 4:
                y0 = y if y0 is None else y0
            else:
                y0 = None
            logE = math.log(3) + s * math.log(Lam) + 4 * s * math.log(s)
            terms = {
                "tail": 1 - y * y / (2 * math.e * Vbar),
                "bias_K": 2 * y + 2 * Vbar + math.log(16 * d * d / (1 - xp)) + K * math.log(xp),
                "bias_J": 2 * y + 2 * Vbar + math.log(16) - 2 * (J + 1),
                "moments": math.log(48) + 2 * y + 2 * Vbar + 2 * d * K + logE - L,
                "tail_moments": 2 * m * math.log(d * K) + logE - L,
                "second_moment": 2 * y + Vbar + math.log(16) - 0.5 * L,
            }
            tot = float(special.logsumexp(list(terms.values())))
            rows.append(dict(ln_ln_n=float(lnln), y=y, K=K, J=J, m=m, s_star=s, a_y4=a * y ** 4,
                             log10_total=tot / math.log(10), log10_rate=-cstar * math.sqrt(L / lnln) / math.log(10),
                             q1_margin=worst))
            if first is None and tot < math.log(0.5):
                first = float(lnln)
        out.append(dict(theta=theta, x=x, a=a, c_star=cstar, q1_holds_on_grid=bool(q1_ok), m_le_J=bool(mJ_ok),
                        smallest_y_from_which_s_below_a_y4=y0, smallest_ln_ln_n_with_bound_below_half=first, rows=rows[::16]))
    return out


def a3():
    n, Tb, mblocks, reps = 10, 3, 4, 20000
    cuts = np.array([c for c in itertools.product((-1, 1), repeat=n) if sum(c) == 0 and c[0] == 1], float)
    rng = np.random.default_rng([MASTER, 3])
    viol = 0; fail_all = 0; fail_first = 0; fail_blocks = np.zeros(mblocks)
    for _ in range(reps):
        T = Tb * mblocks
        z = rng.standard_normal(T)[:, None] + rng.standard_normal((T, n))
        Rt = np.abs(z.sum(axis=1))
        ok = np.abs(z @ cuts.T) <= Rt[:, None]
        allok = ok.all(axis=0).any()
        blocks = [ok[j * Tb:(j + 1) * Tb].all(axis=0).any() for j in range(mblocks)]
        if allok and not all(blocks):
            viol += 1
        fail_all += (not allok)
        fail_blocks += np.array([not b for b in blocks])
    phi_all = fail_all / reps
    phi_block = float(fail_blocks.sum() / (reps * mblocks))
    se = lambda p, N: math.sqrt(max(p * (1 - p), 1e-12) / N)
    return dict(n=n, markets_per_block=Tb, blocks=mblocks, games=reps, cuts=len(cuts), violations=viol,
                freq_no_cut_all_markets=phi_all, se_all=se(phi_all, reps),
                freq_no_cut_one_block=phi_block, se_block=se(phi_block, reps * mblocks),
                bound_from_all=-math.log(1 - phi_all) / mblocks,
                exact_bound_1_minus_root=1 - (1 - phi_all) ** (1 / mblocks),
                holds=bool(phi_block <= 1 - (1 - phi_all) ** (1 / mblocks) + 3 * se(phi_block, reps * mblocks)))


def log_pi_halvings(n):
    m = np.arange(0, n // 2 + 1)
    lp = 2 * (special.gammaln(n / 2 + 1) - special.gammaln(m + 1) - special.gammaln(n / 2 - m + 1)) \
        - (special.gammaln(n + 1) - 2 * special.gammaln(n / 2 + 1))
    return 4 * m / n - 1, lp


def log_sphere_density(n, rho):
    return special.gammaln(n / 2) - 0.5 * math.log(math.pi) - special.gammaln((n - 1) / 2) \
        + (n - 3) / 2 * np.log1p(-rho * rho)


def Psi_on(kk, lP, rhos):
    return np.array([np.sum(np.log(np.maximum(P2(kk, r), 1e-300)) - 2 * lP) for r in rhos])


def a4():
    res = []
    for theta in (0.2, 0.4):
        for n in (100, 400, 1600):
            rows = []
            for rep in range(5):
                rng = np.random.default_rng([MASTER, 4, int(theta * 10), n, rep])
                kap = margins(n, theta, rng)
                x = float(np.sum(wfun(kap) ** 2) / n)
                kk = kap[kap < 9.0]
                lP = np.log(Pk(kk))
                rho, lp = log_pi_halvings(n)
                rc = min(0.5, 12 / math.sqrt(n))
                keep = np.abs(rho) <= rc
                R = float(np.exp(special.logsumexp(lp[keep] + Psi_on(kk, lP, rho[keep]))))
                Qs = []
                for N in (401, 801):
                    g = np.linspace(-rc, rc, N)
                    f = np.exp(log_sphere_density(n, g) + Psi_on(kk, lP, g))
                    h = g[1] - g[0]
                    Qs.append(float(h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())))
                Q = Qs[1]
                low = (1 - x) ** -0.5 - 3 * (1 - x) ** -2.5 / n - (1 - x) ** -0.5 * math.exp(-(1 - x) * n / 4)
                rows.append(dict(x=x, R=R, Q=Q, Q_step_difference=abs(Qs[1] - Qs[0]), lower_bound=low,
                                 sqrt_n_R_minus_Q=math.sqrt(n) * (R - Q), n_R_minus_Q=n * (R - Q),
                                 n_Q_minus_leading=n * (Q - (1 - x) ** -0.5), Q_above_lower_bound=bool(Q >= low)))
            res.append(dict(theta=theta, n=n,
                            sqrt_n_R_minus_Q_max=max(r["sqrt_n_R_minus_Q"] for r in rows),
                            n_R_minus_Q_max=max(r["n_R_minus_Q"] for r in rows),
                            n_R_minus_Q_min=min(r["n_R_minus_Q"] for r in rows),
                            n_Q_minus_leading_min=min(r["n_Q_minus_leading"] for r in rows),
                            n_Q_minus_leading_max=max(r["n_Q_minus_leading"] for r in rows),
                            Q_step_difference_max=max(r["Q_step_difference"] for r in rows),
                            Q_above_lower_bound=all(r["Q_above_lower_bound"] for r in rows),
                            x_mean=float(np.mean([r["x"] for r in rows]))))
    return res


def a5():
    n, theta, arrays, M = 12, 0.5, 600, 200000
    rng = np.random.default_rng([MASTER, 5])
    kap = margins(n, theta, rng)
    T = len(kap)
    Pprod = float(np.prod(Pk(kap)))
    cuts = np.array([c for c in itertools.product((-1, 1), repeat=n) if sum(c) == 0], float) / math.sqrt(n)
    x = float(np.sum(wfun(kap) ** 2) / n)
    lP = np.log(Pk(kap))
    rho, lp = log_pi_halvings(n)
    Psi = np.array([(-np.sum(lP) if abs(r) > 1 - 1e-12 else np.sum(np.log(P2(kap, r)) - 2 * lP)) for r in rho])
    R = float(np.exp(special.logsumexp(lp + Psi)))
    g = np.linspace(-1 + 1e-9, 1 - 1e-9, 4001)
    f = np.exp(log_sphere_density(n, g) + Psi_on(kap, lP, g))
    h = g[1] - g[0]
    Q = float(h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()))
    X = np.zeros(arrays); Y1 = np.zeros(arrays); Y2 = np.zeros(arrays)
    for i in range(arrays):
        hmat = rng.standard_normal((T, n))
        X[i] = np.mean((np.abs(cuts @ hmat.T) <= kap[None, :]).all(axis=1)) / Pprod
        est = []
        for _ in range(2):
            hit = 0
            for _c in range(M // 50000):
                om = rng.standard_normal((50000, n))
                om /= np.linalg.norm(om, axis=1)[:, None]
                hit += int((np.abs(om @ hmat.T) <= kap[None, :]).all(axis=1).sum())
            est.append(hit / M / Pprod)
        Y1[i], Y2[i] = est
    Y = (Y1 + Y2) / 2
    ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))))
    dz = X * Y - Y1 * Y2
    pos = Y > 0
    return dict(n=n, theta=theta, markets=T, arrays=arrays, sphere_points_per_half=M, prod_P=Pprod, x=x,
                R_exact=R, Q_quadrature=Q, R_minus_Q=R - Q,
                mean_X=ms(X), mean_Y=ms(Y), mean_XY=ms(X * Y), mean_Y2_unbiased=ms(Y1 * Y2), mean_X2=ms(X * X),
                z_EXY_minus_EY2=float(np.mean(dz) / (np.std(dz, ddof=1) / math.sqrt(arrays))),
                z_EX2_against_R=float((np.mean(X * X) - R) / (np.std(X * X, ddof=1) / math.sqrt(arrays))),
                z_EY2_against_Q=float((np.mean(Y1 * Y2) - Q) / (np.std(Y1 * Y2, ddof=1) / math.sqrt(arrays))),
                mean_squared_difference_unbiased=ms(X * X - 2 * X * Y + Y1 * Y2),
                arrays_with_X_zero=int((X == 0).sum()), arrays_with_Y_estimate_zero=int((~pos).sum()),
                mean_ln_Y=float(np.mean(np.log(Y[pos]))), var_ln_Y=float(np.var(np.log(Y[pos]), ddof=1)),
                minus_half_ln_1_minus_x=-0.5 * math.log(1 - x))


QM = np.array([[math.sqrt(2 / 3), 0.0], [-1 / math.sqrt(6), 1 / math.sqrt(2)], [-1 / math.sqrt(6), -1 / math.sqrt(2)]])


def tri_nodes(k, N):
    """Gauss-Legendre nodes and weights (Lebesgue measure) on the triangle {d : q_a . d <= 2k/sqrt 3}."""
    c = 2 * k / math.sqrt(3)
    V = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        V.append(np.linalg.solve(QM[[a, b]], np.array([c, c])))
    V = np.array(V)
    gx, gw = np.polynomial.legendre.leggauss(N)
    u = (gx + 1) / 2; wu = gw / 2
    U, W = np.meshgrid(u, u, indexing="ij")
    WU = np.outer(wu, wu)
    e1, e2 = V[1] - V[0], V[2] - V[0]
    area = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
    pts = V[0][None, None, :] + U[..., None] * (V[1] - V[0])[None, None, :] + (U * W)[..., None] * (V[2] - V[1])[None, None, :]
    wts = WU * U * 2 * area
    return pts.reshape(-1, 2), wts.reshape(-1)


def a6():
    out = {}
    Ls = np.concatenate([np.linspace(1e-6, 5, 200001), np.linspace(5, 500, 20001)])
    phi = Ls * np.log(Ls) - Ls + 1
    out["phi_lower_bound_min_gap"] = float(np.min(phi - ((Ls - 1) ** 2 / 2 - (Ls - 1) ** 3 / 6)))
    ss = np.linspace(1e-4, 0.5, 2001)
    series = ss ** 3 * (4 / (1 - ss) + ss / (1 - ss) ** 2)
    out["hermite_tail_series_max_over_10s3"] = float(np.max(series / (10 * ss ** 3)))
    rows = []
    for n in (30, 60, 90, 120):
        q = n // 3
        r = np.arange(q + 1)
        A, B, C, D = np.meshgrid(r, r, r, r, indexing="ij", sparse=True)
        n13 = q - A - B; n23 = q - C - D; n31 = q - A - C; n32 = q - B - D; n33 = q - n13 - n23
        ok = (n13 >= 0) & (n23 >= 0) & (n31 >= 0) & (n32 >= 0) & (n33 >= 0)
        cells = [A, B, n13, C, D, n23, n31, n32, n33]
        lg = 6 * special.gammaln(q + 1) - special.gammaln(n + 1)
        for c in cells:
            lg = lg - special.gammaln(np.where(ok, c, 0) + 1.0)
        sq = sum((np.where(ok, c, 0) / n - 1 / 9) ** 2 for c in cells)
        K2 = 9 * sq
        lg = np.where(ok, lg, -np.inf)
        total = float(np.exp(special.logsumexp(lg)))
        for lam in (0.1, 0.2, 0.3):
            S = float(np.exp(special.logsumexp(lg + lam * n * K2)))
            rows.append(dict(n=n, lam=lam, total_probability=total, sum=S, limit=(1 - 2 * lam) ** -2,
                             sqrt_n_excess=math.sqrt(n) * (S - (1 - 2 * lam) ** -2)))
    out["overlap_law"] = rows
    rng = np.random.default_rng([MASTER, 6])
    N = 20
    res = []
    for k in (0.1, 0.5, 1.0, 1.5, 2.0):
        pts, wts = tri_nodes(k, 40)
        dens = np.exp(-(pts ** 2).sum(axis=1) / 2) / (2 * math.pi)
        p3 = float(np.sum(wts * dens))
        alpha = float(np.sum(wts * dens * ((pts ** 2).sum(axis=1) / 2 - 1)))
        w3 = alpha / p3
        e3 = 10 * math.e ** 4 if k <= 1 else (1 - p3) / p3
        p1, w1 = tri_nodes(k, N)
        for trial in range(4):
            s1 = (0.05, 0.2, 0.35, 0.5)[trial]; s2 = s1 * rng.uniform(0, 1)
            a1_, a2_ = rng.uniform(0, 2 * math.pi, 2)
            rot = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            Kc = rot(a1_) @ np.diag([s1, s2]) @ rot(a2_).T
            Cov = np.eye(2) - Kc.T @ Kc
            Ci = np.linalg.inv(Cov); det = np.linalg.det(Cov)
            mean = p1 @ Kc
            diff = p1[None, :, :] - mean[:, None, :]
            qf = np.einsum("abi,ij,abj->ab", diff, Ci, diff)
            cond = np.exp(-qf / 2) / (2 * math.pi * math.sqrt(det))
            d1 = np.exp(-(p1 ** 2).sum(axis=1) / 2) / (2 * math.pi)
            p2 = float(np.sum((w1 * d1)[:, None] * cond * w1[None, :]))
            k2 = s1 * s1 + s2 * s2
            lhs = p2 / p3 ** 2
            rhs = 1 + w3 * w3 / 2 * k2 + e3 * s1 ** 3
            res.append(dict(k=k, sigma1=s1, sigma2=s2, p3=p3, w3=w3, ratio=lhs, bound=rhs, holds=bool(lhs <= rhs + 1e-9),
                            excess_over_quadratic=(lhs - 1) / (w3 * w3 / 2 * k2) if abs(w3) > 1e-6 else None))
    out["p2_bound"] = res
    out["p2_bound_holds"] = all(r["holds"] for r in res)
    return out


CHECKS = dict(A1=a1, A2=a2, A3=a3, A4=a4, A5=a5, A6=a6)


def main(argv):
    names = [a for a in argv if a in CHECKS] or list(CHECKS)
    rec = {}
    if OUT.exists():
        rec = json.loads(OUT.read_text())
    meta = dict(script="paper1a/code/checks/threshold_rate_refinements.py", master_seed=MASTER,
                seeds="numpy default_rng([20261207, check number, ...])",
                python=platform.python_version(), libraries=libs())
    t0 = time.time()
    for nm in names:
        t = time.time()
        print(nm, "...", flush=True)
        rec[nm] = CHECKS[nm]()
        rec[nm + "_seconds"] = round(time.time() - t, 1)
        print(json.dumps(rec[nm], default=float)[:900], flush=True)
    meta["seconds_this_run"] = round(time.time() - t0, 1)
    rec["meta"] = meta
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
