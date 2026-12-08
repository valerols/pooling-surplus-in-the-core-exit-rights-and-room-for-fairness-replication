r"""threshold_rate_checks.py: numerical checks of the inequalities behind a rate for the lower end of the
core-thickening threshold (equal types, normal noise): the probability that no cut into halves mirrors the grand
coalition in every market, below theta_low. The checks look for errors in the proofs. They are evidence, not proof.
Record: results/threshold-rate/checks.json.

Model of the simulated blocks: positions a_t + eps_it with standard normal shocks and noise and zero types
(s0 = 1/sqrt(2 pi), sigma = 1), R_t = sum_i z_it, kappa_t = |R_t|/sqrt n, T = ceil(theta n^1.5).
P(k) = Pr(|X| <= k), w(k) = -2 k phi(k)/P(k), a(k) = w(k)^2/2, b(k) = (1 - P(k))/P(k),
psi(k, r) = ln(P2(k, r)/P(k)^2) with P2(k, r) = Pr(|X1| <= k, |X2| <= k) for standard normals of correlation r.

 Q1. The inequality |He_j(y)| exp(-y^2/4) <= sqrt(j!) (DLMF 18.14.9 for H_n, rescaled) for j <= 60 on a grid of y (mpmath, 60 digits).
 Q2. The bound on conditional Hermite moments of a symmetric interval, |E[He_R(X) | |X| <= k]| <= 1.4 sqrt(R!), for
     R = 1..60 and k on a grid of [1e-4, 20], from the exact formula E[He_R 1{|X| <= k}] = -2 He_{R-1}(k) phi(k)
     (R even), 0 (R odd) (mpmath, 60 digits). Also the same bound for the equilateral triangle T(k) of Proposition 40 (prop:threeway)
     (inradius sqrt(2) k), |E[He_b1(d1) He_b2(d2) | d in T(k)]| <= mu sqrt((b1 + b2)!) with mu = max(e^(2 k*^2),
     sqrt(1 - p3(k*))/p3(k*)) at k* = 1, for b1 + b2 <= 12 and k in a grid, by Gauss-Legendre quadrature on the
     triangle.
 Q3. Exact integer checks: the number I_a of involutions of a points is at most a^(a/2) (a <= 300); the Bell number
     B_s is at most s^s (s <= 120); the sum of the absolute Hermite coefficients of y^m' (y^2 - 1)^q is at most
     2^q m^(m/2), m = m' + 2q (m' <= 14, q <= 7); (2m - 1)!! <= (2m)^m (m <= 200); ln(1 + u) <= (4/3) u^(3/4).
 Q4. The Laplace bounds for halvings: for even n from 8 to 4000 and x in {0, 0.2, 0.5, 0.7, 0.9} (with
     n(1 - x) >= 8/3), the exact sum S1 = sum over |rho_m| <= 1/2 of pi_m exp(n x rho_m^2/2) against the bound
     e^(1/(3n)) [(1-x)^(-1/2) + 4/(3n) (1-x)^(-3/2) + 4/sqrt(2 pi n)], and the exact sum
     S3 = sum pi_m n |rho_m|^3 exp(lam n rho_m^2) (lam in {0, 0.2, 0.4}) against
     4 e^(1/(3n))/(3 sqrt(2 pi n)) [c^(-2) + 16 n^(-1/2) (3/(2 c e))^(3/2)], c = 1/2 - lam.
 Q5. The second-moment ratio given the margins, computed exactly (sum over the overlaps of two halvings, P2 by
     Gauss-Legendre quadrature), against (1 - x_n)^(-1/2) with x_n = (1/n) sum_t w(kappa_t)^2 over all markets:
     n in {100, 400, 1600}, theta in {0.2, 0.4}, 10 draws of the margins each. Reported: the largest and the mean of
     sqrt(n) (R - (1 - x_n)^(-1/2)), and x_n. Detects a wrong leading constant in the bound of Part II.
 Q6. The moment lemma over all markets (no cut-off L), Monte Carlo: n = 40, margins of one simulated game with
     theta = 0.3 (T = 76), the frame of one halving; 20,000 arrays under the null law and 20,000 under the planted law.
     E[C1^2] against x/2, E[C2^2] against sigma_2^2 = (n)_2 e_2/(4 n^4), E[C1 C2] against 0, planted means of C1 and
     C2 against mu_k = e_k t_k(V)/(2k n^k). Reported as z scores.
 Q7. The size of the explicit part of the final bound: for the parameters of the theorem (ell = (ln n)^(1/4)) at
     x_- = 0.9 x and x_+ = 1.1 x with x = 2 theta s0 J_2, theta in {0.1, 0.2, 0.3}, the logarithm of each term as a
     function of ln n, and the smallest ln n at which the sum of the explicit terms is below 1/2. Shows how large n
     must be before the bound says anything.

Seeds: numpy default_rng([20261202, check, ...]), master seed 20261202, written into the record.
  python checks/threshold_rate_checks.py           # all checks, about one minute
  python checks/threshold_rate_checks.py Q4 Q5     # only the named checks
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, math, sys, time, platform
from fractions import Fraction
from importlib import metadata as _md
from pathlib import Path
import numpy as np
from scipy import special
import mpmath as mp

MASTER = 20261202
HERE = Path(__file__).resolve()
OUT = HERE.parents[2] / "results" / "threshold-rate" / "checks.json"
SQ2PI = math.sqrt(2 * math.pi)
J2 = 1.0543840768
S0 = 1 / SQ2PI


def libs():
    out = {}
    for name in ("numpy", "scipy", "mpmath"):
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            pass
    return out


def q1():
    mp.mp.dps = 60
    worst = (0.0, None)
    for j in range(0, 61):
        fj = mp.sqrt(mp.factorial(j))
        for y in np.linspace(0, 40, 801):
            v = abs(mp.hermite(j, mp.mpf(y) / mp.sqrt(2))) * mp.power(2, -mp.mpf(j) / 2) * mp.e ** (-mp.mpf(y) ** 2 / 4) / fj
            if v > worst[0]:
                worst = (float(v), (j, float(y)))
    return dict(max_ratio=worst[0], at=worst[1], bound=1.0, holds=worst[0] <= 1.0 + 1e-40)


def he(n, y):
    """probabilists' Hermite polynomial He_n(y) in mpmath."""
    return mp.hermite(n, y / mp.sqrt(2)) * mp.power(2, -mp.mpf(n) / 2)


def q2():
    mp.mp.dps = 60
    worst = (0.0, None)
    kap = np.concatenate([np.geomspace(1e-4, 1, 200), np.linspace(1, 20, 400)])
    for k in kap:
        km = mp.mpf(k)
        P = mp.erf(km / mp.sqrt(2))
        phi = mp.e ** (-km ** 2 / 2) / mp.sqrt(2 * mp.pi)
        for R in range(2, 61, 2):
            v = abs(-2 * he(R - 1, km) * phi / P) / mp.sqrt(mp.factorial(R))
            if v > worst[0]:
                worst = (float(v), (float(k), R))
    out = dict(interval=dict(max_ratio=worst[0], at=worst[1], bound=1.4, holds=worst[0] <= 1.4))
    ang = np.deg2rad([90, 210, 330])
    q = np.sqrt(2 / 3) * np.stack([np.cos(ang), np.sin(ang)], 1)
    def verts(k):
        V = []
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            A = np.stack([q[a], q[b]])
            V.append(np.linalg.solve(A, np.full(2, 2 * k / np.sqrt(3))))
        return np.array(V)
    xg, wg = np.polynomial.legendre.leggauss(80)
    def tri_integral(fun, V):
        u = (xg + 1) / 2; wu = wg / 2
        U, W = np.meshgrid(u, u, indexing="ij"); WU = np.outer(wu, wu)
        s = U; t = U * W
        P = V[0][None, None, :] * (1 - s)[..., None] + V[1][None, None, :] * (s - t)[..., None] + V[2][None, None, :] * t[..., None]
        jac = abs(np.linalg.det(np.stack([V[1] - V[0], V[2] - V[1]]))) * U
        vals = fun(P[..., 0], P[..., 1])
        return float(np.sum(vals * jac * WU))
    from numpy.polynomial import hermite_e as HE
    def hev(n, y):
        c = np.zeros(n + 1); c[n] = 1
        return HE.hermeval(y, c)
    kstar = 1.0
    p3star = tri_integral(lambda a, b: np.exp(-(a * a + b * b) / 2) / (2 * np.pi), verts(kstar))
    mu = max(math.exp(2 * kstar ** 2), math.sqrt(1 - p3star) / p3star)
    worst = (0.0, None)
    for k in np.concatenate([np.geomspace(0.01, 1, 15), np.linspace(1.2, 3, 10)]):
        V = verts(k)
        p3 = tri_integral(lambda a, b: np.exp(-(a * a + b * b) / 2) / (2 * np.pi), V)
        for b1 in range(0, 13):
            for b2 in range(0, 13 - b1):
                if b1 + b2 == 0:
                    continue
                val = tri_integral(lambda a, b: hev(b1, a) * hev(b2, b) * np.exp(-(a * a + b * b) / 2) / (2 * np.pi), V) / p3
                r = abs(val) / math.sqrt(math.factorial(b1 + b2))
                if r > worst[0]:
                    worst = (r, (float(k), b1, b2))
    out["triangle"] = dict(p3_at_kstar=p3star, mu=mu, max_ratio=worst[0], at=worst[1], holds=worst[0] <= mu)
    return out


def q3():
    res = {}
    I = [1, 1]
    for a in range(2, 301):
        I.append(I[-1] + (a - 1) * I[-2])
    res["involutions"] = all(I[a] ** 2 <= a ** a for a in range(1, 301))
    B = [1]
    row = [1]
    for s in range(1, 121):
        new = [row[-1]]
        for v in row:
            new.append(new[-1] + v)
        row = new
        B.append(row[0])
    res["bell"] = all(B[s] <= s ** s for s in range(1, 121))
    def mono_to_he(a):
        c = {}
        for j in range(a % 2, a + 1, 2):
            h = (a - j) // 2
            c[j] = Fraction(math.factorial(a), math.factorial(j) * math.factorial(h) * 2 ** h)
        return c
    ok = True; worst = 0.0
    for mp_ in range(0, 15):
        for qq in range(0, 8):
            coeff = {}
            for aa in range(qq + 1):
                cm = math.comb(qq, aa) * (-1) ** (qq - aa)
                for j, v in mono_to_he(mp_ + 2 * aa).items():
                    coeff[j] = coeff.get(j, 0) + cm * v
            tot = sum(abs(v) for v in coeff.values())
            m = mp_ + 2 * qq
            bound = 2 ** qq * (m ** (m / 2) if m > 0 else 1)
            worst = max(worst, float(tot) / bound)
            ok &= float(tot) <= bound
    res["hermite_coefficient_sums"] = dict(holds=ok, max_ratio=worst)
    res["double_factorial"] = all(math.prod(range(1, 2 * m, 2)) <= (2 * m) ** m for m in range(1, 201))
    u = np.concatenate([np.geomspace(1e-12, 1e12, 20001)])
    res["log_power"] = bool(np.all(np.log1p(u) <= (4 / 3) * u ** 0.75 * (1 + 1e-12)))
    return res


def log_pi_halvings(n):
    m = np.arange(0, n // 2 + 1)
    lp = 2 * (special.gammaln(n / 2 + 1) - special.gammaln(m + 1) - special.gammaln(n / 2 - m + 1)) \
        - (special.gammaln(n + 1) - 2 * special.gammaln(n / 2 + 1))
    rho = 4 * m / n - 1
    return rho, lp


def q4():
    out = []
    worst1 = -1e9; worst3 = -1e9
    for n in list(range(8, 200, 2)) + list(range(200, 4001, 50)):
        rho, lp = log_pi_halvings(n)
        sel = np.abs(rho) <= 0.5
        for x in (0.0, 0.2, 0.5, 0.7, 0.9):
            if n * (1 - x) < 8 / 3:
                continue
            S1 = np.exp(special.logsumexp(lp[sel] + n * x * rho[sel] ** 2 / 2))
            B1 = math.exp(1 / (3 * n)) * ((1 - x) ** -0.5 + 4 / (3 * n) * (1 - x) ** -1.5 + 4 / math.sqrt(2 * math.pi * n))
            worst1 = max(worst1, S1 / B1)
        for lam in (0.0, 0.2, 0.4):
            c = 0.5 - lam
            vals = lp[sel] + np.log(n * np.abs(rho[sel]) ** 3 + 1e-300) + lam * n * rho[sel] ** 2
            S3 = np.exp(special.logsumexp(vals))
            B3 = 4 * math.exp(1 / (3 * n)) / (3 * math.sqrt(2 * math.pi * n)) * (c ** -2 + 16 / math.sqrt(n) * (3 / (2 * c * math.e)) ** 1.5)
            worst3 = max(worst3, S3 / B3)
        if n in (8, 100, 1000, 4000):
            out.append(dict(n=n, S1_x05=float(np.exp(special.logsumexp(lp[sel] + n * 0.5 * rho[sel] ** 2 / 2))),
                            limit_x05=2 ** 0.5))
    return dict(max_S1_over_bound=float(worst1), max_S3_over_bound=float(worst3), holds=bool(worst1 <= 1 and worst3 <= 1),
                samples=out)


GLX, GLW = np.polynomial.legendre.leggauss(48)


def Pk(k):
    return special.erf(k / math.sqrt(2))


def P2(k, r):
    """Pr(|X1| <= k, |X2| <= k), correlation r, for arrays k (shape K) and scalar r, by Gauss-Legendre in X1."""
    k = np.asarray(k, float)
    y = k[:, None] * GLX[None, :]
    wts = k[:, None] * GLW[None, :]
    if abs(r) >= 1 - 1e-12:
        return Pk(k)
    s = math.sqrt(1 - r * r)
    inner = special.ndtr((k[:, None] - r * y) / s) - special.ndtr((-k[:, None] - r * y) / s)
    return np.sum(wts * np.exp(-y * y / 2) / SQ2PI * inner, axis=1)


def wfun(k):
    k = np.asarray(k, float)
    return -2 * k * np.exp(-k * k / 2) / SQ2PI / Pk(k)


def q5(rng_seed):
    res = []
    for theta in (0.2, 0.4):
        for n in (100, 400, 1600):
            vals = []; xs = []
            for rep in range(10):
                rng = np.random.default_rng([MASTER, 5, int(theta * 10), n, rep])
                T = math.ceil(theta * n ** 1.5)
                a = rng.standard_normal(T)
                xi = rng.standard_normal(T)
                kap = np.abs(math.sqrt(n) * a + xi)
                x = float(np.sum(wfun(kap) ** 2) / n)
                kk = kap[kap < 12.0]
                lP = np.log(Pk(kk))
                rho, lp = log_pi_halvings(n)
                logR = []
                for r, l in zip(rho, lp):
                    if l < -80:
                        continue
                    if abs(r) >= 1 - 1e-12:
                        Psi = -np.sum(lP)
                    else:
                        Psi = np.sum(np.log(np.maximum(P2(kk, r), 1e-300)) - 2 * lP)
                    logR.append(l + Psi)
                R = float(np.exp(special.logsumexp(logR)))
                vals.append(math.sqrt(n) * (R - (1 - x) ** -0.5)); xs.append(x)
            res.append(dict(theta=theta, n=n, sqrt_n_excess_max=max(vals), sqrt_n_excess_mean=float(np.mean(vals)),
                            x_mean=float(np.mean(xs)), x_limit=2 * theta * S0 * J2))
    return res


def cycle_stats(h, w):
    """C1, C2 over all rows; h is T x n, w length T."""
    T, n = h.shape
    C1 = float(np.sum(w[:, None] * (h ** 2 - 1)) / (2 * n))
    M = (w[:, None] * h)
    G = h @ h.T
    Gw = (w[:, None] * w[None, :]) * G ** 2
    D = (w[:, None] * w[None, :]) * ((h ** 2) @ (h ** 2).T)
    S = np.sum(Gw - D) - np.sum(np.diag(Gw - D))
    return C1, float(S / (4 * n ** 2))


def q6():
    n = 40
    theta = 0.3
    rng = np.random.default_rng([MASTER, 6, 0])
    T = math.ceil(theta * n ** 1.5)
    kap = np.abs(math.sqrt(n) * rng.standard_normal(T) + rng.standard_normal(T))
    w = wfun(kap)
    x = float(np.sum(w ** 2) / n)
    w2 = w ** 2
    e2 = float(np.sum(w2) ** 2 - np.sum(w2 ** 2))
    sig2 = n * (n - 1) * e2 / (4 * n ** 4)
    u = np.array([1] * (n // 2) + [-1] * (n // 2), float)
    v = u / math.sqrt(n)
    Pi = np.outer(v, v)
    t2 = float(np.sum(Pi ** 2) - np.sum(np.diag(Pi) ** 2))
    mu1 = x / 2
    mu2 = e2 * t2 / (4 * n ** 2)
    reps = 20000
    nul = np.zeros((reps, 2)); pla = np.zeros((reps, 2))
    rng = np.random.default_rng([MASTER, 6, 1])
    for r in range(reps):
        h = rng.standard_normal((T, n))
        nul[r] = cycle_stats(h, w)
        g = rng.standard_normal((T, n))
        g = g - np.outer(g @ v, v)
        uu = rng.uniform(size=T)
        Pt = Pk(kap)
        z = special.ndtri(0.5 + (uu - 0.5) * Pt)
        g = g + np.outer(z, v)
        pla[r] = cycle_stats(g, w)
    def zs(sample, target):
        return float((sample.mean() - target) / (sample.std(ddof=1) / math.sqrt(len(sample))))
    return dict(n=n, T=T, x=x, reps=reps,
                z_null_C1sq=zs(nul[:, 0] ** 2, x / 2), z_null_C2sq=zs(nul[:, 1] ** 2, sig2),
                z_null_C1C2=zs(nul[:, 0] * nul[:, 1], 0.0),
                z_planted_C1=zs(pla[:, 0], mu1), z_planted_C2=zs(pla[:, 1], mu2),
                planted_mean_C1=float(pla[:, 0].mean()), mu1=mu1, planted_mean_C2=float(pla[:, 1].mean()), mu2=mu2)


def logE(s, Lam):
    return math.log(3) + s * math.log(Lam) + 4 * s * math.log(s)


def q7():
    kC = 1.0
    out = []
    for theta in (0.1, 0.2, 0.3):
        x = 2 * theta * S0 * J2
        xm, xp = 0.9 * x, 1.1 * x
        Vbar = -0.5 * math.log(1 - xp)
        Lam = 8 * 1.4
        first = None
        rows = []
        for lnln in np.arange(1.0, 40.0, 0.25):
            lnn = math.exp(lnln)
            ell = lnn ** 0.25
            K = math.ceil(3 * ell / math.log(1 / xp))
            J = math.ceil(max(math.e ** 3 * Vbar, math.log(4 * kC) + ell + Vbar + ell ** 2 / (2 * xm)))
            m = max(1, math.floor(ell ** 2 / (2 * math.e * Vbar)))
            s = 2 * K * max(J, m)
            terms = {
                "tail": 1 - ell ** 2 / (2 * math.e * Vbar),
                "bias_K": 2 * ell + 2 * Vbar + K * math.log(xp) + math.log(16 / (2 * (K + 1) * (1 - xp))),
                "moments": 2 * ell + Vbar + math.log(16 * 3) + 2 * K + logE(s, Lam) - lnn,
                "second_moment": 2 * ell + Vbar + math.log(16) - 0.5 * lnn,
            }
            tot = float(special.logsumexp(list(terms.values())))
            rows.append(dict(ln_ln_n=float(lnln), **{k: v / math.log(10) for k, v in terms.items()}))
            if first is None and tot < math.log(0.5):
                first = float(lnln)
        out.append(dict(theta=theta, x=x, smallest_ln_ln_n_with_bound_below_half=first, rows=rows[::8]))
    return out


CHECKS = dict(Q1=q1, Q2=q2, Q3=q3, Q4=q4, Q5=lambda: q5(MASTER), Q6=q6, Q7=q7)


def main(argv):
    names = [a for a in argv if a in CHECKS] or list(CHECKS)
    rec = {}
    if OUT.exists():
        rec = json.loads(OUT.read_text())
    meta = dict(script="paper1a/code/checks/threshold_rate_checks.py", master_seed=MASTER,
                seeds="numpy default_rng([20261202, check number, ...])",
                python=platform.python_version(), libraries=libs())
    t0 = time.time()
    for nm in names:
        t = time.time()
        print(nm, "...", flush=True)
        rec[nm] = CHECKS[nm]()
        rec[nm + "_seconds"] = round(time.time() - t, 1)
        print(json.dumps(rec[nm], default=float)[:600], flush=True)
    meta["seconds_this_run"] = round(time.time() - t0, 1)
    rec["meta"] = meta
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
