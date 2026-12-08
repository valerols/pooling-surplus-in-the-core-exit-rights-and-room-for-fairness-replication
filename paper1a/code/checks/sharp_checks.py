r"""sharp_checks.py: numerical checks of a working note (Paper 1A, the sharp form; : a zero
budget with probability tending to one below theta_low, and below theta_three). Exact enumeration, floating point and
Monte Carlo. The checks look for errors in the proofs. They are evidence, not proof, and nothing here is printed in the
paper. Record: results/sharp/checks.json.

Model: positions a_t + eps_it with standard normal shocks and noise, zero types (s0 = 1/sqrt(2 pi), sigma = 1).
R_t = sum_i z_it, kappa_t = |R_t|/sqrt n. h_ti = eps_ti - mean_i eps_ti + eta_t/sqrt n with fresh standard normal eta_t
(the array of Section 3.1 of the note: independent standard normal entries, independent of R).
Weights: w(kappa) = E[X^2 | |X| <= kappa] - 1 = -2 kappa phi(kappa)/P(kappa) for an interval (one direction, d = 1) and
w3(kappa) = alpha(kappa)/p3(kappa) for the triangle of Proposition 40 (prop:threeway) (two directions, d = 2).
Cycle statistics over the active rows (margin <= L): C_1 = (1/2n) sum_a w_a sum_i (h_ai^2 - 1) and, for k >= 2,
C_k = (1/(2k n^k)) sum over distinct rows a_1..a_k and distinct members i_1..i_k of prod_j w_{a_j} h_{a_j i_j} h_{a_j i_{j+1}}.
s_k^2 = x^k/(2k) with x = (1/n) sum_a w_a^2.  W = exp(sum_{k <= 3} (d C_k - d^2 s_k^2/2)).

 K1. Lemma H (projection of products of Hermite polynomials on a frame). n = 3. Left side by Monte Carlo (4,000,000
     draws), right side by quadrature. d = 1: random unit vector, intervals of half-width 0.5 and 1.5. d = 2: random
     orthonormal 3 x 2 frame, the triangle T(kappa) of Proposition 40 (prop:threeway) for kappa = 0.4 and 1.0 (not symmetric about the
     origin, so the terms of odd order do not vanish). Reported: the largest |z| over the multi-indices.
     Detects a wrong coefficient in Lemma H (a missing product of frame entries, a wrong Hermite index).
 K2. Lemma M, the exact constants at finite n. Random margins (uniform on [0, L], L = 2.5), 150 active rows,
     4,000 draws of the array under the null law and 4,000 under the planted law, for
       (a) n = 120, d = 1, the frame of a halving;   (b) n = 121, d = 1, the frame v_u of a cut into 61 and 60;
       (c) n = 120, d = 2, the frame of a partition into three equal parts (triangles, random signs).
     Compared: null means with 0, null variances with sigma_k^2 = (n)_k e_k/(2k n^(2k)), planted means with
     mu_k = e_k t_k(V)/(2k n^k), for k = 1, 2, 3 (z scores), and the planted variances, the correlations between
     lengths and the skewness are reported. The evaluator of C_1, C_2, C_3 is first compared with a brute-force sum
     over all labelled cycles on a 5 x 6 array.
     Detects a wrong normalisation (2k), a wrong weight, a wrong shift (for example a missing factor d).
 K3. The mechanism, two parts, by full enumeration. For n = 16, 20, 24 (halvings) and n = 17, 21 (cuts into
     (n+1)/2 and (n-1)/2 members, the count N' of Proposition 26 (prop:odd) with the margins c_n kappa_t), theta = 0.2 and 0.3,
     T = round(theta n^1.5), 200 games each: X = N/E[N | R] and W (L = 3, lengths 1 to 3). Reported: the means of
     (X - 1)^2 and (X - W)^2 with standard errors, the mean of 1/E[N | R] (the part of the variance of X that comes
     from the pairs u = u', which no statistic of the array can carry and which vanishes as n grows), the correlation
     of X and W, the share of games with N > 0 with a Wilson interval. All games are reported, and the same numbers
     for the games with ln E[N | R] >= 5, with their count.
     Detects wrong statistics: with a wrong sign, a wrong weight or statistics that do not carry the variance, the mean
     of (X - W)^2 would be at least that of (X - 1)^2.
 K4. The mechanism, three parts, by full enumeration: n = 12, 15, 18, theta = 0.3, T = round(theta n^1.5), 100 games
     each; X = N_3/E[N_3 | R] over ordered partitions into three equal parts whose complements have zero slack in every
     market, W = exp(sum_{k <= 3} (2 C_k - 2 s_k^2)) with the weights w3. Same report as K3.
 K5. Lemma G by enumeration of shapes: for every list of lengths (k_1..k_p) with p <= 3 and lengths in {1, 2, 3}, except
     (3, 3, 3), which has 8.8 million patterns and is left out, and p = 4 with lengths in {1, 2}, every pattern of coincidences between the rows and between the members of p
     labelled cycles (rows distinct within a cycle, members distinct within a cycle). For each: the graph H, the
     polynomial of each edge, the admissible Hermite indices R_e computed from the polynomial itself, and the check
     that v <= |k| + |r|/2 for the smallest admissible r, with equality exactly when every component is of one of the
     four kinds (G1) to (G4) of the lemma. Exact (integers). Detects a configuration that the lemma overlooks.

Seeds: numpy default_rng([20261123, 22, check, ...]), written into the record with every block.
  python checks/sharp_checks.py            # all checks, about eight minutes on 4 cores
  python checks/sharp_checks.py K5 K1      # only the named checks (the record keeps the others)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
from numpy.polynomial import hermite_e as HE
from scipy import integrate, special

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import runmeta

VERSION = "1.0"
OUTDIR = HERE.parents[1] / "results" / "sharp"
OUT = OUTDIR / "checks.json"
MASTER = 20261123
S0 = 1 / math.sqrt(2 * math.pi)
SQ2 = math.sqrt(2.0)
Q = np.array([[2, 0], [-1, math.sqrt(3)], [-1, -math.sqrt(3)]]) / math.sqrt(6)


def phi(x): return np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
def Pint(k): return special.erf(k / SQ2)
def w_int(k): return -2 * k * phi(k) / Pint(k)


def tri_p3_alpha(k):
    """p3(kappa) and alpha(kappa) = E[(|d|^2/2 - 1) 1_T(d)] for the triangle of inradius sqrt2 kappa, in polar form."""
    rho2 = 2 * k * k
    f = lambda t: 1 - math.exp(-rho2 / (2 * math.cos(t) ** 2))
    g = lambda t: (rho2 / (2 * math.cos(t) ** 2)) * math.exp(-rho2 / (2 * math.cos(t) ** 2))
    p3 = 3 / math.pi * integrate.quad(f, 0, math.pi / 3, epsabs=1e-13, epsrel=1e-13)[0]
    al = -3 / math.pi * integrate.quad(g, 0, math.pi / 3, epsabs=1e-13, epsrel=1e-13)[0]
    return p3, al


def w_tri(k): p, a = tri_p3_alpha(float(k)); return a / p


def tri_vertices(k):
    return np.array([-Q[a] / np.linalg.norm(Q[a]) * 2 * SQ2 * k for a in range(3)])


def in_triangle(x, k):
    return (x @ Q.T <= 2 * k / math.sqrt(3) + 1e-15).all(axis=-1)


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def cycles123(G, w, n):
    """C_1, C_2, C_3 of the note for the array G (active rows x members) and the weights w, by closed formulas.
    With A = G^T diag(w) G and S = A without its diagonal: sum over all rows of the off-diagonal products is a trace of
    powers of S, and the terms with coinciding rows are removed by inclusion and exclusion."""
    C1 = (w[:, None] * (G * G - 1)).sum() / (2 * n)
    A = G.T @ (w[:, None] * G)
    S = A - np.diag(np.diag(A))
    g2 = (G * G).sum(1); g4 = (G ** 4).sum(1); g6 = (G ** 6).sum(1)
    C2 = ((S * S).sum() - (w * w * (g2 * g2 - g4)).sum()) / (4 * n * n)
    t3 = np.trace(S @ S @ S)
    Sg = G @ S
    c1 = (w * w * (g2 * (G * Sg).sum(1) - 2 * ((G ** 3) * Sg).sum(1))).sum()
    c2 = (w ** 3 * (g2 ** 3 - 3 * g2 * g4 + 2 * g6)).sum()
    C3 = (t3 - 3 * c1 + 2 * c2) / (6 * n ** 3)
    return np.array([C1, C2, C3])


def cycles_brute(G, w, n):
    m = G.shape[0]
    C1 = sum(w[a] * (G[a, i] ** 2 - 1) for a in range(m) for i in range(n)) / (2 * n)
    C2 = sum(w[a] * w[b] * G[a, i] * G[a, j] * G[b, j] * G[b, i]
             for a, b in itertools.permutations(range(m), 2) for i, j in itertools.permutations(range(n), 2)) / (4 * n * n)
    C3 = sum(w[a] * w[b] * w[c] * G[a, i] * G[a, j] * G[b, j] * G[b, k] * G[c, k] * G[c, i]
             for a, b, c in itertools.permutations(range(m), 3) for i, j, k in itertools.permutations(range(n), 3))
    return np.array([C1, C2, C3 / (6 * n ** 3)])


def exact_constants(w, V, n):
    """sigma_k^2 = (n)_k e_k/(2k n^2k) and mu_k = e_k t_k(V)/(2k n^k), k = 1, 2, 3 (Lemma M, Step 5)."""
    S2, S4, S6 = (w ** 2).sum(), (w ** 4).sum(), (w ** 6).sum()
    e = [S2, S2 ** 2 - S4, S2 ** 3 - 3 * S2 * S4 + 2 * S6]
    Pi = V @ V.T; d = V.shape[1]
    P0 = Pi - np.diag(np.diag(Pi))
    t = [d, (P0 * P0).sum(), np.trace(P0 @ P0 @ P0)]
    fall = [n, n * (n - 1), n * (n - 1) * (n - 2)]
    sig2 = [fall[k] * e[k] / (2 * (k + 1) * n ** (2 * (k + 1))) for k in range(3)]
    mu = [e[k] * t[k] / (2 * (k + 1) * n ** (k + 1)) for k in range(3)]
    x = S2 / n
    return dict(x=x, s2=[x ** (k + 1) / (2 * (k + 1)) for k in range(3)], sigma2=sig2, mu=mu)


def He(r, x): return HE.hermeval(x, [0] * r + [1])


def check_K1():
    out = {"d1": [], "d2": []}
    nmc = 4_000_000
    rng = np.random.default_rng([MASTER, 22, 1, 1])
    v = rng.standard_normal(3); v /= np.linalg.norm(v)
    g = rng.standard_normal((nmc, 3)); X = g @ v
    rs = [(1, 1, 0), (2, 0, 0), (0, 1, 1), (2, 1, 1), (1, 1, 2), (4, 0, 0), (2, 2, 0), (1, 3, 0), (1, 2, 0), (3, 0, 0)]
    worst = 0.0
    for kap in (0.5, 1.5):
        ind = (np.abs(X) <= kap)
        for r in rs:
            f = He(r[0], g[:, 0]) * He(r[1], g[:, 1]) * He(r[2], g[:, 2]) * ind
            lhs, se = f.mean(), f.std(ddof=1) / math.sqrt(nmc)
            R = sum(r)
            mom = integrate.quad(lambda x: He(R, x) * phi(x), -kap, kap, epsabs=1e-12, epsrel=1e-12)[0]
            rhs = np.prod(v ** np.array(r)) * mom
            z = (lhs - rhs) / se
            worst = max(worst, abs(z))
            out["d1"].append(dict(kappa=kap, r=list(r), lhs=lhs, se=se, rhs=rhs, z=z))
    out["d1_worst_abs_z"] = worst
    rng = np.random.default_rng([MASTER, 22, 1, 2])
    V, _ = np.linalg.qr(rng.standard_normal((3, 2)))
    g = rng.standard_normal((nmc, 3)); xi = g @ V
    xg, wg = np.polynomial.legendre.leggauss(80); xg = (xg + 1) / 2; wg = wg / 2
    worst = 0.0
    for kap in (0.4, 1.0):
        ind = in_triangle(xi, kap)
        p0, p1, p2 = tri_vertices(kap)
        area2 = abs((p1 - p0)[0] * (p2 - p0)[1] - (p1 - p0)[1] * (p2 - p0)[0])
        a, b = np.meshgrid(xg, xg, indexing="ij"); wa, wb = np.meshgrid(wg, wg, indexing="ij")
        pts = p0 + a[..., None] * (p1 - p0) + (a * b)[..., None] * (p2 - p1)

        def mom(beta):
            f = He(beta[0], pts[..., 0]) * He(beta[1], pts[..., 1]) * np.exp(-(pts ** 2).sum(-1) / 2) / (2 * math.pi)
            return area2 * (f * a * wa * wb).sum()

        for r in rs:
            f = He(r[0], g[:, 0]) * He(r[1], g[:, 1]) * He(r[2], g[:, 2]) * ind
            lhs, se = f.mean(), f.std(ddof=1) / math.sqrt(nmc)
            idx = [i for i in range(3) for _ in range(r[i])]
            rhs = 0.0
            for al in itertools.product(range(2), repeat=len(idx)):
                beta = (al.count(0), al.count(1))
                rhs += np.prod([V[i, c] for i, c in zip(idx, al)]) * mom(beta)
            z = (lhs - rhs) / se
            worst = max(worst, abs(z))
            out["d2"].append(dict(kappa=kap, r=list(r), lhs=lhs, se=se, rhs=rhs, z=z))
    out["d2_worst_abs_z"] = worst
    out["draws"] = nmc
    out["seeds"] = [[MASTER, 22, 1, 1], [MASTER, 22, 1, 2]]
    out["pass"] = bool(out["d1_worst_abs_z"] < 4.5 and out["d2_worst_abs_z"] < 4.5)
    return out


def sample_truncated(rng, kap):
    lo, hi = special.ndtr(-kap), special.ndtr(kap)
    return special.ndtri(lo + (hi - lo) * rng.random(len(kap)))


def sample_triangle(rng, k):
    """A standard normal point of the plane conditioned on the triangle T(k)."""
    if k < 0.7:
        p0, p1, p2 = tri_vertices(k)
        while True:
            u1, u2 = rng.random(2)
            if u1 + u2 > 1: u1, u2 = 1 - u1, 1 - u2
            x = p0 + u1 * (p1 - p0) + u2 * (p2 - p0)
            if rng.random() < math.exp(-x @ x / 2): return x
    while True:
        x = rng.standard_normal(2)
        if in_triangle(x, k): return x


def frame(kind, n):
    if kind == "halving":
        u = np.ones(n); u[n // 2:] = -1
        return (u / math.sqrt(n))[:, None]
    if kind == "odd":
        u = np.ones(n); u[(n + 1) // 2:] = -1
        return ((u - 1 / n) / math.sqrt(n - 1 / n))[:, None]
    M = np.zeros((n, 3))
    for a in range(3): M[a * (n // 3):(a + 1) * (n // 3), a] = 1
    return math.sqrt(3 / n) * (M - 1 / 3) @ Q


def check_K2():
    out = {}
    rng = np.random.default_rng([MASTER, 22, 2, 0])
    G = rng.standard_normal((5, 6)); w = -rng.random(5)
    out["evaluator_vs_brute_force_max_abs_diff"] = float(np.abs(cycles123(G, w, 6) - cycles_brute(G, w, 6)).max())
    reps, m, L = 4000, 150, 2.5
    ok = out["evaluator_vs_brute_force_max_abs_diff"] < 1e-12
    for j, (name, n, kind) in enumerate([("a_halving_n120", 120, "halving"), ("b_odd_n121", 121, "odd"),
                                          ("c_three_parts_n120", 120, "three")]):
        seed = [MASTER, 22, 2, j + 1]
        rng = np.random.default_rng(seed)
        kap = rng.random(m) * L
        V = frame(kind, n); d = V.shape[1]
        w = w_int(kap) if d == 1 else np.array([w_tri(k) for k in kap])
        ex = exact_constants(w, V, n)
        nul = np.empty((reps, 3)); pla = np.empty((reps, 3))
        for r in range(reps):
            nul[r] = cycles123(rng.standard_normal((m, n)), w, n)
            H = rng.standard_normal((m, n))
            if d == 1:
                X = sample_truncated(rng, kap)[:, None]
            else:
                X = np.array([(1 if rng.random() < 0.5 else -1) * sample_triangle(rng, k) for k in kap])
            pla[r] = cycles123(H - (H @ V) @ V.T + X @ V.T, w, n)
        se = lambda a: a.std(0, ddof=1) / math.sqrt(reps)
        var_se = lambda a: a.var(0, ddof=1) * math.sqrt(2 / (reps - 1))
        z_null_mean = nul.mean(0) / se(nul)
        z_null_var = (nul.var(0, ddof=1) - np.array(ex["sigma2"])) / var_se(nul)
        z_pl_mean = (pla.mean(0) - np.array(ex["mu"])) / se(pla)
        sk = lambda a: ((a - a.mean(0)) ** 3).mean(0) / a.std(0) ** 3
        cn = np.corrcoef(nul.T); cp = np.corrcoef(pla.T)
        blk = dict(n=n, d=d, active_rows=m, L=L, draws=reps, seed=seed, x=ex["x"], s2_limit=ex["s2"],
                   sigma2_exact=ex["sigma2"], mu_exact=ex["mu"], d_times_s2=[d * s for s in ex["s2"]],
                   null_mean=nul.mean(0).tolist(), null_mean_se=se(nul).tolist(), z_null_mean=z_null_mean.tolist(),
                   null_var=nul.var(0, ddof=1).tolist(), z_null_var=z_null_var.tolist(),
                   planted_mean=pla.mean(0).tolist(), planted_mean_se=se(pla).tolist(), z_planted_mean=z_pl_mean.tolist(),
                   planted_var=pla.var(0, ddof=1).tolist(),
                   null_corr_12_13_23=[cn[0, 1], cn[0, 2], cn[1, 2]], planted_corr_12_13_23=[cp[0, 1], cp[0, 2], cp[1, 2]],
                   null_skewness=sk(nul).tolist(), planted_skewness=sk(pla).tolist())
        blk["max_abs_z"] = float(max(np.abs(z_null_mean).max(), np.abs(z_null_var).max(), np.abs(z_pl_mean).max()))
        ok = ok and blk["max_abs_z"] < 4.5
        out[name] = blk
    out["pass"] = bool(ok)
    return out


def mechanism_stats(X, W, lnEN, npos):
    X, W, lnEN = np.array(X), np.array(W), np.array(lnEN)

    def blk(sel):
        x, w_, l = X[sel], W[sel], lnEN[sel]
        k = len(x)
        if k < 3: return dict(games=int(k))
        a, b = (x - 1) ** 2, (x - w_) ** 2
        return dict(games=int(k), mean_X=float(x.mean()), mean_W=float(w_.mean()),
                    mean_sq_X_minus_1=float(a.mean()), se_sq_X_minus_1=float(a.std(ddof=1) / math.sqrt(k)),
                    mean_sq_X_minus_W=float(b.mean()), se_sq_X_minus_W=float(b.std(ddof=1) / math.sqrt(k)),
                    mean_inverse_EN=float(np.exp(-l).mean()), corr_X_W=float(np.corrcoef(x, w_)[0, 1]),
                    corr_lnX_lnW_where_X_positive=(float(np.corrcoef(np.log(x[x > 0]), np.log(w_[x > 0]))[0, 1])
                                                   if (x > 0).sum() >= 3 else None),
                    median_ln_EN=float(np.median(l)))
    k = len(X)
    return dict(all_games=blk(np.ones(k, bool)), games_with_ln_EN_at_least_5=blk(lnEN >= 5),
                share_N_positive=npos / k, wilson95=wilson(npos, k))


def halving_cuts(n):
    """Rows u in {-1, 1}^n: sum 0 with u_0 = 1 (n even, each halving once), or sum 1 (n odd)."""
    if n % 2 == 0:
        combs = itertools.combinations(range(1, n), n // 2 - 1); first = True
    else:
        combs = itertools.combinations(range(n), (n + 1) // 2); first = False
    idx = np.array(list(combs), dtype=np.int32)
    U = -np.ones((len(idx), n), dtype=np.float32)
    np.put_along_axis(U, idx, 1.0, axis=1)
    if first: U[:, 0] = 1.0
    return U


def stats_W(h, w, n, d):
    C = cycles123(h, w, n)
    x = (w * w).sum() / n
    s2 = np.array([x ** k / (2 * k) for k in (1, 2, 3)])
    return float(np.exp((d * C - d * d * s2 / 2).sum())), C.tolist(), float(x)


def check_K3(L=3.0, reps=200):
    out = {}
    ok = True
    for n in (16, 17, 20, 21, 24):
        U = halving_cuts(n)
        mult = 2 if n % 2 == 0 else 1
        cn = 1.0 if n % 2 == 0 else math.sqrt((n - 1) / (n + 1))
        for theta in (0.2, 0.3):
            T = round(theta * n ** 1.5)
            seed = [MASTER, 22, 3, n, round(100 * theta)]
            rng = np.random.default_rng(seed)
            Xs, Ws, lns, npos = [], [], [], 0
            for _ in range(reps):
                a = rng.standard_normal(T); eps = rng.standard_normal((T, n)); eta = rng.standard_normal(T)
                R = n * a + eps.sum(1); kap = np.abs(R) / math.sqrt(n)
                if n % 2 == 0:
                    half = np.abs(R); shift = np.zeros(T)
                else:
                    half = (1 - 1 / n) * np.abs(R); shift = eps.sum(1) / n
                alive = np.arange(len(U))
                for t in np.argsort(kap):
                    y = U[alive] @ eps[t].astype(np.float32) - shift[t]
                    alive = alive[np.abs(y) <= half[t]]
                    if len(alive) == 0: break
                N = mult * len(alive)
                kp = cn * kap
                lnEN = math.log(mult * len(U)) + np.log(Pint(kp)).sum()
                h = eps - eps.mean(1, keepdims=True) + eta[:, None] / math.sqrt(n)
                act = kp <= L
                W, _, _ = stats_W(h[act], w_int(kp[act]), n, 1)
                Xs.append(N / math.exp(lnEN)); Ws.append(W); lns.append(lnEN); npos += (N > 0)
            blk = mechanism_stats(Xs, Ws, lns, npos)
            blk.update(n=n, theta=theta, T=T, cuts=mult * len(U), seed=seed, L=L)
            a = blk["all_games"]
            g = blk["games_with_ln_EN_at_least_5"]
            blk["W_closer_than_1"] = bool(a["mean_sq_X_minus_W"] < a["mean_sq_X_minus_1"])
            ok = ok and (g.get("games", 0) < 30 or g["mean_sq_X_minus_W"] < g["mean_sq_X_minus_1"])
            out[f"n{n}_theta{theta}"] = blk
            print("  K3", n, theta, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()},
                  "| lnEN>=5:", g.get("games"), round(g.get("mean_sq_X_minus_1", float("nan")), 4),
                  round(g.get("mean_sq_X_minus_W", float("nan")), 4), flush=True)
    out["pass"] = bool(ok)
    out["pass_rule"] = "in every cell with at least 30 games with ln E[N | R] >= 5, the mean of (X - W)^2 over those " \
                       "games is below that of (X - 1)^2"
    return out


def three_partitions(n):
    """Labels in {0, 1, 2}^n of the unordered partitions into three equal parts (member 0 in part 0, the smallest
    member outside part 0 in part 1)."""
    q = n // 3
    rows = []
    for s1 in itertools.combinations(range(1, n), q - 1):
        rest = [i for i in range(1, n) if i not in set(s1)]
        r0, rr = rest[0], np.array(rest[1:])
        c2 = np.array(list(itertools.combinations(range(len(rr)), q - 1)), dtype=np.int32)
        lab = np.full((len(c2), n), 2, dtype=np.int8)
        lab[:, 0] = 0; lab[:, list(s1)] = 0; lab[:, r0] = 1
        np.put_along_axis(lab, rr[c2], 1, axis=1)
        rows.append(lab)
    return np.concatenate(rows)


def check_K4(L=3.0, reps=100):
    out = {}
    ok = True
    kgrid = np.linspace(1e-4, 9.0, 4001)
    p3g = np.array([tri_p3_alpha(k)[0] for k in kgrid])
    for n in (12, 15, 18):
        lab = three_partitions(n)
        ind = [(lab == a).astype(np.float32) for a in range(2)]
        nparts = 6 * len(lab)
        theta = 0.3
        T = round(theta * n ** 1.5)
        seed = [MASTER, 22, 4, n, round(100 * theta)]
        rng = np.random.default_rng(seed)
        Xs, Ws, lns, npos = [], [], [], 0
        for _ in range(reps):
            a = rng.standard_normal(T); eps = rng.standard_normal((T, n)); eta = rng.standard_normal(T)
            R = n * a + eps.sum(1); kap = np.abs(R) / math.sqrt(n)
            alive = np.arange(len(lab))
            for t in np.argsort(kap):
                e = (a[t] + eps[t]).astype(np.float32); s = 1.0 if R[t] >= 0 else -1.0
                g1 = s * (ind[0][alive] @ e - R[t] / 3); g2 = s * (ind[1][alive] @ e - R[t] / 3)
                lim = 2 * abs(R[t]) / 3
                keep = (g1 <= lim) & (g2 <= lim) & (-g1 - g2 <= lim)
                alive = alive[keep]
                if len(alive) == 0: break
            N = 6 * len(alive)
            p3 = np.array([tri_p3_alpha(k)[0] if k < 9 else 1.0 for k in kap])
            lnEN = math.log(nparts) + np.log(p3).sum()
            h = eps - eps.mean(1, keepdims=True) + eta[:, None] / math.sqrt(n)
            act = kap <= L
            W, _, _ = stats_W(h[act], np.array([w_tri(k) for k in kap[act]]), n, 2)
            Xs.append(N / math.exp(lnEN)); Ws.append(W); lns.append(lnEN); npos += (N > 0)
        blk = mechanism_stats(Xs, Ws, lns, npos)
        blk.update(n=n, theta=theta, T=T, ordered_partitions=nparts, seed=seed, L=L)
        a = blk["all_games"]; g = blk["games_with_ln_EN_at_least_5"]
        blk["W_closer_than_1"] = bool(a["mean_sq_X_minus_W"] < a["mean_sq_X_minus_1"])
        ok = ok and (g.get("games", 0) < 30 or g["mean_sq_X_minus_W"] < g["mean_sq_X_minus_1"])
        out[f"n{n}_theta{theta}"] = blk
        print("  K4", n, theta, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()},
              "| lnEN>=5:", g.get("games"), round(g.get("mean_sq_X_minus_1", float("nan")), 4),
              round(g.get("mean_sq_X_minus_W", float("nan")), 4), flush=True)
    out["pass"] = bool(ok)
    out["pass_rule"] = "as K3"
    return out


def restricted_partitions(groups):
    """All set partitions of range(sum(groups)) in which the positions of one group lie in different blocks.
    Returned as tuples of block labels (restricted growth strings)."""
    gid = [g for g, size in enumerate(groups) for _ in range(size)]
    npos = len(gid)
    res = []

    def rec(i, lab, nb):
        if i == npos:
            res.append(tuple(lab)); return
        used = {lab[j] for j in range(i) if gid[j] == gid[i]}
        for b in range(nb + 1):
            if b in used: continue
            lab.append(b); rec(i + 1, lab, max(nb, b + 1)); lab.pop()
    rec(0, [], 0)
    return res


_RE = {}


def hermite_support(mp, q):
    """The indices r with a nonzero coefficient of He_r in y^mp (y^2 - 1)^q."""
    if (mp, q) not in _RE:
        poly = np.polynomial.polynomial.polymul(np.polynomial.polynomial.polypow([0, 1], mp) if mp else [1.0],
                                                 np.polynomial.polynomial.polypow([-1, 0, 1], q) if q else [1.0])
        c = HE.poly2herme(poly)
        _RE[(mp, q)] = [r for r, v in enumerate(c) if abs(v) > 1e-9]
    return _RE[(mp, q)]


def _k5_block(args):
    """Lemma G on the patterns (la, li) for the row patterns la of one chunk and every member pattern li."""
    ks, la_chunk, pa = args
    off = np.cumsum([0] + list(ks))
    nshape = nviol = neq = nmis = 0
    for la in la_chunk:
        for li in pa:
            mprime, qq = {}, {}
            for l, k in enumerate(ks):
                if k == 1:
                    e = (la[off[l]], li[off[l]]); qq[e] = qq.get(e, 0) + 1
                else:
                    for j in range(k):
                        for e in ((la[off[l] + j], li[off[l] + j]), (la[off[l] + j], li[off[l] + (j + 1) % k])):
                            mprime[e] = mprime.get(e, 0) + 1
            edges = set(mprime) | set(qq)
            rsum = sum(min(hermite_support(mprime.get(e, 0), qq.get(e, 0))) for e in edges)
            v = len({e[0] for e in edges}) + len({e[1] for e in edges})
            bound2 = 2 * sum(ks) + rsum
            nshape += 1
            if 2 * v > bound2: nviol += 1
            par = {}

            def find(x):
                while par.setdefault(x, x) != x:
                    par[x] = par[par[x]]; x = par[x]
                return x
            for (a_, i_) in edges: par[find(("a", a_))] = find(("i", i_))
            comp = {}
            for e in edges: comp.setdefault(find(("a", e[0])), []).append(e)
            good = True
            for es in comp.values():
                kinds = {(mprime.get(e, 0), qq.get(e, 0)) for e in es}
                if len(es) == 1:
                    good = good and kinds <= {(0, 1), (0, 2)}
                else:
                    deg = {}
                    for e in es:
                        deg[("a", e[0])] = deg.get(("a", e[0]), 0) + 1; deg[("i", e[1])] = deg.get(("i", e[1]), 0) + 1
                    is_cycle = all(x == 2 for x in deg.values()) and len(deg) == len(es)
                    good = good and is_cycle and (kinds == {(1, 0)} or kinds == {(2, 0)})
            is_eq = (2 * v == bound2)
            neq += is_eq
            if is_eq != good: nmis += 1
    return nshape, nviol, neq, nmis


def check_K5():
    import multiprocessing as mp
    out = {"lists": []}
    lists = [ks for p in (1, 2, 3) for ks in itertools.combinations_with_replacement((1, 2, 3), p) if ks != (3, 3, 3)]
    lists += [ks for ks in itertools.combinations_with_replacement((1, 2), 4)]
    total = viol = eq_total = eq_mismatch = 0
    with mp.Pool(min(4, os.cpu_count() or 1)) as pool:
        for ks in lists:
            pa = restricted_partitions(ks)
            step = max(1, len(pa) // 64)
            jobs = [(ks, pa[i:i + step], pa) for i in range(0, len(pa), step)]
            parts = pool.map(_k5_block, jobs) if len(pa) > 50 else [_k5_block(j) for j in jobs]
            nshape, nviol, neq, nmis = (sum(p[i] for p in parts) for i in range(4))
            out["lists"].append(dict(lengths=list(ks), shapes=nshape, violations=nviol, equality_shapes=neq,
                                     equality_not_as_described=nmis))
            total += nshape; viol += nviol; eq_total += neq; eq_mismatch += nmis
    out.update(shapes=total, violations=viol, equality_shapes=eq_total, equality_not_as_described=eq_mismatch,
               hermite_supports={f"{mp_},{q}": hermite_support(mp_, q) for mp_ in range(0, 5) for q in range(0, 5)
                                 if 0 < mp_ + 2 * q <= 8},
               note="exact; a pattern is a pair of set partitions of the row positions and of the member positions; "
                    "the list (3, 3, 3) is left out (8.8 million patterns)",
               **{"pass": bool(viol == 0 and eq_mismatch == 0)})
    return out


CHECKS = dict(K1=check_K1, K2=check_K2, K3=check_K3, K4=check_K4, K5=check_K5)


def main():
    which = [a for a in sys.argv[1:] if a in CHECKS] or list(CHECKS)
    run = runmeta.start(__file__, VERSION, master_seed=MASTER,
                        seeds="numpy default_rng([20261123, 22, check, ...]); each block carries its seed",
                        settings=dict(threads=os.environ.get("OMP_NUM_THREADS")), checks=which)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    res = json.load(open(OUT)) if OUT.exists() else {}
    for name in which:
        t0 = time.time()
        print(name, "...", flush=True)
        r = CHECKS[name]()
        r["seconds"] = round(time.time() - t0, 1)
        res[name] = r
        print(name, "pass" if r["pass"] else "FAIL", f"({r['seconds']} s)", flush=True)
    res["all_pass"] = bool(all(res[k]["pass"] for k in CHECKS if k in res))
    res["checks_present"] = [k for k in CHECKS if k in res]
    res["run"] = runmeta.finish(run)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("all pass" if res["all_pass"] else "SOME CHECK FAILED", "-> wrote", OUT)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
