r"""covers_checks.py: numerical checks of a working note (Paper 1A; second rerun).
Floating point, exact rational arithmetic where said, and Monte Carlo: evidence, never proof. Each check says what it
would have detected. Model: positions a_t + eps_it, standard normal shocks and noise, zero types, s0 = 1/sqrt(2 pi).

 K1 (Proposition O2, Step 2; exact rationals). For odd n = 5..31: the law of j = |S_u cap S_u'| for two uniform cuts
    with sides (n+1)/2 and (n-1)/2 equals (1 + rho_j) pi_j with pi_j the law of two halvings of n + 1 members, and
    rho0 = (<u,u'> - 1/n)/(n - 1/n) = (n rho_j - 1)/(n - 1). Detects a wrong hypergeometric identity or a wrong correlation.
 K2 (Proposition O2, Step 1; exact conditional moments against Monte Carlo). n = 9 (126 cuts), T = 6, three draws of R.
    Given R the noise is redrawn 40,000 times with its sum fixed; the mean of N' and of N'^2 against
    |U| prod P(kappa') and sum_{u,u'} prod P_2(kappa', rho0). Detects a wrong variance (n in place of n - 1/n), a wrong
    correlation (<u,u'>/n in place of rho0: printed as the alternative), a failure of independence from R.
 K3 (Proposition O2, whole games). n = 11, 15, 19 against n = 10, 14, 18, theta = 0.2 and 0.4, T = round(theta n^1.5),
    400 games each: the share of games with a mirroring cut (N > 0) and with a cut inside the smaller symmetric window
    (N' > 0), Wilson 95 percent intervals, the bound sqrt(1 - 2 theta s0 J_2), and the count of games in which a cut
    counted by N' does not mirror (must be zero). Detects a wrong window, and odd n behaving unlike even n.
 K4 (Proposition T, Step 2; linear algebra). n = 13, 14, 16, 17, 31, 32, 100, 101, 1000, 1001: beta_n against the
    largest |eigenvalue - 1| of 3 Sigma_pi on H, |L - I| <= beta_n, the law of g0, and that L maps the vertices of the
    triangle T(1 - delta_n) into T_pi(1) (the largest value of (L v)_a/(1 - pi_a), which must be at most one).
 K5 (Proposition T, Steps 4 and 5; exact enumeration of overlaps). n = 13, 14, 16, 17: sum of Pr(mu) = 1; bound (i);
    bound (ii) where every count is positive; mu1 is a regular overlap; |I_3(mu1) - I_pi(mu)| <= iota_n;
    n |K(mu1) - K0(mu)|_F <= c_K = 100; bound (iii) on |K0|_F <= 1/12. And for n = 100, 101, 124, 125 the local sum
    sum_{|K0| <= r0} Pr(mu) exp(lambda n |K0|^2): at lambda = 0.2, r0 = 1/12 against the limit bound of Step 4 (at these
    n only a small part of the overlaps has |K0| <= 1/12, so this comparison is weak), and at r0 = 0.3, which holds
    nearly all overlaps, with lambda = 0.1 and 0.2 against (1 - 2 lambda)^-2, the limit when sqrt(n) K0 is a standard
    normal vector in four dimensions. A wrong determinant or prefactor in Step 4 would show as a ratio away from one.
 K6 (Proposition T, whole games). n = 6..11, theta = 0.3 and 0.5, T = round(theta n^1.5), 300 games each: the share of
    games with a three-part partition (sizes within one) whose complements all have zero slack (N > 0), the share with
    one inside the smaller regular triangle (N' > 0), and the count of games in which a partition counted by N' fails
    the zero-slack test on the positions (must be zero). Detects a wrong L, delta_n or threshold.
 K7 (Proposition S). alpha_k = -c p_k'(c)/(k - 1) against Monte Carlo for k = 4, 5 at three margins (500,000 draws);
    J_{a,k} (from a cubic spline of L_k in ln c on 459 points) and the local constant 1/(2 s0 J_{a,k}) for k = 2..8,
    with J_{a,2} against J_2 and the local constant at
    k = 3 against the paper's 1.934; det(G x G) = k^(2(k-1)) for k = 2..6.
 K8 (Proposition N). The ceilings nu_{k,q} theta_q of nested schemes, and the first-moment value of the nested scheme
    4 = 2 x 2 with a linear window for the blocks (computed), against the ceiling.
 K9 (Section 4.3). Two partitions into four equal parts that share a halving and are otherwise independent: with
    xi the standard normal deviation of the halving, p_4(kappa) = E[P((3 kappa - xi)/sqrt 2) P((3 kappa + xi)/sqrt 2);
    |xi| <= 3 kappa] and p_2 = E[the same product squared], so I_4 = ln 2 and J_4 by one-dimensional quadrature. J_{4,1}
    from the same formula against results/kway_independent.json. Detects a wrong representation of the four-part event.
Seeds: numpy default_rng([20261123, check number, ...]), listed with each check in the output.
  python checks/covers_checks.py        # about 5 minutes; writes results/thresholdproof-second-moment/checks.json
  python checks/covers_checks.py K7 K8  # reruns the named checks only and keeps the others in the file
"""
import itertools, json, math, sys, time
from fractions import Fraction
from math import comb
from pathlib import Path
import numpy as np
from scipy import integrate, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kway_independent as kw

RES = Path(__file__).resolve().parents[2] / "results"
OUT = RES / "thresholdproof-second-moment"
MASTER = 20261123
S0 = 1 / math.sqrt(2 * math.pi)
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def P(x):
    return 2 * special.ndtr(x) - 1


def P2(k, r):
    """Pr(|X1| <= k, |X2| <= k), correlation r."""
    if r >= 1 - 1e-12: return float(P(k))
    if r <= -1 + 1e-12: return float(P(k))
    mv = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
    F = lambda a, b: mv.cdf([a, b])
    return float(F(k, k) - F(-k, k) - F(k, -k) + F(-k, -k))


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def J2():
    a = lambda y: 2 * y * y * phi(y) ** 2 / P(y) ** 2 if y > 1e-12 else 0.5
    return 2 * integrate.quad(a, 0, 12, limit=400)[0]


def cuts(n, k):
    """All u in {-1,1}^n with k entries +1, as an array."""
    rows = []
    for S in itertools.combinations(range(n), k):
        u = -np.ones(n); u[list(S)] = 1; rows.append(u)
    return np.array(rows)


def k1():
    worst = Fraction(0); ok = True
    for n in range(5, 33, 2):
        m = (n - 1) // 2
        tot = Fraction(0)
        for j in range(0, m + 2):
            pr = Fraction(comb(m + 1, j) * comb(m, m + 1 - j), comb(2 * m + 1, m + 1)) if 0 <= m + 1 - j <= m else Fraction(0)
            pi_j = Fraction(comb(m + 1, j) ** 2, comb(2 * m + 2, m + 1))
            rho = Fraction(4 * j, n + 1) - 1
            if pr != (1 + rho) * pi_j: ok = False
            inner = 4 * j - n - 2
            rho0 = (Fraction(inner) - Fraction(1, n)) / (Fraction(n) - Fraction(1, n))
            if j >= 1 and rho0 != (n * rho - 1) / Fraction(n - 1): ok = False
            if j >= 1: worst = max(worst, abs(rho0 - rho) * (n - 1))
            tot += pr
        if tot != 1: ok = False
    return {"n": "5, 7, ..., 31", "identities_hold_exactly": ok, "max_(n-1)|rho0-rho|": float(worst)}


def k2():
    n, T, B = 9, 6, 40000
    U = cuts(n, 5); nu = len(U)
    out = []
    for idx in range(3):
        rng = np.random.default_rng([MASTER, 2, idx])
        a = rng.standard_normal(T); tot = rng.standard_normal(T) * math.sqrt(n)
        R = n * a + tot; kap = np.abs(R) / math.sqrt(n)
        cn = math.sqrt((n - 1) / (n + 1)); kp = cn * kap
        inner = U @ U.T
        rho0 = (inner - 1 / n) / (n - 1 / n)
        alt = inner / n
        EN = nu * np.prod(P(kp))
        vals = {}
        for name, mat in (("rho0", rho0), ("alt", alt)):
            s = 0.0
            for r in np.unique(np.round(mat, 12)):
                cnt = np.sum(np.isclose(mat, r))
                s += cnt * np.prod([P2(k, float(r)) for k in kp])
            vals[name] = s
        N1 = np.zeros(B)
        for lo in range(0, B, 2000):
            G = rng.standard_normal((2000, n, T))
            eps = G - G.mean(axis=1, keepdims=True) + tot / n
            W = np.einsum("ui,bit->but", U - 1 / n, eps)
            okc = np.all(np.abs(W) <= (1 - 1 / n) * np.abs(R), axis=2)
            N1[lo:lo + 2000] = okc.sum(axis=1)
        m1, se1 = N1.mean(), N1.std(ddof=1) / math.sqrt(B)
        m2, se2 = (N1 ** 2).mean(), (N1 ** 2).std(ddof=1) / math.sqrt(B)
        EN_wrongvar = nu * np.prod(P(kap * (1 - 1 / n)))
        out.append({"seed": [MASTER, 2, idx], "E_N_formula": EN, "E_N_mc": m1, "se": se1, "z": (m1 - EN) / se1,
                    "E_N2_formula": vals["rho0"], "E_N2_mc": m2, "se2": se2, "z2": (m2 - vals["rho0"]) / se2,
                    "z2_if_correlation_inner_over_n": (m2 - vals["alt"]) / se2,
                    "z_if_variance_n": (m1 - EN_wrongvar) / se1})
    return out


def k3(j2):
    out = []
    for n, theta in itertools.product([10, 11, 14, 15, 18, 19], [0.2, 0.4]):
        T = round(theta * n ** 1.5)
        rng = np.random.default_rng([MASTER, 3, n, round(100 * theta)])
        U = cuts(n, (n + 1) // 2)
        if n % 2 == 0:
            U = U[U[:, 0] > 0]
        games = 400; cN = 0; cN1 = 0; bad = 0
        for _ in range(games):
            z = rng.standard_normal(T)[None, :] + rng.standard_normal((n, T))
            R = z.sum(axis=0)
            Y = U @ z
            mir = np.all(np.abs(Y) <= np.abs(R), axis=1)
            sig = U.sum(axis=1, keepdims=True) / n
            W = Y - sig * R
            sub = np.all(np.abs(W) <= (1 - abs(sig)) * np.abs(R), axis=1)
            if np.any(sub & ~mir): bad += 1
            cN += bool(mir.any()); cN1 += bool(sub.any())
        out.append({"n": n, "theta": theta, "T": T, "games": games, "seed": [MASTER, 3, n, round(100 * theta)],
                    "share_N_pos": cN / games, "wilson_N": wilson(cN, games),
                    "share_N1_pos": cN1 / games, "wilson_N1": wilson(cN1, games),
                    "games_with_a_counted_cut_that_does_not_mirror": bad,
                    "bound_limit": math.sqrt(max(0.0, 1 - 2 * theta * S0 * j2))})
    return out


def sizes3(n):
    q, e = divmod(n, 3)
    return [q + 1] * e + [q] * (3 - e)


def plane_tools(n):
    na = sizes3(n); pi = np.array(na) / n
    Sig = np.diag(pi) - np.outer(pi, pi)
    Q = np.array([[1, -1, 0], [1, 1, -2]], float).T
    Q = Q / np.linalg.norm(Q, axis=0)
    M = Q.T @ (3 * Sig) @ Q
    w, V = np.linalg.eigh(M)
    Lt = V @ np.diag(np.sqrt(w)) @ V.T
    L = Q @ Lt @ Q.T; Linv = Q @ np.linalg.inv(Lt) @ Q.T
    beta = 2 / n + 4 / n ** 2
    delta = 1 - (1 - 1 / n) / (1 + math.sqrt(6) * beta)
    return na, pi, Sig, Q, w, Lt, L, Linv, beta, delta


def k4():
    out = []
    for n in [13, 14, 16, 17, 31, 32, 100, 101, 1000, 1001]:
        na, pi, Sig, Q, w, Lt, L, Linv, beta, delta = plane_tools(n)
        c = 1 - delta
        verts = [np.array(v) * 2 * c / 3 for v in ([1, 1, -2], [1, -2, 1], [-2, 1, 1])]
        worst = max(float(((L @ v) / (1 - pi)).max()) for v in verts)
        cov0 = Linv @ Sig @ Linv
        PH = np.eye(3) - np.ones((3, 3)) / 3
        out.append({"n": n, "sizes": na, "beta_n": beta, "max_abs_eig_minus_1": float(np.abs(w - 1).max()),
                    "norm_L_minus_I": float(np.linalg.norm(Lt - np.eye(2), 2)), "delta_n": delta,
                    "max_(Lv)_a/(1-pi_a)_over_vertices": worst,
                    "max_abs_cov_g0_minus_PH/3": float(np.abs(cov0 - PH / 3).max())})
    return out


def lnfact(x):
    return special.gammaln(x + 1.0)


def overlaps(n):
    """All count matrices with row and column sums sizes3(n); arrays x11, x12, x21, x22 and the full 3 x 3 counts."""
    na = sizes3(n)
    r = np.arange(0, na[0] + 1)
    x11, x12, x21, x22 = np.meshgrid(r, r, r, r, indexing="ij")
    x11, x12, x21, x22 = [a.ravel() for a in (x11, x12, x21, x22)]
    x13 = na[0] - x11 - x12; x23 = na[1] - x21 - x22
    x31 = na[0] - x11 - x21; x32 = na[1] - x12 - x22
    x33 = na[2] - x13 - x23
    ok = (x13 >= 0) & (x23 >= 0) & (x31 >= 0) & (x32 >= 0) & (x33 >= 0) & (x21 <= na[1]) & (x22 <= na[1])
    C = np.stack([x11, x12, x13, x21, x22, x23, x31, x32, x33], axis=1)[ok].reshape(-1, 3, 3)
    return na, C


def overlap_quantities(n):
    na, C = overlaps(n)
    _, pi, Sig, Q, w, Lt, L, Linv, beta, delta = plane_tools(n)
    mu = C / n
    lnPr = 2 * sum(lnfact(a) for a in na) - lnfact(n) - lnfact(C).sum(axis=(1, 2))
    pp = np.outer(pi, pi)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ipi = np.where(mu > 0, mu * np.log(mu / pp), 0.0).sum(axis=(1, 2))
    Delta = mu - pp
    K0 = 3 * np.einsum("ia,nab,bj->nij", Q.T @ Linv, Delta, Linv @ Q)
    K0F = np.sqrt((K0 ** 2).sum(axis=(1, 2)))
    return na, pi, C, mu, lnPr, Ipi, K0, K0F, Q, beta


def k5():
    out = {"small_n": [], "local_sum": []}
    for n in [13, 14, 16, 17]:
        na, pi, C, mu, lnPr, Ipi, K0, K0F, Q, beta = overlap_quantities(n)
        e = n % 3; ep = {0: 0, 1: 2, 2: 1}[e]
        add = np.zeros((3, 3))
        if e == 1: add[1, 1] = 1; add[2, 2] = 1
        if e == 2: add[2, 2] = 1
        mu1 = (C + add) / (n + ep)
        reg = bool(np.allclose(mu1.sum(axis=1), 1 / 3) and np.allclose(mu1.sum(axis=2), 1 / 3) and mu1.min() >= 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            I3 = np.where(mu1 > 0, mu1 * np.log(9 * mu1), 0.0).sum(axis=(1, 2))
        K1 = 3 * np.einsum("ia,nab,bj->nij", Q.T, mu1, Q)
        dK = np.sqrt(((K1 - K0) ** 2).sum(axis=(1, 2)))
        iota = 27 / n * math.log(n / 3) + 8 / n ** 2
        b1 = lnPr - (2 * math.log(n + 1) - n * Ipi)
        pos = C.min(axis=(1, 2)) >= 1
        Lab = mu / np.outer(pi, pi)
        pref = -2 * np.log(pi).sum() + sum(1 / (6 * a) for a in na) - 2 * math.log(2 * math.pi) - 2 * math.log(n)
        b2 = lnPr[pos] - (pref - 0.5 * np.log(Lab[pos]).sum(axis=(1, 2)) - n * Ipi[pos])
        r0 = 1 / 12
        gam = (1 + beta) / (1 - 2 / n) ** 2 - 1
        an = (1 - beta) ** 2 / (2 * (1 + 2 / n) ** 2 * (1 + 3 * r0 * (1 + gam)))
        near = K0F <= r0
        out["small_n"].append({"n": n, "sizes": na, "overlaps": int(len(C)), "sum_Pr_minus_1": float(np.exp(lnPr).sum() - 1),
                               "mu1_regular": reg, "max_abs_I3(mu1)-Ipi(mu)": float(np.abs(I3 - Ipi).max()), "iota_n": iota,
                               "max_n_|K(mu1)-K0(mu)|_F": float(n * dK.max()),
                               "max_lnPr_minus_bound_i": float(b1.max()), "max_lnPr_minus_bound_ii": float(b2.max()),
                               "overlaps_with_|K0|<=1/12": int(near.sum()),
                               "min_Ipi_minus_a_n|K0|^2_there": float((Ipi[near] - an * K0F[near] ** 2).min()) if near.any() else None,
                               "max_op_norm_K0": float(max(np.linalg.norm(k, 2) for k in K0))})
    for n in [100, 101, 124, 125]:
        na, pi, C, mu, lnPr, Ipi, K0, K0F, Q, beta = overlap_quantities(n)
        for lam, r0 in ((0.2, 1 / 12), (0.1, 0.3), (0.2, 0.3)):
            near = K0F <= r0
            s = float(np.exp(lnPr[near] + lam * n * K0F[near] ** 2).sum())
            out["local_sum"].append({"n": n, "sizes": na, "lambda": lam, "r0": r0, "sum": s,
                                     "limit_bound_of_Step_4_(valid_for_r0<=1/12)":
                                         (1 - 3 * r0) ** -4.5 * (1 + 3 * r0) ** 2 / (1 - 2 * (1 + 3 * r0) * lam) ** 2
                                         if r0 <= 1 / 12 else None,
                                     "(1-2lambda)^-2": (1 - 2 * lam) ** -2, "sum_over_(1-2lambda)^-2": s * (1 - 2 * lam) ** 2,
                                     "Pr(|K0|<=r0)": float(np.exp(lnPr[near]).sum())})
    return out


def partitions3(n):
    """All ordered partitions of range(n) with sizes sizes3(n): array of labels in {0,1,2}."""
    na = sizes3(n); rows = []
    idx = list(range(n))
    for S1 in itertools.combinations(idx, na[0]):
        rest = [i for i in idx if i not in S1]
        for S2 in itertools.combinations(rest, na[1]):
            lab = np.full(n, 2); lab[list(S1)] = 0; lab[list(S2)] = 1
            rows.append(lab)
    return na, np.array(rows)


def k6():
    out = []
    for n, theta in itertools.product([6, 7, 8, 9, 10, 11], [0.3, 0.5]):
        T = round(theta * n ** 1.5)
        na, labs = partitions3(n)
        _, pi, Sig, Q, w, Lt, L, Linv, beta, delta = plane_tools(n)
        ind = np.stack([(labs == a).astype(float) for a in range(3)], axis=1)
        rng = np.random.default_rng([MASTER, 6, n, round(100 * theta)])
        games = 300; cN = 0; cN1 = 0; bad = 0
        for _ in range(games):
            z = rng.standard_normal(T)[None, :] + rng.standard_normal((n, T))
            R = z.sum(axis=0); s = np.sign(R)
            ZS = ind @ z
            good = np.all((R[None, None, :] - ZS) * R[None, None, :] >= 0, axis=(1, 2))
            g = (ZS - pi[None, :, None] * R[None, None, :]) / math.sqrt(n)
            g0 = np.einsum("ab,pbt->pat", Linv, g)
            kp = (1 - delta) * np.abs(R) / math.sqrt(n)
            sub = np.all(s[None, None, :] * g0 <= 2 * kp[None, None, :] / 3, axis=(1, 2))
            if np.any(sub & ~good): bad += 1
            cN += bool(good.any()); cN1 += bool(sub.any())
        out.append({"n": n, "sizes": na, "theta": theta, "T": T, "games": games, "partitions": int(len(labs)),
                    "seed": [MASTER, 6, n, round(100 * theta)],
                    "share_N_pos": cN / games, "wilson_N": wilson(cN, games),
                    "share_N1_pos": cN1 / games, "wilson_N1": wilson(cN1, games),
                    "games_with_a_counted_partition_that_fails": bad})
    return out


def k7(j2):
    out = {"alpha_mc": [], "local": [], "det": []}
    for k in (4, 5):
        rng = np.random.default_rng([MASTER, 7, k])
        G = rng.standard_normal((500000, k)); X = G - G.mean(axis=1, keepdims=True)
        mx = X.max(axis=1); q = (X ** 2).sum(axis=1) - (k - 1)
        for c in (0.6, 1.0, 1.6):
            ind = mx <= c
            v = q * ind / (k - 1)
            h = 1e-4
            dp = (math.exp(kw.ln_p(k, c + h)) - math.exp(kw.ln_p(k, c - h))) / (2 * h)
            form = -c * dp / (k - 1)
            out["alpha_mc"].append({"k": k, "c": c, "seed": [MASTER, 7, k], "alpha_formula": form, "alpha_mc": float(v.mean()),
                                    "se": float(v.std(ddof=1) / math.sqrt(len(v))),
                                    "z": float((v.mean() - form) / (v.std(ddof=1) / math.sqrt(len(v))))})
    from scipy.interpolate import CubicSpline
    xs = np.concatenate([np.linspace(math.log(1e-4), math.log(0.05), 40)[:-1], np.linspace(math.log(0.05), math.log(9.0), 420)])
    for k in range(2, 9):
        a1 = (k - 1) / math.sqrt(k)
        Lk = np.array([-kw.ln_p(k, math.exp(x)) for x in xs])
        sp = CubicSpline(xs, Lk)
        xf = np.linspace(xs[0], xs[-1], 20001)
        integrand = sp(xf, 1) ** 2 / (2 * (k - 1) ** 2) * np.exp(xf)
        Ja = 2 * (float(np.trapezoid(integrand, xf)) + 0.5 * math.exp(xs[0])) / a1
        out["local"].append({"k": k, "J_a_k": Ja, "local_constant_1/(2 s0 J_a_k)": 1 / (2 * S0 * Ja),
                             "exponent_(k-1)^2/2": (k - 1) ** 2 / 2, "theta_k_times_2_s0_J_a_k": None})
    out["J_2_of_prop_bracket"] = j2
    for k in range(2, 7):
        Gm = np.eye(k - 1) + np.ones((k - 1, k - 1))
        out["det"].append({"k": k, "det_GxG": float(np.linalg.det(np.kron(Gm, Gm))), "k^(2(k-1))": k ** (2 * (k - 1))})
    return out


def k8():
    th = json.load(open(RES / "kway_independent.json"))["theta"]
    theta = {int(k): v["theta_k"] for k, v in th.items()}
    rows = []
    for q in (2, 3, 4, 5, 6, 7):
        for mult in (2, 3, 4):
            k = q * mult
            nu = q ** 1.5 * (k - 1) / ((q - 1) * k ** 1.5)
            rows.append({"q": q, "k": k, "nu": nu, "theta_q": theta[q], "ceiling": nu * theta[q]})
    L = lambda x: -np.log(np.maximum(2 * special.ndtr(x) - 1, 1e-300)) if x < 4 else -math.log1p(-2 * special.ndtr(-x))
    J1 = 2 * integrate.quad(lambda y: float(L(y)), 0, np.inf, limit=400)[0]
    gk, wk = np.polynomial.legendre.leggauss(200)

    def inner(kap, g):
        x = g * gk; wgt = g * wk
        den = np.sum(wgt * stats.norm.pdf(x))
        num = np.sum(wgt * stats.norm.pdf(x) * np.array([float(L((3 * kap - xi) / math.sqrt(2))) for xi in x]))
        return num / den
    best = None; tab = []
    for c in [0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.5, 2.0, 3.0]:
        f = lambda kap: inner(kap, c * kap) if kap > 1e-9 else 0.0
        C2 = 2 * (integrate.quad(f, 0, 0.5, limit=200)[0] + integrate.quad(f, 0.5, 12, limit=200)[0])
        t1 = c * math.log(2) / (S0 * J1); t2 = 0.5 * math.log(2) / (S0 * C2)
        tab.append({"c": c, "blocks_level": t1, "halves_level": t2, "min": min(t1, t2)})
        if best is None or min(t1, t2) > best: best = min(t1, t2)
    return {"ceilings": rows, "largest_ceiling": max(r["ceiling"] for r in rows),
            "nested_2x2_linear_window": tab, "best_nested_2x2_linear": best,
            "ceiling_2x2": 2 ** 1.5 * 3 / 8 * theta[2]}


def k9():
    gk, wk = np.polynomial.legendre.leggauss(300)

    def mom(kap):
        x = 3 * kap * gk; w = 3 * kap * wk
        pp = P((3 * kap - x) / math.sqrt(2)) * P((3 * kap + x) / math.sqrt(2))
        f = stats.norm.pdf(x) * pp
        return np.sum(w * f), np.sum(w * f * pp)
    J41 = 2 * integrate.quad(lambda kap: -math.log(mom(kap)[0]), 0, 12, limit=400, points=[0.01, 0.1, 1])[0]
    Jh = 2 * integrate.quad(lambda kap: math.log(mom(kap)[1] / mom(kap)[0] ** 2), 1e-9, 12, limit=400, points=[0.01, 0.1, 1])[0]
    rec = json.load(open(RES / "kway_independent.json"))["theta"]["4"]
    return {"J_41_from_the_halving_formula": J41, "J_4_of_the_record": rec["J_k"], "theta_4": math.log(4) / (S0 * J41),
            "J_4_shared_halving": Jh, "I_4_shared_halving": math.log(2), "ratio_I/(s0 J)": math.log(2) / (S0 * Jh),
            "C_4_margin_I*J41-ln4*J": math.log(2) * J41 - math.log(4) * Jh}


def main():
    t0 = time.time(); OUT.mkdir(exist_ok=True)
    j2 = J2()
    res = {"script": "paper1a/code/checks/covers_checks.py", "master_seed": MASTER, "J_2": j2}
    todo = sys.argv[1:]
    if todo and (OUT / "checks.json").exists():
        res = json.load(open(OUT / "checks.json"))
    for name, fn in (("K1", k1), ("K2", k2), ("K3", lambda: k3(j2)), ("K4", k4), ("K5", k5), ("K6", k6),
                     ("K7", lambda: k7(j2)), ("K8", k8), ("K9", k9)):
        if todo and name not in todo:
            continue
        t = time.time(); res[name] = fn(); print(name, "done in %.0f s" % (time.time() - t), flush=True)
        res.setdefault("seconds_by_check", {})[name] = round(time.time() - t, 1)
        json.dump(res, open(OUT / "checks.json", "w"), indent=1, default=float)
    import scipy, platform
    res["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    res["seconds"] = round(sum(res.get("seconds_by_check", {}).values()), 1)
    json.dump(res, open(OUT / "checks.json", "w"), indent=1, default=float)
    print("K1", res["K1"])
    for r in res["K2"]: print("K2 z=%.2f z2=%.2f (wrong correlation z2=%.1f, wrong variance z=%.1f)" % (r["z"], r["z2"], r["z2_if_correlation_inner_over_n"], r["z_if_variance_n"]))
    for r in res["K3"]: print("K3", r["n"], r["theta"], r["share_N_pos"], r["share_N1_pos"], r["games_with_a_counted_cut_that_does_not_mirror"], round(r["bound_limit"], 3))
    for r in res["K4"]: print("K4", r["n"], r["beta_n"], r["max_abs_eig_minus_1"], r["delta_n"], r["max_(Lv)_a/(1-pi_a)_over_vertices"])
    for r in res["K5"]["small_n"]: print("K5", r)
    for r in res["K5"]["local_sum"]: print("K5 local", r["n"], r["lambda"], round(r["r0"], 4), round(r["sum"], 4), round(r["sum_over_(1-2lambda)^-2"], 4), round(r["Pr(|K0|<=r0)"], 4))
    for r in res["K6"]: print("K6", r["n"], r["theta"], r["share_N_pos"], r["share_N1_pos"], r["games_with_a_counted_partition_that_fails"])
    for r in res["K7"]["alpha_mc"]: print("K7 alpha", r["k"], r["c"], round(r["z"], 2))
    for r in res["K7"]["local"]: print("K7 local", r)
    print("K7 J_2", j2, res["K7"]["det"])
    print("K8", res["K8"]["largest_ceiling"], res["K8"]["best_nested_2x2_linear"], res["K8"]["ceiling_2x2"])
    print("K9", res["K9"])
    print("total %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
