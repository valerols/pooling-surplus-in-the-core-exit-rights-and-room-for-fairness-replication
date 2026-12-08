r"""recheck.py: the independent checker's independent recheck of a working note (independent check).

Written from the statements of the note, not from the author's script. Master seed: numpy default_rng([20261207, 2, item]).
Writes record.json next to this file. Items:
 C1 constants: J_1, J_2, theta_low, x_max, c(x_inf), c_* (x_- = 0.9 x, x_+ = 1.1 x), int |w|, omega-bar <= 1, and the
    ln n beyond which c sqrt(ln n/ln ln n) >= (ln n)^(1/4) (Remark (1) of Theorem R2).
 C2 Proposition R for d = 1: (Q1) at the worst V, m <= J, s* against a y^4, and the terms of Proposition Q evaluated
    exactly (not through the simplified bounds), on a grid of ln ln n; smallest ln ln n with the sum below 1/2.
 C3 Proposition S3 for n NOT a multiple of three (and for multiples): exact enumeration of the overlaps of two
    partitions with sizes floor/ceil(n/3); checks ell <= 3(1 + gamma_n) k <= 4k, the Robbins bound of (ii), the lower bound
    I_nu >= (k^2/2)(1 - 4k/3 - 9/n), the lattice bound G(b) <= (1 + 50/n)/(4 b^2) by direct summation over Z^4, and the
    statement of S3 with Psi'(mu) = (n x/2) k^2 + e n k^3 (the largest value Lemma T allows) on k <= r_0.
 C4 A6(b): exact overlap law for three equal parts, sum of Pr(mu) exp(lam n ||K||^2) against (1 - 2 lam)^(-2).
 C5 Lemma T by deterministic quadrature on the two triangles (Duffy map, Gauss-Legendre).
 C6 A4: R (halvings, exact sum) and Q = E Y^2 (Theorem O(d)) on simulated margins, Proposition L.
"""
import json, math, sys, time
import numpy as np
from scipy import integrate, special, stats

OUT = {}
SQ2PI = math.sqrt(2 * math.pi)
S0 = 1 / SQ2PI


def P(k):
    return special.erf(np.asarray(k) / math.sqrt(2))


def phi(k):
    return np.exp(-np.asarray(k) ** 2 / 2) / SQ2PI


def w(k):
    k = np.asarray(k, dtype=float)
    return -2 * k * phi(k) / P(k)


def c1():
    o = {}
    f1 = lambda k: -math.log(float(P(k))) if k > 0 else np.inf
    J1 = 2 * sum(integrate.quad(lambda k: -math.log(float(special.erf(k / math.sqrt(2)))), a, b, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
                 for a, b in [(0, 1e-8), (1e-8, 1), (1, 4), (4, 40)])
    J2 = 2 * sum(integrate.quad(lambda k: float(w(k)) ** 2 / 2, a, b, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
                 for a, b in [(1e-12, 1), (1, 4), (4, 40)])
    Jw = 2 * sum(integrate.quad(lambda k: abs(float(w(k))), a, b, limit=400)[0] for a, b in [(1e-12, 1), (1, 4), (4, 40)])
    o.update(J1=J1, J2=J2, int_abs_w=Jw, theta_low=math.log(2) / (S0 * J1), x_max=2 * math.log(2) * J2 / J1)
    c = lambda x: math.sqrt(2 * x * math.log(1 / x) / (math.e * math.log(1 / (1 - x)))) / 8
    vinf = lambda x: -0.5 * math.log(1 - x)
    rows = []
    for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.59):
        x = 2 * th * S0 * J2
        xm, xp = 0.9 * x, 1.1 * x
        cs = math.sqrt(xm * math.log(1 / xp) / (math.e * vinf(xp))) / 8
        ob = 1.1 * th * S0 * Jw
        cc = c(x)
        g = lambda lL: cc * math.sqrt(math.exp(lL) / lL) - math.exp(lL / 4)
        lo, hi = 3.0, 40.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if g(mid) >= 0: hi = mid
            else: lo = mid
        rows.append(dict(theta=th, x_inf=x, c=cc, c_star=cs, omega_bar=ob, L_crossing=math.exp(hi), log10_L_crossing=hi / math.log(10)))
    o["rows"] = rows
    return o


def c2():
    res = []
    J2 = OUT["C1"]["J2"]
    d = 1
    for th in (0.1, 0.2, 0.3):
        x = 2 * th * S0 * J2
        xm, xp = 0.9 * x, 1.1 * x
        Vb = -0.5 * math.log(1 - xp)
        Vmin = xm / 2
        a = 1 / (math.e * Vb * xm * math.log(1 / xp))
        cs = math.sqrt(xm * math.log(1 / xp) / (math.e * Vb)) / 8
        C1 = math.e + 16 * math.exp(2 * Vb) * (1 + 1 / (1 - xp))
        Lam = 8 * 1 * 1 * 1 * (1 * 2) ** 2 * 1.4
        q1ok = mJok = True
        first_exact = first_R = first_steps = None
        y_s_from = None
        rows = []
        for lnln in np.arange(2.0, 30.01, 0.25):
            L = math.exp(lnln)
            y = (L / (16 * a * math.log(L))) ** 0.25
            if y < 1: continue
            E = y * y / (2 * math.e * Vb)
            m = math.floor(E)
            if m < 1: continue
            K = math.ceil((E + 2 * y) / math.log(1 / xp))
            J = math.ceil(max(math.e ** 3 * Vb, y * y / (4 * Vmin) + y + Vb + math.log(4)))
            s = 2 * K * J
            if s <= a * y ** 4:
                if y_s_from is None: y_s_from = y
            else:
                y_s_from = None
            mJok &= (m <= J)
            Vs = np.linspace(Vmin, Vb, 21)
            js = np.arange(J + 1, J + 5000)
            worst_q1 = max(y * y / (4 * V) + special.logsumexp(js / 2 * math.log(V) - 0.5 * special.gammaln(js + 1)) + y + V / 2 + math.log(2) for V in Vs)
            q1ok &= worst_q1 <= 0
            logEbar = lambda ss: math.log(3) + ss * math.log(Lam) + 4 * ss * math.log(ss)
            def terms(V):
                lt = {}
                lt["tail"] = special.gammaln(2 * m + 1) - special.gammaln(m + 1) - m * math.log(2) + m * math.log(V) - 2 * m * math.log(y)
                lt["tail_mom"] = 2 * m * math.log(d * K) + logEbar(2 * m * K) - L - 2 * m * math.log(y)
                pre = math.log(16) + 2 * y + V
                bk = -1e300
                kk = np.arange(K + 1, K + 3001)
                for xx in (xm, xp):
                    gap = float(np.exp(kk * math.log(xx) - np.log(2 * kk)).sum())
                    vinf = -0.5 * math.log(1 - xx)
                    bk = max(bk, vinf + math.log(max(-math.expm1(-gap), 1e-300)))
                lt["bias_K"] = pre + bk
                jj = np.arange(J + 1, J + 400)
                lt["bias_J"] = pre + float(special.logsumexp(jj * math.log(V) - special.gammaln(jj + 1)))
                lt["ratio"] = pre - 0.5 * L
                lt["mom"] = pre + math.log(3) + V + 2 * d * K + logEbar(2 * J * K) - L
                return lt
            worst = None
            for V in Vs:
                lt = terms(V)
                tot = special.logsumexp(list(lt.values()))
                if worst is None or tot > worst[0]: worst = (tot, lt)
            tot = worst[0]
            totR = special.logsumexp([math.log(C1) - cs * math.sqrt(L / math.log(L)), -0.5 * L, math.log(16) + Vb - 0.375 * L])
            stp = [1 - E, math.log(16 * math.exp(2 * Vb) / (1 - xp)) + 2 * y + K * math.log(xp),
                   math.log(16) + 2 * y + 2 * Vb - 2 * (J + 1),
                   math.log(48) + 2 * y + 2 * Vb + 2 * K + logEbar(s) - L, 2 * m * math.log(K) + logEbar(s) - L,
                   math.log(16) + 2 * y + Vb - 0.5 * L]
            totS = special.logsumexp(stp)
            if first_steps is None and totS < math.log(0.5): first_steps = float(lnln)
            if first_exact is None and tot < math.log(0.5): first_exact = float(lnln)
            if first_R is None and totR < math.log(0.5): first_R = float(lnln)
            rows.append(dict(lnln=float(lnln), y=y, m=m, K=K, J=J, s=s, ay4=a * y ** 4, log10_exact=tot / math.log(10), log10_propR=totR / math.log(10)))
        res.append(dict(theta=th, a=a, c_star=cs, C1=C1, q1_holds=bool(q1ok), m_le_J=bool(mJok), y_from_which_s_le_ay4=y_s_from,
                        first_lnln_exact_terms_below_half=first_exact, first_lnln_propR_explicit_below_half=first_R, first_lnln_step_bounds_below_half=first_steps, rows=rows[::8]))
    return res


def sizes(n):
    q, e = divmod(n, 3)
    return [q + 1] * e + [q] * (3 - e)


def Qmat():
    Q = np.array([[1, 1], [-1, 1], [0, -2]], dtype=float)
    Q[:, 0] /= math.sqrt(2); Q[:, 1] /= math.sqrt(6)
    return Q


def overlaps(n, box=None):
    """All overlap count tables (n11, n12, n21, n22) with the margins; box: half-width around n nu_a nu_b"""
    na = np.array(sizes(n)); nu = na / n
    x0 = n * np.outer(nu, nu)[:2, :2].ravel()
    rngs = []
    for idx, (a_, b_) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        hi = min(na[a_], na[b_])
        if box is None:
            rngs.append(np.arange(0, hi + 1))
        else:
            c = x0[idx]
            rngs.append(np.arange(max(0, math.floor(c - box)), min(hi, math.ceil(c + box)) + 1))
    g = np.meshgrid(*rngs, indexing="ij")
    n11, n12, n21, n22 = [t.ravel() for t in g]
    n13 = na[0] - n11 - n12; n23 = na[1] - n21 - n22
    n31 = na[0] - n11 - n21; n32 = na[1] - n12 - n22
    n33 = na[2] - n31 - n32
    ok = (n13 >= 0) & (n23 >= 0) & (n31 >= 0) & (n32 >= 0) & (n33 >= 0)
    N = np.stack([n11, n12, n13, n21, n22, n23, n31, n32, n33], 1)[ok]
    return N, na, nu


def geometry(n):
    na = np.array(sizes(n)); nu = na / n
    Q = Qmat()
    S = np.diag(nu) - np.outer(nu, nu)
    M = Q.T @ (3 * S) @ Q
    ev, U = np.linalg.eigh(M)
    Lt = U @ np.diag(np.sqrt(ev)) @ U.T
    Lti = np.linalg.inv(Lt)
    return Q, Lt, Lti, nu


def overlap_stats(n, N):
    na = np.array(sizes(n)); nu = na / n
    Q, Lt, Lti, _ = geometry(n)
    mu = N / n
    Delta = mu - np.outer(nu, nu).ravel()
    D = Delta.reshape(-1, 3, 3)
    Kc = 3 * np.einsum("ij,njk,kl->nil", Lti @ Q.T, D, Q @ Lti)
    k = np.sqrt((Kc ** 2).sum((1, 2)))
    nunu = np.outer(nu, nu).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        Iv = np.where(mu > 0, mu * np.log(mu / nunu), 0).sum(1)
    logPr = (special.gammaln(na + 1).sum() * 2 - special.gammaln(n + 1) - special.gammaln(N + 1).sum(1))
    Lab = mu / nunu
    return k, Iv, logPr, Lab, Kc


def c3():
    out = {"intermediate": [], "lattice": [], "statement": []}
    beta = lambda n: 2 / n + 4 / n ** 2
    for n in (30, 31, 32, 45, 46, 47, 61, 62, 91, 92, 121, 122):
        N, na, nu = overlaps(n, box=n / 20 + 2)
        k, Iv, logPr, Lab, _ = overlap_stats(n, N)
        sel = k <= 1 / 12
        ell = np.abs(Lab - 1).max(1)
        gam = (1 + beta(n)) / (1 - 2 / n) ** 2 - 1
        cn = np.prod(3 * nu) ** (-2) * math.exp(sum(1 / (6 * na)))
        with np.errstate(divide='ignore'):
            rob = math.log(cn * 729 / ((2 * math.pi) ** 2 * n ** 2)) - 0.5 * np.log(Lab).sum(1) - n * Iv
            rob27 = math.log(cn * 729 / ((2 * math.pi) ** 2 * n ** 2)) + 27 * k - n * Iv
        Ilow = (k ** 2 / 2) * (1 - 4 * k / 3 - 9 / n)
        out["intermediate"].append(dict(
            n=n, sizes=[int(t) for t in na], overlaps_with_k_le_1_12=int(sel.sum()),
            max_ell_over_k=float((ell[sel] / np.maximum(k[sel], 1e-300))[k[sel] > 0].max()) if (k[sel] > 0).any() else None,
            three_1_plus_gamma=3 * (1 + gam),
            min_nab=int(N[sel].min()) if sel.any() else None,
            max_logPr_minus_robbins=float((logPr - rob)[sel].max()) if sel.any() else None,
            max_logPr_minus_robbins_e27k=float((logPr - rob27)[sel].max()) if sel.any() else None,
            min_I_minus_lower=float((Iv - Ilow)[sel].min()) if sel.any() else None))
    for n in (30, 31, 32, 61, 62):
        na = np.array(sizes(n)); nu = na / n
        Q, Lt, Lti, _ = geometry(n)
        cn = np.prod(3 * nu) ** (-2) * math.exp(sum(1 / (6 * na)))
        x0 = n * np.outer(nu, nu)[:2, :2].ravel()
        for b in (0.25, 0.5):
            R = int(math.ceil(math.sqrt(32 * n / (9 * b * 0.8)))) + 2
            rng = np.arange(-R, R + 1)
            tot = 0.0
            for i in rng:
                g = np.meshgrid([i], rng, rng, rng, indexing="ij")
                y = np.stack([t.ravel() for t in g], 1) + np.round(x0) - x0
                E = np.zeros((len(y), 3, 3))
                E[:, 0, 0], E[:, 0, 1], E[:, 1, 0], E[:, 1, 1] = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
                E[:, 0, 2] = -E[:, 0, 0] - E[:, 0, 1]; E[:, 1, 2] = -E[:, 1, 0] - E[:, 1, 1]
                E[:, 2, :] = -E[:, 0, :] - E[:, 1, :]
                Kc = 3 / n * np.einsum("ij,njk,kl->nil", Lti @ Q.T, E, Q @ Lti)
                k2 = (Kc ** 2).sum((1, 2))
                tot += np.exp(-n * b * k2).sum()
            G = cn * 729 / ((2 * math.pi) ** 2 * n ** 2) * tot
            out["lattice"].append(dict(n=n, b=b, G=float(G), bound=(1 + 50 / n) / (4 * b * b), ratio=float(G / ((1 + 50 / n) / (4 * b * b))),
                                       G_times_4b2=float(G * 4 * b * b)))
    for (x, eb) in ((0.2, 0.5), (0.2, 5.0), (0.5, 0.5), (0.5, 5.0), (0.7, 1.0)):
        r0 = min(1 / 12, (1 - x) / (8 * (2 / 3 + eb)))
        nmin = max(30, math.ceil(36 / (1 - x)))
        for n in sorted({nmin, nmin + 1, nmin + 2, 2 * nmin, 2 * nmin + 1, 2 * nmin + 2}):
            N, na, nu = overlaps(n, box=n / 20 + 2)
            k, Iv, logPr, Lab, _ = overlap_stats(n, N)
            sel = k <= r0
            S = float(np.exp(logPr[sel] + (n * x / 2) * k[sel] ** 2 + eb * n * k[sel] ** 3).sum())
            S_quad = float(np.exp(logPr[sel] + (n * x / 2) * k[sel] ** 2).sum())
            Ctri = 17000 * (1 + eb) * (1 - x) ** (-3.5)
            out["statement"].append(dict(x=x, e_bar=eb, r0=r0, n=n, sum=S, sum_quadratic_only=S_quad, leading=(1 - x) ** (-2),
                                         sqrt_n_excess=math.sqrt(n) * (S - (1 - x) ** (-2)),
                                         sqrt_n_excess_quadratic_only=math.sqrt(n) * (S_quad - (1 - x) ** (-2)),
                                         C_tri=Ctri, holds=S <= (1 - x) ** (-2) + Ctri / math.sqrt(n)))
    out["unequal_law"] = []
    for n in (60, 61, 62, 90, 91, 92, 120, 121, 122):
        N, na, nu = overlaps(n)
        k, Iv, logPr, Lab, _ = overlap_stats(n, N)
        tp = float(np.exp(logPr).sum())
        for lam in (0.1, 0.2):
            S = float(np.exp(logPr + lam * n * k ** 2).sum())
            out["unequal_law"].append(dict(n=n, sizes=[int(t) for t in na], lam=lam, total_probability=tp, sum=S,
                                           sqrt_n_excess=math.sqrt(n) * (S - (1 - 2 * lam) ** -2)))
    return out


def c4():
    out = []
    for n in (30, 60, 90, 120):
        N, na, nu = overlaps(n)
        k, Iv, logPr, Lab, _ = overlap_stats(n, N)
        tp = float(np.exp(logPr).sum())
        for lam in (0.1, 0.2, 0.3):
            S = float(np.exp(logPr + lam * n * k ** 2).sum())
            out.append(dict(n=n, lam=lam, total_probability=tp, sum=S, limit=(1 - 2 * lam) ** -2, sqrt_n_excess=math.sqrt(n) * (S - (1 - 2 * lam) ** -2)))
    return out


def tri_nodes(kap, m):
    nrm = [np.array([math.cos(t), math.sin(t)]) for t in (math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 + 4 * math.pi / 3)]
    V = [-2 * math.sqrt(2) * kap * v for v in nrm]
    u, wu = np.polynomial.legendre.leggauss(m); u = (u + 1) / 2; wu = wu / 2
    pts, wts = [], []
    for (A, B, C) in ((np.zeros(2), V[0], V[1]), (np.zeros(2), V[1], V[2]), (np.zeros(2), V[2], V[0])):
        area2 = abs((B - A)[0] * (C - A)[1] - (B - A)[1] * (C - A)[0])
        U1, V1 = np.meshgrid(u, u, indexing="ij"); W1 = np.outer(wu, wu)
        P_ = A[None, :] + U1.ravel()[:, None] * ((1 - V1.ravel())[:, None] * (B - A) + V1.ravel()[:, None] * (C - A))
        pts.append(P_); wts.append(W1.ravel() * U1.ravel() * area2)
    return np.vstack(pts), np.concatenate(wts)


def c5(rng):
    out = []
    for kap in (0.3, 0.7, 1.0, 1.5, 2.0, 3.0):
        X, Wt = tri_nodes(kap, 30)
        ph = np.exp(-(X ** 2).sum(1) / 2) / (2 * math.pi)
        p3 = float((Wt * ph).sum())
        alpha = float((Wt * ph * ((X ** 2).sum(1) / 2 - 1)).sum())
        w3 = alpha / p3
        e3 = 10 * math.e ** 4 if kap <= 1 else (1 - p3) / p3
        for s1 in (0.02, 0.1, 0.3, 0.5):
            for rep in range(3):
                s2 = s1 * rng.uniform()
                t1, t2 = rng.uniform(0, 2 * math.pi, 2)
                R1 = np.array([[math.cos(t1), -math.sin(t1)], [math.sin(t1), math.cos(t1)]])
                R2 = np.array([[math.cos(t2), -math.sin(t2)], [math.sin(t2), math.cos(t2)]])
                K = R1 @ np.diag([s1, s2]) @ R2.T
                Sig = np.block([[np.eye(2), K], [K.T, np.eye(2)]])
                Si = np.linalg.inv(Sig); ld = np.linalg.slogdet(Sig)[1]
                A11, A12, A22 = Si[:2, :2], Si[:2, 2:], Si[2:, 2:]
                qa = np.einsum("ni,ij,nj->n", X, A11, X); qb = np.einsum("ni,ij,nj->n", X, A22, X)
                cross = X @ A12 @ X.T
                expo = -(qa[:, None] + qb[None, :] + 2 * cross) / 2 - ld / 2
                prod = -((X ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :]) / 2
                diff = np.exp(prod) * np.expm1(expo - prod) / (2 * math.pi) ** 2
                p2mp3 = float(Wt @ diff @ Wt)
                F2 = float((K ** 2).sum())
                lhs = p2mp3 / p3 ** 2
                bound = (w3 ** 2 / 2) * F2 + e3 * s1 ** 3
                out.append(dict(kappa=kap, p3=p3, w3=w3, sigma1=s1, sigma2=s2, ratio_minus_1=lhs, bound=bound,
                                lhs_over_bound=lhs / bound, lhs_over_quadratic=lhs / ((w3 ** 2 / 2) * F2), holds=lhs <= bound))
    return out


def mehler_coeffs(kap, kmax):
    """a_{t,j} = c_{2j}^2/((2j)! P^2), j = 0..kmax/2, for every margin (stable recursion of He_k/sqrt(k!))"""
    kap = np.asarray(kap, float)
    Pk = P(kap); ph = phi(kap)
    h_prev = np.zeros_like(kap); h = phi(kap) * np.ones_like(kap)
    coeffs = [np.ones_like(kap)]
    hs = [h]
    for kk in range(0, kmax):
        h_new = (kap * h - math.sqrt(kk) * h_prev) / math.sqrt(kk + 1)
        h_prev, h = h, h_new
        hs.append(h)
    for j in range(1, kmax // 2 + 1):
        k = 2 * j
        coeffs.append(4 * hs[k - 1] ** 2 / k / Pk ** 2)
    return np.array(coeffs)


def c6(rng):
    out = []
    rmax = 0.98; kmax = 2000
    for theta in (0.2, 0.4):
        for n in (100, 400):
            for draw in range(3):
                T = math.ceil(theta * n ** 1.5)
                a = rng.standard_normal(T); eps_sum = rng.standard_normal(T) * math.sqrt(n)
                kap = np.abs(n * a + eps_sum) / math.sqrt(n)
                x = float((w(kap) ** 2).sum() / n)
                Gam = float(-np.log(P(kap)).sum())
                A = mehler_coeffs(kap, kmax)
                def Psi(r):
                    r = np.atleast_1d(r)
                    pw = np.power.outer(r ** 2, np.arange(A.shape[0]))
                    return np.log(pw @ A).sum(1)
                ks = np.arange(0, n // 2 + 1)
                logpi = (special.gammaln(n // 2 + 1) * 2 - special.gammaln(ks + 1) - special.gammaln(n // 2 - ks + 1)
                         - special.gammaln(n // 2 - ks + 1) - special.gammaln(ks + 1) + special.gammaln(n // 2 + 1) * 2 - special.gammaln(n + 1)
                         - 2 * special.gammaln(n // 2 + 1) + special.gammaln(n // 2 + 1) * 0)
                logpi = stats.hypergeom.logpmf(ks, n, n // 2, n // 2)
                rho = (4 * ks - n) / n
                inner = np.abs(rho) <= rmax
                R_in = float(np.exp(logpi[inner] + Psi(rho[inner])).sum())
                R_out_max = float(np.exp(logpi[~inner] + Gam).sum())
                grid = np.linspace(-rmax, rmax, 4001)
                logf = special.gammaln(n / 2) - special.gammaln((n - 1) / 2) - 0.5 * math.log(math.pi) + (n - 3) / 2 * np.log1p(-grid ** 2)
                vals = np.exp(Psi(grid) + logf)
                Q1 = integrate.simpson(vals, x=grid)
                Q2 = integrate.simpson(vals[::2], x=grid[::2])
                tail = 2 * stats.beta.sf((1 + rmax) / 2, (n - 1) / 2, (n - 1) / 2) * math.exp(Gam)
                lowL = (1 - x) ** -0.5 - 3 * (1 - x) ** -2.5 / n - (1 - x) ** -0.5 * math.exp(-(1 - x) * n / 4)
                out.append(dict(theta=theta, n=n, draw=draw, T=T, x=x, R=R_in, R_outer_terms_at_most=R_out_max, Q=float(Q1),
                                Q_step_difference=float(abs(Q1 - Q2)), Q_tail_at_most=float(tail),
                                n_R_minus_Q=n * (R_in - Q1), sqrt_n_R_minus_Q=math.sqrt(n) * (R_in - Q1),
                                Q_minus_propL=float(Q1 - lowL), n_Q_minus_leading=n * (Q1 - (1 - x) ** -0.5)))
    return out


def main():
    t0 = time.time()
    OUT["meta"] = dict(script="paper1a/results/threshold-rates-2-recheck/recheck.py", master_seed=[20261207, 2],
                       seeds="numpy default_rng([20261207, 2, item])", numpy=np.__version__, python=sys.version.split()[0])
    for name, fn, item in (("C1", c1, None), ("C2", c2, None), ("C3", c3, None), ("C4", c4, None), ("C5", c5, 5), ("C6", c6, 6)):
        t = time.time()
        OUT[name] = fn(np.random.default_rng([20261207, 2, item])) if item else fn()
        OUT[name + "_seconds"] = round(time.time() - t, 1)
        print(name, OUT[name + "_seconds"], flush=True)
    OUT["meta"]["seconds"] = round(time.time() - t0, 1)
    with open(__file__.replace("recheck.py", "record.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)


if __name__ == "__main__":
    main()
