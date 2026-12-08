"""threeway_upper_types_checks.py: numerical checks of a working note (the upper half
of the threshold of three-part partitions with arbitrary types: a first moment over all partitions, with the Gaussian
measure of a shifted triangle at most that of the centred one).

Run from paper1a:   python code/checks/threeway_upper_types_checks.py
Reads results/sharp/constants_certified.json (the certified enclosure of theta_three, for check U4 only). Writes
results/threeway-upper-types/checks.json and prints a console summary. Master seed 20261202; every block that draws
random numbers uses numpy.random.default_rng([20261202, 41, k]) with the fixed integer k of the block, written into its
record. Takes about two minutes on one core.

The checks look for errors in the proofs. No statement of the note rests on them.

U1  Lemma G (the shifted triangle): gamma(s T(c) - m) <= p_3(c) for c on a grid and shifts m on a polar grid and at
    random, both signs s; invariance under the rotation by 120 degrees; the gradient at m = 0 (central differences);
    the Hessian of ln F at 0; midpoint log-concavity of F = gamma(s T(c) - .) along random segments [computed, Gaussian
    measure of a polygon by Gauss-Legendre quadrature on the pieces between vertices; p_3 cross-checked by scipy dblquad].
U2  Lemma B (the window for every n): for n = 12..600, the eigenvalues of Sigma'_n = 3 Q^T Sigma_nu Q against
    [1 - beta_n, 1 + beta_n], ||Lt^{-1} - I|| <= beta_n, and the smallest c with Lt^{-1} sqrt3 Q^T T_nu(1) inside T(c)
    against c'_n = (1 + 1/n)(1 + 2 beta_n) and against 1 [computed, exact vertices].
U3  Claim 1 and Lemma B end to end: for small games with types, fixed partitions and fixed (a_t, sum of noises), the
    conditional probability that all three complements have zero slack, (i) by simulating the noise given its sum
    (Wilson interval), (ii) by quadrature of the Gaussian measure of the transformed triangle, and (iii) the bound
    p_3(c'_n kappa) [estimated and computed]. Seed [20261202, 41, 3].
U4  The constant: J_{3,1} = int ln(1/p_3(|y|)) dy by two quadratures, and ln 3/(s0 J_{3,1}) at s0 = 1/sqrt(2 pi)
    against the certified enclosure of theta_three [computed]. One draw of the margins at n = 3000 with types and
    theta = 1.1 ln 3/(s0 J_{3,1}): the logarithm of the first-moment bound n ln 3 - sum_t ln(1/p_3(c'_n kappa_t))
    [computed on one draw; an illustration, not an estimate]. Seed [20261202, 41, 4].
U5  Section 5 (k parts and covers): for the regular simplex of k = 4 and k = 5 parts, Pr(P_H G in s K(c) - m) <=
    Pr(P_H G in s K(c)) for shifts m in H, by Monte Carlo with common random numbers (the largest standardized excess)
    [estimated]. Seed [20261202, 41, 5].
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate
from scipy.special import ndtr

MASTER = 20261202
BLOCK = 41
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "threeway-upper-types" / "checks.json"
CERT = ROOT / "results" / "sharp" / "constants_certified.json"
S0 = 1.0 / math.sqrt(2.0 * math.pi)
SQ3 = math.sqrt(3.0)
QMAT = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0.0, -2 / math.sqrt(6)]])
ROT = np.array([[math.cos(2 * math.pi / 3), -math.sin(2 * math.pi / 3)],
                [math.sin(2 * math.pi / 3), math.cos(2 * math.pi / 3)]])
GLN = np.polynomial.legendre.leggauss(64)


def rng_for(k):
    return np.random.default_rng([MASTER, BLOCK, k])


def interval_prob(lo, hi):
    """Phi(hi) - Phi(lo), elementwise, without cancellation in the upper tail."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    out = np.where(lo > 0.0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    return np.where(hi > lo, out, 0.0)


def poly_gauss(A, b):
    """Standard normal measure on R^2 of the bounded polygon {z : A z <= b} (A k x 2, b length k), by Gauss-Legendre
    quadrature in the first coordinate on each piece between consecutive vertex abscissas. Returns 0 if empty."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    k = len(b)
    verts = []
    for i in range(k):
        for j in range(i + 1, k):
            M = A[[i, j]]
            det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
            if abs(det) < 1e-14:
                continue
            v = np.linalg.solve(M, b[[i, j]])
            if np.all(A @ v <= b + 1e-11 * (1.0 + np.abs(b))):
                verts.append(v)
    if len(verts) < 3:
        return 0.0
    xs = np.unique(np.round(np.array([v[0] for v in verts]), 14))
    y, w = GLN
    total = 0.0
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 < 1e-15:
            continue
        x = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * y
        lo = np.full_like(x, -np.inf)
        hi = np.full_like(x, np.inf)
        for r in range(k):
            a0, a1 = A[r]
            if a1 > 1e-14:
                hi = np.minimum(hi, (b[r] - a0 * x) / a1)
            elif a1 < -1e-14:
                lo = np.maximum(lo, (b[r] - a0 * x) / a1)
        f = np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi) * interval_prob(lo, hi)
        total += 0.5 * (x1 - x0) * float(np.sum(w * f))
    return total


def tri_halfplanes(c, s=1.0, m=(0.0, 0.0), Lt=None):
    """Half-plane form of Lt^{-1}(s T(c) - m), where T(c) = {d : q_a . d <= 2c/sqrt3}. With Lt = None, Lt = I.
    z in Lt^{-1}(s T - m)  iff  s (Lt z + m) in T  iff  s q_a^T Lt z <= 2c/sqrt3 - s q_a . m."""
    m = np.asarray(m, dtype=float)
    LtM = np.eye(2) if Lt is None else Lt
    A = s * QMAT @ LtM
    b = 2.0 * c / SQ3 - s * QMAT @ m
    return A, b


def F(c, m, s=1.0):
    A, b = tri_halfplanes(c, s, m)
    return poly_gauss(A, b)


def p3(c):
    return F(c, (0.0, 0.0))


def p3_dblquad(c):
    """p_3(c) by scipy dblquad over the triangle T(c) (vertices -2 sqrt2 c q_a/|q_a|), an independent second route."""
    V = [-2.0 * math.sqrt(2.0) * c * QMAT[a] / np.linalg.norm(QMAT[a]) for a in range(3)]
    V = sorted(V, key=lambda v: v[0])

    def edge(P, R):
        return lambda x: P[1] + (R[1] - P[1]) * (x - P[0]) / (R[0] - P[0]) if abs(R[0] - P[0]) > 1e-15 else P[1]

    P0, P1, P2 = V
    tot = 0.0
    f = lambda yy, xx: math.exp(-0.5 * (xx * xx + yy * yy)) / (2 * math.pi)
    for (xa, xb, e1, e2) in ((P0[0], P1[0], edge(P0, P1), edge(P0, P2)), (P1[0], P2[0], edge(P1, P2), edge(P0, P2))):
        if xb - xa < 1e-14:
            continue
        lo = lambda x, e1=e1, e2=e2: min(e1(x), e2(x))
        hi = lambda x, e1=e1, e2=e2: max(e1(x), e2(x))
        val, _ = integrate.dblquad(f, xa, xb, lo, hi, epsabs=1e-13, epsrel=1e-12)
        tot += val
    return tot


def wilson(k, N, z=1.96):
    p = k / N
    den = 1 + z * z / N
    cen = (p + z * z / (2 * N)) / den
    half = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
    return [cen - half, cen + half]


def u1():
    rng = rng_for(1)
    cs = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    radii = [1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    angles = np.linspace(0.0, 2 * math.pi, 73)[:-1]
    worst_excess = -np.inf
    worst_at = None
    worst_rot = 0.0
    worst_grad = 0.0
    hess_max_eig = -np.inf
    worst_lc = np.inf
    quad_ratio = []
    p3_cross = 0.0
    rows = []
    for c in cs:
        p = p3(c)
        p3_cross = max(p3_cross, abs(p - p3_dblquad(c)) / p)
        row_max = -np.inf
        for s in (1.0, -1.0):
            shifts = [r * np.array([math.cos(t), math.sin(t)]) for r in radii for t in angles]
            shifts += list(rng.standard_normal((200, 2)) * rng.choice([0.05, 0.5, 2.0], size=(200, 1)))
            for m in shifts:
                v = F(c, m, s)
                ex = (v - p) / p
                if ex > worst_excess:
                    worst_excess, worst_at = ex, [c, s, float(m[0]), float(m[1])]
                row_max = max(row_max, ex)
                if np.linalg.norm(m) <= 1.0 and rng.random() < 0.1:
                    worst_rot = max(worst_rot, abs(F(c, ROT @ m, s) - v) / p)
            h = 1e-3 * max(c, 0.05)
            e = np.eye(2)
            lnF = lambda m: math.log(F(c, m, s))
            g = np.array([(lnF(h * e[i]) - lnF(-h * e[i])) / (2 * h) for i in range(2)])
            worst_grad = max(worst_grad, float(np.linalg.norm(g)))
            H = np.zeros((2, 2))
            l0 = lnF(np.zeros(2))
            for i in range(2):
                for j in range(2):
                    H[i, j] = (lnF(h * (e[i] + e[j])) - lnF(h * (e[i] - e[j])) - lnF(h * (e[j] - e[i]))
                               + lnF(-h * (e[i] + e[j]))) / (4 * h * h)
            hess_max_eig = max(hess_max_eig, float(np.max(np.linalg.eigvalsh(0.5 * (H + H.T)))))
            for t in np.linspace(0, 2 * math.pi, 13)[:-1]:
                m = 0.01 * np.array([math.cos(t), math.sin(t)])
                quad_ratio.append((p - F(c, m, s)) / (1e-4 * p))
            for _ in range(60):
                m0 = rng.standard_normal(2) * 1.5
                m1 = rng.standard_normal(2) * 1.5
                lam = rng.random()
                f0, f1, fl = F(c, m0, s), F(c, m1, s), F(c, (1 - lam) * m0 + lam * m1, s)
                if f0 > 1e-280 and f1 > 1e-280 and fl > 1e-280:
                    worst_lc = min(worst_lc, math.log(fl) - (1 - lam) * math.log(f0) - lam * math.log(f1))
        rows.append({"c": c, "p_3(c)": p, "max over shifts of (F(m) - p_3)/p_3": row_max})
    ok = (worst_excess <= 1e-10 and worst_rot <= 1e-9 and worst_grad <= 1e-5 and hess_max_eig < 0
          and worst_lc >= -1e-9 and p3_cross <= 1e-8 and min(quad_ratio) > 0)
    return {"what": "Lemma G: F(m) = gamma(s T(c) - m) against p_3(c); 11 values of c, both signs, 648 polar and 200 "
                    "random shifts per sign; rotation invariance; gradient and Hessian of ln F at 0 (central "
                    "differences); midpoint log-concavity on 60 random segments per (c, s)",
            "seed": [MASTER, BLOCK, 1],
            "largest relative excess (F(m) - p_3(c))/p_3(c) over all shifts": worst_excess,
            "where (c, s, m)": worst_at,
            "largest |F(R m) - F(m)|/p_3 (R: rotation by 120 degrees)": worst_rot,
            "largest |grad ln F(0)| (central differences)": worst_grad,
            "largest eigenvalue of the Hessian of ln F at 0 (should be negative)": hess_max_eig,
            "smallest ln F(m_lam) - (1-lam) ln F(m0) - lam ln F(m1) (log-concavity; should be >= 0)": worst_lc,
            "smallest and largest (p_3 - F(m))/(|m|^2 p_3) at |m| = 0.01 (quadratic decay)": [min(quad_ratio),
                                                                                              max(quad_ratio)],
            "largest relative difference of p_3 between the two quadratures": p3_cross,
            "rows": rows, "pass": bool(ok)}


def sizes(n):
    q, e = divmod(n, 3)
    return [q + 1] * e + [q] * (3 - e)


def window_numbers(n):
    nu = np.array(sizes(n), dtype=float) / n
    Snu = np.diag(nu) - np.outer(nu, nu)
    Sp = 3.0 * QMAT.T @ Snu @ QMAT
    ev, U = np.linalg.eigh(Sp)
    Lt = U @ np.diag(np.sqrt(ev)) @ U.T
    Lti = U @ np.diag(1.0 / np.sqrt(ev)) @ U.T
    beta = 2.0 / n + 4.0 / n ** 2
    return nu, Sp, ev, Lt, Lti, beta


def u2():
    worst_ev = 0.0
    worst_norm = 0.0
    worst_c = 0.0
    need_above_one = 0
    rows = []
    for n in range(12, 601):
        nu, Sp, ev, Lt, Lti, beta = window_numbers(n)
        worst_ev = max(worst_ev, float(np.max(np.abs(ev - 1.0))) / beta)
        worst_norm = max(worst_norm, float(np.linalg.norm(Lti - np.eye(2), 2)) / beta)
        u = 1.0 - nu
        cmax = 0.0
        for a in range(3):
            x = u.copy()
            x[a] = -(u.sum() - u[a])
            d = SQ3 * QMAT.T @ x
            z = Lti @ d
            cmax = max(cmax, float(np.max(QMAT @ z)) * SQ3 / 2.0)
        cprime = (1.0 + 1.0 / n) * (1.0 + 2.0 * beta)
        worst_c = max(worst_c, cmax / cprime)
        if cmax > 1.0 + 1e-15:
            need_above_one += 1
        if n in (12, 13, 14, 15, 100, 101, 102, 599, 600):
            rows.append({"n": n, "sizes": sizes(n), "eigenvalues of Sigma'_n": ev.tolist(), "beta_n": beta,
                         "smallest c with Lt^{-1} sqrt3 Q^T T_nu(1) in T(c)": cmax, "c'_n": cprime})
    ok = worst_ev <= 1.0 + 1e-12 and worst_norm <= 1.0 + 1e-12 and worst_c <= 1.0 + 1e-12
    return {"what": "Lemma B, n = 12..600: the spectrum of Sigma'_n, the norm of Lt^{-1} - I, and the dilation needed",
            "largest max|eigenvalue - 1|/beta_n (should be <= 1)": worst_ev,
            "largest ||Lt^{-1} - I||/beta_n (should be <= 1)": worst_norm,
            "largest (smallest c needed)/c'_n (should be <= 1)": worst_c,
            "number of n with a needed c above 1 (a dilation is needed)": need_above_one,
            "rows": rows, "pass": bool(ok)}


def u3():
    rng = rng_for(3)
    sigma = 1.0
    cases = []
    NMC = 400_000
    worst_z = 0.0
    worst_bound = -np.inf
    excess_p3_plain = 0
    for n, kind in ((12, "uniform"), (13, "uniform"), (14, "two clusters"), (13, "two clusters"), (20, "skewed"),
                    (31, "uniform"), (13, "equal"), (14, "equal")):
        if kind == "equal":
            b = np.zeros(n)
        elif kind == "uniform":
            b = rng.uniform(-1.0, 1.0, n)
        elif kind == "two clusters":
            b = np.where(np.arange(n) % 2 == 0, -1.0, 1.0) + 0.05 * rng.standard_normal(n)
        else:
            b = rng.exponential(1.0, n) - 1.0
        sz = sizes(n)
        nu, Sp, ev, Lt, Lti, beta = window_numbers(n)
        cprime = (1.0 + 1.0 / n) * (1.0 + 2.0 * beta)
        order = np.argsort(b)
        parts = [
            ("sorted blocks (large shift)", np.concatenate([np.full(k, a) for a, k in enumerate(sz)])[np.argsort(order)]),
            ("random", rng.permutation(np.concatenate([np.full(k, a) for a, k in enumerate(sz)]))),
        ]
        for pname, lab in parts:
            S = [np.where(lab == a)[0] for a in range(3)]
            Delta = np.array([np.sum(b[S[a]] - b.mean()) for a in range(3)])
            m = SQ3 * QMAT.T @ Delta / (sigma * math.sqrt(n))
            for kappa_target, sgn in ((0.3, 1.0), (1.0, -1.0), (2.0, 1.0)):
                E = float(rng.standard_normal() * math.sqrt(n) * sigma)
                R = sgn * kappa_target * sigma * math.sqrt(n)
                a_t = R / n - b.mean() - E / n
                kappa = abs(R) / (sigma * math.sqrt(n))
                hits = 0
                done = 0
                while done < NMC:
                    k = min(100_000, NMC - done)
                    ep = rng.standard_normal((k, n)) * sigma
                    eps = E / n + ep - ep.mean(axis=1, keepdims=True)
                    z = a_t + b[None, :] + eps
                    Rt = z.sum(axis=1)
                    ok = np.ones(k, dtype=bool)
                    for a in range(3):
                        ZC = Rt - z[:, S[a]].sum(axis=1)
                        ok &= ZC * Rt >= 0.0
                    hits += int(ok.sum())
                    done += k
                ci = wilson(hits, NMC)
                s = 1.0 if R > 0 else -1.0
                A = s * QMAT @ Lt / SQ3
                bb = (1.0 - nu) * kappa - s * QMAT @ m / SQ3
                exact = poly_gauss(A, bb)
                bound = p3(cprime * kappa)
                plain = p3(kappa)
                phat = hits / NMC
                se = math.sqrt(max(exact * (1 - exact), 1e-300) / NMC)
                zsc = (phat - exact) / se if se > 0 else 0.0
                worst_z = max(worst_z, abs(zsc))
                worst_bound = max(worst_bound, (exact - bound) / bound)
                if exact > plain * (1 + 1e-12):
                    excess_p3_plain += 1
                cases.append({"n": n, "types": kind, "partition": pname, "|mean of d| (shift)": float(np.linalg.norm(m)),
                              "kappa": kappa, "sign": s, "simulated (Wilson 95%)": [phat] + ci,
                              "quadrature": exact, "z-score": zsc, "p_3(c'_n kappa)": bound, "p_3(kappa)": plain})
    ok = worst_z <= 4.5 and worst_bound <= 1e-10
    return {"what": "Claim 1 and Lemma B end to end, small games (six with types, two with equal types), 16 "
                    "partitions x 3 markets, "
                    f"{NMC} simulated noise vectors per case",
            "seed": [MASTER, BLOCK, 3],
            "largest |z| of simulated against quadrature": worst_z,
            "largest (quadrature - p_3(c'_n kappa))/p_3(c'_n kappa) (should be <= 0)": worst_bound,
            "cases with probability above p_3(kappa) itself": excess_p3_plain,
            "cases": cases, "pass": bool(ok)}


def u4():
    h = lambda y: -math.log(p3(abs(y)))
    q1a, e1a = integrate.quad(h, 0.0, 1.0, limit=400, epsabs=1e-12)
    q1b, e1b = integrate.quad(h, 1.0, 12.0, limit=400, epsabs=1e-13)
    J1 = 2.0 * (q1a + q1b)
    y, w = np.polynomial.legendre.leggauss(400)
    u0, u1_ = -30.0, math.log(12.0)
    u = 0.5 * (u0 + u1_) + 0.5 * (u1_ - u0) * y
    k = np.exp(u)
    vals = np.array([h(x) for x in k])
    J2 = 2.0 * 0.5 * (u1_ - u0) * float(np.sum(w * vals * k))
    tail0 = 2.0 * math.exp(-30.0) * (1.0 + 2 * 30.0)
    theta_up = math.log(3.0) / (S0 * J1)
    cert = json.loads(CERT.read_text())["three_parts"]["theta_three"]["theta"]
    rng = rng_for(4)
    n = 3000
    theta = 1.1 * theta_up
    T = math.ceil(theta * n ** 1.5)
    b = rng.uniform(-1.0, 1.0, n)
    a = rng.standard_normal(T)
    E = rng.standard_normal(T) * math.sqrt(n)
    R = n * (a + b.mean()) + E
    kap = np.abs(R) / math.sqrt(n)
    nu, Sp, ev, Lt, Lti, beta = window_numbers(n)
    cprime = (1.0 + 1.0 / n) * (1.0 + 2.0 * beta)
    grid = np.linspace(0.0, 8.0, 4001)[1:]
    lp = np.array([-math.log(p3(g)) for g in grid])
    x = np.minimum(cprime * kap, 8.0)
    near = x > 0
    hv = np.interp(x[near], grid, lp, left=np.inf)
    small = x[near] < grid[0]
    hv[small] = [-math.log(p3(v)) for v in x[near][small]]
    Gam = float(np.sum(hv))
    s0_draw = math.exp(-0.5 * b.mean() ** 2) / math.sqrt(2 * math.pi)
    log_bound = n * math.log(3.0) - Gam
    ok = abs(J1 - J2) <= 1e-7 * J1 and cert[0] - 1e-7 <= theta_up <= cert[1] + 1e-7 and log_bound < 0
    return {"what": "J_{3,1} by two quadratures; ln3/(s0 J_{3,1}) at s0 = 1/sqrt(2 pi) against the certified "
                    "theta_three; one draw of the first-moment exponent at n = 3000, theta = 1.1 ln3/(s0 J_{3,1})",
            "seed": [MASTER, BLOCK, 4],
            "J_{3,1} (scipy quad)": J1, "J_{3,1} (Gauss-Legendre in log k)": J2,
            "bound on the omitted piece near 0 of the second rule": tail0,
            "ln 3/(s0 J_{3,1}), s0 = 1/sqrt(2 pi)": theta_up,
            "certified theta_three enclosure (results/sharp/constants_certified.json)": cert,
            "one draw: n, T, theta, s0 at -bbar": [n, T, theta, s0_draw],
            "one draw: sum_t ln(1/p_3(c'_n kappa_t)) / (theta s0 J_{3,1} n)": Gam / (theta * s0_draw * J1 * n),
            "one draw: ln of the first-moment bound, n ln3 - sum_t ln(1/p_3(c'_n kappa_t))": log_bound,
            "pass": bool(ok)}


def u5():
    rng = rng_for(5)
    out = []
    worst = -np.inf
    NS = 400_000
    for k in (4, 5):
        G = rng.standard_normal((NS, k))
        X = G - G.mean(axis=1, keepdims=True)
        for c in (0.3, 1.0, 2.0):
            for s in (1.0, -1.0):
                base = np.all(s * X <= c, axis=1)
                F0 = base.mean()
                zs = []
                for _ in range(40):
                    m = rng.standard_normal(k)
                    m -= m.mean()
                    m *= rng.choice([0.05, 0.3, 1.0]) / np.linalg.norm(m)
                    hit = np.all(s * (X + m) <= c, axis=1)
                    diff = hit.astype(float) - base.astype(float)
                    se = diff.std(ddof=1) / math.sqrt(NS)
                    z = diff.mean() / se if se > 0 else 0.0
                    zs.append(z)
                    worst = max(worst, z)
                out.append({"k": k, "c": c, "s": s, "Pr at m = 0": float(F0), "largest z of (F(m) - F(0))": max(zs),
                            "smallest z": min(zs)})
    ok = worst <= 4.0
    return {"what": "Section 5: the regular simplex {x in H : s x_j <= c} of k = 4, 5 parts, 40 shifts per (k, c, s), "
                    f"{NS} common normal draws",
            "seed": [MASTER, BLOCK, 5],
            "largest z-score of an excess F(m) - F(0)": worst, "rows": out, "pass": bool(ok)}


def main():
    t0 = time.time()
    res = {"script": "paper1a/code/checks/threeway_upper_types_checks.py", "master_seed": MASTER, "block": BLOCK,
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    names = (("U1", u1), ("U2", u2), ("U3", u3), ("U4", u4), ("U5", u5))
    for name, fun in names:
        t = time.time()
        res[name] = fun()
        res[name]["seconds"] = round(time.time() - t, 1)
        print(f"{name}: pass = {res[name]['pass']}  ({res[name]['seconds']} s)", flush=True)
        for key, val in res[name].items():
            if key not in ("rows", "cases", "what", "pass", "seconds"):
                print(f"    {key}: {val}")
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("written", OUT.relative_to(ROOT), "in", res["seconds"], "s")
    return 0 if all(res[k]["pass"] for k, _ in names) else 1


if __name__ == "__main__":
    sys.exit(main())
