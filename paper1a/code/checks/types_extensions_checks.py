"""Numerical checks for the extensions of the sharp threshold with types: unequal variances, three parts, moved windows.

Floating point and exact rational arithmetic; nothing here is certified and no statement rests on these checks.

  E1  The set of intervals [lo, hi] for which the two-point law on {lo, hi} with mean one keeps the infimum of
      I_Lambda(r)/J_psi(r) at r = 1: for a list of lo, the largest hi (bisection, on a grid of overlaps), the binding
      overlap just beyond it, and the second moment there. J_psi from Plackett's identity with Gauss-Legendre rules.
      Also the smallest value over the mass of the lighter point of the ratio to ln 2/J_1, for a list of variance ratios.
  E2  The term of order n^(-1/2) of the transfer for two moved windows. For a pair (w, w') that is centred normal with
      cross covariance Gamma, windows K = K0 - sh and K' = K0 - sh', an odd cubic A and an odd cubic A_x with
      coefficients of order |Gamma|:
        Theta(sh, sh') = E[A(w) + A(w') + A_x(w, w') | w in K, w' in K'] - E[A(w) | w in K] - E[A(w') | w' in K'].
      The check evaluates |Theta(sh, sh') - Theta(0, 0)| / (|Gamma| (|sh| + |sh'|)) for an interval that is not
      symmetric (d = 1) and for the triangle of inradius sqrt 2 (d = 2), over margins, shifts and |Gamma| -> 0, and the
      same quotient for the first term alone (which is not bounded as |Gamma| -> 0). Tensor Gauss-Legendre rules.
  E3  Three parts with member variances: the identities for the Gram matrices of the frames of a partition
      (plain and weighted) in exact rational arithmetic, on random instances.
  E4  The third cumulants of the standardized noise of a cut and of the grand coalition's noise sum, for noise
      sigma_i xi_i with a skewed law of xi: the closed forms against direct sums, exact rationals.

  E5  The facts about the rate I_Lambda (order against the two-point law at the ends of the carrier, the monotone
      quotient I_Lambda(r)/r^2, the lower bound r^2/(2m), the dual upper bound, the bound near r = 1), on random discrete
      laws with mean one.
  E6  Three equal parts with member variances: the covariance 3 Q^T diag(lam) Q of the standardized deviations has
      trace 2 and determinant 3 e_2(lam); the probability of a small triangle against area/(2 pi sqrt(det)).

  E7  Three parts with moved triangles: (i) for two moved triangles and a pair with cross covariance Gamma, the mean
      of (|w|^2 - 2)(|w'|^2 - 2) given K x K' against tr W(K) tr W(K'), divided by |Gamma|; (ii) the second moments
      W(K) of a moved triangle against w_3 I and the bound |sh| (1 + 8 k^2 + 23 k^3); (iii) for the frame of a
      trisection, sums over member tuples of products v_i^T W v_j against traces, and the path sums.

Run:    python checks/types_extensions_checks.py        (about one minute)
Reads:  nothing.
Writes: ../results/types-extensions/checks.json and console.txt (next to it).
Seed:   master seed 20261207; checks E3 and E4 draw with random.Random(20261207 * 10 + k), k = 3, 4; E5 and E6 with
        numpy.random.default_rng([20261207, k]), k = 5, 6, 7; E1 and E2 draw nothing.
"""
import json
import math
import platform
import random
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, special

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "types-extensions"
MASTER = 20261207
LINES = []


def say(s):
    print(s, flush=True)
    LINES.append(s)


XG, WG = np.polynomial.legendre.leggauss(160)
XP, WP = np.polynomial.legendre.leggauss(40)
PANELS = [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0]


def Pk(k):
    return special.erf(k / math.sqrt(2))


def excess(k, r):
    th = math.asin(r) * (XG + 1) / 2
    s = np.sin(th)
    return float(np.sum(WG * (np.exp(-k * k / (1 + s)) - np.exp(-k * k / (1 - s)))) * math.asin(r) / 2 / math.pi)


def J_psi(r):
    tot = 0.0
    for a, b in zip(PANELS[:-1], PANELS[1:]):
        ks = a + (b - a) * (XP + 1) / 2
        if r >= 1:
            if a == 0.0:
                c = 2 / math.sqrt(2 * math.pi)
                tot += b * (1 - math.log(c * b))
                vals = np.array([math.log(c * k / Pk(k)) for k in ks])
            else:
                vals = np.array([-math.log(Pk(k)) for k in ks])
        else:
            vals = np.array([math.log1p(excess(k, r) / Pk(k) ** 2) for k in ks])
        tot += float(np.sum(WP * vals)) * (b - a) / 2
    return 2 * tot


def lncosh(x):
    x = abs(x)
    return x + math.log1p(math.exp(-2 * x)) - math.log(2)


def I_two(r, lo, hi):
    p = (hi - 1) / (hi - lo)
    if r >= 1:
        return math.log(2)
    g = lambda y: p * lo * math.tanh(y * lo) + (1 - p) * hi * math.tanh(y * hi) - r
    b = 1.0
    while g(b) < 0:
        b *= 2
    y = optimize.brentq(g, 0, b, xtol=1e-14)
    return y * r - p * lncosh(y * lo) - (1 - p) * lncosh(y * hi)


def check_e1():
    t0 = time.time()
    rs = np.unique(np.round(np.concatenate([np.linspace(0.01, 0.9, 90), 1 - np.geomspace(0.1, 1e-5, 101)[1:]]), 12))
    J = np.array([J_psi(r) for r in rs])
    J1 = J_psi(1.0)
    a2 = lambda k: 2 * k * k * (math.exp(-k * k) / (2 * math.pi)) / Pk(k) ** 2
    J2 = 0.0
    for a, b in zip(PANELS[:-1], PANELS[1:]):
        ks = a + (b - a) * (XP + 1) / 2
        J2 += float(np.sum(WP * np.array([a2(k) if k > 0 else 0.5 for k in ks]))) * (b - a) / 2
    J2 *= 2
    tstar, mcrit = math.log(2) / J1, J1 / (2 * J2 * math.log(2))

    def minratio(lo, hi):
        m = lo + hi - lo * hi
        vals = np.array([I_two(r, lo, hi) / Jr for r, Jr in zip(rs, J)]) / tstar
        i = int(np.argmin(vals))
        v0 = mcrit / m
        return (float(vals[i]), float(rs[i])) if vals[i] < v0 else (float(v0), 0.0)

    table = []
    for lo in [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]:
        f = lambda hi: minratio(lo, hi)[0] - 1
        hi = optimize.brentq(f, 1.0001, 400.0, xtol=1e-7)
        beyond = minratio(lo, hi * 1.01)
        table.append(dict(lo=lo, hi_boundary=round(hi, 4), variance_ratio=round(hi / lo, 3),
                          m_at_boundary=round(lo + hi - lo * hi, 4), binding_r=round(beyond[1], 4)))
    ratios = []
    for K in [3.0, 5.0, 5.5, 5.75, 5.8, 5.83, 5.84, 6.0, 9.0]:
        best = (9.0, None, None)
        for p in np.linspace(0.02, 0.98, 97):
            lo = 1 / (p + (1 - p) * K)
            v = minratio(lo, K * lo)
            if v[0] < best[0]:
                best = (v[0], float(p), v[1])
        ratios.append(dict(K=K, smallest_ratio_to_tstar=round(best[0], 5), mass_of_lighter_point=round(best[1], 3),
                           at_r=best[2]))
    sym = [dict(a=a, value=round(minratio(1 - a, 1 + a)[0], 5), at_r=minratio(1 - a, 1 + a)[1])
           for a in [0.5, 0.7, 0.8, 0.81, 0.82, 0.9]]
    say("E1: J_1 = %.7f, J_2 = %.7f, m_crit = %.6f (floating point)" % (J1, J2, mcrit))
    for row in table:
        say("E1: lo = %.2f: largest hi %.4f (variance ratio %.3f, second moment %.4f); binding overlap beyond it r = %s"
            % (row["lo"], row["hi_boundary"], row["variance_ratio"], row["m_at_boundary"], row["binding_r"]))
    for row in ratios:
        say("E1: variance ratio %s: smallest value of (inf_r I/J_psi)/(ln 2/J_1) over the mass %.5f (mass of the lighter "
            "point %.3f, r = %s)" % (row["K"], row["smallest_ratio_to_tstar"], row["mass_of_lighter_point"], row["at_r"]))
    for row in sym:
        say("E1: equal masses at 1 -+ %s: %.5f at r = %s" % (row["a"], row["value"], row["at_r"]))
    return dict(J1=J1, J2=J2, m_crit=mcrit, overlaps=len(rs), boundary=table, ratios=ratios, equal_masses=sym,
                seed=None, seconds=round(time.time() - t0, 1))


def gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return a + (b - a) * (x + 1) / 2, w * (b - a) / 2


def theta_1d(kappa, gam, sh, shp, with_centring=True):
    """d = 1, K0 = [-kappa, 2 kappa]; A(w) = w^3 - 3 w, A_x = gam (w^2 w' - w')."""
    x, wx = gl(120, -kappa - sh, 2 * kappa - sh)
    y, wy = gl(120, -kappa - shp, 2 * kappa - shp)
    X, Yv = np.meshgrid(x, y, indexing="ij")
    W = np.outer(wx, wy)
    dens = np.exp(-(X * X - 2 * gam * X * Yv + Yv * Yv) / (2 * (1 - gam * gam)))
    A = lambda w: w ** 3 - 3 * w
    num = np.sum(W * dens * (A(X) + A(Yv) + gam * (X * X * Yv - Yv)))
    first = num / np.sum(W * dens)
    if not with_centring:
        return first
    c1 = np.sum(wx * np.exp(-x * x / 2) * A(x)) / np.sum(wx * np.exp(-x * x / 2))
    c2 = np.sum(wy * np.exp(-y * y / 2) * A(y)) / np.sum(wy * np.exp(-y * y / 2))
    return first - c1 - c2


def tri_rule(n, verts):
    """Tensor Gauss-Legendre rule on a triangle (collapsed square)."""
    u, wu = gl(n, 0.0, 1.0)
    v, wv = gl(n, 0.0, 1.0)
    U, V = np.meshgrid(u, v, indexing="ij")
    Wt = np.outer(wu, wv) * U
    l1, l2, l3 = 1 - U, U * (1 - V), U * V
    pts = l1[..., None] * verts[0] + l2[..., None] * verts[1] + l3[..., None] * verts[2]
    e1, e2 = verts[1] - verts[0], verts[2] - verts[0]
    area2 = abs(e1[0] * e2[1] - e1[1] * e2[0])
    return pts.reshape(-1, 2), (Wt * area2).reshape(-1)


E_DIR = np.array([[math.cos(a), math.sin(a)] for a in (math.pi / 2, math.pi / 2 + 2 * math.pi / 3,
                                                        math.pi / 2 + 4 * math.pi / 3)])


def theta_2d(kappa, G, sh, shp, with_centring=True, nq=22):
    """d = 2, K0 = kappa times the triangle of inradius sqrt 2; A(w) = (1/18) sum_a (v_a . w)^3 + (w_1^3 - 3 w_1)/6
    with rows v_a = sqrt 2 e_a at 120 degrees (the first part is the skew polynomial of three equal parts, which has
    the symmetry of the triangle; the second part has not); A_x(w, w') = g (w_1^2 w'_2 + w'_1 w_2 w'_2), g the
    operator norm of G."""
    verts = -2 * math.sqrt(2) * kappa * E_DIR
    p, wp_ = tri_rule(nq, verts - sh)
    q, wq = tri_rule(nq, verts - shp)
    g = np.linalg.norm(G, 2)
    S = np.block([[np.eye(2), G], [G.T, np.eye(2)]])
    Si = np.linalg.inv(S)
    A = lambda w: sum((math.sqrt(2) * (w @ e)) ** 3 for e in E_DIR) / 18 + (w[:, 0] ** 3 - 3 * w[:, 0]) / 6
    Ap, Aq = A(p), A(q)
    Spp, Spq, Sqq = Si[:2, :2], Si[:2, 2:], Si[2:, 2:]
    qp = np.einsum("ia,ab,ib->i", p, Spp, p)
    qq = np.einsum("ja,ab,jb->j", q, Sqq, q)
    cross = p @ Spq @ q.T
    dens = np.exp(-(qp[:, None] + 2 * cross + qq[None, :]) / 2)
    Wt = np.outer(wp_, wq) * dens
    Ax = g * (p[:, 0:1] ** 2 * q[None, :, 1] + q[None, :, 0] * p[:, 1:2] * q[None, :, 1])
    first = np.sum(Wt * (Ap[:, None] + Aq[None, :] + Ax)) / np.sum(Wt)
    if not with_centring:
        return first
    fp = wp_ * np.exp(-np.sum(p * p, axis=1) / 2)
    fq = wq * np.exp(-np.sum(q * q, axis=1) / 2)
    return first - np.sum(fp * Ap) / np.sum(fp) - np.sum(fq * Aq) / np.sum(fq)


def check_e2():
    t0 = time.time()
    rows1, rows2 = [], []
    worst1 = worst2 = 0.0
    raw1 = raw2 = 0.0
    for kappa in [0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0]:
        for gam in [0.2, 0.1, 0.05, 0.025, 0.0125]:
            q_max = r_max = 0.0
            for sh, shp in [(0.05, -0.03), (0.1, 0.1), (0.02, 0.0), (-0.08, 0.04)]:
                d = abs(theta_1d(kappa, gam, sh, shp) - theta_1d(kappa, gam, 0.0, 0.0))
                q_max = max(q_max, d / (gam * (abs(sh) + abs(shp))))
                d0 = abs(theta_1d(kappa, gam, sh, shp, False) - theta_1d(kappa, gam, 0.0, 0.0, False))
                r_max = max(r_max, d0 / (gam * (abs(sh) + abs(shp))))
            rows1.append(dict(kappa=kappa, gamma=gam, quotient=q_max, quotient_without_centring=r_max))
            worst1, raw1 = max(worst1, q_max), max(raw1, r_max)
    base = np.array([[0.6, -0.3], [0.2, 0.5]])
    base = base / np.linalg.norm(base, 2)
    for kappa in [0.05, 0.3, 1.0, 2.0, 3.0]:
        for gam in [0.2, 0.1, 0.05, 0.025]:
            G = gam * base
            q_max = r_max = 0.0
            for sh, shp in [(np.array([0.05, -0.02]), np.array([-0.03, 0.04])), (np.array([0.08, 0.06]), np.array([0.08, 0.06]))]:
                size = np.linalg.norm(sh) + np.linalg.norm(shp)
                z = np.zeros(2)
                d = abs(theta_2d(kappa, G, sh, shp) - theta_2d(kappa, G, z, z))
                q_max = max(q_max, d / (gam * size))
                d0 = abs(theta_2d(kappa, G, sh, shp, False) - theta_2d(kappa, G, z, z, False))
                r_max = max(r_max, d0 / (gam * size))
            rows2.append(dict(kappa=kappa, gamma=gam, quotient=q_max, quotient_without_centring=r_max))
            worst2, raw2 = max(worst2, q_max), max(raw2, r_max)
    by_k1 = {}
    for r in rows1:
        by_k1.setdefault(r["kappa"], []).append(r["quotient"])
    by_k2 = {}
    for r in rows2:
        by_k2.setdefault(r["kappa"], []).append(r["quotient"])
    stable1 = max(max(v) / max(min(v), 1e-12) for k, v in by_k1.items() if k <= 1.0)
    stable2 = max(max(v) / max(min(v), 1e-12) for k, v in by_k2.items() if k <= 1.0)
    passes = worst1 < 5 and worst2 < 5 and stable1 < 1.5 and stable2 < 1.5 and raw1 > 10 * worst1 and raw2 > 10 * worst2
    say("E2 (d = 1, interval [-k, 2k]): largest quotient |Theta(sh, sh') - Theta(0, 0)|/(|Gamma|(|sh| + |sh'|)) = %.3f; "
        "largest over smallest across |Gamma| at one margin k <= 1 %.3f; without the centring terms the largest quotient is %.1f"
        % (worst1, stable1, raw1))
    say("E2 (d = 2, triangle): largest quotient %.3f; largest over smallest across |Gamma| at one margin k <= 1 %.3f; without the centring "
        "terms %.1f" % (worst2, stable2, raw2))
    say("E2: quotients by margin, d = 1: " + ", ".join("k=%s: %.3g" % (k, max(v)) for k, v in by_k1.items()))
    say("E2: quotients by margin, d = 2: " + ", ".join("k=%s: %.3g" % (k, max(v)) for k, v in by_k2.items()))
    say("E2 passes: %s" % passes)
    return dict(d1=rows1, d2=rows2, largest_quotient_d1=worst1, largest_quotient_d2=worst2,
                stability_d1=stable1, stability_d2=stable2, without_centring_d1=raw1, without_centring_d2=raw2,
                passes=bool(passes), seed=None, seconds=round(time.time() - t0, 1))


def check_e3():
    t0 = time.time()
    rnd = random.Random(MASTER * 10 + 3)
    worst = Fraction(0)
    cases = 0
    for n in [6, 7, 9, 12, 13]:
        for _ in range(6):
            raw = [Fraction(rnd.randint(1, 9), rnd.randint(1, 5)) for _ in range(n)]
            mean = sum(raw) / n
            l = [x / mean for x in raw]
            sizes = [n // 3 + (1 if a < n % 3 else 0) for a in range(3)]
            lab = [a for a in range(3) for _ in range(sizes[a])]
            rnd.shuffle(lab)
            lab2 = lab[:]
            rnd.shuffle(lab2)
            nu = [Fraction(s, n) for s in sizes]
            F0 = Fraction(0)
            lam = [sum((l[i] for i in range(n) if lab[i] == a), F0) / n for a in range(3)]
            lam2 = [sum((l[i] for i in range(n) if lab2[i] == a), F0) / n for a in range(3)]
            mu2 = [sum((l[i] ** 2 for i in range(n) if lab[i] == a), F0) / n for a in range(3)]
            m = sum(x * x for x in l) / n
            ind = lambda i, a, lb: (1 if lb[i] == a else 0)
            for a in range(3):
                for b in range(3):
                    direct = sum(l[i] * (ind(i, a, lab) - nu[a]) * (ind(i, b, lab) - nu[b]) for i in range(n)) / n
                    closed = (lam[a] if a == b else 0) - nu[b] * lam[a] - nu[a] * lam[b] + nu[a] * nu[b]
                    worst = max(worst, abs(direct - closed))
                    direct = sum(l[i] ** 2 * (ind(i, a, lab) - nu[a]) * (ind(i, b, lab) - nu[b]) for i in range(n)) / n
                    closed = (mu2[a] if a == b else 0) - nu[b] * mu2[a] - nu[a] * mu2[b] + nu[a] * nu[b] * m
                    worst = max(worst, abs(direct - closed))
                    tab = sum((l[i] for i in range(n) if lab[i] == a and lab2[i] == b), F0) / n
                    direct = sum(l[i] * (ind(i, a, lab) - nu[a]) * (ind(i, b, lab2) - nu[b]) for i in range(n)) / n
                    closed = tab - nu[b] * lam[a] - nu[a] * lam2[b] + nu[a] * nu[b]
                    worst = max(worst, abs(direct - closed))
                direct = sum(l[i] * (ind(i, a, lab) - nu[a]) for i in range(n)) / n
                worst = max(worst, abs(direct - (lam[a] - nu[a])))
            cases += 1
    say("E3: %d random instances in exact rationals, largest deviation of the closed forms %s" % (cases, worst))
    return dict(cases=cases, largest_deviation=str(worst), passes=worst == 0, seed=MASTER * 10 + 3,
                seconds=round(time.time() - t0, 1))


def check_e4():
    t0 = time.time()
    rnd = random.Random(MASTER * 10 + 4)
    worst = Fraction(0)
    cases = 0
    k3 = Fraction(7, 5)
    for n in [6, 8, 10, 11]:
        for _ in range(8):
            sig2 = [Fraction(rnd.randint(1, 9), rnd.randint(1, 4)) ** 2 for _ in range(n)]
            sig = [Fraction(math.isqrt(s.numerator), math.isqrt(s.denominator)) for s in sig2]
            s = n % 2
            u = [1] * ((n + s) // 2) + [-1] * ((n - s) // 2)
            rnd.shuffle(u)
            y = [Fraction(ui) - Fraction(s, n) for ui in u]
            direct = {(a, 3 - a): k3 * sum((y[i] * sig[i]) ** a * sig[i] ** (3 - a) for i in range(n)) for a in range(4)}
            S3 = sum(x ** 3 for x in sig)
            U3 = sum(u[i] * sig[i] ** 3 for i in range(n))
            c = Fraction(s, n)
            closed = {(0, 3): k3 * S3, (1, 2): k3 * (U3 - c * S3),
                      (2, 1): k3 * (S3 - 2 * c * U3 + c * c * S3),
                      (3, 0): k3 * (U3 - 3 * c * S3 + 3 * c * c * U3 - c ** 3 * S3)}
            for key in direct:
                worst = max(worst, abs(direct[key] - closed[key]))
            cases += 1
    say("E4: %d random cuts in exact rationals, largest deviation of the closed forms of the third cumulants %s" % (cases, worst))
    return dict(cases=cases, largest_deviation=str(worst), passes=worst == 0, seed=MASTER * 10 + 4,
                seconds=round(time.time() - t0, 1))


def I_disc(r, ls, ws):
    """I_Lambda(r) for a discrete law (values ls, masses ws) by solving the first-order condition."""
    g = lambda y: float(np.sum(ws * ls * np.tanh(y * ls))) - r
    b = 1.0
    while g(b) < 0:
        b *= 2
    y = optimize.brentq(g, 0, b, xtol=1e-14)
    return y * r - float(np.sum(ws * np.array([lncosh(y * l) for l in ls]))), y


def check_e5():
    t0 = time.time()
    rng = np.random.default_rng([MASTER, 5])
    rs = np.linspace(0.02, 0.98, 49)
    worst_order = worst_mono = worst_dual = worst_near = worst_low = 1e9
    cases = 0
    for _ in range(60):
        lo = float(rng.uniform(0.05, 0.95))
        hi = float(rng.uniform(1.05, 6.0))
        k = int(rng.integers(2, 6))
        ls = rng.uniform(lo, hi, size=k)
        ws = rng.dirichlet(np.ones(k))
        if not (ls.min() < 1 < ls.max()):
            continue
        mean = float(np.sum(ws * ls))
        far = hi if mean < 1 else lo
        t = (1 - mean) / (far - mean)
        ls, ws = np.append(ls, far), np.append(ws * (1 - t), t)
        assert abs(float(np.sum(ws * ls)) - 1) < 1e-12 and ws.min() >= 0
        m = float(np.sum(ws * ls * ls))
        prev = 0.0
        for r in rs:
            val, y = I_disc(r, ls, ws)
            worst_order = min(worst_order, val - I_two(r, lo, hi))
            worst_mono = min(worst_mono, val / r ** 2 - prev)
            prev = val / r ** 2
            worst_low = min(worst_low, val - r * r / (2 * m))
            rho = np.tanh(0.8 * y * ls)
            rr = float(np.sum(ws * ls * rho))
            h = lambda x: (1 + x) / 2 * np.log1p(x) + (1 - x) / 2 * np.log1p(-x)
            worst_dual = min(worst_dual, float(np.sum(ws * h(rho))) - I_disc(rr, ls, ws)[0])
        for eps in [1e-2, 1e-3, 1e-4]:
            if eps <= 2 * ls.min():
                a = float(ls.min())
                bound = eps / (2 * a) * (1 + math.log(2 * a / eps))
                worst_near = min(worst_near, bound - (math.log(2) - I_disc(1 - eps, ls, ws)[0]))
        cases += 1
    tol = -1e-10
    passes = min(worst_order, worst_mono, worst_dual, worst_near, worst_low) >= tol
    say("E5: %d random laws with mean one; smallest slack of Lemma V1: order %.3g, monotone quotient %.3g, lower bound "
        "%.3g, dual bound %.3g, bound near one %.3g; passes %s" % (cases, worst_order, worst_mono, worst_low, worst_dual,
                                                                worst_near, passes))
    return dict(cases=cases, slack_convex_order=worst_order, slack_monotone_quotient=worst_mono, slack_lower=worst_low,
                slack_dual=worst_dual, slack_near_one=worst_near, passes=bool(passes), seed=[MASTER, 5],
                seconds=round(time.time() - t0, 1))


def check_e6():
    t0 = time.time()
    rng = np.random.default_rng([MASTER, 6])
    Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0.0, -2 / math.sqrt(6)]])
    worst_det = worst_tr = 0.0
    rows = []
    for _ in range(20):
        lam = rng.dirichlet(np.ones(3) * 4)
        C = 3 * Q.T @ np.diag(lam) @ Q
        e2 = lam[0] * lam[1] + lam[0] * lam[2] + lam[1] * lam[2]
        worst_det = max(worst_det, abs(np.linalg.det(C) - 3 * e2))
        worst_tr = max(worst_tr, abs(np.trace(C) - 2))
    for lam in [np.array([1 / 3, 1 / 3, 1 / 3]), np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.45, 0.45])]:
        C = 3 * Q.T @ np.diag(lam) @ Q
        Ci = np.linalg.inv(C)
        for kappa in [0.02, 0.05, 0.1]:
            verts = -2 * math.sqrt(2) * kappa * E_DIR
            pts, w = tri_rule(30, verts)
            dens = np.exp(-0.5 * np.einsum("ia,ab,ib->i", pts, Ci, pts)) / (2 * math.pi * math.sqrt(np.linalg.det(C)))
            prob = float(np.sum(w * dens))
            area = float(np.sum(w))
            rows.append(dict(shares=[round(float(x), 4) for x in lam], kappa=kappa,
                             ratio_to_small_window_formula=prob / (area / (2 * math.pi * math.sqrt(np.linalg.det(C))))))
    probs = {}
    for lam in [np.array([1 / 3, 1 / 3, 1 / 3]), np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.45, 0.45])]:
        C = 3 * Q.T @ np.diag(lam) @ Q
        Ci = np.linalg.inv(C)
        verts = -2 * math.sqrt(2) * 0.05 * E_DIR
        pts, w = tri_rule(30, verts)
        dens = np.exp(-0.5 * np.einsum("ia,ab,ib->i", pts, Ci, pts)) / (2 * math.pi * math.sqrt(np.linalg.det(C)))
        probs[tuple(round(float(x), 4) for x in lam)] = float(np.sum(w * dens))
    base = probs[(0.3333, 0.3333, 0.3333)]
    gains = {str(k): v / base for k, v in probs.items()}
    pred = {str((0.2, 0.3, 0.5)): (3 * (0.06 + 0.1 + 0.15)) ** -0.5, str((0.1, 0.45, 0.45)): (3 * (0.045 + 0.045 + 0.2025)) ** -0.5}
    small = max(abs(r["ratio_to_small_window_formula"] - 1) for r in rows)
    passes = worst_det < 1e-12 and worst_tr < 1e-12 and small < 0.02
    say("E6: det C(lam) = 3 e_2(lam) and tr C = 2 on 20 random shares, largest deviations %.2g and %.2g; probability of "
        "the small triangle over the formula within %.4f of one; at kappa = 0.05 the probability relative to equal "
        "shares is %s (formula (3 e_2)^(-1/2): %s); passes %s"
        % (worst_det, worst_tr, small, {k: round(v, 4) for k, v in gains.items()}, {k: round(v, 4) for k, v in pred.items()}, passes))
    return dict(largest_deviation_det=worst_det, largest_deviation_trace=worst_tr, small_window=rows,
                probability_relative_to_equal_shares_at_kappa_0_05=gains, predicted=pred, passes=bool(passes),
                seed=[MASTER, 6], seconds=round(time.time() - t0, 1))


def tri_moments(kappa, sh, nq=40):
    """gamma_2(K), E[xi | K] and W(K) = E[xi xi^T - I | K] for K = kappa T(1) - sh."""
    verts = -2 * math.sqrt(2) * kappa * E_DIR
    p, w = tri_rule(nq, verts - sh)
    f = w * np.exp(-np.sum(p * p, axis=1) / 2) / (2 * math.pi)
    mass = float(np.sum(f))
    mean = (f @ p) / mass
    second = (p.T * f) @ p / mass
    return mass, mean, second - np.eye(2)


def check_e7():
    t0 = time.time()
    rng = np.random.default_rng([MASTER, 7])
    base = np.array([[0.6, -0.3], [0.2, 0.5]])
    base = base / np.linalg.norm(base, 2)
    rows_i, worst_i = [], 0.0
    for kappa in [0.2, 0.7, 1.5, 2.5]:
        for gam in [0.08, 0.04, 0.02, 0.01]:
            G = gam * base
            sh, shp = np.array([0.06, -0.03]), np.array([-0.02, 0.05])
            verts = -2 * math.sqrt(2) * kappa * E_DIR
            p, wp_ = tri_rule(22, verts - sh)
            q, wq = tri_rule(22, verts - shp)
            Si = np.linalg.inv(np.block([[np.eye(2), G], [G.T, np.eye(2)]]))
            qp = np.einsum("ia,ab,ib->i", p, Si[:2, :2], p)
            qq = np.einsum("ja,ab,jb->j", q, Si[2:, 2:], q)
            dens = np.exp(-(qp[:, None] + 2 * p @ Si[:2, 2:] @ q.T + qq[None, :]) / 2)
            Wt = np.outer(wp_, wq) * dens
            F = (np.sum(p * p, axis=1) - 2)[:, None] * (np.sum(q * q, axis=1) - 2)[None, :]
            joint = float(np.sum(Wt * F) / np.sum(Wt))
            prod = float(np.trace(tri_moments(kappa, sh, 22)[2]) * np.trace(tri_moments(kappa, shp, 22)[2]))
            quot = abs(joint - prod) / gam
            rows_i.append(dict(kappa=kappa, gamma=gam, quotient=quot))
            worst_i = max(worst_i, quot)
    rows_ii, worst_ratio, first_order = [], 0.0, []
    for kappa in [0.1, 0.4, 1.0, 2.0, 3.0]:
        w3 = float(np.trace(tri_moments(kappa, np.zeros(2))[2])) / 2
        cW = 1 + 8 * kappa ** 2 + 23 * kappa ** 3
        for size in [0.2, 0.1, 0.05, 0.025]:
            worst_dir = 0.0
            for ang in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                sh = size * np.array([math.cos(ang), math.sin(ang)])
                W = tri_moments(kappa, sh)[2]
                worst_dir = max(worst_dir, float(np.linalg.norm(W - w3 * np.eye(2), 2)))
            rows_ii.append(dict(kappa=kappa, move=size, norm_W_minus_w3=worst_dir, bound=size * cW))
            worst_ratio = max(worst_ratio, worst_dir / (size * cW))
        first_order.append(rows_ii[-1]["norm_W_minus_w3"] / rows_ii[-4]["norm_W_minus_w3"])
    Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0.0, -2 / math.sqrt(6)]])
    worst_iii = 0.0
    for n in [12, 13, 14]:
        sizes = [n // 3 + (1 if a < n % 3 else 0) for a in range(3)]
        lab = np.repeat(np.arange(3), sizes)
        rng.shuffle(lab)
        nu = np.array(sizes) / n
        M = (lab[:, None] == np.arange(3)[None, :]).astype(float) - nu[None, :]
        Sig = np.diag(nu) - np.outer(nu, nu)
        ev, U = np.linalg.eigh(3 * Sig)
        Linv = U[:, 1:] @ np.diag(ev[1:] ** -0.5) @ U[:, 1:].T
        V = math.sqrt(3 / n) * M @ Linv @ Q
        Ws = []
        for _ in range(3):
            A = rng.normal(size=(2, 2))
            Ws.append((A + A.T) / 2)
        Pm = [V @ W @ V.T for W in Ws]
        s2 = sum(Pm[0][i, j] * Pm[1][j, i] for i in range(n) for j in range(n))
        s3 = sum(Pm[0][i, j] * Pm[1][j, k] * Pm[2][k, i] for i in range(n) for j in range(n) for k in range(n))
        path = sum(Pm[0][i, j] * Pm[1][j, k] for i in range(n) for j in range(n) for k in range(n))
        worst_iii = max(worst_iii, abs(s2 - np.trace(Ws[0] @ Ws[1])), abs(s3 - np.trace(Ws[0] @ Ws[1] @ Ws[2])),
                        abs(path), float(np.linalg.norm(V.T @ V - np.eye(2))), float(np.linalg.norm(V.sum(axis=0))))
    stable = max(r["quotient"] for r in rows_i if r["gamma"] == 0.01) / max(1e-12, max(r["quotient"] for r in rows_i if r["gamma"] == 0.08))
    passes = worst_i < 20 and stable < 2 and worst_ratio <= 1 and worst_iii < 1e-10 and max(first_order) < 0.2
    say("E7 (i): largest quotient |E[(|w|^2 - 2)(|w'|^2 - 2) | K x K'] - tr W(K) tr W(K')|/|Gamma| = %.3f; at |Gamma| = 0.01 "
        "over at 0.08: %.3f" % (worst_i, stable))
    say("E7 (ii): largest ||W(K0 - sh) - w_3 I|| over |sh| c_W(kappa) = %.3f; its value at |sh| = 0.025 over the one at "
        "0.2, by margin: %s" % (worst_ratio, ", ".join("%.3f" % x for x in first_order)))
    say("E7 (iii): trace and path identities for trisection frames (n = 12, 13, 14), largest deviation %.2g; passes %s"
        % (worst_iii, passes))
    return dict(order_one_over_n=rows_i, largest_quotient=worst_i, quotient_smallest_over_largest_gamma=stable,
                moved_second_moments=rows_ii, largest_ratio_to_bound=worst_ratio, first_order_ratios=first_order,
                frame_identities_largest_deviation=worst_iii, passes=bool(passes), seed=[MASTER, 7],
                seconds=round(time.time() - t0, 1))


def main():
    t0 = time.time()
    out = dict(script="types_extensions_checks.py", master_seed=MASTER, python=platform.python_version(),
               numpy=np.__version__, scipy=scipy.__version__)
    for name, fn in [("E3", check_e3), ("E4", check_e4), ("E5", check_e5), ("E6", check_e6), ("E7", check_e7), ("E2", check_e2),
                     ("E1", check_e1)]:
        out[name] = fn()
    out["seconds"] = round(time.time() - t0, 1)
    say("total %.0f s" % (time.time() - t0))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "checks.json", "w", newline="\n") as fh:
        fh.write(json.dumps(out, indent=1) + "\n")
    with open(OUT / "console.txt", "w", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
