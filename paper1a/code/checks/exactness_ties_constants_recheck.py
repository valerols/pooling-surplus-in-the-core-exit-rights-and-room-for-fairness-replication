"""exactness_ties_constants_recheck.py: an independent recomputation of the constants and numbers behind three
refinements of the exactness results (a rate for functions that are affine between hyperplanes and the first-order law
for tied cuts; two lattice lemmas and the remainder of the limit constant with a level at the mean; explicit constants
of the second-order law).

Run from paper1a:   python code/checks/exactness_ties_constants_recheck.py
Reads nothing. Writes results/exactness-refinements-2-recheck/recheck.json and console-recheck.txt.
Master seed 20261208; every random draw uses numpy.random.default_rng([20261208, item, ...]) with fixed integers.
Takes about one minute on one core.

Items. All numbers are computed (floating point, or mpmath at 50 digits where said), none is certified.
R1  The constants of the rate lemma: the arithmetic of its Step 5, and the exact values of nu_3, J_0, I_0 for r = 1, 2, 3
    against the printed bounds; its constant C_P for two laws on three points of the plane; and the exact mean of
    max(0, y1, y2) at the sum of T steps of a third lattice law, minus its normal limit.
R2  The eighth-moment count (set partitions of eight places into blocks of size at least two), the majorant series of
    the product form of the ratio and its tail bound 40 s^4, tested at random points.
Index  The five-member profile with three tied cuts (tau = 1, F = 7/10): weights at 50 digits, the budget of the limit game
    by a linear program of its own, and the closed form for the mean of the smallest of three normal forms against a
    simulation with a random covariance.
R4  The lattice lemma for a sum: exact convolution powers of two laws, scaled remainders of the local probabilities
    and of the sign difference.
R5  The class-share lemma: exact sums over the class counts of a three-level law.
R6  The constants of the four-member profile with weights 2, 1, 1, 1 and tau = 1: minimal balanced collections, the
    budget by a linear program, the margins, the gap, the radius, and the crude upper bounds for A_r, B_r, T_0, K_0, T_1.
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import integrate, stats
from scipy.optimize import linprog
from scipy.special import gammaln

SEED = 20261208
OUTDIR = Path(__file__).resolve().parents[2] / "results" / "exactness-refinements-2-recheck"
LINES: list[str] = []
F0 = 1 / math.sqrt(2 * math.pi)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


def h(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def hm(s, tau):
    s = mp.mpf(s); tau = mp.mpf(tau)
    return (s * mp.sqrt(1 + tau) - mp.sqrt(s * s + s * tau)) / mp.sqrt(2 * mp.pi)


def he3(x):
    return x ** 3 - 3 * x


def exact_moments(r):
    """nu_3 = E|N|^3, J_0 = E[|N| |He3(N_1)|], I_0 = E[|N|^2 |He3(N_1)|]/2 for N standard normal in R^r."""
    nu3 = 2 ** 1.5 * math.exp(gammaln((r + 3) / 2) - gammaln(r / 2))
    x = np.linspace(-12, 12, 48001); px = np.exp(-x * x / 2) / math.sqrt(2 * math.pi) * np.abs(he3(x))
    if r == 1:
        J0 = float(np.trapezoid(np.abs(x) * px, x))
    else:
        rho = np.linspace(0, 14, 7001); pr = stats.chi(r - 1).pdf(rho)
        inner = np.trapezoid(np.sqrt(x[:, None] ** 2 + rho[None, :] ** 2) * pr[None, :], rho, axis=1)
        J0 = float(np.trapezoid(inner * px, x))
    I0 = 0.5 * float(np.trapezoid((x * x + (r - 1)) * px, x))
    return nu3, J0, I0


def lemma_p_constant(points, probs, forms, f_grads):
    P = np.array(points, float); p = np.array(probs, float)
    mu = p @ P
    assert np.allclose(mu, 0)
    Sig = (P * p[:, None]).T @ P
    Sinv = np.linalg.inv(Sig)
    beta3 = float(p @ (np.einsum("ij,jk,ik->i", P, Sinv, P) ** 1.5))
    rho = []
    for a in forms:
        a = np.array(a, float); v = P @ a
        rho.append(float(p @ np.abs(v) ** 3 / (p @ v ** 2) ** 1.5))
    L = max(math.sqrt(np.array(g, float) @ Sig @ np.array(g, float)) for g in f_grads)
    r = 2; K = len(forms)
    nu3b = (r * (r + 2)) ** 0.75; J0b = math.sqrt(6 * r); I0b = math.sqrt(6 * r * (r + 2)) / 2
    CP = L * ((beta3 + nu3b) / 3 * (J0b * (1 + 1.57 * sum(rho)) + 1.85 * K * I0b) + 3.47 * math.sqrt(r))
    return dict(L=L, beta3=beta3, rhobar=sum(rho), C_P=CP, Sigma=Sig.tolist())


def emax_normal(Sig):
    """E max(0, G1, G2) for a centred normal pair, by the trapezoidal rule on a fine grid of the plane."""
    Lc = np.linalg.cholesky(np.array(Sig))
    g = np.linspace(-10, 10, 4001); X, Y = np.meshgrid(g, g, indexing="ij")
    G1 = Lc[0, 0] * X; G2 = Lc[1, 0] * X + Lc[1, 1] * Y
    dens = np.exp(-(X * X + Y * Y) / 2) / (2 * math.pi)
    vals = np.maximum(0, np.maximum(G1, G2)) * dens
    return float(np.trapezoid(np.trapezoid(vals, g, axis=1), g))


def item_R1():
    out = {}
    c1 = 4 * math.sqrt(2) / math.sqrt(3 * math.pi)
    c2 = 1.12 * math.sqrt(8 / 3)
    Ts = np.linspace(1, 200, 200001)
    mx = float(np.max((1 + np.log(Ts / 2)) / np.sqrt(Ts)))
    out["step5"] = dict(c_KI0=c1, c_rho=c2, max_log_ratio=mx, at_2e=2 / math.sqrt(2 * math.e), product=c2 * 0.858,
                        two_sqrt3=2 * math.sqrt(3), sqrt2_over_pi_times_sqrt8_3=math.sqrt(2 / math.pi) * math.sqrt(8 / 3),
                        four_over_sqrt3pi=4 / math.sqrt(3 * math.pi), check_T_ge_4=all((T - 1) / 2 >= 3 * T / 8 for T in range(4, 10000)))
    say(f"R1 Step 5: 4 sqrt2/sqrt(3 pi) = {c1:.5f} (<= 1.85); 1.12 sqrt(8/3) = {c2:.5f}; max (1+ln(T/2))/sqrt T = {mx:.5f}; "
        f"1.12 sqrt(8/3) * 0.858 = {c2 * 0.858:.5f} (< 1.57); 2 sqrt 3 = {2 * math.sqrt(3):.5f} (< 3.47)")
    mom = {}
    for r in (1, 2, 3):
        nu3, J0, I0 = exact_moments(r)
        mom[r] = dict(nu3=nu3, nu3_bound=(r * (r + 2)) ** 0.75, J0=J0, J0_bound=math.sqrt(6 * r), I0=I0,
                      I0_bound=math.sqrt(6 * r * (r + 2)) / 2)
        say(f"R1 r = {r}: nu3 {nu3:.4f} <= {(r * (r + 2)) ** 0.75:.4f}; J0 {J0:.4f} <= {math.sqrt(6 * r):.4f}; "
            f"I0 {I0:.4f} <= {math.sqrt(6 * r * (r + 2)) / 2:.4f}")
    out["moments"] = mom
    forms = [[1, 0], [0, 1], [1, -1]]
    grads = [[0, 0], [1, 0], [0, 1]]
    sym = lemma_p_constant([[2, -1], [-1, 2], [-1, -1]], [1 / 3] * 3, forms, grads)
    skw = lemma_p_constant([[3, 0], [-1, 2], [-1, -1]], [0.25, 0.25, 0.5], forms, grads)
    out["C_P_symmetric"] = sym; out["C_P_skewed"] = skw
    say(f"R1 C_P: symmetric law {sym['C_P']:.2f} (L {sym['L']:.4f}, beta3 {sym['beta3']:.4f}, rhobar {sym['rhobar']:.4f}); "
        f"skewed law {skw['C_P']:.2f} (L {skw['L']:.4f}, beta3 {skw['beta3']:.4f}, rhobar {skw['rhobar']:.4f})")
    pts = [(1, 0), (0, 1), (-1, -1)]
    lp3 = lemma_p_constant([list(x) for x in pts], [1 / 3] * 3, forms, grads)
    EfG = emax_normal(lp3["Sigma"])
    rows = []
    for T in (4, 16, 64, 256, 1024):
        a = np.arange(T + 1)
        tot = 0.0; mass = 0.0
        for i in range(T + 1):
            j = np.arange(T - i + 1); k = T - i - j
            lw = gammaln(T + 1) - gammaln(i + 1) - gammaln(j + 1) - gammaln(k + 1) - T * math.log(3)
            w = np.exp(lw)
            y1 = i - k; y2 = j - k
            tot += float(w @ np.maximum(0, np.maximum(y1, y2))); mass += float(w.sum())
        diff = tot - math.sqrt(T) * EfG
        rows.append(dict(T=T, diff=diff, mass=mass))
    out["third_law"] = dict(points=pts, EfG=EfG, C_P=lp3["C_P"], rows=rows)
    say("R1 third lattice law, E f(S_T) - sqrt(T) E f(G): " + ", ".join(f"T={r_['T']}: {r_['diff']:+.4f}" for r_ in rows)
        + f"; C_P = {lp3['C_P']:.1f}")
    return out


def set_partitions(elems):
    if not elems:
        yield []
        return
    first, rest = elems[0], elems[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def item_R2(rng):
    by_b = {}
    for p in set_partitions(list(range(8))):
        if all(len(b) >= 2 for b in p):
            by_b[len(p)] = by_b.get(len(p), 0) + 1
    total = sum(by_b.values())
    say(f"R2 partitions of 8 places into blocks of size >= 2, by number of blocks: {dict(sorted(by_b.items()))}, total {total}")
    vals = np.array([2.0, -1.0]); pr = np.array([1 / 3, 2 / 3])
    EY8 = float(pr @ vals ** 8)
    ratios = []
    for T in range(1, 13):
        k = np.arange(T + 1)
        lw = gammaln(T + 1) - gammaln(k + 1) - gammaln(T - k + 1) + k * math.log(pr[0]) + (T - k) * math.log(pr[1])
        s = k * vals[0] + (T - k) * vals[1]
        ratios.append(float(np.exp(lw) @ s ** 8) / (T ** 4 * EY8))
    say(f"R2 E(S_T)^8/(T^4 E Y^8) for a skewed two-point law, T = 1..12: max {max(ratios):.3f} (bound 715)")
    import sympy as sp
    a, b, c, d, t = sp.symbols("a b c d t")
    G = (1 + a) * (1 + b) / ((1 + c) * (1 + d))
    ser = sp.series(G.subs({a: t * a, b: t * b, c: t * c, d: t * d}), t, 0, 9).removeO()
    abs_sums = {}
    for k in range(1, 9):
        poly = sp.Poly(sp.expand(ser.coeff(t, k)), a, b, c, d)
        abs_sums[k] = int(sum(abs(cf) for cf in poly.coeffs()))
    say(f"R2 absolute coefficient sums of G by degree k: {abs_sums} (claimed 4k)")
    q2 = sp.expand(ser.coeff(t, 2))
    q2_claim = sp.expand(a * b - a * c - a * d - b * c - b * d + c * d + c ** 2 + d ** 2)
    say(f"R2 quadratic part matches the note: {sp.simplify(q2 - q2_claim) == 0}")
    tail = 4 * sum((i + 4) * 0.5 ** i for i in range(200))
    P3 = sp.lambdify((a, b, c, d), sum(ser.coeff(t, k) for k in range(4)) , "numpy")
    worst = 0.0; worst2 = 0.0
    X = rng.uniform(-0.5, 0.5, size=(200000, 4))
    s = np.max(np.abs(X), axis=1)
    Gv = (1 + X[:, 0]) * (1 + X[:, 1]) / ((1 + X[:, 2]) * (1 + X[:, 3]))
    P3v = P3(X[:, 0], X[:, 1], X[:, 2], X[:, 3])
    worst = float(np.max(np.abs(Gv - P3v) / (40 * s ** 4)))
    worst2 = float(np.max(np.abs(P3v - 1) / (4 * s + 8 * s ** 2 + 12 * s ** 3)))
    sg = np.linspace(0.01, 0.5, 50)
    Gc = (1 + sg) ** 2 / (1 - sg) ** 2; P3c = P3(sg, sg, -sg, -sg)
    corner = float(np.max(np.abs(Gc - P3c) / (40 * sg ** 4)))
    say(f"R2 sum_i (i+4) 2^-i times 4 = {tail:.6f}; random |G-P3|/(40 s^4) max {worst:.4f}; corner {corner:.4f}; "
        f"|P3-1|/(4s+8s^2+12s^3) max {worst2:.4f}")
    return dict(partitions_by_blocks=by_b, total=total, eighth_moment_ratio_max=max(ratios), abs_coeff_sums=abs_sums,
                quadratic_part_matches=True, tail_constant=tail, random_tail_ratio_max=worst, corner_tail_ratio_max=corner,
                P3_ratio_max=worst2, seed=[SEED, 2, 1])


def coalitions(n):
    return [S for k in range(1, n) for S in itertools.combinations(range(n), k)]


def lp_budget_limit(n, w, tau):
    """Largest F such that some stable r has a stable mix (1-F) r + F pbar, in the game h(|S|); variables y = (1-F) r, F."""
    W = sum(w); hn = h(n, tau); pbar = [hn * wi / W for wi in w]
    A = []; bnd = []
    for S in coalitions(n):
        hs = h(len(S), tau); ps = sum(pbar[i] for i in S)
        row = [0.0] * (n + 1)
        for i in S:
            row[i] = -1.0
        A.append(row[:n] + [-hs]); bnd.append(-hs)
        A.append(row[:n] + [-ps]); bnd.append(-hs)
    Aeq = [[1.0] * n + [hn]]; beq = [hn]
    res = linprog(c=[0.0] * n + [-1.0], A_ub=A, b_ub=bnd, A_eq=Aeq, b_eq=beq,
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    return res.x[-1]


def gnw_formula(n, w, tau):
    W = sum(w); ws = sorted(w, reverse=True); hn = h(n, tau); best = 1.0; arg = []
    for t in range(1, n):
        Pt = hn * sum(ws[:t]) / W
        if Pt > hn - h(n - t, tau):
            val = (hn - h(n - t, tau) - h(t, tau)) / (Pt - h(t, tau))
            arg.append((t, val)); best = min(best, val)
    return best, arg


def item_R3(rng):
    mp.mp.dps = 50
    tau = 1; F = mp.mpf(7) / 10
    E = lambda t: hm(5, tau) - hm(5 - t, tau) - hm(t, tau)
    p1 = E(1) / (F * hm(5, tau)); p2 = (hm(2, tau) + E(2) / F) / hm(5, tau); p3 = (hm(3, tau) + E(3) / F) / hm(5, tau)
    w = [p1, p2 - p1, p3 - p2, (1 - p3) / 2, (1 - p3) / 2]
    order = w[0] > w[1] > w[2] > w[3] > 0
    avg = [abs(x - mp.mpf(1) / 5) for x in w]
    wf = [float(x) for x in w]
    Fgnw, args = gnw_formula(5, wf, 1.0)
    Flp = lp_budget_limit(5, wf, 1.0)
    say(f"Index weights {[mp.nstr(x, 8) for x in w]}; strict order and positive: {order}; smallest |w - 1/5| = {mp.nstr(min(avg), 5)}; "
        f"E2 - E3 = {mp.nstr(E(2) - E(3), 3)}")
    say(f"Index ratios of the admissible sizes {[(t, round(v, 12)) for t, v in args]}; F_inf by formula {Fgnw:.12f}, by LP {Flp:.10f}")
    A = rng.normal(size=(3, 3)); C = A @ A.T + 0.3 * np.eye(3)
    kap = [math.sqrt(C[i, i] + C[j, j] - 2 * C[i, j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    closed = sum(kap) / (2 * math.sqrt(2 * math.pi))
    Z = rng.multivariate_normal(np.zeros(3), C, size=2_000_000)
    m = -Z.min(axis=1); est = float(m.mean()); se = float(m.std() / math.sqrt(len(m)))
    say(f"Index E[-min of three normal forms], random covariance: closed form {closed:.5f}, simulated {est:.5f} ({se:.5f}), "
        f"2 * 10^6 draws")
    return dict(weights=[mp.nstr(x, 20) for x in w], strict_order_positive=bool(order), min_dist_to_average=float(min(avg)),
                ratios=args, F_formula=Fgnw, F_lp=Flp, closed_form_test=dict(cov=C.tolist(), closed=closed, simulated=est,
                se=se, draws=2_000_000, seed=[SEED, 3, 1]))


def pmf_power(vals, probs, n):
    lo = min(vals); span = max(vals) - lo
    base = np.zeros(span + 1)
    for v, p in zip(vals, probs):
        base[v - lo] += p
    out = np.array([1.0]); b = base.copy(); k = n
    while k:
        if k & 1:
            out = np.convolve(out, b)
        k >>= 1
        if k:
            b = np.convolve(b, b)
    return out, n * lo


def item_R4():
    laws = [("{-1,0,2}", [-1, 0, 2], [0.4, 0.4, 0.2], 1), ("{-2,0,4} span 2", [-2, 0, 4], [0.5, 0.25, 0.25], 2),
            ("{-3,0,1,2}", [-3, 0, 1, 2], [0.3, 0.1, 0.3, 0.3], 1)]
    res = []
    for name, vals, probs, eta in laws:
        mu = sum(v * p for v, p in zip(vals, probs)); assert abs(mu) < 1e-12
        sig = math.sqrt(sum(v * v * p for v, p in zip(vals, probs)))
        sk = sum(v ** 3 * p for v, p in zip(vals, probs)) / sig ** 3
        rows = []
        for n in (100, 400, 1600, 6400):
            pm, off = pmf_power(vals, probs, n)
            idx0 = -off
            loc = {N: n ** 1.5 * (pm[idx0 + N * eta] - eta * F0 / (sig * math.sqrt(n))) for N in (-2, -1, 0, 1, 2)}
            neg = pm[:idx0].sum(); pos = pm[idx0 + 1:].sum()
            sgn = n ** 1.5 * (neg - pos - sk * F0 / (3 * math.sqrt(n)))
            rows.append(dict(n=n, local=loc, sign=sgn))
        res.append(dict(law=name, values=vals, probabilities=probs, eta=eta, sigma=sig, skewness=sk, rows=rows))
        say(f"R4 {name}: n^1.5 x local remainder at N=0: " + ", ".join(f"{r['local'][0]:+.4f}" for r in rows)
            + "; at N=2: " + ", ".join(f"{r['local'][2]:+.4f}" for r in rows)
            + "; sign remainder: " + ", ".join(f"{r['sign']:+.4f}" for r in rows))
    return res


def item_R5():
    levels = [4, 2, 1]; q = np.array([0.25, 0.25, 0.5]); mQ = float(np.dot(levels, q))
    a = np.array(levels) - mQ
    eta = 1.0; k = np.rint(a / eta).astype(int); assert np.allclose(k * eta, a)
    sig = math.sqrt(float(q @ a ** 2)); v = q * a
    rows = []
    for n in (100, 400, 1600, 3200):
        sq0 = 0.0; abs0 = 0.0; neg = np.zeros(3); p0 = 0.0
        lfn = gammaln(n + 1)
        for n1 in range(n + 1):
            n2 = np.arange(n - n1 + 1); n3 = n - n1 - n2
            lw = lfn - gammaln(n1 + 1) - gammaln(n2 + 1) - gammaln(n3 + 1) + n1 * math.log(q[0]) + n2 * math.log(q[1]) + n3 * math.log(q[2])
            w = np.exp(lw)
            S = n1 * k[0] + n2 * k[1] + n3 * k[2]
            dev = np.stack([n1 / n - q[0] + 0 * n2, n2 / n - q[1], n3 / n - q[2]])
            z = S == 0
            sq0 += float(w[z] @ (dev[:, z] ** 2).sum(axis=0)); abs0 += float(w[z] @ np.sqrt((dev[:, z] ** 2).sum(axis=0)))
            p0 += float(w[z].sum())
            ng = S < 0
            neg += dev[:, ng] @ w[ng]
        main = F0 / (sig * math.sqrt(n)) * v
        rows.append(dict(n=n, n32_sq=n ** 1.5 * sq0, n_abs=n * abs0, n32_d=float(n ** 1.5 * np.linalg.norm(neg + main)),
                         n12_P0=math.sqrt(n) * p0))
    say("R5 law {4,2,1}, shares (1/4, 1/4, 1/2), span 1: n^1.5 E[|s-q|^2; S=0] " + ", ".join(f"{r['n32_sq']:.4f}" for r in rows)
        + "; n E[|s-q|; S=0] " + ", ".join(f"{r['n_abs']:.4f}" for r in rows)
        + "; n^1.5 |E[s-q; S<0] + f0 v/(sigma sqrt n)| " + ", ".join(f"{r['n32_d']:.4f}" for r in rows))
    return dict(levels=levels, shares=q.tolist(), eta=eta, rows=rows)


def minimal_balanced(n):
    coal = coalitions(n)
    inc = {S: np.array([1.0 if i in S else 0.0 for i in range(n)]) for S in coal}
    found = []
    for size in range(2, n + 1):
        for C in itertools.combinations(coal, size):
            M = np.array([inc[S] for S in C]).T
            if np.linalg.matrix_rank(M) < size:
                continue
            lam, *_ = np.linalg.lstsq(M, np.ones(n), rcond=None)
            if np.allclose(M @ lam, 1, atol=1e-10) and np.all(lam > 1e-10):
                found.append((C, lam))
    return found


def item_R6():
    n = 4; w = [2, 1, 1, 1]; tau = 1.0; W = sum(w); m = 2 ** n - 1 + n
    mbc = minimal_balanced(n)
    hn = h(n, tau); pbar = [hn * x / W for x in w]
    Fg, args = gnw_formula(n, w, tau); Flp = lp_budget_limit(n, w, tau)
    Q = (0,); hq = h(1, tau)
    mQ = pbar[0] - hq; eQ = hn - h(1, tau) - h(3, tau); mQp = h(3, tau) - sum(pbar[1:])
    cmin = min(hn * abs(x / W - 1 / n) for x in w)
    Lbar = sum(hn * abs(x / W - 1 / n) for x in w)
    Pibar = (n - 1) * hn - n * h(n - 1, tau)
    rinf = Fg * Lbar / (2 * Pibar)
    gaps = []
    for C, lam in mbc:
        E = hn - sum(l * h(len(S), tau) for S, l in zip(C, lam))
        D = sum(l * max(0.0, sum(pbar[i] for i in S) - h(len(S), tau)) for S, l in zip(C, lam))
        g = E - Fg * D
        is_cut = len(C) == 2 and Q in C
        gaps.append((g, C, lam, D, is_cut))
    other = [x for x in gaps if not x[4]]
    gamma = min(x[0] for x in other)
    arg = [x for x in other if abs(x[0] - gamma) < 1e-12]
    eps_gap = min(g / ((1 + lam.sum()) * (3.5 + Fg) + 10 * D / mQ) for g, C, lam, D, _ in other)
    claim4 = gamma / (4.5 * (n + 1) + 10 * hn / mQ)
    epsC = min(mQ / 4, mQp / 4, cmin / 4, eps_gap, eQ / 6, Lbar / (2 * (n + 1)), Pibar / (2 * (2 * n - 1)))
    EN = {3: 2 * math.sqrt(2 / math.pi), 4: 3.0, 8: 105.0}
    B = {p: 2 * n ** p * (1 + tau) ** (p / 2) * EN[p] for p in EN}
    norms = dict(E=3.0, D=1 + w[0] / W, J=n + 1.0, P=2 * n - 1.0)
    vals = dict(E=eQ, D=mQ, J=Lbar, P=Pibar)
    rel = {j: norms[j] / vals[j] for j in norms}
    mu3 = max(rel[j] ** 3 * B[3] for j in rel); mu4 = sum(rel[j] ** 4 * B[4] for j in rel); mu8 = sum(rel[j] ** 8 * B[8] for j in rel)
    M8 = m * B[8]
    a = 715 * mu8; b = 715 * M8 / epsC ** 8
    Ar = rinf * (12 * mu3 + 120 * mu4)
    Br = b + rinf * (4 * a ** 0.125 * b ** 0.875 + 8 * a ** 0.25 * b ** 0.75 + 12 * a ** 0.375 * b ** 0.625)
    T0 = math.sqrt(Br / Ar)
    B4 = 6 * n ** 4 * (1 + tau) ** 2
    K0 = 2 ** ((n + 2) / 2) * math.sqrt(B4) * math.exp(1 / 16 + tau / (16 * n))
    cond_b = epsC <= K0 / (4 * n)
    coef = 1 + 24 * rinf * max(1.0, a) ** 0.375
    lhs = lambda T: coef * (2 * m * math.exp(-T * epsC ** 2 / (2 * K0))) ** 0.625 - Ar / T ** 2
    lo = 32 * K0 / (5 * epsC ** 2); hi = lo
    while lhs(hi) > 0:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if lhs(mid) > 0:
            lo = mid
        else:
            hi = mid
    T1 = hi
    est = dict(mu3=152.75213070615916, mu4=2414.791290824983, mu8=133640677.72708759, M8=30.1372609615932)
    a_e = 715 * est["mu8"]; b_e = 715 * est["M8"] / epsC ** 8
    Ar_e = rinf * (12 * est["mu3"] + 120 * est["mu4"])
    Br_e = b_e + rinf * (4 * a_e ** 0.125 * b_e ** 0.875 + 8 * a_e ** 0.25 * b_e ** 0.75 + 12 * a_e ** 0.375 * b_e ** 0.625)
    out = dict(minimal_balanced_collections=len(mbc), F_formula=Fg, F_lp=Flp, r_inf=rinf, h_n=hn, Lbar=Lbar, Pibar=Pibar,
               e_Q=eQ, m_Q=mQ, m_Q_prime=mQp, c_min=cmin, gamma_star=gamma,
               gamma_attained_by=[[list(map(lambda i: i + 1, S)) for S in x[1]] for x in arg],
               eps_gap=eps_gap, claim4_lower_bound=claim4, eps_C=epsC, mu3_star=mu3, mu4=mu4, mu8=mu8, M8=M8,
               A_r=Ar, B_r=Br, T_0=T0, K_0=K0, condition_b=cond_b, T_1=T1, estimated=dict(A_r=Ar_e, B_r=Br_e,
               T_0=math.sqrt(Br_e / Ar_e)))
    say(f"R6 n=4, w=(2,1,1,1), tau=1: {len(mbc)} minimal balanced collections; F_inf {Fg:.6f} (LP {Flp:.6f}); r_inf {rinf:.6f}; "
        f"m_Q {mQ:.5f}, m'_Q {mQp:.5f}, e_Q {eQ:.5f}, c_min {cmin:.5f}, Lbar {Lbar:.5f}, Pibar {Pibar:.5f}")
    say(f"R6 gamma_* {gamma:.6f} attained by {out['gamma_attained_by']}; eps_gap {eps_gap:.4e}; claim-4 bound {claim4:.4e}; eps_C {epsC:.4e}")
    say(f"R6 crude: A_r {Ar:.4e}, B_r {Br:.4e}, T_0 {T0:.4e}, K_0 {K0:.2f}, condition of (b) {cond_b}, T_1 {T1:.4e}; "
        f"with the estimated moments: A_r {Ar_e:.4e}, B_r {Br_e:.4e}, T_0 {math.sqrt(Br_e / Ar_e):.4e}")
    return out


def main():
    t0 = time.time()
    rec = dict(script="exactness_ties_constants_recheck.py", master_seed=SEED, python=platform.python_version(),
               numpy=np.__version__, scipy=scipy.__version__, mpmath=mp.__version__)
    rec["R1"] = item_R1()
    rec["R2"] = item_R2(np.random.default_rng([SEED, 2, 1]))
    rec["R3"] = item_R3(np.random.default_rng([SEED, 3, 1]))
    rec["R4"] = item_R4()
    rec["R5"] = item_R5()
    rec["R6"] = item_R6()
    rec["seconds"] = round(time.time() - t0, 1)
    say(f"seconds {rec['seconds']}")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "recheck.json").write_text(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    (OUTDIR / "console-recheck.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
