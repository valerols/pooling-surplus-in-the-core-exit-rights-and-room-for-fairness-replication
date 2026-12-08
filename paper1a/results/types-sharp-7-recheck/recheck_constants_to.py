"""Independent check of a working note. Section 7: independent recheck, part 1 (constants, Lemma TO, Claims 7.3 and 7.4).

Written by the independent checker, independently of check C7 of the note. No randomness except in R4 and R5, whose generators come
from numpy.random.SeedSequence([2026, 12, 2, 7, k]) with k the number of the section (master seed [2026, 12, 2, 7]).

R1  p_3, alpha, J_{3,1}, J_a by quadrature (computed, floating point) against the certified enclosures of
    results/threeway_constant_certified.json and results/threeway_ja_certified.json; x_three = 2 ln3 J_a/J_{3,1}
    against results/sharp/constants_certified.json; (9/4) x_three < 1 in exact rational arithmetic from the
    certified upper end.
R2  Lemma TO(a): exact variance of <A, X> by enumeration of the 3 x 3 tables, in exact rationals, M = 1..5, for integer
    matrices A with zero row and column sums.
Index  Lemma TO(b): ln E exp(<A, X>) exactly (log-sum-exp over the tables), M = 1..30, against (11/10)(M/3)|A|_F^2, for
    |A|_F = 1/100 along random and adversarial directions; also at larger |A|_F to see where the bound stops.
R4  Claim 7.3: the largest |Delta(pi)| over the block family, by a greedy construction that attains max Delta_a, for
    adversarial and random types, against (2/3)(4 ell + 2) b_max and D3_n.
R5  Claim 7.4: ln(|Pi_n|/|F_n|) exactly (log-gamma) against the note's bound and the corrected one.
"""
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from scipy import integrate, special

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MASTER = [2026, 12, 2, 7]
res = {"master_seed": MASTER}

GLX, GLW = np.polynomial.legendre.leggauss(400)


def tri_moments(kappa):
    """p_3(kappa) and alpha(kappa) for the equilateral triangle of inradius sqrt2 kappa centred at the origin.
    One side horizontal at y = -r, apex at (0, 2r); half-width at height y is (2r - y)/sqrt3."""
    r = math.sqrt(2) * kappa
    a, b = -r, 2 * r
    y = 0.5 * (b - a) * GLX + 0.5 * (a + b)
    w = 0.5 * (b - a) * GLW
    h = (2 * r - y) / math.sqrt(3)
    phy = np.exp(-y * y / 2) / math.sqrt(2 * math.pi)
    inner0 = special.erf(h / math.sqrt(2))
    inner2 = inner0 - 2 * h * np.exp(-h * h / 2) / math.sqrt(2 * math.pi)
    p3 = np.sum(w * phy * inner0)
    alpha = np.sum(w * phy * (0.5 * inner2 + (0.5 * y * y - 1) * inner0))
    return p3, alpha


def J31_integrand(k):
    return math.log(1 / tri_moments(k)[0])


def Ja_integrand(k):
    p3, al = tri_moments(k)
    return al * al / (2 * p3 * p3)


brk = [0.0, 1e-6, 1e-3, 0.05, 0.3, 1, 2, 4, 7, 12]
J31 = 2 * sum(integrate.quad(J31_integrand, brk[i], brk[i + 1], limit=200, epsabs=1e-13, epsrel=1e-12)[0]
              for i in range(len(brk) - 1))
Ja = 2 * sum(integrate.quad(Ja_integrand, brk[i], brk[i + 1], limit=200, epsabs=1e-13, epsrel=1e-12)[0]
             for i in range(len(brk) - 1))
x3 = 2 * math.log(3) * Ja / J31
cert_ja = json.load(open(ROOT / "results" / "threeway_ja_certified.json"))
cert_th = json.load(open(ROOT / "results" / "threeway_constant_certified.json"))
cert_c = json.load(open(ROOT / "results" / "sharp" / "constants_certified.json"))
x3_lo, x3_hi = cert_c["three_parts"]["theta_three"]["x3"]
s0 = 1 / math.sqrt(2 * math.pi)
res["R1"] = dict(
    grade="computed (scipy quad over Gauss-Legendre triangle integrals, floating point)",
    p3_at_1=tri_moments(1.0)[0], p3_at_1_certified=cert_th["p3_at_1"],
    J31=J31, J31_certified=cert_th["J31"], Ja=Ja, Ja_certified=[cert_ja["J_a_lower"], cert_ja["J_a_upper"]],
    Ja_inside=bool(cert_ja["J_a_lower"] - 1e-9 <= Ja <= cert_ja["J_a_upper"] + 1e-9),
    x3=x3, x3_certified=[x3_lo, x3_hi], x3_from_theta_upper=2 * cert_th["theta_first_upper"] * s0 * cert_ja["J_a_upper"],
    x3_inside=bool(x3_lo - 1e-8 <= x3 <= x3_hi + 1e-8),
    cT_times_x3_upper_exact=str(Fraction(9, 4) * Fraction(x3_hi)),
    cT_times_x3_upper_below_0861=bool(Fraction(9, 4) * Fraction(x3_hi) < Fraction(861, 1000)),
    note_bound_038245_above_x3=bool(Fraction(x3_hi) <= Fraction(38245, 100000)),
    alpha_over_p3_near_0=tri_moments(1e-4)[1] / tri_moments(1e-4)[0],
)


def tables(M):
    """All 3 x 3 nonnegative integer tables with row and column sums M, with log-probabilities under a uniform ordered
    partition of a block of 3M elements (M per label) into parts of M (rows = labels, columns = parts)."""
    T, LP = [], []
    lnorm = math.lgamma(3 * M + 1) - 3 * math.lgamma(M + 1)
    for n11 in range(M + 1):
        for n12 in range(M + 1 - n11):
            n13 = M - n11 - n12
            for n21 in range(M + 1 - n11):
                for n22 in range(M + 1 - n12):
                    n23 = M - n21 - n22
                    if n23 < 0 or n13 + n23 > M:
                        continue
                    n31, n32, n33 = M - n11 - n21, M - n12 - n22, M - n13 - n23
                    if min(n31, n32, n33) < 0 or n31 + n32 + n33 != M:
                        continue
                    t = (n11, n12, n13, n21, n22, n23, n31, n32, n33)
                    lp = 3 * math.lgamma(M + 1) - sum(math.lgamma(v + 1) for v in t) - lnorm
                    T.append(t)
                    LP.append(lp)
    return np.array(T, dtype=float).reshape(-1, 3, 3), np.array(LP)


def exact_tables(M):
    out = []
    tot = Fraction(math.factorial(3 * M), math.factorial(M) ** 3)
    Ts, _ = tables(M)
    for t in Ts.astype(int):
        num = Fraction(1)
        for a in range(3):
            num *= Fraction(math.factorial(M), math.prod(math.factorial(int(v)) for v in t[a]))
        out.append((t, num / tot))
    return out


r2 = []
for M in range(1, 6):
    tabs = exact_tables(M)
    assert sum(p for _, p in tabs) == 1
    for A in ([[1, -1, 0], [-1, 1, 0], [0, 0, 0]], [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],
              [[1, 2, -3], [0, -3, 3], [-1, 1, 0]], [[5, -2, -3], [-4, 1, 3], [-1, 1, 0]]):
        A = np.array(A)
        assert (A.sum(0) == 0).all() and (A.sum(1) == 0).all()
        mean = sum(p * Fraction(int((A * t).sum())) for t, p in tabs)
        ex2 = sum(p * Fraction(int((A * t).sum())) ** 2 for t, p in tabs)
        var = ex2 - mean ** 2
        F2 = int((A * A).sum())
        r2.append(dict(M=M, A=A.tolist(), mean=str(mean), var=str(var), formula=str(Fraction(M * M * F2, 3 * M - 1)),
                       equal=bool(var == Fraction(M * M * F2, 3 * M - 1) and mean == 0)))
res["R2"] = dict(grade="exact rational arithmetic", all_equal=all(x["equal"] for x in r2), cases=r2)

QQ = np.array([[1, -1, 0], [1, 1, -2]], dtype=float).T
QQ /= np.linalg.norm(QQ, axis=0)


def lnmgf(Ts, LP, A, M):
    X = Ts - M / 3.0
    s = np.einsum("kab,ab->k", X, A)
    m = (LP + s).max()
    return m + math.log(np.exp(LP + s - m).sum())


rng3 = np.random.default_rng(np.random.SeedSequence(MASTER + [3]))
r3 = []
worst_small = 0.0
for M in list(range(1, 31)):
    Ts, LP = tables(M)
    dirs = [QQ @ S @ QQ.T for S in (rng3.standard_normal((2, 2)) for _ in range(40))]
    dirs += [QQ @ np.diag([1.0, 0]) @ QQ.T, QQ @ np.eye(2) @ QQ.T, QQ @ np.array([[0, 1.0], [0, 0]]) @ QQ.T,
             np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2.0]]), np.array([[1, -1, 0], [-1, 1, 0], [0, 0, 0.0]])]
    best = 0.0
    for D in dirs:
        D = D / np.linalg.norm(D)
        for sgn in (1, -1):
            A = sgn * D / 100
            val = lnmgf(Ts, LP, A, M) / ((M / 3) * (A * A).sum())
            best = max(best, val)
    S = rng3.standard_normal((2, 2))
    for it in range(300):
        cand = S + 0.3 * rng3.standard_normal((2, 2)) / (1 + it / 50)
        D = QQ @ cand @ QQ.T
        D /= np.linalg.norm(D)
        v = lnmgf(Ts, LP, D / 100, M) / ((M / 3) * 1e-4)
        if v > best:
            best, S = v, cand
    worst_small = max(worst_small, best)
    D = QQ @ S @ QQ.T
    D /= np.linalg.norm(D)
    exact_var_ratio = 3 * M / (3 * M - 1) / 2
    stop = None
    for f in np.geomspace(0.01, 3, 60):
        if lnmgf(Ts, LP, f * D, M) / ((M / 3) * f * f) > 1.1:
            stop = float(f)
            break
    r3.append(dict(M=M, max_ratio_at_001=best, half_exact_var_factor=exact_var_ratio, first_norm_where_ratio_above_1_1=stop))
res["R3"] = dict(grade="computed (exact enumeration of the tables, float log-sum-exp)",
                 claim="ln E exp(<A,X>) <= 1.1 (M/3)|A|_F^2 for |A|_F <= 1/100",
                 worst_ratio_over_M_1_to_30=worst_small, holds=bool(worst_small <= 1.1), per_M=r3)


def blocks(n):
    ell = math.ceil(n ** 0.125 - 1e-12)
    Kb = n // (3 * ell)
    sizes = [3 * ell] * (Kb - 1) + [n - 3 * ell * (Kb - 1)]
    na = [n // 3 + (1 if a < n % 3 else 0) for a in range(3)]
    nka = [[ell] * 3 for _ in range(Kb - 1)] + [[na[a] - ell * (Kb - 1) for a in range(3)]]
    return ell, Kb, sizes, nka, na


def max_delta_a(b, n, a):
    """Max over F_n of Delta_a: in each block put the largest n_{k,a} types into S_a (b sorted ascending)."""
    ell, Kb, sizes, nka, na = blocks(n)
    bbar = b.mean()
    start, tot = 0, 0.0
    for k, nk in enumerate(sizes):
        blk = b[start:start + nk]
        tot += blk[nk - nka[k][a]:].sum()
        start += nk
    return tot - na[a] * bbar


rng4 = np.random.default_rng(np.random.SeedSequence(MASTER + [4]))
r4 = []
for n in (60, 61, 62, 300, 1001, 10000, 100000):
    ell, Kb, sizes, nka, na = blocks(n)
    assert all(3 * ell <= s < 6 * ell for s in sizes) and all(ell <= v <= 2 * ell for v in nka[-1])
    for kind in ("two-point", "uniform", "staircase"):
        if kind == "two-point":
            b = np.where(np.arange(n) < n // 2, -1.0, 1.0)
        elif kind == "uniform":
            b = np.sort(rng4.uniform(-1, 1, n))
        else:
            b = np.sort(np.concatenate([np.linspace(-1, 1, n)]))
        bmax = 1.0
        m = max(max(max_delta_a(b, n, a), max_delta_a(-b[::-1], n, a)) for a in range(3))
        r4.append(dict(n=n, ell=ell, K_b=Kb, types=kind, max_abs_Delta_a=m,
                       bound_Delta_a=(2 / 3) * (4 * ell + 2) * bmax,
                       D3_n=2 * (4 * ell + 2) * bmax, holds=bool(m <= (2 / 3) * (4 * ell + 2) * bmax + 1e-9)))
res["R4"] = dict(grade="computed (exact maximisation of Delta_a over the block family by a greedy choice)",
                 all_hold=all(x["holds"] for x in r4), cases=r4)

r5 = []
for n in (36, 37, 38, 300, 301, 3001, 30000, 300001):
    ell, Kb, sizes, nka, na = blocks(n)
    lnPi = math.lgamma(n + 1) - sum(math.lgamma(v + 1) for v in na)
    lnF = sum(math.lgamma(s + 1) - sum(math.lgamma(v + 1) for v in nka[k]) for k, s in enumerate(sizes))
    nK = sizes[-1]
    nuK = np.array(nka[-1]) / nK
    HK = -(nuK * np.log(nuK)).sum()
    r5.append(dict(n=n, ell=ell, K_b=Kb, n_K=nK, ln_ratio=lnPi - lnF,
                   half_n_kap3_as_written=4 / nK ** 2 + 2 * Kb * math.log(n / Kb + 1),
                   half_n_kap3_corrected=4 / nK + 2 * Kb * math.log(n / Kb + 1),
                   last_block_entropy_deficit_times_nK=nK * (math.log(3) - HK),
                   written_step_4_over_nK2=4 / nK ** 2, corrected_step_4_over_nK=4 / nK,
                   written_step_holds=bool(nK * (math.log(3) - HK) <= 4 / nK ** 2 + 1e-15),
                   final_bound_holds=bool(lnPi - lnF <= 4 / nK ** 2 + 2 * Kb * math.log(n / Kb + 1))))
res["R5"] = dict(grade="computed (log-gamma, floating point)", cases=r5)

(OUT / "recheck_constants_to.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: (v if k in ("R1",) else {kk: vv for kk, vv in v.items() if kk not in ("cases", "per_M")})
                  for k, v in res.items() if k != "master_seed"}, indent=1))
for x in res["R5"]["cases"]:
    print(x["n"], x["n_K"], round(x["last_block_entropy_deficit_times_nK"], 6), x["written_step_4_over_nK2"],
          x["corrected_step_4_over_nK"], x["written_step_holds"], x["final_bound_holds"])
for x in res["R3"]["per_M"][::5]:
    print(x)
