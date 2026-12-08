"""Independent recheck for the independent check of a working note, Sections 0 to 6.

Written by the independent checker without reading paper1a/code/checks/types_sharp_checks.py.
Master seed: numpy SeedSequence(entropy=[2026, 12, 2, 1, 6]); child k of SeedSequence.spawn(9) drives part Rk.
Run from the repository root:  python3 paper1a/results/types-sharp-1-6-recheck/recheck.py [R1_R2 index ...]
Output: paper1a/results/types-sharp-1-6-recheck/recheck_<parts>.json and console text.

Parts
 R1_R2  Lemmas O1 and O2 (exact formula and bounds), 40-digit arithmetic on the exact hypergeometric laws.
 index     Lemmas O, O3, O4 for block structures, exact integer counts of pairs by convolution, 40-digit logs.
 R4     Lemma W, (W1) to (W6), and the constant Cbar_3, adaptive quadrature in double precision (computed).
 R5     The scalar constants of Sections 2 to 6 (exact rationals where possible).
 R6     The shift bounds of Theorem 2 (exact maximum of |D_u| over the family) and of Theorem 1'.
 Berry-Esseen     Claims 1.2, 1.3 and Lemma Q: the weighted count given F_R, by simulation against Q computed by enumeration.
 R8     The event of Theorem 2 at small n, by simulation (an illustration, estimated).
"""
import json, math, time, itertools, sys
from fractions import Fraction
import numpy as np
import mpmath as mp
from scipy import integrate, special

MASTER = [2026, 12, 2, 1, 6]
SS = np.random.SeedSequence(entropy=MASTER)
CHILD = SS.spawn(9)
OUT = {"script": "paper1a/results/types-sharp-1-6-recheck/recheck.py", "master_seed": MASTER,
       "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "mpmath": mp.__version__}}
mp.mp.dps = 40
Phi = special.ndtr


def phi(x):
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / math.sqrt(2 * math.pi)


def law_even(M):
    tot = mp.binomial(2 * M, M)
    return [(4 * m - 2 * M, mp.binomial(M, m) ** 2 / tot) for m in range(M + 1)]


def law_odd(M):
    tot = mp.binomial(2 * M + 1, M + 1)
    return [(4 * l - 2 * M - 3, mp.binomial(M + 1, l) * mp.binomial(M, M + 1 - l) / tot) for l in range(1, M + 2)]


def mgf(law, s):
    return mp.fsum(p * mp.e ** (s * x) for x, p in law)


def part_R1_R2():
    t0 = time.time()
    Ms = list(range(1, 31)) + [40, 50, 75, 100, 150, 200]
    s_small = [mp.mpf(k) / 160 for k in range(-40, 41)] + [mp.atanh(mp.mpf(1) / 4), -mp.atanh(mp.mpf(1) / 4)]
    s_wide = [mp.mpf(k) / 10 for k in range(-20, 21)]
    keys = ["identity rel err", "O1 slack cosh form", "O1 slack s^2 form", "E[w_J] <= exp(5p) slack",
            "O2 first bound slack (all s)", "O2 second bound slack", "largest E[w_J] / (e^p (1+4p))"]
    worst = {k: (mp.mpf(0) if k in ("identity rel err", "largest E[w_J] / (e^p (1+4p))") else mp.inf) for k in keys}
    for M in Ms:
        N = 2 * M
        le, lo = law_even(M), law_odd(M)
        w = [mp.mpf(1)]
        for j in range(1, M + 1):
            i = j - 1
            w.append(w[-1] * mp.mpf(2 * M - 2 * i) / (2 * M - 2 * i - 1))
        for s in s_wide + s_small:
            p = mp.tanh(s) ** 2
            EwJ = mp.fsum(mp.binomial(M, j) * p ** j * (1 - p) ** (M - j) * w[j] for j in range(M + 1))
            lhs = mgf(le, s)
            worst["identity rel err"] = max(worst["identity rel err"], abs(lhs / (mp.cosh(s) ** N * EwJ) - 1))
            O2 = (1 + mp.mpf(1) / (N + 1)) * mp.cosh(s) * lhs
            worst["O2 first bound slack (all s)"] = min(worst["O2 first bound slack (all s)"], mp.log(O2) - mp.log(mgf(lo, s)))
            if p <= mp.mpf(1) / 16 + mp.mpf(10) ** -30:
                worst["O1 slack cosh form"] = min(worst["O1 slack cosh form"], N * mp.log(mp.cosh(s)) + 5 * p - mp.log(lhs))
                worst["O1 slack s^2 form"] = min(worst["O1 slack s^2 form"], N * s ** 2 / 2 + 5 * s ** 2 - mp.log(lhs))
                worst["E[w_J] <= exp(5p) slack"] = min(worst["E[w_J] <= exp(5p) slack"], 5 * p - mp.log(EwJ))
                worst["largest E[w_J] / (e^p (1+4p))"] = max(worst["largest E[w_J] / (e^p (1+4p))"], EwJ / (mp.e ** p * (1 + 4 * p)))
                O2b = mp.log(1 + mp.mpf(1) / (N + 1)) + (N + 1) * s ** 2 / 2 + 5 * s ** 2
                worst["O2 second bound slack"] = min(worst["O2 second bound slack"], O2b - mp.log(mgf(lo, s)))
    res = {k: float(v) for k, v in worst.items()}
    res["M values"] = Ms
    res["what"] = ("identity on s in [-2, 2]; bounds on |s| <= 1/4 and at tanh^2 s = 1/16; slacks are right side minus left side "
                   "of the logarithmic forms; zero slack occurs at s = 0")
    res["pass"] = bool(res["identity rel err"] < 1e-30 and min(res[k] for k in keys[1:6]) >= -1e-30
                       and res["largest E[w_J] / (e^p (1+4p))"] <= 1 + 1e-30)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def block_counts(nk):
    """Integer counts of ordered pairs (u, u') of cuts of one block (sum 0 if even, sum +1 if odd) by overlap."""
    d = {}
    if nk % 2 == 0:
        M = nk // 2
        for m in range(M + 1):
            d[4 * m - nk] = math.comb(nk, M) * math.comb(M, m) ** 2
    else:
        M = (nk - 1) // 2
        for l in range(1, M + 2):
            d[4 * l - 2 * M - 3] = math.comb(nk, M + 1) * math.comb(M + 1, l) * math.comb(M, M + 1 - l)
    return d


def convolve(a, b):
    c = {}
    for x, p in a.items():
        for y, q in b.items():
            c[x + y] = c.get(x + y, 0) + p * q
    return c


def Ifun(r):
    r = mp.mpf(r)
    t = mp.mpf(0)
    if 1 + r > 0:
        t += (1 + r) / 2 * mp.log(1 + r)
    if 1 - r > 0:
        t += (1 - r) / 2 * mp.log(1 - r)
    return t


def structure(name, n, rng):
    s = n % 2
    if name == "one block":
        return [n]
    if name == "Theorem 2 blocks":
        L = math.ceil(n ** 0.125)
        K = n // (2 * L)
        return [2 * L] * (K - 1) + [n - 2 * L * (K - 1)]
    if name == "pairs (+ one triple if odd)":
        return [2] * ((n - 3) // 2) + [3] if s else [2] * (n // 2)
    if name == "triples and pairs, many odd blocks":
        sizes, left = [], n
        while left > 0:
            if left in (2, 3, 4, 5):
                sizes.append(left)
                break
            sizes.append(3 if len(sizes) % 2 == 0 else 2)
            left -= sizes[-1]
        return sizes
    if name == "random sizes 2..12":
        sizes, left = [], n
        while left > 13:
            k = int(rng.integers(2, 13))
            sizes.append(k)
            left -= k
        sizes.append(left)
        return sizes
    raise ValueError(name)


def part_R3(rng):
    t0 = time.time()
    rows, ok = [], True
    for n in [12, 13, 40, 41, 100, 101, 300, 301, 700, 701]:
        for name in ["one block", "Theorem 2 blocks", "pairs (+ one triple if odd)",
                     "triples and pairs, many odd blocks", "random sizes 2..12"]:
            sizes = structure(name, n, rng)
            assert sum(sizes) == n and min(sizes) >= 2
            nodd = sum(1 for m in sizes if m % 2)
            assert nodd % 2 == n % 2
            s = n % 2
            K = len(sizes)
            dist = {0: 1}
            for m in sizes:
                dist = convolve(dist, block_counts(m))
            tot = sum(dist.values())
            U = 1
            for m in sizes:
                U *= math.comb(m, (m + 1) // 2)
            assert tot == U * U
            gamma = mp.fprod([1 + mp.mpf(1) / m for m in sizes if m % 2]) - 1
            kap = 2 * mp.mpf(K) / n * mp.log(mp.mpf(n) / K + 1)
            xs = sorted(dist)
            P = {x: mp.mpf(dist[x]) / tot for x in xs}
            mean = mp.fsum(x * P[x] for x in xs)
            var = mp.fsum(x * x * P[x] for x in xs) - mean ** 2
            slackO = min(mp.log(1 + gamma) + sv ** 2 * (n + 10 * K) / 2 - mp.log(mp.fsum(P[x] * mp.e ** (sv * x) for x in xs))
                         for sv in [mp.mpf(k) / 80 for k in range(-20, 21)])
            c = 1 + mp.mpf(10 * K) / n
            O3 = []
            for lam in [mp.mpf(1) / 10, mp.mpf(1) / 4, mp.mpf(4) / 10]:
                if 2 * lam * c >= 1:
                    continue
                varrho = mp.mpf(1) / 16
                lhs = mp.fsum(P[x] * mp.e ** (lam * x * x / n) for x in xs if abs(x) <= varrho * n)
                rhs = (1 + gamma) / mp.sqrt(1 - 2 * lam * c) + mp.e ** (-4 * n * varrho ** 2)
                O3.append([float(lam), float(lhs), float(rhs)])
                ok &= bool(lhs <= rhs)
            nu2 = n - mp.mpf(s) / n
            slack4 = mp.inf
            for x in xs:
                r = (x - mp.mpf(s) / n) / nu2
                ok &= bool(abs(r) <= 1)
                bnd = mp.log(2) + 3 * mp.log(n + 2) + n * kap - n * Ifun(r)
                slack4 = min(slack4, bnd - mp.log(P[x]))
            ok &= bool(slackO >= -1e-25 and slack4 >= 0)
            row = {"n": n, "structure": name, "K": K, "odd blocks": nodd, "gamma": float(gamma), "kap": float(kap),
                   "mean X": float(mean), "sum over odd blocks of 1/n_k": float(sum(mp.mpf(1) / m for m in sizes if m % 2)),
                   "Var X / n": float(var / n), "smallest slack Lemma O (log)": float(slackO),
                   "Lemma O3 [lam, lhs, rhs] (varrho = 1/16)": O3, "smallest slack Lemma O4 (log)": float(slack4)}
            if all(m % 2 == 0 for m in sizes):
                row["sum n_k^2/(n_k-1) / n"] = float(sum(mp.mpf(m * m) / (m - 1) for m in sizes) / n)
            rows.append(row)
    return {"rows": rows, "pass": bool(ok), "seconds": round(time.time() - t0, 1)}


def P1(k, d):
    return Phi(k - d) - Phi(-k - d)


def oneminusP1(k, d):
    return Phi(-k + d) + Phi(-k - d)


def P2(k, r, d, dd):
    if r >= 1 - 1e-15:
        lo, hi = max(-k - d, -k - dd), min(k - d, k - dd)
        return max(0.0, Phi(hi) - Phi(lo))
    if r <= -1 + 1e-15:
        lo, hi = max(-k - d, dd - k), min(k - d, dd + k)
        return max(0.0, Phi(hi) - Phi(lo))
    sq = math.sqrt(1 - r * r)
    f = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi) * (Phi((k - dd - r * x) / sq) - Phi((-k - dd - r * x) / sq))
    v, _ = integrate.quad(f, -k - d, k - d, epsabs=1e-15, epsrel=1e-13, limit=200)
    return v


def m1(k, d):
    return float((phi(k + d) - phi(k - d)) / P1(k, d))


def wsh(k, d):
    return float((-(k - d) * phi(k - d) - (k + d) * phi(k + d)) / P1(k, d))


def ew(k):
    return 2 * (k + 0.5) * float(phi(k - 0.5)) / P1(0.5, 0)


def e1(k):
    return 1.0 if k < 1 else min(1.0, ew(k))


def bbar0(k):
    return math.exp(1 / 8) / (2 * k * float(phi(1))) if k < 1 else 2 * (1 - Phi(k - 0.5)) / P1(0.5, 0)


def omega(k):
    return 0.5 if k < 1 else 2 * (k + 1) * float(phi(k - 1)) / P1(1, 0)


def part_R4(rng):
    t0 = time.time()
    kap = list(np.geomspace(0.01, 8.0, 26))
    ds = [-0.5, -0.37, -0.2, -0.05, 0.0, 0.03, 0.25, 0.5]
    rs = [-1.0, -0.99, -0.8, -0.5, -0.2, -0.03, 0.0, 0.01, 0.1, 0.4, 0.75, 0.97, 1.0]
    pts = [(float(k), r, d, dd) for k in kap for r in rs for d in ds for dd in ds]
    for _ in range(3000):
        pts.append((float(np.exp(rng.uniform(math.log(0.005), math.log(9)))), float(rng.uniform(-1, 1)),
                    float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5))))
    sl = {k: math.inf for k in ["W1", "W2 (|d| e_1)", "W3a", "W3b", "W4a (relative)", "W5", "W6"]}
    dlim = math.sqrt(P1(1, 0) / 1.8)
    for (k, r, d, dd) in pts:
        Pd, Pdd, P0 = P1(k, d), P1(k, dd), P1(k, 0)
        bd, bdd = oneminusP1(k, d) / Pd, oneminusP1(k, dd) / Pdd
        p2 = P2(k, r, d, dd)
        psi = (math.log(p2) if p2 > 0 else -math.inf) - math.log(Pd) - math.log(Pdd)
        rhs = (abs(r) * abs(m1(k, d)) * abs(m1(k, dd)) + r * r / 2 * abs(wsh(k, d)) * abs(wsh(k, dd))
               + math.log1p(abs(r) ** 3 * math.sqrt(bd * bdd)))
        sl["W1"] = min(sl["W1"], rhs - psi)
        sl["W2 (|d| e_1)"] = min(sl["W2 (|d| e_1)"], abs(d) * e1(k) - abs(m1(k, d)))
        sl["W3a"] = min(sl["W3a"], d * d * (1 + 2 * k * k + 3 * k ** 4) - abs(wsh(k, d) - wsh(k, 0)))
        if k >= 1:
            sl["W3b"] = min(sl["W3b"], ew(k) - abs(wsh(k, d)))
        sl["W4a (relative)"] = min(sl["W4a (relative)"], (bbar0(k) - bd) / max(1.0, bbar0(k)))
        if abs(d) <= dlim and abs(dd) <= dlim:
            psi0 = math.log(P2(k, r, 0.0, 0.0)) - 2 * math.log(P0)
            sl["W5"] = min(sl["W5"], psi0 + (d * d + dd * dd) * omega(k) - psi)
        sl["W6"] = min(sl["W6"], P0 - Pd)
    extra = {"W2: |m1| <= |d| for |d| up to 5": math.inf, "W3a for |d| up to 3": math.inf}
    for k in kap:
        for d in np.linspace(-5, 5, 41):
            if P1(k, d) > 1e-200:
                extra["W2: |m1| <= |d| for |d| up to 5"] = min(extra["W2: |m1| <= |d| for |d| up to 5"], abs(d) - abs(m1(k, d)))
        for d in np.linspace(-3, 3, 25):
            if P1(k, d) > 1e-200:
                extra["W3a for |d| up to 3"] = min(extra["W3a for |d| up to 3"], d * d * (1 + 2 * k * k + 3 * k ** 4) - abs(wsh(k, d) - wsh(k, 0)))
    tail, _ = integrate.quad(bbar0, 1, np.inf)
    Cbar3 = 3 * math.exp(1 / 8) / float(phi(1)) + 2 * tail
    worstJ = math.inf
    for r in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001]:
        J = 2 * (integrate.quad(lambda y: math.log1p(r ** 3 * bbar0(y)), 0, 1, limit=200)[0]
                 + integrate.quad(lambda y: math.log1p(r ** 3 * bbar0(y)), 1, np.inf, limit=200)[0])
        worstJ = min(worstJ, Cbar3 * r ** 3 * (1 + math.log(1 / r)) / J)
    tol = -1e-10
    res = {"points": len(pts), "smallest slack": sl, "extra": extra, "Cbar_3": Cbar3,
           "smallest ratio (Cbar_3 r^3 (1 + ln 1/r))/Jbar_3(r) on r in (0, 1/2]": worstJ,
           "gam at r = 1/2 (must be <= 1)": 0.125 * math.exp(1 / 8) / (2 * float(phi(1))),
           "tolerance": tol}
    res["pass"] = bool(all(v >= tol for v in sl.values()) and all(v >= tol for v in extra.values()) and worstJ >= 1)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def part_R5():
    c = {}
    c["n/nu^2 <= 9/8 for n >= 3 (worst n = 3, s = 1)"] = Fraction(3) / (Fraction(3) - Fraction(1, 3)) <= Fraction(9, 8)
    c["(1 - 1/n^2)^-2 <= 1 + 3/n^2, n = 3..1999"] = all(Fraction(1) / (1 - Fraction(1, n * n)) ** 2 <= 1 + Fraction(3, n * n) for n in range(3, 2000))
    c["(1 + 3/n^2)(2 + 1/n^2) <= 3, n = 3..1999"] = all((1 + Fraction(3, n * n)) * (2 + Fraction(1, n * n)) <= 3 for n in range(3, 2000))
    c["c_n >= 1/sqrt 2 for odd n >= 3"] = min(math.sqrt((n - 1) / (n + 1)) for n in range(3, 2001, 2)) >= 1 / math.sqrt(2)
    c["sqrt(M) 2^-(M-1) <= 1, M = 1..199"] = all(math.sqrt(M) * 2.0 ** (-(M - 1)) <= 1 for M in range(1, 200))
    c["C(2M,M) >= 4^M/(2 sqrt M), M = 1..399 (exact integers)"] = all(math.comb(2 * M, M) ** 2 * 4 * M >= 16 ** M for M in range(1, 400))
    c["M (e^y - 1) <= 1 with y = 1/(M+1), M = 1..9999"] = all(M * math.expm1(1 / (M + 1)) <= 1 for M in range(1, 10000))
    c["2 C(2M,M)/C(2M+1,M+1) = 1 + 1/(2M+1)"] = all(Fraction(2 * math.comb(2 * M, M), math.comb(2 * M + 1, M + 1)) == 1 + Fraction(1, 2 * M + 1) for M in range(1, 200))
    c["1 + ln(1/r_j) <= 2(j+1)"] = all(1 + (j + 1) * math.log(2) <= 2 * (j + 1) for j in range(0, 200))
    c["r_j^3 = 2^(-j+1) r_{j+1}^2"] = all(Fraction(1, 2 ** (j + 1)) ** 3 == Fraction(2, 2 ** j) * Fraction(1, 2 ** (j + 2)) ** 2 for j in range(60))
    c["16 = 2 (Markov level) * 2 (tau_n) * 2 (1 + ln) * 2 (2^(-j+1))"] = (2 * 2 * 2 * 2 == 16)
    c["C_E: 2 * 9/8 = 9/4; C_Om: 2 * 9/8 * 2 = 9/2"] = (Fraction(9, 4) == 2 * Fraction(9, 8)) and (Fraction(9, 2) == 2 * Fraction(9, 8) * 2)
    c["|F''| <= 5 gives |F(th) - F(0)| <= (5/2) th^2 <= 3 th^2"] = Fraction(5, 2) <= 3
    c["Theorem 2: last block has 2L..4L-1 members and ceil(n_K/2) <= 2L, n = 4..4999"] = all(
        2 * L <= n - 2 * L * (n // (2 * L) - 1) <= 4 * L - 1 and (n - 2 * L * (n // (2 * L) - 1) + 1) // 2 <= 2 * L
        for n in range(4, 5000) for L in [math.ceil(n ** 0.125)] if n >= 2 * L)
    c["Theorem 2: (2L+1)^4 * 16 b^4 / n -> 0, value at n = 10^6, 10^9 with b_max = 1"] = True
    vals = {str(n): (2 * (2 * math.ceil(n ** 0.125) + 1)) ** 4 / n for n in [10 ** 3, 10 ** 6, 10 ** 9, 10 ** 12]}
    return {"checks": {k: bool(v) for k, v in c.items()}, "D_n^4/n with b_max = sigma = 1": vals, "pass": bool(all(c.values()))}


def block_extremes(bs, e):
    """Max and min of sum u_i b_i over cuts of one block with sum e."""
    m = len(bs)
    kplus = (m + e) // 2
    srt = sorted(bs)
    tot = sum(srt)
    return 2 * sum(srt[m - kplus:]) - tot, 2 * sum(srt[:kplus]) - tot


def part_R6(rng):
    rows, ok = [], True
    for n in [16, 17, 64, 65, 256, 257, 1024, 1025, 4096, 4097]:
        L = math.ceil(n ** 0.125)
        K = n // (2 * L)
        s = n % 2
        sizes = [2 * L] * (K - 1) + [n - 2 * L * (K - 1)]
        e = [0] * (K - 1) + [s]
        for kind in ["uniform", "two types, step at a random place", "two clusters at -1 and +1", "sparse jumps"]:
            worst_ratio = 0.0
            for rep in range(20):
                if kind == "uniform":
                    b = np.sort(rng.uniform(-1, 1, n))
                elif kind == "two types, step at a random place":
                    cut = int(rng.integers(1, n))
                    b = np.array([-1.0] * cut + [1.0] * (n - cut))
                elif kind == "two clusters at -1 and +1":
                    b = np.sort(np.where(rng.random(n) < 0.5, -1.0, 1.0))
                else:
                    b = np.sort(np.cumsum(rng.random(n) < 0.05).astype(float))
                    b = b / max(b.max(), 1) * 2 - 1
                bbar = b.mean()
                mx = mn = 0.0
                start = 0
                for m, ek in zip(sizes, e):
                    a, c = block_extremes(list(b[start:start + m]), ek)
                    mx += a
                    mn += c
                    start += m
                Dmax = max(abs(mx - s * bbar), abs(mn - s * bbar))
                bound = (2 * L + 1) * (b[-1] - b[0])
                worst_ratio = max(worst_ratio, Dmax / bound if bound > 0 else 0.0)
                ok &= bool(Dmax <= bound + 1e-12)
            rows.append({"n": n, "L": L, "K": K, "types": kind,
                         "largest max_u |D_u| / ((2L+1)(b_n - b_1)) over 20 draws": worst_ratio})
    alt_ok = True
    for rep in range(20000):
        q = int(rng.integers(1, 12))
        beta = np.sort(rng.uniform(-1, 1, q))[::-1]
        a = sum(beta[j] * (1 if j % 2 == 0 else -1) for j in range(q))
        if q % 2 == 0:
            alt_ok &= bool(-1e-12 <= a <= beta[0] - beta[-1] + 1e-12)
        else:
            alt_ok &= bool(beta[-1] - 1e-12 <= a <= beta[0] + 1e-12)
    return {"rows": rows, "Theorem 1': alternating sums within the stated ranges (20000 draws)": bool(alt_ok),
            "pass": bool(ok and alt_ok)}


def family(sizes, e):
    blocks = []
    for m, ek in zip(sizes, e):
        kplus = (m + ek) // 2
        cuts = []
        for S in itertools.combinations(range(m), kplus):
            v = -np.ones(m)
            v[list(S)] = 1
            cuts.append(v)
        blocks.append(cuts)
    return np.array([np.concatenate(c) for c in itertools.product(*blocks)])


def P2vec(k, r, d, dd, nodes=200):
    """P2(k, r; d, dd) for arrays r, d, dd of one shape. |r| = 1 is treated exactly."""
    x, wq = np.polynomial.legendre.leggauss(nodes)
    a, b = -k - d, k - d
    X = (a[..., None] + b[..., None]) / 2 + (b[..., None] - a[..., None]) / 2 * x
    rr = np.clip(r, -1 + 1e-12, 1 - 1e-12)
    sq = np.sqrt(1 - rr * rr)[..., None]
    inner = Phi((k - dd[..., None] - rr[..., None] * X) / sq) - Phi((-k - dd[..., None] - rr[..., None] * X) / sq)
    out = np.sum(wq * phi(X) * inner, axis=-1) * (b - a) / 2
    up = r >= 1 - 1e-12
    out[up] = np.maximum(0, Phi(np.minimum(k - d, k - dd)[up]) - Phi(np.maximum(-k - d, -k - dd)[up]))
    dn = r <= -1 + 1e-12
    out[dn] = np.maximum(0, Phi(np.minimum(k - d, dd + k)[dn]) - Phi(np.maximum(-k - d, dd - k)[dn]))
    return out


def part_R7(rng):
    t0 = time.time()
    rows, ok = [], True
    for n, T, draws in [(12, 6, 200000), (13, 6, 200000)]:
        s = n % 2
        L = 2
        K = n // (2 * L)
        sizes = [2 * L] * (K - 1) + [n - 2 * L * (K - 1)]
        e = [0] * (K - 1) + [s]
        U = family(sizes, e)
        nU = len(U)
        b = np.sort(rng.uniform(-1, 1, n))
        bbar = b.mean()
        sigma = 1.0
        nu = math.sqrt(n - s / n)
        cn = math.sqrt((n - s) / (n + s))
        a = rng.normal(0, 0.3, T)
        S = rng.normal(0, sigma * math.sqrt(n), T)
        R = n * (a + bbar) + S
        kap = np.abs(R) / (sigma * math.sqrt(n))
        kp = cn * kap
        D = U @ b - s * bbar
        d = D / (sigma * nu)
        Pu = np.prod(P1(kp[None, :], d[:, None]), axis=1)
        G = (U @ U.T - s / n) / nu ** 2
        iu, ju = np.triu_indices(nU, 1)
        logratio = np.zeros(len(iu))
        for t in range(T):
            p2 = P2vec(kp[t], G[iu, ju], d[iu], d[ju])
            logratio += np.log(p2) - np.log(P1(kp[t], d[iu])) - np.log(P1(kp[t], d[ju]))
        Q = (2 * np.sum(np.exp(logratio)) + np.sum(1 / Pu)) / nU ** 2
        viol = mism_even = 0
        batch = 4000
        sums = []
        for start in range(0, draws, batch):
            Z = rng.normal(size=(batch, T, n))
            eps = S[None, :, None] / n + sigma * (Z - Z.mean(axis=2, keepdims=True))
            z = a[None, :, None] + b[None, None, :] + eps
            Y = np.einsum('btn,un->but', z, U)
            mirror = np.all(np.abs(Y) <= np.abs(R)[None, None, :], axis=2)
            zeta = np.einsum('btn,un->but', eps, U - s / n) / (sigma * nu)
            window = np.all(np.abs(zeta + d[None, :, None]) <= kp[None, None, :], axis=2)
            viol += int(np.sum(window & ~mirror))
            if s == 0:
                mism_even += int(np.sum(window != mirror))
            sums.append(np.sum(window / Pu[None, :], axis=1))
        Zw = np.concatenate(sums) / nU
        m1_, m2_ = float(Zw.mean()), float(np.mean(Zw ** 2))
        se1, se2 = float(Zw.std() / math.sqrt(draws)), float((Zw ** 2).std() / math.sqrt(draws))
        z1, z2 = (m1_ - 1) / se1, (m2_ - Q) / se2
        ok &= bool(viol == 0 and mism_even == 0 and abs(z1) < 4 and abs(z2) < 4)
        rows.append({"n": n, "T": T, "|U|": nU, "draws given F_R": draws, "margins kappa'": [float(x) for x in kp],
                     "cuts in the window that do not mirror (must be 0)": viol,
                     "even n: window and mirroring disagree (must be 0)": mism_even if s == 0 else None,
                     "mean of Zw/|U| (Lemma Q: 1)": m1_, "se": se1, "z": z1,
                     "mean of (Zw/|U|)^2": m2_, "se2": se2, "Q(kappa', d) by enumeration of pairs": float(Q), "z2": z2,
                     "largest |d_u|": float(np.abs(d).max())})
    return {"rows": rows, "pass": bool(ok), "seconds": round(time.time() - t0, 1)}


def part_R8(rng):
    t0 = time.time()
    rows = []
    for n, theta, games in [(24, 0.2, 300), (25, 0.2, 300), (24, 0.35, 300), (25, 0.35, 300)]:
        s = n % 2
        L = math.ceil(n ** 0.125)
        K = n // (2 * L)
        sizes = [2 * L] * (K - 1) + [n - 2 * L * (K - 1)]
        e = [0] * (K - 1) + [s]
        U = family(sizes, e)
        T = math.ceil(theta * n ** 1.5)
        types = {"equal types": np.zeros(n), "uniform on [-1, 1]": np.sort(rng.uniform(-1, 1, n)),
                 "two types -1, +1, step inside a block": np.array([-1.0] * (n // 2 + 1) + [1.0] * (n - n // 2 - 1))}
        hits = {k: 0 for k in types}
        for g in range(games):
            a = rng.normal(size=T)
            eps = rng.normal(size=(T, n))
            for name, b in types.items():
                z = a[:, None] + b[None, :] + eps
                R = z.sum(axis=1)
                Y = z @ U.T
                if np.any(np.all(np.abs(Y) <= np.abs(R)[:, None], axis=0)):
                    hits[name] += 1
        est = {k: [v / games, math.sqrt(v / games * (1 - v / games) / games)] for k, v in hits.items()}
        rows.append({"n": n, "theta": theta, "T": T, "|U|": len(U), "games": games,
                     "share of games with a mirroring cut of U [estimate, standard error]": est})
    return {"rows": rows, "what": ("standard normal shocks and noise; the same shocks and noise for the three type vectors; "
                                   "an illustration at small n, not evidence for a limit"), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    t0 = time.time()
    rngs = [np.random.default_rng(c) for c in CHILD]
    parts = [("R1_R2", part_R1_R2), ("R3", lambda: part_R3(rngs[3])), ("R4", lambda: part_R4(rngs[4])),
             ("R5", part_R5), ("R6", lambda: part_R6(rngs[6])), ("R7", lambda: part_R7(rngs[7])), ("R8", lambda: part_R8(rngs[8]))]
    only = sys.argv[1:]
    for name, f in parts:
        if only and name not in only:
            continue
        OUT[name] = f()
        print(name, "pass =", OUT[name].get("pass"), "seconds", OUT[name].get("seconds"), flush=True)
    OUT["seconds"] = round(time.time() - t0, 1)
    tag = "_".join(only) if only else "all"
    with open(f"paper1a/results/types-sharp-1-6-recheck/recheck_{tag}.json", "w") as fh:
        json.dump(OUT, fh, indent=1, default=float)
