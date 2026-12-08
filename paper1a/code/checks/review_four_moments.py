"""review_four_moments.py -- checks for the independent check of the paragraph "A fourth moment with a logarithmic factor"
of paper1a/theory/a-sharp-universal.tex (Lemma 109 (lem:univ-log-near), Lemma 111 (lem:univ-outer-four) with Lemma 110 (lem:univ-tail-sum-four),
Lemma 112 (lem:univ-ratio-log), (T2) and (T3) of Lemma 106 (lem:univ-log-tilt), the closing proof of Proposition 44(b) (prop:universal(b)), (c)).

Purpose: look for errors; none of these numbers is part of a proof.
 (A) Exact (sympy) identities behind the arithmetic of the passages: h_n M_n = 8 e_n; sigma^2 h_n / 2 = sigma e_max/sqrt n
     (T3); B/H >= e_max iff e_n <= 1/16 at B = 1/2 and the bound exponent e_max^2/(4*2) = 2 ln n (T4 deg);
     varrho_1/sqrt d = 1 and kappa_n = 8 sqrt(ln n) in the three counts; y/(8H) = ln n/(3 C_b e_n) (Lemma 94 (lem:univ-far) at
     this level); y_n = rho lambda_n/sqrt n = 4 rho kappa_n sigma >= 16 sigma sqrt(ln n) for rho >= varrho_1/(2 sqrt d)
     (Lemma 111 (lem:univ-outer-four)); r_n n = l_n + n^(-1/2) (Lemma 112 (lem:univ-ratio-log)); the constants of Steps 3 to 5 of
     Lemma 110 (lem:univ-tail-sum-four).
 (B) Random tests of the pointwise statements of Lemma 110 (lem:univ-tail-sum-four): the split of Step 0, the containment of
     Step 3, the decomposition of Step 4 and the identity of Step 5 (each a deterministic inequality, tested on draws
     of a heavy-tailed law at small n and small levels so that the large-noise events occur).
 (C) (T3) for one law: Student t with 5 degrees of freedom scaled to variance one, truncated at M_n and centred; the
     image m_n([-h_n, h_n]) of the tilted means, by quadrature, against the interval [-sigma e_max/sqrt n,
     sigma e_max/sqrt n], at n = 10^4, 10^6, 10^8 with e_n = 1/ln n (its smallest admissible value).

Run: python paper1a/code/checks/review_four_moments.py (from the repository root). Reads nothing. Writes
paper1a/results/review-four-moments/review_four_moments.json. Master seed 20261207 (numpy default_rng([20261207, 41])).
Run time: a few seconds.
"""
import json
import math
import os
import platform
import time

import numpy as np
import sympy as sp

MASTER_SEED = 20261207
OUT = os.path.join("paper1a", "results", "review-four-moments", "review_four_moments.json")


def part_a():
    n, sigma, e, Cb, rho, l = sp.symbols("n sigma e C_b rho l", positive=True)
    L = sp.log(n)
    M = sigma * e * sp.sqrt(n) / sp.sqrt(L)
    emax = 4 * sp.sqrt(L)
    h = 2 * emax / (sigma * sp.sqrt(n))
    res = {}
    res["hM_eq_8e"] = sp.simplify(h * M - 8 * e) == 0
    res["T3_interval"] = sp.simplify(sigma**2 * h / 2 - sigma * emax / sp.sqrt(n)) == 0
    H_T4 = 2 * M / (sigma * sp.sqrt(n))
    BoverH = sp.Rational(1, 2) / H_T4
    res["T4_BH_at_e_1_16"] = sp.simplify(BoverH.subs(e, sp.Rational(1, 16)) - emax) == 0
    res["T4_exponent"] = sp.simplify(emax**2 / (4 * 2) - 2 * L) == 0
    kappa = {}
    for name, rho1, d in (("C1", 1, 1), ("C2", 1, 1), ("C3", sp.sqrt(2), 2)):
        Ck = 64 * d / rho1**2
        kappa[name] = bool(sp.simplify(sp.sqrt(Ck * L) - 8 * sp.sqrt(L)) == 0 and sp.simplify(rho1 / sp.sqrt(d) - 1) == 0)
    res["kappa_and_rho1_over_sqrtd"] = kappa
    Mhat = 3 * M / sigma
    Hfar = Cb * Mhat / sp.sqrt(n)
    y = 8 * sp.sqrt(L)
    res["far_y_over_8H"] = sp.simplify(y / (8 * Hfar) - L / (3 * Cb * e)) == 0
    kap = 8 * sp.sqrt(L)
    lam = 4 * kap * sigma * sp.sqrt(n)
    yn = rho * lam / sp.sqrt(n)
    res["outer_yn"] = sp.simplify(yn - 4 * rho * kap * sigma) == 0
    res["outer_yn_at_rho_min"] = sp.simplify(yn.subs(rho, sp.Rational(1, 2)) - 16 * sigma * sp.sqrt(L)) == 0
    rn = l / n + n ** sp.Rational(-3, 2)
    res["ratio_rn_n"] = sp.simplify(rn * n - (l + n ** sp.Rational(-1, 2))) == 0
    m4, yy = sp.symbols("m_4 y", positive=True)
    ybar = sigma * sp.sqrt(n) / (4 * Cb * sp.sqrt(L))
    step3b = 2 * sigma * n**2 / 2 * m4**2 / ybar**8
    res["step3_last"] = sp.simplify(step3b - sigma * m4**2 * (4 * Cb) ** 8 * L**4 / (sigma**8 * n**2)) == 0
    step4b = Cb * m4**2 * n ** sp.Rational(3, 2) / ybar**7
    res["step4_last"] = sp.simplify(step4b - Cb * m4**2 * (4 * Cb) ** 7 * L ** sp.Rational(7, 2) / (sigma**7 * n**2)) == 0
    step5 = sp.sqrt(n) * m4 / ybar**3
    res["step5"] = sp.simplify(step5 - m4 * (4 * Cb) ** 3 * L ** sp.Rational(3, 2) / (sigma**3 * n)) == 0
    x = yy * sp.sqrt(n) / (2 * Cb)
    s4 = n * (Cb / sp.sqrt(n)) / x**3
    res["step4_first"] = sp.simplify(s4 - (2 * Cb) ** 4 / (2 * yy**3 * n)) == 0
    s3 = 2 * sigma * n / x**4
    res["step3_first"] = sp.simplify(s3 - 2 * sigma * (2 * Cb) ** 4 / (yy**4 * n)) == 0
    H = 2 * Cb * ybar / sp.sqrt(n)
    res["H_value"] = sp.simplify(H - sigma / (2 * sp.sqrt(L))) == 0
    res["step2_exps"] = bool(sp.simplify((8 * sigma * sp.sqrt(L)) / (4 * H) - 4 * L) == 0)
    res["step5_exps"] = bool(sp.simplify((16 * sigma * sp.sqrt(L)) / (16 * H) - 2 * L) == 0)

    def flat(v):
        return all(flat(w) for w in v.values()) if isinstance(v, dict) else bool(v)
    return {"all_hold": flat(res), "items": {k: (v if isinstance(v, dict) else bool(v)) for k, v in res.items()}}


def part_b(rng):
    out = []
    for n in (8, 16, 32):
        c = np.array([1.0, -1.0] * (n // 2)) / math.sqrt(n)
        Cb = 1.0
        viol = {"step0": 0, "step3": 0, "step4": 0, "step5": 0}
        draws = 20000
        for _ in range(draws):
            eps = rng.standard_t(3, size=n) * 3.0
            ybar = 1.5
            y = float(rng.uniform(0.5, 6.0))
            small = np.abs(eps) <= ybar
            Yl = float(np.sum(c * eps * small))
            w = np.abs(c) * np.abs(eps) * (~small)
            W = float(w.sum())
            Y = float(np.sum(c * eps))
            lhs = abs(Y) * (abs(Y) > y)
            rhs = abs(Yl) * (abs(Yl) > y / 2) + abs(Yl) * (W > y / 2) + W * (W > y / 2) + W * (abs(Yl) > y / 2)
            if lhs > rhs + 1e-12:
                viol["step0"] += 1
            if W > y / 2:
                x = y * math.sqrt(n) / (2 * Cb)
                big = np.abs(eps) > ybar
                if not (np.any(np.abs(eps) > x) or big.sum() >= 2):
                    viol["step3"] += 1
            l4 = W * (W > y / 2)
            r4 = 0.0
            for i in range(n):
                Wmi = W - w[i]
                r4 += w[i] * (w[i] > y / 2) + w[i] * (Wmi > 0)
            if l4 > r4 + 1e-12:
                viol["step4"] += 1
            for i in range(n):
                if w[i] > 0:
                    Ymi = Yl - c[i] * eps[i] * small[i]
                    if (abs(Yl) > y / 2) != (abs(Ymi) > y / 2):
                        viol["step5"] += 1
        out.append({"n": n, "draws": draws, "violations": viol})
    return out


def part_c():
    from math import gamma, pi
    nu = 5.0
    scale = math.sqrt((nu - 2) / nu)
    sigma = 1.0

    def dens(x):
        t = x / scale
        return gamma((nu + 1) / 2) / (math.sqrt(nu * pi) * gamma(nu / 2)) * (1 + t * t / nu) ** (-(nu + 1) / 2) / scale

    rows = []
    for k in (4, 6, 8):
        n = 10.0**k
        L = math.log(n)
        e = 1 / L
        M = sigma * e * math.sqrt(n / L)
        emax = 4 * math.sqrt(L)
        hn = 2 * emax / (sigma * math.sqrt(n))
        xs = np.linspace(-M, M, 400001)
        f = np.array([dens(v) for v in xs[::100]])
        xs2 = xs[::100]
        f = f / np.trapezoid(f, xs2)
        mn = np.trapezoid(xs2 * f, xs2)
        y = xs2 - mn

        def mean_h(h):
            wts = f * np.exp(h * y)
            return float(np.trapezoid(y * wts, xs2) / np.trapezoid(wts, xs2))

        lo, hi = mean_h(-hn), mean_h(hn)
        target = sigma * emax / math.sqrt(n)
        rows.append({"n": n, "M_n": M, "h_n": hn, "m(-h_n)": lo, "m(h_n)": hi, "target": target,
                     "contains": bool(lo <= -target and hi >= target), "ratio_hi_over_target": hi / target})
    return rows


def main():
    t0 = time.time()
    rng = np.random.default_rng([MASTER_SEED, 41])
    rec = {"master_seed": MASTER_SEED, "rng": "default_rng([20261207, 41])", "A": part_a(), "B": part_b(rng), "C": part_c()}
    rec["python"] = platform.python_version()
    rec["numpy"] = np.__version__
    rec["sympy"] = sp.__version__
    rec["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
