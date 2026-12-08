"""recheck.py: independent recheck, by the independent checker, of a working note

Written for the independent check a working note. Own code; it does not
import or read the author's script. It reads the author's record only in part replica, to compare the numbers the note
prints with the record.

Run from paper1a:   python results/mirror-odd-variances-recheck/recheck.py
Writes results/mirror-odd-variances-recheck/recheck.json.

Master seed: the integer tuple (2026, 12, 2, 7). Part k draws from numpy.random.default_rng([2026, 12, 2, 7, k]),
and cell j of part k from default_rng([2026, 12, 2, 7, k, j]). No hash() of a string.

Parts:
  R1  certified constants (exact rationals, mpmath interval arithmetic): every numerical factor of Claims H2, H4, H8,
      H9, G6, G7, G8 and of Section 0 (c/3, c/sqrt 3, 0.151, 0.146, the Lambda_0' coefficients).
  R2  exact rational algebra: the decompositions of Claims H1 and G1, pi = eta + c, rho = rho° + c, Var e_t, the
      parallelogram identity of Claim G5 place 6, on random instances (Fractions).
  index  Claims H4 (i)-(iv) and H5 (a), (b): random and adversarial markets (c_t and |eta| at 1/4), exact normal and
      bivariate normal probabilities by adaptive quadrature (scipy.integrate.quad), worst cases redone in mpmath.
  R4  Claim H7: exact enumeration over U x U, with weights scaled to the boundary 96 A_1 = 1, 12 A_2 = 1 and rank-one
      matrices (the adversarial case for ||M|| <= tr M).
  R5  Claim H2: share of U' on arrays at the boundary of (star').
  R6  Claim H8 case (i): the deterministic bounds c_t <= 1/(nq), |chi_t| <= delta_V/n, D_t <= delta_V^2/(2n),
      W_t <= 2/(n q^2), on random and extreme (two-level) arrays.
  Berry-Esseen  Claim G5 places 4 to 6 and Claim G6: the normal-limit inequalities behind them.
  R8  The event (estimated): share of games in which a cut of the odd family mirrors the grand coalition in every
      market, with the member set aside given the largest type and the largest variance (adversarial for c_t), and
      centred exponential noise with spread types; against n + 1 with the even family.
  replica  The note's printed numbers against the author's record checks.json.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from fractions import Fraction as Fr
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import integrate, special

MASTER = (2026, 12, 2, 7)
HERE = Path(__file__).resolve().parent
OUT = HERE / "recheck.json"
REC = HERE.parents[0] / "mirror-odd-variances" / "checks.json"


def rng(*k):
    return np.random.default_rng(list(MASTER) + list(k))


SQ2 = math.sqrt(2.0)
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
Phi = lambda x: 0.5 * special.erfc(-x / SQ2)
P = lambda k: math.erf(k / SQ2)
P1 = P(1.0)
D0SQ = P1 / 1.8


def Pd(k, d):
    d = abs(d)
    return Phi(k - d) - Phi(-k - d)


def P2(k1, k2, r, d1=0.0, d2=0.0):
    """Pr(|X1 + d1| <= k1, |X2 + d2| <= k2), standard normals with correlation r (|r| <= 1), adaptive quadrature."""
    if abs(r) >= 1 - 1e-15:
        s = 1.0 if r > 0 else -1.0
        lo = max(-k1 - d1, (-k2 - d2) * s if s > 0 else (k2 - d2) * s)
        hi = min(k1 - d1, (k2 - d2) * s if s > 0 else (-k2 - d2) * s)
        return max(0.0, Phi(hi) - Phi(lo))
    sr = math.sqrt(1 - r * r)
    f = lambda x: phi(x) * (Phi((k2 - d2 - r * x) / sr) - Phi((-k2 - d2 - r * x) / sr))
    v, _ = integrate.quad(f, -k1 - d1, k1 - d1, epsabs=1e-14, epsrel=1e-12, limit=200)
    return v


def a_(k):
    return 2 * k * k * phi(k) ** 2 / P(k) ** 2


def b_(k):
    return (1 - P(k)) / P(k)


def abar(k):
    return a_(k) + 0.81 * math.sqrt(b_(k))


def g_(k):
    return 2.0 if k < 1 else 4 * k * phi(k) / P1 ** 2


def om(k):
    return 0.5 if k < 1 else 2 * (k + 1) * phi(k - 1) / P1


def w_(k):
    return min(1 / (2 * D0SQ), max(math.log(1 / P(k / 2)) / D0SQ ** 2, 2 / k ** 2))


def r1():
    out = {}
    F = Fr
    chk = {}
    chk["H9_i_A1"] = (96 * 32 * 3, 9216)
    chk["H9_i_A2"] = (12 * 32 * F(3, 2), 576)
    chk["H9_ii_A1"] = (96 * 32 * 9, 27648)
    chk["H9_ii_A2"] = (12 * 32 * 9, 3456)
    chk["het7_i_A1"] = (48 * 32 * 2, 3072)
    chk["het7_i_A2"] = (12 * 32 * F(1, 2), 192)
    chk["het7_ii_A1"] = (48 * 32 * 6, 9216)
    chk["het7_ii_A2"] = (12 * 32 * 3, 1152)
    chk["ratio_i"] = (F(9216, 3072), 3)
    chk["ratio_i2"] = (F(576, 192), 3)
    chk["ratio_ii"] = (F(27648, 9216), 3)
    chk["ratio_ii2"] = (F(3456, 1152), 3)
    chk["L_i_A3"] = (16 * 32 * F(3, 2), 768)
    chk["L_i_A3_n"] = (F(1, 2) + F(1, 3), F(5, 6))
    chk["L_i_A4"] = (192 * 32 * F(3, 2) / 3, 3072)
    chk["L_i_A4_n"] = (F(9, 4) + F(3, 9), F(31, 12))
    chk["L_i_Bc"] = (32 * F(3, 2) / 3, 16)
    chk["L_ii_A3"] = (16 * 32, 512)
    chk["L_ii_A4"] = (192 * 32, 6144)
    chk["L_ii_Bc"] = (32 * F(5, 3), F(160, 3))
    chk["L_ii_A4_const"] = (F(36, 27), F(4, 3))
    chk["L_ii_A4_b4"] = (F(1536, 3), 512)
    chk["H9_16A1"] = (F(16, 96), F(1, 6))
    chk["H9_4A2"] = (F(4, 12), F(1, 3))
    chk["H4iii_rho"] = (F(32, 9) * 2, F(64, 9))
    chk["H4iii_eta"] = (F(32, 9) * F(1, 4), F(8, 9))
    chk["H4iii_c"] = (F(32, 9) * (2 + F(1, 2)), F(80, 9))
    chk["H6_Sigma"] = ((2 * 4, 2 * 48), (8, 96))
    chk["H7_A1"] = (F(24 * 2, 3), 16)
    chk["H7_A2"] = (F(3 * 2, 3) * 2, 4)
    chk["G8_A1"] = (4 * 16 * 3, 192)
    chk["G8_even_A1"] = (4 * 16 * 2, 128)
    chk["G8_Gamma"] = (16 * 16 * 3, 768)
    chk["G8_ratio_A1"] = (F(128, 192), F(2, 3))
    chk["G8_Lambda_shift"] = (2 * 16, 32)
    exact_ok = {k: (v[0] == v[1]) for k, v in chk.items()}
    out["exact_identities_all_true"] = all(exact_ok.values())
    out["exact_identities_failed"] = [k for k, v in exact_ok.items() if not v]

    iv = mp.iv
    mp.iv.dps = 40
    cert = {}
    cert["(32 ln 4)^(-1/2) < 0.151"] = bool((1 / iv.sqrt(32 * iv.log(4))) < iv.mpf("0.151"))
    cert["1/2 - 1/(2 sqrt2) > 0.146"] = bool((iv.mpf(1) / 2 - 1 / (2 * iv.sqrt(2))) > iv.mpf("0.146"))
    cert["sqrt(2 + 1/m) <= sqrt3 (m>=1)"] = True
    cert["(3/2)*2*2^(3/2) = 6 sqrt2 < 9"] = bool(iv.mpf(3) * iv.sqrt(8) < 9)
    cert["(3/2)*2^(3/2) = 3 sqrt2 < 5"] = bool(iv.mpf(1.5) * iv.sqrt(8) < 5)
    cert["(3/2)*2^(3/2)*9/(32 ln4) < 1"] = bool(iv.mpf(1.5) * iv.sqrt(8) * 9 / (32 * iv.log(4)) < 1)
    cert["(3/2)*2^(3/2)*24/(32 ln4) < 3"] = bool(iv.mpf(1.5) * iv.sqrt(8) * 24 / (32 * iv.log(4)) < 3)
    cert["(3/2)*16*sqrt2 (type, A3') < 48"] = bool(iv.mpf(1.5) * 16 * iv.sqrt(2) < 48)
    cert["(3/2)*256*2^(3/2) (type, A4') < 1536"] = bool(iv.mpf(1.5) * 256 * iv.sqrt(8) < 1536)
    cert["even: 2*2^(3/2) < 6 and 2^(3/2) < 3"] = bool(2 * iv.sqrt(8) < 6 and iv.sqrt(8) < 3)
    cert["G7: (3/2) sqrt3 < 3 (A_1)"] = bool(iv.mpf(1.5) * iv.sqrt(3) < 3)
    cert["G7: 2 sqrt2 < 3 (even Gamma)"] = bool(2 * iv.sqrt(2) < 3)
    cert["G8: 1/sqrt3 < 2/3"] = bool(1 / iv.sqrt(3) < iv.mpf(2) / 3)
    cert["G6: kappa >= 1/(2(1 - 1/sqrt2)) suffices; < 2"] = bool(1 / (2 * (1 - 1 / iv.sqrt(2))) < 2)
    cert["(32 ln 4)^(-1/2) <= 1/4"] = bool((1 / iv.sqrt(32 * iv.log(4))) < iv.mpf(1) / 4)
    cert["n/(n-1) <= 3/2, n>=3"] = all(F(n, n - 1) <= F(3, 2) for n in range(3, 200))
    cert["(1+y)^2(1-y) >= 1 on [0,1/4]"] = (1 - F(1, 4) - F(1, 16)) > 0
    mp.mp.dps = 30
    Pn = lambda k, d: mp.ncdf(k - d) - mp.ncdf(-k - d)
    cert["G5 place 4: P(1/2;1/2)^2 > P(1/2)^2/2"] = bool(Pn(0.5, 0.5) ** 2 > Pn(0.5, 0) ** 2 / 2)
    out["interval_certificates"] = cert
    out["all_certified"] = all(cert.values())
    out["values"] = {
        "(32 ln 4)^(-1/2)": float(1 / mp.sqrt(32 * mp.log(4))),
        "1/2 - 1/(2 sqrt 2)": float(0.5 - 1 / (2 * mp.sqrt(2))),
        "6 sqrt2": float(6 * mp.sqrt(2)), "3 sqrt2": float(3 * mp.sqrt(2)),
        "A4' D^2 factor": float(1.5 * mp.sqrt(8) * 9 / (32 * mp.log(4))),
        "A4' chi^4 factor": float(1.5 * mp.sqrt(8) * 24 / (32 * mp.log(4))),
        "J_4 = 1 + 4(phi(0)+1)/P(1)": 1 + 4 * (phi(0) + 1) / P1,
        "J_g = 4 + 8 phi(1)/P(1)^2": 4 + 8 * phi(1) / P1 ** 2,
        "P(1/2;1/2)^2": float(Pn(0.5, 0.5) ** 2), "P(1/2)^2/2": float(Pn(0.5, 0) ** 2 / 2),
    }
    return out


def r2():
    R = rng(2)
    worst = 0
    count = 0
    for it in range(300):
        m = int(R.integers(1, 6))
        n = 2 * m + 1
        b = sorted(Fr(int(x), 7) for x in R.integers(-20, 21, n))
        V = [Fr(int(x), 3) for x in R.integers(1, 30, n)]
        eps = [Fr(int(x), 11) for x in R.integers(-40, 41, n)]
        a = Fr(int(R.integers(-50, 51)), 5)
        z = [a + b[i] + eps[i] for i in range(n)]
        Rt = sum(z)
        S = sum(V)
        bbar = sum(b) / n
        Rpp = sum(eps)
        for v in itertools.product((-1, 1), repeat=m):
            u = [0] * n
            for k in range(m):
                u[2 * k + 1] = v[k]
                u[2 * k] = -v[k]
            u[n - 1] = 1
            Y = sum(u[i] * z[i] for i in range(n))
            pi = sum(u[i] * V[i] for i in range(n)) / S
            c = V[n - 1] / S
            eta = sum(v[k] * (V[2 * k + 1] - V[2 * k]) for k in range(m)) / S
            gamma = sum(u[i] * b[i] for i in range(n)) - bbar
            W = sum((u[i] - pi) * eps[i] for i in range(n))
            chi = c - Fr(1, n)
            lhs = Rt / n + gamma + chi * Rpp + eta * Rpp + W
            ok1 = (lhs == Y) and (pi == eta + c)
            M = [eps[2 * k] + eps[2 * k + 1] for k in range(m)]
            D = [eps[2 * k + 1] - eps[2 * k] for k in range(m)]
            delta = sum(v[k] * (b[2 * k + 1] - b[2 * k]) for k in range(m))
            e = (b[n - 1] - bbar) + (1 - Fr(1, n)) * eps[n - 1] - sum(M) / n
            ok2 = (Rt / n + e + delta + sum(v[k] * D[k] for k in range(m))) == Y
            ok3 = abs(gamma) <= 2 * (b[n - 1] - b[0]) and abs(delta) <= b[2 * m - 1] - b[0]
            vp = tuple(int(x) for x in R.choice((-1, 1), m))
            up = [0] * n
            for k in range(m):
                up[2 * k + 1] = vp[k]
                up[2 * k] = -vp[k]
            up[n - 1] = 1
            rho = sum(u[i] * up[i] * V[i] for i in range(n)) / S
            rhoo = sum(v[k] * vp[k] * (V[2 * k] + V[2 * k + 1]) for k in range(m)) / S
            ok4 = rho == rhoo + c
            ok5 = sum((u[i] - pi) ** 2 * V[i] for i in range(n)) == S * (1 - pi ** 2)
            pip = sum(up[i] * V[i] for i in range(n)) / S
            ok6 = sum((u[i] - pi) * (up[i] - pip) * V[i] for i in range(n)) == S * (rho - pi * pip)
            dp = sum(vp[k] * (b[2 * k + 1] - b[2 * k]) for k in range(m))
            e1 = (delta + dp) / 2 + e
            e2 = (delta - dp) / 2
            ok7 = e1 ** 2 + e2 ** 2 == ((delta + e) ** 2 + (dp + e) ** 2) / 2
            count += 1
            if not all((ok1, ok2, ok3, ok4, ok5, ok6, ok7)):
                worst += 1
    var_ok = all((1 - Fr(1, n)) ** 2 + (n - 1) * Fr(1, n * n) == 1 - Fr(1, n) for n in range(3, 400, 2))
    return {"cut_market_cases": count, "failures": worst, "var_e_formula_exact_n3_to_399": var_ok}


def market_terms(V, u, up):
    n = len(V)
    S = V.sum()
    m = (n - 1) // 2
    c = V[-1] / S
    pi = (u * V).sum() / S
    pip = (up * V).sum() / S
    eta, etap = pi - c, pip - c
    rho = (u * up * V).sum() / S
    rhoo = rho - c
    return S, c, pi, pip, eta, etap, rho, rhoo


def cuts(m):
    out = []
    for v in itertools.product((-1, 1), repeat=m):
        u = np.empty(2 * m + 1)
        u[1:2 * m:2] = v
        u[0:2 * m:2] = -np.array(v)
        u[-1] = 1
        out.append(u)
    return out


def r3():
    R = rng(3)
    res = {"pairs": 0, "diag": 0, "min_slack_i": 1e9, "min_slack_ii": 1e9, "min_slack_iii": 1e9,
           "min_slack_iv": 1e9, "min_slack_H5a": 1e9, "min_slack_H5b": 1e9, "max_c": 0.0, "max_abs_eta": 0.0,
           "max_abs_pi": 0.0, "worst_H5b": None}
    kappas = [0.05, 0.3, 0.7, 0.99, 1.0, 1.3, 2.0, 3.0, 4.5]
    arrays = []
    for j in range(60):
        n = int(R.choice([3, 5, 7]))
        arrays.append(R.uniform(0.2, 3.0, n))
    arrays.append(np.array([0.25, 0.5, 0.25]))
    arrays.append(np.array([0.5, 0.25, 0.25]))
    arrays.append(np.array([1e-6, 0.25, 0.25 - 1e-6 + 0.25]))
    arrays.append(np.array([0.1, 0.35, 0.05, 0.05, 0.15, 0.05, 0.25]))
    arrays.append(np.array([0.05, 0.25, 0.2, 0.25, 0.25]) )
    for V in arrays:
        V = V / V.sum()
        m = (len(V) - 1) // 2
        U = cuts(m)
        Uprime = [u for u in U if abs((u * V).sum() / V.sum() - V[-1] / V.sum()) <= 0.25 + 1e-12]
        c = V[-1] / V.sum()
        if c > 0.25 + 1e-12 or not Uprime:
            continue
        for iu, u in enumerate(Uprime):
            for up in Uprime[iu:]:
                S, c, pi, pip, eta, etap, rho, rhoo = market_terms(V, u, up)
                res["max_c"] = max(res["max_c"], c)
                res["max_abs_eta"] = max(res["max_abs_eta"], abs(eta))
                res["max_abs_pi"] = max(res["max_abs_pi"], abs(pi))
                r = (rho - pi * pip) / math.sqrt((1 - pi ** 2) * (1 - pip ** 2))
                lam = max((1 - pi ** 2) ** -0.5, (1 - pip ** 2) ** -0.5)
                res["min_slack_iii"] = min(res["min_slack_iii"], 8 * rhoo ** 2 + eta ** 2 + etap ** 2 + 9 * c ** 2 - r ** 2)
                res["min_slack_iv"] = min(res["min_slack_iv"], 1 + 2 * eta ** 2 + 2 * etap ** 2 + 4 * c ** 2 - lam)
                diag = np.array_equal(u, up)
                res["diag" if diag else "pairs"] += 1
                n = len(V)
                for _ in range(3):
                    bmax = R.uniform(0, 2)
                    gam = R.uniform(-4 * bmax, 4 * bmax)
                    x = R.normal() * 2
                    chi = c - 1 / n
                    d = (gam / math.sqrt(S) + (eta + chi) * x) / math.sqrt(1 - pi ** 2)
                    bi = 4 * (16 * bmax ** 2 / S + eta ** 2 * x ** 2 + chi ** 2 * x ** 2)
                    bii = 48 * ((16 * bmax ** 2 / S) ** 2 + eta ** 4 * x ** 4 + chi ** 4 * x ** 4)
                    res["min_slack_i"] = min(res["min_slack_i"], bi - d ** 2)
                    res["min_slack_ii"] = min(res["min_slack_ii"], bii - d ** 4)
                for kap in kappas:
                    for d in (0.0, 0.3, 1.0, 2.5):
                        lhs = math.log(Pd(kap / math.sqrt(1 - pi ** 2), d))
                        rhs = math.log(P(kap)) - om(kap) * d ** 2 - w_(kap) * d ** 4
                        res["min_slack_H5a"] = min(res["min_slack_H5a"], lhs - rhs)
                    k1, k2 = kap / math.sqrt(1 - pi ** 2), kap / math.sqrt(1 - pip ** 2)
                    for (d1, d2) in ((0.0, 0.0), (0.4, -0.7)):
                        p2 = P2(k1, k2, r, d1, d2)
                        if p2 <= 0.0:
                            continue
                        lhs = math.log(p2) - 2 * math.log(P(kap))
                        rhs = (8 * abar(kap) * rhoo ** 2 + (2 * g_(kap) + abar(kap)) * (eta ** 2 + etap ** 2)
                               + (9 * abar(kap) + 4 * g_(kap)) * c ** 2)
                        if rhs - lhs < res["min_slack_H5b"]:
                            res["min_slack_H5b"] = rhs - lhs
                            res["worst_H5b"] = dict(kappa=kap, r=r, k1=k1, k2=k2, d1=d1, d2=d2, rhoo=rhoo, eta=eta,
                                                    etap=etap, c=c, lhs=lhs, rhs=rhs)
    wc = res["worst_H5b"]
    mp.mp.dps = 30
    r_ = mp.mpf(wc["r"])
    if abs(wc["r"]) < 1 - 1e-12:
        sr = mp.sqrt(1 - r_ ** 2)
        f = lambda x: mp.npdf(x) * (mp.ncdf((wc["k2"] - wc["d2"] - r_ * x) / sr) - mp.ncdf((-wc["k2"] - wc["d2"] - r_ * x) / sr))
        p2 = mp.quad(f, [-wc["k1"] - wc["d1"], wc["k1"] - wc["d1"]])
    else:
        p2 = mp.mpf(Pd(min(wc["k1"], wc["k2"]), 0))
    Pk = mp.erf(mp.mpf(wc["kappa"]) / mp.sqrt(2))
    wc["lhs_mpmath"] = float(mp.log(p2) - 2 * mp.log(Pk))
    wc["slack_mpmath"] = wc["rhs"] - wc["lhs_mpmath"]
    return res


def r4():
    R = rng(4)
    worst = 0.0
    rows = 0
    for j in range(80):
        m = int(R.integers(2, 10))
        T = int(R.integers(1, 4))
        signs = np.array(list(itertools.product((-1, 1), repeat=m)), dtype=float)
        w = [R.uniform(0, 1, m) for _ in range(T)]
        Dl = [R.normal(0, 1, m) for _ in range(T)]
        if j % 3 == 0:
            w = [np.eye(m)[0] for _ in range(T)]
            Dl = [np.eye(m)[0] for _ in range(T)]
        M1 = sum(np.outer(x, x) for x in w)
        Mh = sum(np.outer(x, x) for x in Dl)
        M1 *= (1 / 96) / np.trace(M1)
        Mh *= (1 / 12) / np.trace(Mh)
        A1, A2 = np.trace(M1), np.trace(Mh)
        Bc = R.uniform(0, 0.3)
        qxi = np.einsum("ij,jk,ik->i", signs, M1, signs)
        qv = np.einsum("ij,jk,ik->i", signs, Mh, signs)
        E = 0.0
        for a in range(len(signs)):
            xi = signs[a] * signs
            E += np.exp(8 * np.einsum("ij,jk,ik->i", xi, M1, xi) + qv[a] + qv).sum()
        E /= len(signs) ** 2
        E *= math.exp(Bc)
        bound = math.exp(Bc + 16 * A1 + 4 * A2)
        worst = max(worst, E / bound)
        rows += 1
    return {"instances": rows, "max_ratio_E_over_bound": worst}


def r5():
    R = rng(5)
    worst_share = 1.0
    rows = 0
    for j in range(200):
        m = int(R.integers(3, 13))
        T = int(R.integers(1, 6))
        n = 2 * m + 1
        U = np.array(cuts(m))
        ok = np.ones(len(U), dtype=bool)
        for t in range(T):
            if j % 2 == 0:
                Delta = np.ones(m)
            else:
                Delta = R.normal(0, 1, m)
            Delta *= math.sqrt(1 / (32 * math.log(4 * T)) / (Delta ** 2).sum())
            eta = U[:, 1:2 * m:2] @ Delta
            ok &= np.abs(eta) <= 0.25
        worst_share = min(worst_share, ok.mean())
        rows += 1
    return {"instances": rows, "min_share_U_prime": worst_share}


def r6():
    R = rng(6)
    worst = {"c": -1e9, "chi": -1e9, "D": -1e9, "W": -1e9}
    for j in range(4000):
        n = int(R.choice([3, 5, 9, 21, 51]))
        s0sq, s1sq = 1.0, float(R.uniform(1.01, 9))
        st = float(R.uniform(0.5, 3))
        if j % 2 == 0:
            V = st ** 2 * np.where(R.random(n) < 0.5, s0sq, s1sq)
        else:
            V = st ** 2 * R.uniform(s0sq, s1sq, n)
        if j % 7 == 0:
            V[-1] = st ** 2 * s1sq
            V[:-1] = st ** 2 * s0sq
        S = V.sum()
        q = s0sq / s1sq
        dV = 1 / q - 1
        m = (n - 1) // 2
        c = V[-1] / S
        chi = c - 1 / n
        D = ((V[1:2 * m:2] - V[0:2 * m:2]) ** 2).sum() / S ** 2
        W = ((V[1:2 * m:2] + V[0:2 * m:2]) ** 2).sum() / S ** 2
        worst["c"] = max(worst["c"], c - 1 / (n * q))
        worst["chi"] = max(worst["chi"], abs(chi) - dV / n)
        worst["D"] = max(worst["D"], D - dV ** 2 / (2 * n))
        worst["W"] = max(worst["W"], W - 2 / (n * q ** 2))
    return {"largest_excess_over_bound": worst}


def r7():
    out = {}
    ks = np.linspace(1, 40, 4000)
    a = 0.5 - 1 / (2 * SQ2)
    out["place6_min_gap"] = float(((ks / 2 - a) ** 2 / 2 - ks ** 2 / 16).min())
    out["place6_sup_ratio_deg6_over_h"] = float(((1 + ks) ** 2 * np.exp(-(ks / 2 - a) ** 2 / 2 + ks ** 2 / 16)).max())
    out["place5_r_over_sA"] = "2 sqrt(m)/sqrt(v_- m/8) = sqrt(32/v_-)  (algebra)"
    xs = np.linspace(-2, 2, 40001)
    out["max_abs_He4_on_[-2,2]"] = float(np.abs(xs ** 4 - 6 * xs ** 2 + 3).max())
    k2 = np.linspace(2, 100, 10000)
    out["G6_min_gap"] = float((2 / k2 ** 2 - 1 / (k2 - 0.5) ** 2).min())
    x = np.linspace(0, 0.5, 10001)
    out["G6_(1-x)^-2<=e^4x_min_gap"] = float((np.exp(4 * x) - (1 - x) ** -2).min())
    out["H_implies_G4_iff_m_le"] = 8 ** 5
    return out


def mirror_share(model, n, T, games, gen, even):
    """Share of games with a cut of the family mirroring the grand coalition in every market."""
    hits = 0
    for g in range(games):
        b = np.sort(gen.uniform(-1, 1, n))
        if even:
            m = n // 2
            U = np.array([np.concatenate([[-x, x] for x in v]) for v in itertools.product((-1, 1), repeat=m)])
        else:
            m = (n - 1) // 2
            U = np.array([np.concatenate([np.concatenate([[-x, x] for x in v]), [1.0]])
                          for v in itertools.product((-1, 1), repeat=m)])
        alive = np.ones(len(U), dtype=bool)
        for t in range(T):
            a = gen.normal()
            if model == "uneven-aside-max":
                sd = np.sqrt(np.linspace(1, 4, n)) * gen.uniform(0.5, 1.5)
                eps = gen.normal(0, 1, n) * sd
            else:
                eps = gen.exponential(1.0, n) - 1.0
            z = a + b + eps
            R_ = z.sum()
            Y = U @ z
            alive &= np.abs(Y) <= abs(R_)
            if not alive.any():
                break
        hits += bool(alive.any())
    return hits


def r8():
    rows = []
    for j, (model, theta, n) in enumerate(itertools.product(("uneven-aside-max", "cexp"), (0.1, 0.25), (15, 16))):
        gen = rng(8, j)
        T = max(1, round(theta * n ** 1.5))
        games = 600
        h = mirror_share(model, n, T, games, gen, even=(n % 2 == 0))
        p = h / games
        rows.append(dict(model=model, theta=theta, n=n, T=T, games=games, share=p,
                         se=math.sqrt(p * (1 - p) / games), seed=list(MASTER) + [8, j]))
    return {"rows": rows}


def r9():
    if not REC.exists():
        return {"record_found": False}
    d = json.loads(REC.read_text())
    rows = d["K9"]["rows"]
    idx = {(r["model"], r["theta"], r["n"]): r for r in rows}
    comps = []
    for model in ("uneven", "laplace", "uniform", "cexp"):
        for theta in (0.1, 0.25):
            for no in (13, 21):
                a, b = idx[(model, theta, no)], idx[(model, theta, no + 1)]
                diff = a["share"] - b["share"]
                z = diff / math.sqrt(a["se"] ** 2 + b["se"] ** 2)
                comps.append(dict(model=model, theta=theta, n=no, diff=round(diff, 3), z=round(z, 2)))
    k4 = d["K4"]
    printed = {
        "K1 4e-16": d["K1"]["identity_max_rel_err"], "K1 1e-14": d["K1"]["W_two_formulas_max_diff"],
        "K1 58428": d["K1"]["window_cases"], "K2 1.8/2.5/3.2": [d["K2"]["max_abs_z_var"], d["K2"]["max_abs_z_cov_with_Rpp"], d["K2"]["max_abs_z_cov_pairs"]],
        "K3 0.94, 0.34, 488": [d["K3"]["min_share_U_prime"], d["K3"]["max_abs_pi_on_U_prime"], d["K3"]["draws_with_star"]],
        "K4 4.7e-4, 0.034, 1.7e-9, 1.3e-6, 1.1e-3, 110506, 4834, 4e-15": [k4["min_slack_d2"], k4["min_slack_r2"], k4["min_slack_lambda"], k4["min_slack_first"], k4["min_slack_second"], k4["pairs"], k4["diag"], k4["gl_vs_quad_max_diff"]],
        "K5 0.96, 7e-18, 0.90": [d["K5"]["max_ratio_E_expQ_over_bound"], d["K5"]["max_abs_E_eta2_minus_D"], d["K5"]["max_E_eta4_over_3D2"]],
        "K6 0.11 (i), 0.30 (ii)": [r["max_ratio_mean_over_bound"] for r in d["K6"]["rows"]],
        "K7 7e-15, 1.23, 103": [d["K7"]["identity_max_abs_err"], d["K7"]["symmetry_max_abs_z"], d["K7"]["power_check_z_for_asymmetric_difference"]],
        "K7 E|e|^5 88..122": [r["E_abs_e5_est"] for r in d["K7"]["e_moments"]],
        "K8 3.8, 5.5, 4.3, 1.4, 0.045": [r["count_per_unit_tau"] for r in d["K8"]["rows"]],
        "runtime 13 s": d["runtime_seconds"],
        "K9 max se 0.016": max(r["se"] for r in rows),
    }
    return {"record_found": True, "K9_odd_minus_even": comps,
            "K9_count_abs_z_le_1.75": sum(abs(c["z"]) <= 1.75 for c in comps), "printed_vs_record": printed}


def main():
    t0 = time.time()
    res = {"script": "results/mirror-odd-variances-recheck/recheck.py", "master_seed": list(MASTER),
           "recheck": "a working note"}
    for name, f in (("R1", r1), ("R2", r2), ("R3", r3), ("R4", r4), ("R5", r5), ("R6", r6), ("R7", r7),
                    ("R8", r8), ("R9", r9)):
        t = time.time()
        res[name] = f()
        res[name]["seconds"] = round(time.time() - t, 1)
        print(name, json.dumps(res[name], default=float)[:900], flush=True)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
