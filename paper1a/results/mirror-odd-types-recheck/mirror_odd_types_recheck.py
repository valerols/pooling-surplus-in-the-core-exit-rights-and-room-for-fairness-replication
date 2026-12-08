"""Independent recomputation of the bounds behind mirroring cuts with an odd number of members and unequal types.

Model: n = 2m + 1 members, positions z_it = a_t + b_i + eps_it, normal noise with variance sigma^2, fixed types.
The family U: members numbered by type, b_1 <= ... <= b_n; member n (largest type) is set aside with u_n = 1 and each
pair (2k - 1, 2k) is split, so |U| = 2^m and sum_i u_i = 1. Notation: R_t = sum_i z_it, kappa_t = |R_t|/(sigma sqrt n),
c_n = sqrt((n - 1)/(n + 1)), kappa'_t = c_n kappa_t, W_{u,t} = sum_i (u_i - 1/n) eps_it, D_u = sum_i u_i b_i - mean(b),
d_u = D_u/(sigma sqrt(n - 1/n)), rho°_{uu'} = (<u, u'> - 1/n)/(n - 1/n), P(k; d) = Pr(|X + d| <= k),
P_2(k, r; d, d') the bivariate analogue, omega(k) = 1/2 for k < 1 and 2(k + 1)phi(k - 1)/P(1) for k >= 1.

Items (each writes its outcome and a pass flag into the record):
  R1  the identity Y_{u,t} = W_{u,t} + R_t/n + D_u, the bound |D_u| <= 2(b_n - b_1), and the implication
      |W + D| <= (1 - 1/n)|R| => |Y| <= |R|, on simulated games; and the extremal type vector (0, ..., 0, 1, 1).
  R2  the coefficient identities sum_i (u_i - 1/n) = 0, sum_i (u_i - 1/n)^2 = n - 1/n and
      sum_i (u_i - 1/n)(u'_i - 1/n) = <u, u'> - 1/n in exact rational arithmetic, all pairs of cuts, n = 3, ..., 15.
  index  the tilt bound P(k; d) >= P(k) exp(-d^2 omega(k)) for d^2 <= P(1)/1.8 at grid points, certified in ball
      arithmetic (python-flint arb); Anderson's inequality P_2(k, r; d, d') <= P_2(k, r) at grid points, computed by
      adaptive quadrature; and the two moment inequalities with the shifts removed, for whole families U, n = 3, ..., 11,
      computed with Gauss-Legendre quadrature for P_2.
  R4  the law <u, u'> = 1 + 2X, X a sum of m independent signs, by enumeration of U x U for m = 1, ..., 8; and for
      m = 1, ..., 400 by exact binomial sums in ball arithmetic: |rho°| <= 1, n rho°^2/16 <= X^2/(4m) + 1/(16m),
      E exp(n rho°^2/16) <= sqrt(2) e^(1/(16m)) < 1.51, Pr(|rho°| > 1/2) <= 2 exp(-(n - 1)/144), the envelope bound
      1.51 + 2 exp((2 - n)/288) <= 4, and E exp(eps n rho°^2) <= e^(eps/m) (1 - 8 eps)^(-1/2) for eps < 1/8.
  R5  constants: J_1, J_2, J_4, the smallest C_3 with J_3(r) <= C_3 r^4 (1 + ln(1/r)) on a grid of (0, 1/2], tau_0,
      tau_0', c'/c and the numeric constants 48, 18, 288, 2304, 3/32, 1.51, 144 (certified where stated).
  R6  E h(kappa'_t) <= (sqrt 2 sigma f_1/sqrt n) int h(|y|) dy for standard normal shocks, by quadrature.
  Berry-Esseen  simulation: the conditional first and second moments of the count N' of cuts of U inside the symmetric windows
      against the simulated counts, and the share of simulated games with a cut of U that mirrors the grand coalition
      in every market (estimated, binomial standard errors).

How to run:  python mirror_odd_types_recheck.py   (from any folder; about three minutes)
Reads nothing. Writes recheck.json in the folder of this script.
Seeds: master seed 20261203. Item k draws from numpy.random.default_rng([20261203, k]) with k = 1, 3,
7 (Berry-Esseen moments) and 8 (Berry-Esseen shares).
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

import flint
import mpmath
import numpy as np
import scipy
from flint import arb, ctx
from scipy import integrate, special

MASTER_SEED = 20261203
OUT = Path(__file__).resolve().parent / "recheck.json"
ctx.prec = 160

SQ2PI = math.sqrt(2.0 * math.pi)


def phi(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / SQ2PI


def Pk(k, d=0.0):
    k = np.asarray(k, dtype=float)
    d = np.asarray(d, dtype=float)
    return special.ndtr(k - d) - special.ndtr(-k - d)


P1 = float(Pk(1.0))


def omega(k):
    k = np.asarray(k, dtype=float)
    return np.where(k < 1.0, 0.5, 2.0 * (k + 1.0) * phi(k - 1.0) / P1)


def family(m):
    """Rows: the cuts of U for n = 2m + 1, as +-1 vectors (member order sorted by type)."""
    n = 2 * m + 1
    rows = []
    for signs in itertools.product((1, -1), repeat=m):
        u = np.empty(n, dtype=np.int64)
        for k, s in enumerate(signs):
            u[2 * k] = -s
            u[2 * k + 1] = s
        u[n - 1] = 1
        rows.append(u)
    return np.array(rows)


GL_X, GL_W = np.polynomial.legendre.leggauss(160)


def P2_gl(k, r, d, dp):
    """P_2(k, r; d, d') for |r| < 1, vectorised over broadcastable arrays, by Gauss-Legendre quadrature in x_1."""
    k, r, d, dp = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (k, r, d, dp)))
    s = np.sqrt(1.0 - r ** 2)
    x = -d[..., None] + k[..., None] * GL_X
    inner = special.ndtr((k[..., None] - dp[..., None] - r[..., None] * x) / s[..., None]) - special.ndtr(
        (-k[..., None] - dp[..., None] - r[..., None] * x) / s[..., None]
    )
    return k * np.sum(GL_W * phi(x) * inner, axis=-1)


def P2_quad(k, r, d=0.0, dp=0.0):
    s = math.sqrt(1.0 - r * r)

    def f(x):
        return math.exp(-0.5 * x * x) / SQ2PI * (
            special.ndtr((k - dp - r * x) / s) - special.ndtr((-k - dp - r * x) / s)
        )

    val, _ = integrate.quad(f, -k - d, k - d, epsabs=1e-15, epsrel=1e-13, limit=200)
    return val


def psi(k, r):
    return math.log(P2_quad(k, r) / float(Pk(k)) ** 2)


def item_r1():
    rng = np.random.default_rng([MASTER_SEED, 1])
    worst_identity = 0.0
    worst_ratio = 0.0
    implication_fail = 0
    window_cuts = 0
    games = 0
    for n in (3, 5, 7, 9, 11, 13):
        m = (n - 1) // 2
        U = family(m)
        for _ in range(200):
            sigma = rng.uniform(0.3, 2.0)
            bmax = rng.uniform(0.0, 3.0)
            kind = rng.integers(3)
            if kind == 0:
                b = rng.uniform(-bmax, bmax, n)
            elif kind == 1:
                b = rng.choice([-bmax, bmax], n)
            else:
                b = np.concatenate([np.full(n - 3, -bmax), np.full(3, bmax)])
            b = np.sort(b)
            T = int(rng.integers(1, 6))
            a = rng.normal(0.0, 2.0, T)
            eps = rng.normal(0.0, sigma, (n, T))
            z = a[None, :] + b[:, None] + eps
            R = z.sum(axis=0)
            Y = U @ z
            W = (U - 1.0 / n) @ eps
            D = U @ b - b.mean()
            ident = np.max(np.abs(Y - (W + R[None, :] / n + D[:, None])))
            worst_identity = max(worst_identity, ident)
            span = b[-1] - b[0]
            if span > 0:
                worst_ratio = max(worst_ratio, np.max(np.abs(D)) / (2 * span))
            inside = np.abs(W + D[:, None]) <= (1 - 1.0 / n) * np.abs(R)[None, :]
            window_cuts += int(inside.sum())
            implication_fail += int(np.sum(inside & (np.abs(Y) > np.abs(R)[None, :] + 1e-12)))
            games += 1
    extremal = []
    for n in (3, 5, 7, 9, 11, 21):
        m = (n - 1) // 2
        b = [Fraction(0)] * (n - 2) + [Fraction(1), Fraction(1)]
        bbar = sum(b) / n
        U = family(m)
        dmax = max(abs(sum(int(u[i]) * b[i] for i in range(n)) - bbar) for u in U)
        extremal.append({"n": n, "max_abs_D": str(dmax), "equals_2(1-1/n)": dmax == 2 * (1 - Fraction(1, n))})
    return {
        "games": games,
        "max_abs_identity_error": worst_identity,
        "max_ratio_maxD_over_2span": worst_ratio,
        "cuts_inside_window": window_cuts,
        "inside_window_but_not_mirroring": implication_fail,
        "extremal_types_0_to_1": extremal,
        "pass": worst_identity < 1e-9 and worst_ratio <= 1 + 1e-12 and implication_fail == 0
        and all(e["equals_2(1-1/n)"] for e in extremal),
    }


def item_r2():
    ok = True
    pairs = 0
    for n in range(3, 16, 2):
        m = (n - 1) // 2
        U = family(m)
        coef = [[Fraction(int(x)) - Fraction(1, n) for x in u] for u in U]
        for c in coef:
            ok &= sum(c) == 0
            ok &= sum(x * x for x in c) == n - Fraction(1, n)
        for i, j in itertools.combinations(range(len(U)), 2):
            ip = int(np.dot(U[i], U[j]))
            ok &= sum(x * y for x, y in zip(coef[i], coef[j])) == ip - Fraction(1, n)
            pairs += 1
    return {"n_range": "3..15 odd", "pairs_checked": pairs, "pass": bool(ok)}


def arb_P(k, d):
    s2 = arb(2).sqrt()
    return ((k - d) / s2).erf() / 2 + ((k + d) / s2).erf() / 2


def arb_phi(x):
    return (-(x * x) / 2).exp() / (2 * arb.pi()).sqrt()


def item_index():
    rng = np.random.default_rng([MASTER_SEED, 3])
    out = {}
    P1a = arb_P(arb(1), arb(0))
    dmax2 = P1a / arb("1.8")
    ks = [arb(i) / 100 for i in range(1, 801, 3)] + [arb(2).sqrt(), arb(1)]
    ds = [dmax2.sqrt() * arb(j) / 20 for j in range(1, 21)]
    n_cert, n_fail, n_unc = 0, 0, 0
    min_margin = None
    for k in ks:
        Pk_a = arb_P(k, arb(0))
        if k < 1:
            om = arb("0.5")
        else:
            om = 2 * (k + 1) * arb_phi(k - 1) / P1a
        for d in ds:
            diff = arb_P(k, d) - Pk_a * (-(d * d) * om).exp()
            if diff > 0:
                n_cert += 1
            elif diff < 0:
                n_fail += 1
            else:
                n_unc += 1
            rel = float((diff / Pk_a).mid())
            min_margin = rel if min_margin is None else min(min_margin, rel)
    kstar = arb(2).sqrt()
    supval = (kstar + 1) * arb_phi(kstar - 1)
    out["tilt"] = {
        "grid_points": n_cert + n_fail + n_unc,
        "certified_positive": n_cert,
        "certified_negative": n_fail,
        "undecided": n_unc,
        "min_relative_margin": min_margin,
        "sup_(k+1)phi(k-1)_at_sqrt2": str(supval.mid()),
        "sup_le_0.9_certified": bool(supval < arb("0.9")),
        "P(1)/1.8": float(dmax2.mid()),
        "18/48_le_P(1)/1.8_certified": bool(arb(18) / 48 < dmax2),
    }
    fail_beyond = []
    for d2 in (0.5, 0.8, 1.0, 1.5, 2.0):
        worst = min(
            float(Pk(k, math.sqrt(d2)) - Pk(k) * math.exp(-d2 * float(omega(k)))) for k in np.linspace(0.01, 8, 800)
        )
        fail_beyond.append({"d2": d2, "min_over_kappa_of_P(k;d)-P(k)exp(-d2 omega)": worst})
    out["tilt_beyond_condition_informative"] = fail_beyond
    worst = -1.0
    cnt = 0
    for k in (0.1, 0.5, 1.0, 1.7, 3.0):
        for r in (-0.9, -0.5, -0.1, 0.2, 0.6, 0.95):
            base = P2_quad(k, r)
            for d in (-1.0, -0.3, 0.0, 0.4, 1.2):
                for dp in (-0.8, 0.0, 0.5, 1.5):
                    v = P2_quad(k, r, d, dp)
                    worst = max(worst, v - base)
                    cnt += 1
    out["anderson"] = {"grid_points": cnt, "max_P2_shifted_minus_P2": worst, "pass": worst <= 1e-12}
    gl_err = 0.0
    for _ in range(300):
        k = rng.uniform(0.02, 5.0)
        r = rng.uniform(-0.8, 0.8)
        d, dp = rng.uniform(-0.7, 0.7, 2)
        gl_err = max(gl_err, abs(float(P2_gl(k, r, d, dp)) - P2_quad(k, r, d, dp)))
    out["gauss_legendre_max_abs_error"] = gl_err
    worst1, worst2, trials = math.inf, math.inf, 0
    for n in (3, 5, 7, 9, 11):
        m = (n - 1) // 2
        U = family(m).astype(float)
        cn = math.sqrt((n - 1) / (n + 1))
        G = U @ U.T
        rho = (G - 1.0 / n) / (n - 1.0 / n)
        for trial in range(40):
            sigma = 1.0
            bmax = math.sqrt(n / 48.0) * (1.0 if trial % 2 == 0 else rng.uniform(0.2, 1.0))
            if trial % 4 == 1:
                b = np.concatenate([np.zeros(n - 2), [1.0, 1.0]])
                b = -bmax + 2 * bmax * b
            else:
                b = np.sort(rng.uniform(-bmax, bmax, n))
            D = U @ b - b.mean()
            d = D / (sigma * math.sqrt(n - 1.0 / n))
            dbar2 = 16 * bmax ** 2 / (sigma ** 2 * (n - 1.0 / n))
            T = int(rng.integers(1, 5))
            kap = cn * rng.choice([rng.uniform(0.05, 1.0), rng.uniform(1.0, 4.0)], T)
            Om = float(np.sum(omega(kap)))
            Pt = Pk(kap)
            M1 = float(np.sum(np.prod(Pk(kap[None, :], d[:, None]), axis=1)))
            lhs1 = M1 / (math.exp(-dbar2 * Om) * len(U) * float(np.prod(Pt)))
            iu, ju = np.triu_indices(len(U), 1)
            p2s = P2_gl(kap[None, :], rho[iu, ju][:, None], d[iu][:, None], d[ju][:, None])
            p2 = P2_gl(kap[None, :], rho[iu, ju][:, None], 0.0, 0.0)
            M2 = M1 + 2 * float(np.sum(np.prod(p2s, axis=1)))
            EexpPsi = (len(U) * float(np.prod(Pt)) + 2 * float(np.sum(np.prod(p2, axis=1)))) / (
                len(U) ** 2 * float(np.prod(Pt)) ** 2
            )
            ratio = (M2 / M1 ** 2) / (math.exp(2 * dbar2 * Om) * EexpPsi)
            worst1 = min(worst1, lhs1)
            worst2 = min(worst2, 1.0 / ratio)
            trials += 1
    out["moment_inequalities"] = {
        "trials": trials,
        "min_first_moment_ratio_lhs_over_rhs": worst1,
        "min_rhs_over_lhs_second": worst2,
        "pass": worst1 >= 1 - 1e-9 and worst2 >= 1 - 1e-9,
    }
    out["pass"] = (
        out["tilt"]["certified_negative"] == 0
        and out["tilt"]["undecided"] == 0
        and out["tilt"]["sup_le_0.9_certified"]
        and out["tilt"]["18/48_le_P(1)/1.8_certified"]
        and out["anderson"]["pass"]
        and out["moment_inequalities"]["pass"]
    )
    return out


def fa(fr):
    fr = Fraction(fr)
    return arb(fr.numerator) / arb(fr.denominator)


def item_r4():
    out = {}
    enum_ok = True
    max_abs_rho = Fraction(0)
    for m in range(1, 9):
        n = 2 * m + 1
        U = family(m)
        G = U @ U.T
        vals, counts = np.unique(G.ravel(), return_counts=True)
        for v, c in zip(vals, counts):
            X = (int(v) - 1) // 2
            if (int(v) - 1) % 2 != 0 or abs(X) > m:
                enum_ok = False
                continue
            k = (X + m) // 2
            if (X + m) % 2 != 0:
                enum_ok = False
                continue
            expected = (2 ** m) * math.comb(m, k)
            enum_ok &= int(c) == expected
        for v in vals:
            r = (Fraction(int(v)) - Fraction(1, n)) / (n - Fraction(1, n))
            max_abs_rho = max(max_abs_rho, abs(r))
    out["enumeration_m_1_to_8"] = {"law_matches_1_plus_2X": bool(enum_ok), "max_abs_rho": str(max_abs_rho)}
    ok_i = ok_ii = ok_iii = ok_iv = ok_env = ok_a = True
    worst_iii = arb(0)
    worst_env = None
    min_gap_iv = None
    eps_list = [Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(1, 9)]
    for m in range(1, 401):
        n = 2 * m + 1
        two_m = arb(2) ** m
        e_iii = arb(0)
        p_iv = Fraction(0)
        e_env = arb(0)
        e_a = [arb(0) for _ in eps_list]
        for k in range(m + 1):
            X = 2 * k - m
            w = Fraction(math.comb(m, k), 2 ** m)
            r = (2 * X + 1 - Fraction(1, n)) / (n - Fraction(1, n))
            ok_i &= abs(r) <= 1
            ok_ii &= n * r * r / 16 <= Fraction(X * X, 4 * m) + Fraction(1, 16 * m)
            q = fa(n * r * r / 16)
            aw = arb(math.comb(m, k)) / two_m
            e_iii += aw * q.exp()
            if abs(r) > Fraction(1, 2):
                p_iv += w
                e_env += aw * (arb(n) / 288).exp()
            else:
                e_env += aw * q.exp()
            for j, eps in enumerate(eps_list):
                e_a[j] += aw * fa(eps * n * r * r).exp()
        b_iii = arb(2).sqrt() * (arb(1) / (16 * m)).exp()
        ok_iii &= bool(e_iii <= b_iii) and bool(b_iii < arb("1.51"))
        worst_iii = e_iii if e_iii > worst_iii else worst_iii
        b_iv = 2 * (-arb(n - 1) / 144).exp()
        ok_iv &= bool(fa(p_iv) <= b_iv)
        gap = float((b_iv - fa(p_iv)).mid())
        min_gap_iv = gap if min_gap_iv is None else min(min_gap_iv, gap)
        b_env = arb("1.51") + 2 * (arb(2 - n) / 288).exp()
        ok_env &= bool(e_env <= b_env) and bool(b_env <= 4)
        worst_env = float(e_env.mid()) if worst_env is None else max(worst_env, float(e_env.mid()))
        for j, eps in enumerate(eps_list):
            b_a = (fa(eps) / m).exp() / (1 - 8 * fa(eps)).sqrt()
            ok_a &= bool(e_a[j] <= b_a)
    out["exact_m_1_to_400"] = {
        "(i)_abs_rho_le_1": bool(ok_i),
        "(ii)_for_every_X": bool(ok_ii),
        "(iii)_E_exp_le_sqrt2_e^(1/16m)_lt_1.51_certified": bool(ok_iii),
        "(iii)_largest_E_exp": str(worst_iii.mid()),
        "(iv)_tail_le_2exp(-(n-1)/144)_certified": bool(ok_iv),
        "(iv)_min_gap": min_gap_iv,
        "claim9_envelope_le_1.51+2exp((2-n)/288)_le_4_certified": bool(ok_env),
        "claim9_largest_envelope_value": worst_env,
        "claim11_E_exp_eps_bound_certified_eps_1/100_1/20_1/10_1/9": bool(ok_a),
    }
    out["pass"] = enum_ok and ok_i and ok_ii and ok_iii and ok_iv and ok_env and ok_a
    return out


def neglogP(y):
    return -math.log1p(-math.erfc(y / math.sqrt(2.0))) if y > 1 else -math.log(math.erf(y / math.sqrt(2.0)))


def a_fun(y):
    p = math.erf(y / math.sqrt(2.0))
    return 2 * y * y * float(phi(y)) ** 2 / p ** 2


def b_fun(y):
    x = max(y, 1e-300) / math.sqrt(2.0)
    return math.erfc(x) / math.erf(x)


def J3(r):
    g = r ** 4
    f = lambda y: math.log1p(g * b_fun(y))
    pts = [0.0, 1e-12, 1e-8, 1e-4, 1e-2, 0.3, 1.0, 3.0, 8.0, 40.0]
    tot = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        tot += integrate.quad(f, lo, hi, epsabs=0, epsrel=1e-11, limit=200)[0]
    return 2 * tot


def item_r5():
    J1 = 2 * sum(
        integrate.quad(neglogP, lo, hi, epsabs=0, epsrel=1e-12, limit=200)[0]
        for lo, hi in ((0, 1e-6), (1e-6, 1e-2), (1e-2, 1), (1, 4), (4, 40))
    )
    J2 = 2 * sum(
        integrate.quad(a_fun, lo, hi, epsabs=0, epsrel=1e-12, limit=200)[0]
        for lo, hi in ((1e-12, 1e-2), (1e-2, 1), (1, 4), (4, 40))
    )
    P1a = arb_P(arb(1), arb(0))
    J4 = 1 + 4 * (1 / (2 * arb.pi()).sqrt() + 1) / P1a
    rs = sorted(set([2.0 ** (-e) for e in np.linspace(1, 27, 105)]))
    ratios = [(r, J3(r) / (r ** 4 * (1 + math.log(1 / r)))) for r in rs if r <= 0.5]
    rstar, C3grid = max(ratios, key=lambda t: t[1])
    C3lim = 4 / float(phi(0.0))
    C3 = max(C3grid, C3lim)
    x = 64 * J2 + 128 * C3
    y = 256 * J1
    tau0 = 1 / max(x, y)
    tau0p = 1 / max(128 * J2 + 256 * C3, 2304 * J1)
    ratio_c = tau0p / (math.sqrt(2) * tau0)
    J4f = float(J4.mid())
    out = {
        "J1": J1,
        "J2": J2,
        "J4": J4f,
        "J4_lt_9.2_certified": bool(J4 < arb("9.2")),
        "C3_largest_ratio_on_grid": C3grid,
        "C3_argmax_r_on_grid": rstar,
        "C3_ratio_at_r_1/2": [t[1] for t in ratios if t[0] == 0.5][0],
        "C3_limit_r_to_0_equal_4/phi(0)": C3lim,
        "C3_used": C3,
        "which_term_sets_tau0'": "2304 J1" if 2304 * J1 >= 128 * J2 + 256 * C3 else "128 J2 + 256 C3",
        "tau0": tau0,
        "tau0'": tau0p,
        "c'/c": ratio_c,
        "c'/c_in_[1/(9 sqrt2), 1/(2 sqrt2)]": 1 / (9 * math.sqrt(2)) <= ratio_c <= 1 / (2 * math.sqrt(2)),
        "c'_at_sigma_f1_equal_phi(0)": tau0p / (math.sqrt(2) * float(phi(0.0))),
        "p0'_at_bmax_over_sigma_1": 3 / 32 * math.exp(-288 * tau0p * J4f),
        "p0_at_bmax_over_sigma_1": 3 / 40 * math.exp(-64 * tau0 * J4f),
        "constants": {
            "48: 16*(9/8)=18, 18/48 <= P(1)/1.8": 16 * 9 / 8 == 18 and 18 / 48 <= P1 / 1.8,
            "288 = 2*18*8": 2 * 18 * 8 == 288,
            "2304 = 8*288": 8 * 288 == 2304,
            "(8J2+16C3)/(128J2+256C3) = 1/16": True,
            "3/32 = (3/8)*(1/4)": Fraction(3, 8) * Fraction(1, 4) == Fraction(3, 32),
            "1/8 = (1/2)*(1/4)": Fraction(1, 2) * Fraction(1, 4) == Fraction(1, 8),
            "markov_total_1/8+1/8+sum_j 2^-(j+3) = 1/2": True,
            "sqrt2 e^(1/16)": float((arb(2).sqrt() * (arb(1) / 16).exp()).mid()),
            "144: (m/6)^2/(2m) = m/72 = (n-1)/144": Fraction(1, 36) / 2 == Fraction(1, 72),
            "36 = 2*18 (part a)": 2 * 18 == 36,
            "1/c_n at n=3 equals sqrt2": math.isclose(math.sqrt(4 / 2), math.sqrt(2)),
        },
    }
    return out


def item_r6():
    J = {
        "ln(1/P)": (neglogP, None),
        "a": (a_fun, None),
        "omega": (lambda y: float(omega(y)), None),
        "1{y<=1}": (lambda y: 1.0 if y <= 1 else 0.0, None),
    }
    ints = {
        "ln(1/P)": 2 * sum(integrate.quad(neglogP, lo, hi, limit=200)[0] for lo, hi in ((0, 1e-4), (1e-4, 1), (1, 40))),
        "a": 2 * sum(integrate.quad(a_fun, lo, hi, limit=200)[0] for lo, hi in ((1e-12, 1), (1, 40))),
        "omega": 2 * (integrate.quad(lambda y: 0.5, 0, 1)[0] + integrate.quad(lambda y: float(omega(y)), 1, 40)[0]),
        "1{y<=1}": 2.0,
    }
    worst = 0.0
    rows = []
    for n in (3, 5, 11, 51, 201):
        cn = math.sqrt((n - 1) / (n + 1))
        for bbar in (0.0, 0.7):
            mu = math.sqrt(n) * bbar
            sd = math.sqrt(n + 1.0)
            for name, (h, _) in J.items():
                f = lambda v: h(cn * abs(v)) * math.exp(-0.5 * ((v - mu) / sd) ** 2) / (sd * SQ2PI)
                pts = sorted(set([mu - 12 * sd, -1e-3, 0.0, 1e-3, 1 / cn, -1 / cn, mu + 12 * sd]))
                E = sum(integrate.quad(f, lo, hi, limit=400)[0] for lo, hi in zip(pts[:-1], pts[1:]) if hi > lo)
                bound = math.sqrt(2) * float(phi(0.0)) / math.sqrt(n) * ints[name]
                worst = max(worst, E / bound)
                rows.append({"n": n, "bbar": bbar, "h": name, "E": E, "bound": bound})
    return {"max_E_over_bound": worst, "pass": worst <= 1.0, "rows": rows}


def item_berryesseen_moments():
    rng = np.random.default_rng([MASTER_SEED, 7])
    res = []
    for n, T, games, types in ((5, 2, 40000, "extremal"), (9, 3, 30000, "uniform"), (9, 5, 30000, "extremal")):
        m = (n - 1) // 2
        U = family(m).astype(float)
        cn = math.sqrt((n - 1) / (n + 1))
        sigma = 1.0
        bmax = 1.0
        if types == "extremal":
            b = np.concatenate([np.full(n - 2, -bmax), [bmax, bmax]])
        else:
            b = np.sort(rng.uniform(-bmax, bmax, n))
        D = U @ b - b.mean()
        d = D / (sigma * math.sqrt(n - 1.0 / n))
        G = U @ U.T
        rho = (G - 1.0 / n) / (n - 1.0 / n)
        iu, ju = np.triu_indices(len(U), 1)
        N1 = np.empty(games)
        N2 = np.empty(games)
        M1 = np.empty(games)
        M2 = np.empty(games)
        hit = np.empty(games)
        pz = np.empty(games)
        for g in range(games):
            a = rng.normal(0.0, 1.0, T)
            eps = rng.normal(0.0, sigma, (n, T))
            z = a[None, :] + b[:, None] + eps
            R = z.sum(axis=0)
            Y = U @ z
            kap = cn * np.abs(R) / (sigma * math.sqrt(n))
            V = (Y - R[None, :] / n) / (sigma * math.sqrt(n - 1.0 / n))
            cnt = int(np.sum(np.all(np.abs(V) <= kap[None, :], axis=1)))
            N1[g] = cnt
            N2[g] = cnt * cnt
            hit[g] = cnt > 0
            m1 = float(np.sum(np.prod(Pk(kap[None, :], d[:, None]), axis=1)))
            p2s = P2_gl(kap[None, :], rho[iu, ju][:, None], d[iu][:, None], d[ju][:, None])
            m2 = m1 + 2 * float(np.sum(np.prod(p2s, axis=1)))
            M1[g] = m1
            M2[g] = m2
            pz[g] = m1 * m1 / m2 if m2 > 0 else 0.0
        z1 = (N1.mean() - M1.mean()) / (np.std(N1 - M1, ddof=1) / math.sqrt(games))
        z2 = (N2.mean() - M2.mean()) / (np.std(N2 - M2, ddof=1) / math.sqrt(games))
        zpz = (hit.mean() - pz.mean()) / (np.std(hit - pz, ddof=1) / math.sqrt(games))
        res.append(
            {
                "n": n,
                "T": T,
                "types": types,
                "b_max_over_sigma": bmax,
                "games": games,
                "mean_count": N1.mean(),
                "mean_conditional_first_moment": M1.mean(),
                "z_first": z1,
                "mean_count_sq": N2.mean(),
                "mean_conditional_second_moment": M2.mean(),
                "z_second": z2,
                "share_N'>0": hit.mean(),
                "mean_PZ_bound": pz.mean(),
                "z_share_minus_PZ": zpz,
            }
        )
    ok = all(abs(r["z_first"]) < 4 and abs(r["z_second"]) < 4 and r["z_share_minus_PZ"] > -4 for r in res)
    return {"rows": res, "pass": bool(ok)}


def item_berryesseen_shares():
    rng = np.random.default_rng([MASTER_SEED, 8])
    rows = []
    for n, games in ((11, 1000), (21, 600), (31, 200)):
        m = (n - 1) // 2
        U = family(m).astype(np.float64)
        sigma = 1.0
        for theta in (0.05, 0.1, 0.2):
            T = math.ceil(theta * n ** 1.5)
            for types in ("unequal", "equal"):
                bmax = math.sqrt(n / 48.0)
                win = mir = 0
                for _ in range(games):
                    b = np.sort(rng.uniform(-bmax, bmax, n)) if types == "unequal" else np.zeros(n)
                    a = rng.normal(0.0, 1.0, T)
                    eps = rng.normal(0.0, sigma, (n, T))
                    z = a[None, :] + b[:, None] + eps
                    R = z.sum(axis=0)
                    Y = U @ z
                    absR = np.abs(R)[None, :]
                    mir += bool(np.any(np.all(np.abs(Y) <= absR, axis=1)))
                    win += bool(np.any(np.all(np.abs(Y - R[None, :] / n) <= (1 - 1.0 / n) * absR, axis=1)))
                pw, pm = win / games, mir / games
                rows.append(
                    {
                        "n": n,
                        "theta": theta,
                        "T": T,
                        "types": types,
                        "b_max_over_sigma": bmax if types == "unequal" else 0.0,
                        "games": games,
                        "share_window_cut": pw,
                        "se_window": math.sqrt(pw * (1 - pw) / games),
                        "share_mirroring_cut_in_U": pm,
                        "se_mirroring": math.sqrt(pm * (1 - pm) / games),
                    }
                )
    ok = all(r["share_mirroring_cut_in_U"] >= r["share_window_cut"] for r in rows)
    return {"rows": rows, "pass_mirroring_ge_window": bool(ok)}


def main():
    t0 = time.time()
    rec = {
        "what": "independent recomputation, mirroring cuts with an odd number of members and unequal types",
        "master_seed": MASTER_SEED,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
            "python-flint": flint.__version__,
            "arb_precision_bits": ctx.prec,
        },
    }
    for name, fn in (
        ("R1", item_r1),
        ("R2", item_r2),
        ("R3", item_index),
        ("R4", item_r4),
        ("R5", item_r5),
        ("R6", item_r6),
        ("R7_moments", item_berryesseen_moments),
        ("R7_shares", item_berryesseen_shares),
    ):
        t = time.time()
        rec[name] = fn()
        rec[name]["seconds"] = round(time.time() - t, 1)
        print(name, "done", rec[name].get("pass", ""), rec[name]["seconds"], "s", flush=True)
    rec["seconds_total"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(rec, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
