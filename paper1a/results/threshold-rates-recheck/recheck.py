"""Independent recheck for the independent check of a working note

Written by the independent checker, not derived from the author's script. Master seed 20261202 with numpy
default_rng([MASTER, block, ...]); no hash() of strings. Output: recheck.json next to this file.
Nothing here is part of a proof: each block looks for an error in a stated inequality or constant.
Run: python3 recheck.py   (from this directory; about two minutes)
"""
import json
import math
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import integrate, special, stats

MASTER = 20261202
OUT = {}
phi = lambda y: math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
P = lambda k: math.erf(k / math.sqrt(2))


def block(name):
    def deco(f):
        def run():
            t = time.time()
            OUT[name] = f()
            OUT[name + "_seconds"] = round(time.time() - t, 2)
        return run
    return deco


@block("A_hermite_bound")
def a_hermite():
    """Lemma B(a): |He_j(y)| e^{-y^2/4}/sqrt(j!) <= 1, j <= 150, y in [0, 60], mpmath 50 digits."""
    mp.mp.dps = 50
    worst = (0, None, None)
    for j in range(0, 151):
        for y in np.linspace(0, 60, 601):
            yy = mp.mpf(y)
            v = abs(mp.hermite(j, yy / mp.sqrt(2))) * mp.power(2, -mp.mpf(j) / 2)
            r = v * mp.exp(-yy * yy / 4) / mp.sqrt(mp.factorial(j))
            if r > worst[0]:
                worst = (float(r), j, float(y))
    return {"max_ratio": worst[0], "at_j": worst[1], "at_y": worst[2], "j_max": 150, "y_grid": "0..60 step 0.1"}


@block("B_interval_hermite_moments")
def b_interval():
    """Lemma B(b): |E[He_R(X) | |X| <= k]| / sqrt(R!) for R <= 40, k on a log grid; claim <= 1.4."""
    mp.mp.dps = 40
    worst = (0, None, None)
    for k in np.geomspace(1e-3, 15, 120):
        kk = mp.mpf(k)
        Pk = mp.erf(kk / mp.sqrt(2))
        for R in range(2, 41, 2):
            he = lambda R_, y: mp.hermite(R_, y / mp.sqrt(2)) * mp.power(2, -mp.mpf(R_) / 2)
            ph = lambda y: mp.exp(-y * y / 2) / mp.sqrt(2 * mp.pi)
            val = -2 * (he(R - 1, kk) * ph(kk) - he(R - 1, 0) * ph(0))
            r = abs(val / Pk) / mp.sqrt(mp.factorial(R))
            if r > worst[0]:
                worst = (float(r), R, float(k))
    w_vals = [-2 * k * phi(k) / P(k) for k in np.geomspace(1e-4, 20, 400)]
    return {"max_ratio": worst[0], "at_R": worst[1], "at_k": worst[2],
            "w_range": [min(w_vals), max(w_vals)],
            "sqrt(1-P(1))/P(1)": math.sqrt(1 - P(1)) / P(1), "e^(1/4)": math.exp(0.25)}


@block("C_counting")
def c_counting():
    """Lemma C exactly: I_a <= a^(a/2) (a <= 200), Bell B_s <= s^s (s <= 80), (C3) coefficient sums."""
    I = [1, 1]
    for a in range(2, 201):
        I.append(I[a - 1] + (a - 1) * I[a - 2])
    c1 = all(I[a] ** 2 <= a ** a for a in range(1, 201))
    bell = [1]
    row = [1]
    for s in range(1, 81):
        new = [row[-1]]
        for x in row:
            new.append(new[-1] + x)
        row = new
        bell.append(row[0])
    c2 = all(bell[s] <= s ** s for s in range(1, 81))
    from numpy.polynomial import hermite_e as H
    worst = 0.0
    for mp_ in range(0, 13):
        for q in range(0, 7):
            poly = np.polynomial.Polynomial([0] * mp_ + [1]) * np.polynomial.Polynomial([-1, 0, 1]) ** q
            coef = H.poly2herme(poly.coef)
            m = mp_ + 2 * q
            if m == 0:
                continue
            worst = max(worst, np.sum(np.abs(coef)) / (2 ** q * m ** (m / 2)))
    u = np.geomspace(1e-12, 1e12, 20001)
    c4 = bool(np.all(np.log1p(u) <= (4 / 3) * u ** 0.75 * (1 + 1e-12)))
    return {"C1_ok": c1, "C2_ok": c2, "C3_max_ratio": float(worst), "C4_log_ok": c4}


def pi_halvings(n):
    """Exact law of the overlap of two uniform halvings of n (even) members: rho_m, pi_m."""
    h = n // 2
    m = np.arange(0, h + 1)
    lp = 2 * (special.gammaln(h + 1) - special.gammaln(m + 1) - special.gammaln(h - m + 1)) \
        - (special.gammaln(n + 1) - 2 * special.gammaln(h + 1))
    return 4 * m / n - 1, lp


@block("D_propS_lattice")
def d_props():
    """Proposition S (iv), (v) and the constants 4, 26: exact sums against the printed bounds.
    S1 = sum_{|rho|<=r1} pi e^{n x rho^2/2} against (1-x)^(-1/2) + 4 (1-x)^(-3/2)/sqrt n (x = x_+);
    S2 = (4/3) sum_{|rho|<=r1} pi n |rho|^3 e^{lam1 n rho^2} against 26 (1-x_+)^(-2)/sqrt n with
    lam1 = 1/2 - (1-x_+)/4 (the largest lam1 the hypotheses allow), s-bar = 1."""
    worst1 = worst2 = 0.0
    arg1 = arg2 = None
    for n in list(range(8, 400, 2)) + list(range(400, 6001, 50)):
        rho, lpi = pi_halvings(n)
        for xp in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97]:
            if n * (1 - xp) < 8 / 3:
                continue
            for r1 in [0.5, 0.25, 0.1]:
                sel = np.abs(rho) <= r1
                S1 = np.sum(np.exp(lpi[sel] + n * xp * rho[sel] ** 2 / 2))
                ex1 = (S1 - (1 - xp) ** -0.5) / (4 * (1 - xp) ** -1.5 / math.sqrt(n))
                lam1 = 0.5 - (1 - xp) / 4
                S2 = (4 / 3) * np.sum(n * np.abs(rho[sel]) ** 3 * np.exp(lpi[sel] + lam1 * n * rho[sel] ** 2))
                ex2 = S2 / (26 * (1 - xp) ** -2 / math.sqrt(n))
                if ex1 > worst1:
                    worst1, arg1 = ex1, (n, xp, r1)
                if ex2 > worst2:
                    worst2, arg2 = ex2, (n, xp, r1)
    c = (1 - 0.0) / 4
    const = {
        "e^(1/24)-1": math.exp(1 / 24) - 1, "1.05/24": 1.05 / 24,
        "e^(1/24)*4/sqrt(2pi)": math.exp(1 / 24) * 4 / math.sqrt(2 * math.pi),
        "e^(1/24)*4/3": math.exp(1 / 24) * 4 / 3,
        "(6/e)^(3/2)": (6 / math.e) ** 1.5,
        "bracket(16+16/sqrt8*3.3)": 16 + 16 / math.sqrt(8) * 3.3,
        "S2 const (4/3)*(4/3)e^(1/24)/sqrt(2pi)*35": (4 / 3) * (4 / 3) * math.exp(1 / 24) / math.sqrt(2 * math.pi) * 35,
    }
    return {"S1_excess_over_bound_max": worst1, "S1_at": arg1, "S2_over_bound_max": worst2, "S2_at": arg2,
            "constants": const}


@block("E_propSprime_algebra")
def e_sprime():
    """Proposition S' (i): n^3 <= (1+2/n)(n+1)(n-1)^2, n^2/(n-1)^2 <= 2, n/(n-1)^2 <= 2/n, by integer n."""
    a = [n for n in range(2, 200) if not n ** 3 * n <= (n + 2) * (n + 1) * (n - 1) ** 2]
    b = [n for n in range(2, 200) if not n * n <= 2 * (n - 1) ** 2]
    c = [n for n in range(2, 200) if not n * n <= 2 * (n - 1) ** 2]
    return {"cubic_fails_at": a, "square_fails_at": b, "third_fails_at": c}


@block("F_lemmaG_integral")
def f_lemmag():
    """Lemma G (3): int_0^1 min((2 phi(1) y)^(-3/2), n^2) dy <= (3/(2 phi(1))) n^(2/3), and b <= 1/(2 k phi(1))."""
    p1 = phi(1)
    rows = []
    for n in [10, 100, 1e4, 1e6, 1e9]:
        yn = n ** (-4 / 3) / (2 * p1)
        exact = n * n * yn + (2 * p1) ** -1.5 * 2 * (yn ** -0.5 - 1)
        rows.append([n, exact / ((3 / (2 * p1)) * n ** (2 / 3))])
    ks = np.geomspace(1e-6, 1, 2000)
    b = (1 - np.array([P(k) for k in ks])) / np.array([P(k) for k in ks])
    return {"ratio_to_bound": rows, "b_le_1/(2k phi(1))": bool(np.all(b <= 1 / (2 * ks * p1))),
            "b(1)": (1 - P(1)) / P(1),
            "beta=int b^(3/4)": 2 * integrate.quad(lambda y: ((1 - P(y)) / P(y)) ** 0.75, 0, 40, limit=200)[0]}


@block("G_lemmaMstar_moments")
def g_moments():
    """Lemma M* with every row active, d = 1: simulated moments of C_1, C_2 under Pr and Pr_V against the
    exact finite-n values (n)_k e_k/(2k n^(2k)) and e_k t_k/(2k n^k) of Step 6, and against s_k^2(x).
    Windows [-k_t, k_t] with k_t drawn once (seed [MASTER, 7, 0]); frame V = u/sqrt n for one halving u."""
    n, T, reps = 30, 60, 40000
    rng0 = np.random.default_rng([MASTER, 7, 0])
    kap = np.abs(rng0.normal(0, 1.0, T)) * rng0.uniform(0.05, 1.5, T)
    w = -2 * kap * np.array([phi(k) for k in kap]) / np.array([P(k) for k in kap])
    x = np.sum(w ** 2) / n
    u = np.array([1] * (n // 2) + [-1] * (n // 2)) / math.sqrt(n)
    Pi = np.outer(u, u)

    def stats_C(g):
        C1 = np.einsum("t,rti->r", w, g ** 2 - 1) / (2 * n)
        M = np.einsum("t,rti,rtj->rij", w, g, g)
        D = np.einsum("t,rti->ri", w * w, g ** 2)
        full = np.einsum("rij,rji->r", M, M)
        G2 = np.einsum("rti->rt", g ** 2)
        tt = np.einsum("t,rt->r", w * w, G2 ** 2)
        ii = np.einsum("rii->r", M * M) if False else np.sum(np.einsum("rii->ri", M) ** 2, axis=1)
        both = np.einsum("t,rti->r", w * w, g ** 4)
        C2 = (full - tt - ii + both) / (4 * n * n)
        return C1, C2

    out = {}
    for label, planted in [("null", False), ("planted", True)]:
        rng = np.random.default_rng([MASTER, 7, 1 if planted else 2])
        acc = []
        for chunk in range(reps // 2000):
            g = rng.normal(size=(2000, T, n))
            if planted:
                proj = np.einsum("rti,i->rt", g, u)
                z = stats.truncnorm.rvs(-kap, kap, size=(2000, T), random_state=rng)
                g = g + np.einsum("rt,i->rti", z - proj, u)
            C1, C2 = stats_C(g)
            acc.append(np.stack([C1, C2, C1 * C1, C2 * C2, C1 * C2], axis=1))
        A = np.concatenate(acc)
        mean, se = A.mean(0), A.std(0, ddof=1) / math.sqrt(len(A))
        out[label] = {"mean": mean.tolist(), "se": se.tolist()}
    e1 = np.sum(w ** 2)
    e2 = e1 ** 2 - np.sum(w ** 4)
    sig1, sig2 = n * e1 / (2 * n ** 2), n * (n - 1) * e2 / (4 * n ** 4)
    t2 = np.sum(Pi * Pi.T) - np.sum(np.diag(Pi) ** 2)
    mu1, mu2 = e1 * 1.0 / (2 * n), e2 * t2 / (4 * n ** 2)
    nul, pla = out["null"], out["planted"]
    z = lambda m, s, v: (m - v) / s
    out["x"] = x
    out["z_null_EC1^2_vs_sigma1^2"] = z(nul["mean"][2], nul["se"][2], sig1)
    out["z_null_EC2^2_vs_sigma2^2"] = z(nul["mean"][3], nul["se"][3], sig2)
    out["z_null_EC1C2_vs_0"] = z(nul["mean"][4], nul["se"][4], 0.0)
    out["z_planted_EC1_vs_mu1"] = z(pla["mean"][0], pla["se"][0], mu1)
    out["z_planted_EC2_vs_mu2"] = z(pla["mean"][1], pla["se"][1], mu2)
    out["sigma2^2 - s2^2"] = sig2 - x ** 2 / 4
    out["mu2 - s2^2"] = mu2 - x ** 2 / 4
    out["Step6_eps_2"] = 8 * 1 * max(1, x) ** 2 * 1 / n
    return out


@block("H_theoremR_parameters")
def h_theorem_r():
    """Theorem R: (Q1) for the chosen J, J >= m, the bias exponents, on a grid of (x_-, x_+, ell);
    and Prop Q (2): |b_i| <= e^(V/2)/i!."""
    bad = []
    for xm in [0.05, 0.2, 0.4]:
        for xp in [xm * 1.05, 0.6, 0.9]:
            if xp <= xm or xp >= 1:
                continue
            Vbar = -0.5 * math.log(1 - xp)
            for ell in [1.0, 2.0, 3.0, 5.0, 8.0]:
                J = math.ceil(max(math.e ** 3 * Vbar, ell ** 2 / (2 * xm) + ell + Vbar + math.log(4)))
                m = math.floor(ell ** 2 / (2 * math.e * Vbar))
                for V in np.linspace(xm / 2, Vbar, 7):
                    tail = sum(math.exp((j / 2) * math.log(V) - 0.5 * math.lgamma(j + 1)) for j in range(J + 1, J + 400))
                    lhs = math.exp(ell ** 2 / (4 * V)) * tail
                    if not lhs <= math.exp(-ell - V / 2) / 2:
                        bad.append(("Q1", xm, xp, ell, V))
                if m > J:
                    bad.append(("m>J", xm, xp, ell))
                if not 2 * (J + 1) >= 3 * ell:
                    bad.append(("J+1<3ell/2", xm, xp, ell))
    worstb = 0
    for V in [0.1, 0.5, 1.0, 2.0]:
        for J in [5, 10, 20]:
            b = np.zeros(J + 1)
            for j in range(J + 1):
                for a in range(j // 2 + 1):
                    b[j - 2 * a] += (-1) ** a * V ** a / (math.factorial(a) * math.factorial(j - 2 * a) * 2 ** a)
            worstb = max(worstb, max(abs(b[i]) * math.factorial(i) / math.exp(V / 2) for i in range(J + 1)))
    worstW = 1e9
    for V in [0.05, 0.3, 0.6]:
        xm = 2 * V
        for ell in [1.0, 2.0, 3.0]:
            J = math.ceil(max(math.e ** 3 * V, ell ** 2 / (2 * min(xm, 0.9)) + ell + V + math.log(4)))
            for Y in np.linspace(-ell, ell, 41):
                Wv = sum(V ** (j / 2) * float(mp.hermite(j, Y / math.sqrt(V) / math.sqrt(2))) * 2 ** (-j / 2)
                         / math.factorial(j) for j in range(J + 1))
                worstW = min(worstW, Wv / (2 * math.exp(-ell - V / 2) / 4))
    return {"violations": bad, "max |b_i| i!/e^(V/2)": worstb, "min W/(2 delta) on |Y|<=y": worstW}


@block("I_theoremU_tail")
def i_tail():
    """Lem:tail as used in (U1): simulated lower tail of sum h(kappa_t), h = ln(1/P), against the bound."""
    rng = np.random.default_rng([MASTER, 9, 0])
    n, theta, sig, reps = 400, 0.2, 1.0, 4000
    T = math.ceil(theta * n ** 1.5)
    res = []
    for r in range(reps // 500):
        a = rng.normal(size=(500, T))
        xi = rng.normal(size=(500, T))
        kap = np.abs(math.sqrt(n) * a / sig + xi)
        res.append(np.sum(-np.log(special.erf(kap / math.sqrt(2))), axis=1))
    S = np.concatenate(res)
    h2 = 2 * integrate.quad(lambda y: math.log(1 / P(y)) ** 2, 0, 40)[0]
    mean_est = S.mean()
    ESY2 = T * (1 / math.sqrt(n)) * (1 / math.sqrt(2 * math.pi)) * h2
    out = []
    for tau_frac in [0.02, 0.05, 0.1]:
        tau = tau_frac * mean_est
        emp = float(np.mean(S <= mean_est - tau))
        out.append([tau_frac, emp, math.exp(-tau ** 2 / (2 * ESY2))])
    return {"n": n, "T": T, "reps": reps, "rows[tau/mean, empirical, bound]": out}


@block("J_theoremR_explicit_part")
def j_explicit():
    """Recompute where the explicit part of Theorem R's bound falls below 1/2, with every explicit term of the
    proof (tail, ratio-of-moments term with C_R of Prop S, both biases, both moment terms incl. K^(2m)),
    for even n (c-hat = 1) and odd n (c-hat = 2), with x_- = 0.9 x_inf, x_+ = 1.1 x_inf (the author's choice),
    J_2 by quadrature, s0 = sigma f_1 = 1/sqrt(2 pi), Omega-hat = max(1, 1.1 theta s0 int|w|), s-bar = 4 theta s0 beta.
    The term C n^(-1/3) of Lemma G is not explicit and is left out (as in the note)."""
    s0 = 1 / math.sqrt(2 * math.pi)
    a = lambda y: 2 * y * y * phi(y) ** 2 / P(y) ** 2
    J2 = 2 * integrate.quad(a, 0, 40, limit=200)[0]
    absw = 2 * integrate.quad(lambda y: 2 * y * phi(y) / P(y), 0, 40, limit=200)[0]
    beta = 2 * integrate.quad(lambda y: ((1 - P(y)) / P(y)) ** 0.75, 0, 40, limit=200)[0]
    res = {"J2": J2, "int|w|": absw}
    for theta in (0.1, 0.2, 0.3):
        x = 2 * theta * s0 * J2
        xm, xp = 0.9 * x, 1.1 * x
        Vbar = -0.5 * math.log(1 - xp)
        Om = max(1.0, 1.1 * theta * s0 * absw)
        sbar = 4 * theta * s0 * beta
        CR = 30 * (1 + sbar) * (1 - xp) ** -2
        for par, chat in (("even", 1.0), ("odd", 2.0)):
            Lam = 8 * 1 * 1 * Om * chat ** 2 * 1.4
            first = None
            for lnln in np.arange(1.0, 40.0, 0.25):
                lnn = math.exp(lnln)
                ell = lnn ** 0.25
                K = math.ceil(3 * ell / math.log(1 / xp))
                J = math.ceil(max(math.e ** 3 * Vbar, ell ** 2 / (2 * xm) + ell + Vbar + math.log(4)))
                m = math.floor(ell ** 2 / (2 * math.e * Vbar))
                if m < 1:
                    continue
                sstar = 2 * K * J
                logEbar = math.log(3) + sstar * math.log(Lam) + 4 * sstar * math.log(sstar)
                terms = [
                    1 - ell ** 2 / (2 * math.e * Vbar),
                    math.log(16) + 2 * ell + Vbar + math.log(CR) - 0.5 * lnn,
                    math.log(16) + 2 * ell + Vbar + Vbar - 3 * ell + math.log(1 + 1 / (1 - xp)),
                    2 * m * math.log(K) + logEbar - lnn,
                    math.log(48) + 2 * ell + 2 * Vbar + 2 * K + logEbar - lnn,
                ]
                if special.logsumexp(terms) < math.log(0.5):
                    first = float(lnln)
                    break
            res[f"theta={theta},{par}"] = first
    return res


@block("K_ratio_of_moments")
def k_ratio():
    """Independent computation of the ratio of moments R = sum_m pi_m e^{Psi(rho_m)} of the halvings on simulated
    margins (standard normal shocks and noise, zero types), against (1 - x)^(-1/2): sqrt n times the excess."""
    out = []
    for theta, n in ((0.2, 100), (0.4, 100), (0.2, 400)):
        T = math.ceil(theta * n ** 1.5)
        rng = np.random.default_rng([MASTER, 11, n, int(10 * theta)])
        rho, lpi = pi_halvings(n)
        exc = []
        for draw in range(3):
            kap = np.abs(math.sqrt(n) * rng.normal(size=T) + rng.normal(size=T))
            kap_near = kap[kap < 12]
            x = np.sum((2 * kap * np.array([phi(k) for k in kap]) / np.array([P(k) for k in kap])) ** 2) / n
            Psi = np.zeros(len(rho))
            for j, r in enumerate(rho):
                if abs(r) > 0.999999:
                    Psi[j] = np.sum([-math.log(P(k)) for k in kap_near])
                    continue
                sr = math.sqrt(1 - r * r)
                tot = 0.0
                for k in kap_near:
                    p2 = integrate.quad(lambda y: phi(y) * (special.ndtr((k - r * y) / sr) - special.ndtr((-k - r * y) / sr)),
                                        -k, k, epsabs=1e-14, epsrel=1e-12)[0]
                    tot += math.log(p2 / P(k) ** 2)
                Psi[j] = tot
            R = float(np.sum(np.exp(lpi + Psi)))
            exc.append(math.sqrt(n) * (R - (1 - x) ** -0.5))
        out.append({"theta": theta, "n": n, "T": T, "sqrt_n_excess": exc})
    return out


if __name__ == "__main__":
    OUT["meta"] = {"master_seed": MASTER, "numpy": np.__version__, "mpmath": mp.__version__}
    for f in [a_hermite, b_interval, c_counting, d_props, e_sprime, f_lemmag, g_moments, h_theorem_r, i_tail, j_explicit, k_ratio]:
        f()
    Path(__file__).with_name("recheck.json").write_text(json.dumps(OUT, indent=1, default=float))
    print(json.dumps(OUT, indent=1, default=float))
