r"""plateau_constants.py: every numerical constant of a working note recomputed, and the
elementary inequalities of its proofs scanned on grids. No randomness. Floating point (computed, not certified).

  N1  gamma_0 = 2/sqrt(e), and binom(q-1, a-1) <= exp(gamma_0 sqrt(q a)) for 1 <= a <= q <= 600 (Theorem A, step 6);
  N2  the bracket K(c, lam0, q) = lam0 + (c/(lam0 sqrt q)) exp(-mu sqrt q)(1 + 2/(mu sqrt q)), mu = lam0^2/(2c) - gamma_0:
      Theorem A uses c = 2, lam0 = 2.95; Theorem D uses c = (1 + sqrt R(1))^2, lam0 = 4.9. Values at q = 2 (the
      largest, K decreases in q) and the limits;
  N3  R(1) = 6 [1/2 + e^(1/2) Phi(1) - 1 - 1/sqrt(2 pi) - 1/4]/sqrt(2/pi) (Lemma 8), also by quadrature, and the
      threshold constant lam0^2 (3 pi/2)/(R (1 + sqrt R)^2) of Theorem D;
  N4  Lemma 5: for 40 <= N, N (1 - Phi(sqrt(ln N))) >= 1, and E max_N (quadrature) against
      (1 - 1/e) sqrt(ln N) - 1/sqrt(2 pi); and the tail bound 1 - Phi(u) >= u phi(u)/(1 + u^2);
  N5  the constants of Theorem B: g(1/3), the pair constant, the code constant at s^2 = 1/8 for even q >= 36, the
      smallest value of [bound]/q^(5/4) over 4 <= q <= 2000, and the asymptotic constant sup_s s sqrt(0.2122 g(1/2 - s));
  N6  Theorem B evaluated (plateau_common.W_lower) against 0.015 tau^(3/4) n^(-1/2) q^(5/4) on a grid of (n, tau, q);
  N7  the bounds on phi and Pi-bar used in Theorem C, on a grid; the identity A_k = 1/(Pi-bar (1 + chi)); condition (S)
      and chi, psi for weights {1, 2}, tau = 1/16, at the sizes of the working note;
  N8  the constants C_up(tau), C_lo(tau), C_D(tau) of Theorems C and D at tau = 1/16;
  N9  Gamma_q <= tau^2/(8 sqrt(2 pi)(n - q)) on a grid, the drift bound of Corollary E, and T_1 at n = 10, k = 5;
  N10 Lemma 8: the two bounds on the moment generating function of one market's pivot cost, against quadrature
      of the exact function E exp(+-mu f) = int 2 p_m(x) E exp(+-mu (sigma g - u x)^+) dx;
  N11 the constants of Proposition F (0.49723, 2.8810, 2983.1, 0.35257).

Record: paper1a/results/plateau-order/constants.json and constants.txt.
Run: python paper1a/code/checks/plateau_constants.py     (under a minute)
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, ndtr

import plateau_common as pc
import jointregime_common as rc
import runmeta

VERSION = "1.2"
SQ2PI = math.sqrt(2.0 * math.pi)


def K(c, lam0, q):
    mu = lam0 * lam0 / (2.0 * c) - pc.GAMMA0
    x = mu * math.sqrt(q)
    return lam0 + (c / (lam0 * math.sqrt(q))) * math.exp(-x) * (1.0 + 2.0 / x)


def R_of(nu):
    """R(nu) = 6 E[e^(nu g+) - 1 - nu g+ - nu^2 g+^2/2] / (nu^3 E g+^3), closed form."""
    val = 0.5 + math.exp(nu * nu / 2.0) * ndtr(nu) - 1.0 - nu / SQ2PI - nu * nu / 4.0
    return 6.0 * val / (nu ** 3 * math.sqrt(2.0 / math.pi))


def R_quad(nu):
    f = lambda x: (math.exp(nu * x) - 1.0 - nu * x - (nu * x) ** 2 / 2.0) * math.exp(-x * x / 2.0) / SQ2PI
    return 6.0 * quad(f, 0.0, 40.0)[0] / (nu ** 3 * math.sqrt(2.0 / math.pi))


def eps(s, tau):
    return s + tau / 2.0 - math.sqrt(s * s + s * tau)


def explicit_lower(q):
    """The explicit chain of Theorem B in units tau^(3/4) n^(-1/2): pair bound for even q >= 4, code bound with
    s^2 = 1/8 for even q >= 36, odd q through q - 1. Returns the bound (not divided by q^(5/4))."""
    if q < 4:
        return 0.0
    if q % 2 == 1:
        return explicit_lower(q - 1)
    c0 = 8.0 / (3.0 * math.pi * math.sqrt(2.0))
    pair = math.sqrt(c0 * pc.gfun(1.0 / 3.0)) * (q / 2.0) ** 0.75 / SQ2PI
    best = pair
    if q >= 36:
        s = math.sqrt(1.0 / 8.0)
        delta2 = c0 * pc.gfun(0.5 - s) * (q / 2.0) ** 1.5
        mN = (1.0 - 1.0 / math.e) * math.sqrt(q / 8.0 - math.log(2.0)) - 1.0 / SQ2PI
        best = max(best, math.sqrt(delta2 / 2.0) * mN)
    return best


def main():
    pc.RECORD.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=None, seeds="no randomness",
                         settings=dict(arithmetic="double precision; quadrature scipy.integrate.quad"))
    out, L = {}, []
    L.append(f"plateau_constants.py version {VERSION}, {meta['started']}. Computed in double precision, not certified.")
    worst = -math.inf
    for q in range(2, 601):
        a = np.arange(1, q + 1)
        lb = gammaln(q) - gammaln(a) - gammaln(q - a + 1)
        worst = max(worst, float((lb - pc.GAMMA0 * np.sqrt(q * a)).max()))
    out["N1"] = dict(gamma0=pc.GAMMA0, largest_log_excess=worst)
    L.append(f"N1 gamma_0 = {pc.GAMMA0:.6f}; largest of log binom(q-1, a-1) - gamma_0 sqrt(q a) over 2 <= q <= 600: "
             f"{worst:.4f} (must be <= 0).")
    R1, R1q = R_of(1.0), R_quad(1.0)
    cR = (1.0 + math.sqrt) ** 2
    KA = [K(2.0, 2.95, q) for q in (2, 3, 4, 10, 100, 10 ** 6)]
    KD = [K(cR, 4.9, q) for q in (2, 3, 4, 10, 100, 10 ** 6)]
    mono_A = all(K(2.0, 2.95, q + 1) <= K(2.0, 2.95, q) for q in range(2, 2000))
    mono_D = all(K(cR, 4.9, q + 1) <= K(cR, 4.9, q) for q in range(2, 2000))
    thrD = 4.9 ** 2 * (1.5 * math.pi) / (R1 * cR)
    out["N2"] = dict(K_A=KA, K_D=KD, decreasing_A=mono_A, decreasing_D=mono_D,
                     limit_A=2.0 * math.sqrt(pc.GAMMA0), limit_D=math.sqrt(2.0 * cR * pc.GAMMA0))
    out["N3"] = dict(R1=R1, R1_quadrature=R1q, c_R=cR, threshold_D=thrD, R_half=R_of(0.5), R_two=R_of(2.0))
    L.append(f"N2 Theorem A bracket K(2, 2.95, q) at q = 2, 3, 4, 10, 100, 10^6: " + ", ".join(f"{x:.4f}" for x in KA)
             + f"; nonincreasing in q on 2..2000: {mono_A}. So K <= {KA[0]:.4f} < 3.26; "
               f"3.26 sqrt(2/(3 pi)) = {3.26 * pc.SBAR_C:.4f}. Infimum over lam0 of the limit: 2 sqrt(gamma_0) = "
               f"{2.0 * math.sqrt(pc.GAMMA0):.4f}, times sqrt(2/(3 pi)) = {2.0 * math.sqrt(pc.GAMMA0) * pc.SBAR_C:.4f}.")
    L.append(f"   Theorem D bracket K(c_R, 4.9, q) at the same q: " + ", ".join(f"{x:.4f}" for x in KD)
             + f"; nonincreasing: {mono_D}. So K <= {KD[0]:.4f} < 5.39; 5.39 sqrt(2/(3 pi)) = {5.39 * pc.SBAR_C:.4f}.")
    L.append(f"N3 R(1) = {R1:.6f} (closed form), {R1q:.6f} (quadrature); c_R = (1 + sqrt R(1))^2 = {cR:.5f}; "
             f"threshold constant 4.9^2 (3 pi/2)/(R c_R) = {thrD:.4f} < 11.6. R(1/2) = {R_of(0.5):.4f}, R(2) = {R_of(2.0):.4f}.")
    Ns = [40, 41, 50, 64, 100, 1000, 10 ** 4, 10 ** 6, 10 ** 9, 10 ** 12]
    rows = []
    ok_cond = True
    for N in Ns:
        u = math.sqrt(math.log(N))
        cond = N * ndtr(-u)
        ok_cond &= cond >= 1.0
        rows.append(dict(N=N, N_tail=cond, emax=pc.emax_iid_exact(N),
                         bound=(1.0 - 1.0 / math.e) * u - 1.0 / SQ2PI, lemma5=pc.emax_iid_lb(math.log(N))))
    grid = np.arange(40, 200001)
    cond_all = bool(np.all(grid * ndtr(-np.sqrt(np.log(grid))) >= 1.0))
    us = np.linspace(0.0, 12.0, 24001)
    tail_ok = bool(np.all(ndtr(-us) >= us * np.exp(-us * us / 2.0) / SQ2PI / (1.0 + us * us) - 1e-300))
    out["N4"] = dict(rows=rows, condition_holds_40_to_200000=cond_all, tail_bound_holds=tail_ok)
    L.append(f"N4 N (1 - Phi(sqrt(ln N))) >= 1 for every integer 40 <= N <= 200000: {cond_all} "
             f"(at N = 39: {39 * ndtr(-math.sqrt(math.log(39))):.4f}; the proof covers larger N). "
             f"1 - Phi(u) >= u phi(u)/(1 + u^2) on a grid of u in [0, 12]: {tail_ok}.")
    L.append("   | N | E max_N (quadrature) | Lemma 5, best u | (1 - 1/e) sqrt(ln N) - 1/sqrt(2 pi) |")
    L.append("   |---|---|---|---|")
    for r in rows:
        L.append(f"   | {r['N']:.0e} | {r['emax']:.4f} | {r['lemma5']:.4f} | {r['bound']:.4f} |")
    c0 = 8.0 / (3.0 * math.pi * math.sqrt(2.0))
    g13 = pc.gfun(1.0 / 3.0)
    pairc = math.sqrt(c0 * g13) * 0.5 ** 0.75 / SQ2PI
    ratios = {q: explicit_lower(q) / q ** 1.25 for q in range(4, 2001)}
    qmin = min(ratios, key=ratios.get)
    ss = np.linspace(0.01, 0.49, 4801)
    asy = ss * np.sqrt(c0 * 2.0 ** -1.5 * pc.gfun(0.5 - ss))
    out["N5"] = dict(c0=c0, g_one_third=g13, pair_constant=pairc, g_band=pc.gfun(0.5 - math.sqrt(1.0 / 8.0)),
                     smallest_ratio=ratios[qmin], at_q=qmin, ratio_36=ratios[36], ratio_2000=ratios[2000],
                     asymptotic=float(asy.max()), asymptotic_s=float(ss[int(asy.argmax())]))
    L.append(f"N5 8/(3 pi sqrt 2) = {c0:.5f}; g(1/3) = {g13:.5f}; pair constant sqrt(c0 g(1/3)) 2^(-3/4)/sqrt(2 pi) = "
             f"{pairc:.5f}; g(1/2 - 8^(-1/2)) = {pc.gfun(0.5 - math.sqrt(1.0 / 8.0)):.5f}. Explicit bound / q^(5/4): "
             f"smallest over 4 <= q <= 2000 is {ratios[qmin]:.5f} at q = {qmin} (so 0.015 holds); at q = 36: "
             f"{ratios[36]:.5f}; at q = 2000: {ratios[2000]:.5f}. Asymptotic constant sup_s s sqrt(c0 2^(-3/2) g(1/2 - s)) = "
             f"{asy.max():.5f} at s = {ss[int(asy.argmax())]:.3f}.")
    cnt = bad = 0
    lo_ratio = math.inf
    for tau in (1.0 / 64, 1.0 / 16, 0.25, 1.0, 1.9):
        for n in (5, 6, 8, 10, 15, 20, 30, 40, 60, 100, 200, 400, 1000):
            for q in sorted({4, 5, 6, 7, 8, 10, 12, 20, 35, 36, 37, 50, 100, n // 4, n // 2, n - 1}):
                if not (4 <= q <= n - 1):
                    continue
                val, _ = pc.W_lower(n, tau, q)
                ref = 0.015 * tau ** 0.75 / math.sqrt(n) * q ** 1.25
                cnt += 1
                bad += val < ref
                lo_ratio = min(lo_ratio, val / ref)
    out["N6"] = dict(cases=cnt, below=int(bad), smallest_ratio=lo_ratio)
    L.append(f"N6 Theorem B evaluated against 0.015 tau^(3/4) n^(-1/2) q^(5/4): {cnt} cases, below in {bad}, "
             f"smallest ratio {lo_ratio:.3f}.")
    cnt = bad = 0
    worst_id = 0.0
    for tau in (1.0 / 64, 1.0 / 16, 0.25, 1.0, 1.9):
        for n in (3, 4, 5, 8, 10, 15, 20, 40, 100, 1000):
            Pi = n * float(pc.phi(1, n, tau))
            cnt += 1
            bad += not ((tau / 2 - n * tau * tau / (8.0 * (n - 1))) / SQ2PI <= Pi * (1 + 1e-12)
                        and Pi <= (tau / 2 + tau * tau / 8.0) / SQ2PI * (1 + 1e-12))
            for a in range(1, n):
                ph = float(pc.phi(a, n, tau))
                lo = (a * tau / (2.0 * n) - tau * tau / (8.0 * (n - a))) / SQ2PI
                hi = (a * tau / (2.0 * n) + tau * tau / (8.0 * n)) / SQ2PI
                cnt += 1
                bad += not (lo <= ph + 1e-15 and ph <= hi + 1e-15)
            for k in range(1, n):
                lp = rc.limit_profile(n, k, tau)
                if lp["F_inf"] >= 1.0:
                    continue
                phl = float(pc.phi(n - k, n, tau))
                A = lp["L"] / (2.0 * lp["Pi"] * (lp["dH"] + phl))
                A2 = 1.0 / (Pi * (1.0 + phl / lp["dH"]))
                worst_id = max(worst_id, abs(A - A2) / A)
    out["N7"] = dict(cases=cnt, violations=int(bad), identity_largest_relative_difference=worst_id)
    L.append(f"N7 bounds on phi(a) and Pi-bar: {cnt} cases, violations {bad}. Identity A_k = 1/(Pi-bar (1 + chi)): largest "
             f"relative difference {worst_id:.1e}.")
    rowsS = []
    tau = 1.0 / 16
    for n in (10, 15, 20, 25, 30, 40):
        ks = []
        chis, psis = [], []
        for k in range(1, n):
            lp = rc.limit_profile(n, k, tau)
            if lp["dH"] / k > float(pc.phi(1, n, tau)):
                ks.append(k)
                chis.append(float(pc.phi(n - k, n, tau)) / lp["dH"])
                psis.append(float(pc.phi(k, n, tau)) / lp["dH"])
        rowsS.append(dict(n=n, S_from=min(ks), S_to=max(ks), chi_max=max(chis), psi_max=max(psis)))
    out["N7_S"] = rowsS
    L.append("   Condition (S), weights {1, 2}, tau = 1/16: " + "; ".join(
        f"n = {r['n']}: k = {r['S_from']} to {r['S_to']}, largest chi {r['chi_max']:.3f}, largest psi {r['psi_max']:.3f}"
        for r in rowsS) + ".")
    Cup = 3.26 * pc.SBAR_C * SQ2PI / (0.5 - tau / 4.0)
    CD = 5.39 * pc.SBAR_C * SQ2PI / (0.5 - tau / 4.0)
    Clo = 0.015 * SQ2PI / (0.5 + tau / 8.0)
    out["N8"] = dict(tau=tau, C_up=Cup, C_D=CD, C_lo=Clo, sbar_sqrt2pi=pc.SBAR_C * SQ2PI,
                     theta0=thrD * tau ** -0.5)
    L.append(f"N8 sqrt(2/(3 pi)) sqrt(2 pi) = {pc.SBAR_C * SQ2PI:.5f} = sqrt(4/3). At tau = 1/16: C_up = "
             f"{Cup:.3f}, C_up tau^(-1/4) = {Cup * tau ** -0.25:.2f}; C_D = {CD:.3f}, C_D tau^(-1/4) = "
             f"{CD * tau ** -0.25:.2f}; C_lo = {Clo:.4f}, C_lo tau^(-1/4) = {Clo * tau ** -0.25:.4f}, times (1/2)^(9/4): "
             f"{Clo * tau ** -0.25 * 0.5 ** 2.25:.4f}; threshold of Theorem D in theta: 11.6 tau^(-1/2) = {11.6 * 4:.1f}.")
    cnt = bad = 0
    hi = worst_phi = 0.0
    for tau_ in (1.0 / 64, 1.0 / 16, 0.25, 1.0, 1.9):
        for n in (3, 5, 10, 20, 40, 100, 1000):
            for q in range(1, n):
                G = pc.gamma_gap(q, n, tau_)
                bnd = tau_ * tau_ / (8.0 * SQ2PI * (n - q))
                cnt += 1
                bad += not (-1e-18 <= G <= bnd * (1 + 1e-12))
                worst_phi = max(worst_phi, abs(float(pc.phi_stable(q, n, tau_)) - float(pc.phi(q, n, tau_)))
                                / float(pc.phi_stable(q, n, tau_)))
                if q >= 2:
                    hi = max(hi, G / bnd)
    n, k = 10, 5
    lp = rc.limit_profile(n, k, tau)
    A = lp["L"] / (2.0 * lp["Pi"] * (lp["dH"] + float(pc.phi(n - k, n, tau))))
    G5 = pc.gamma_gap(5, n, tau)
    drift = A * ((1.0 - lp["F_inf"]) * G5 + G5)
    drift_bound = tau * (1.0 / k + 1.0 / (n - k)) / (4.0 - 2.0 * tau)
    out["N9"] = dict(cases=cnt, violations=int(bad), largest_ratio=hi, phi_forms_largest_relative_difference=worst_phi, drift_n10_k5=drift, drift_bound_n10_k5=drift_bound,
                     T1_with_plateau_4p10=(4.10 / drift) ** 2)
    L.append(f"N9 0 <= Gamma_q <= tau^2/(8 sqrt(2 pi)(n - q)), Gamma_q from the form without cancellation: {cnt} cases, violations {bad}, largest ratio {hi:.4f}; phi and phi_stable differ by at most {worst_phi:.1e} (relative). "
             f"n = 10, k = 5, tau = 1/16: drift coefficient A_k[(1 - F_inf) Gamma_l + Gamma_k] = {drift:.3e}, its bound "
             f"tau (1/k + 1/l)/(4 - 2 tau) = {drift_bound:.3e}; with the plateau 4.10, T_1 = {(4.10 / drift) ** 2:.2e}.")
    cnt = bad = 0
    hi_plus = hi_minus = 0.0
    for tau_ in (1.0 / 64, 1.0 / 16, 0.25, 1.0, 1.9):
        for n in (3, 5, 10, 20, 40, 100):
            v = 1.0 + tau_ / n
            for a in sorted({1, 2, max(1, n // 4), n // 2, n - 1}):
                sig = math.sqrt(tau_ * a * (1.0 - a / n))
                u = n - a
                B = 2.0 * sig ** 3 / (3.0 * math.pi * u * math.sqrt(v))
                ph = float(pc.phi_stable(a, n, tau_))
                dens = lambda x: 2.0 * math.exp(-x * x / (2.0 * v)) / math.sqrt(2.0 * math.pi * v)
                xmax = 14.0 * sig / u
                for nu in (0.1, 0.5, 1.0):
                    mu = nu / sig
                    f = lambda x: dens(x) * (-ndtr(-u * x / sig) + math.exp(-mu * u * x + nu * nu / 2.0)
                                             * ndtr(nu - u * x / sig))
                    val = math.log1p(quad(f, 0.0, xmax, limit=200)[0]) - mu * ph
                    r = val / (mu * mu * B * R_of(nu) / 2.0)
                    hi_plus = max(hi_plus, r)
                    cnt += 1
                    bad += r > 1.0 + 1e-6
                for nu in (0.5, 1.0, 3.0):
                    mu = nu / sig
                    f = lambda x: dens(x) * (-ndtr(-u * x / sig) + math.exp(mu * u * x + nu * nu / 2.0)
                                             * ndtr(-nu - u * x / sig))
                    val = math.log1p(quad(f, 0.0, xmax, limit=200)[0]) + mu * ph
                    r = val / (mu * mu * B / 2.0)
                    hi_minus = max(hi_minus, r)
                    cnt += 1
                    bad += r > 1.0 + 1e-6
    out["N10"] = dict(cases=cnt, violations=int(bad), largest_ratio_plus=hi_plus, largest_ratio_minus=hi_minus)
    L.append(f"N10 Lemma 8 against quadrature of the exact moment generating functions (nu = mu sigma_a in 0.1, 0.5, 1 "
             f"for (b); 0.5, 1, 3 for (a)): {cnt} cases, violations {bad}; largest ratio of ln E exp(mu (f - phi)) to "
             f"mu^2 B R(nu)/2: {hi_plus:.4f}; of ln E exp(-mu (f - phi)) to mu^2 B/2: {hi_minus:.4f} (both must be <= 1).")
    xF = c0 * (2.0 ** 1.5 - 2.0)
    f4 = 8.0 * 2.0 ** 2.5 / (5.0 * math.pi)
    Eg5 = quad(lambda x: x ** 5 * math.exp(-x * x / 2.0) / SQ2PI, 0.0, 40.0)[0]
    yF = 256.0 * f4
    out["N11"] = dict(x=xF, f4=f4, E_gplus_5=Eg5, E_gplus_5_closed=4.0 * math.sqrt(2.0 / math.pi), y=yF,
                      kappa=yF / xF ** 2, front=math.sqrt(xF) / 2.0, C_F=0.352 * SQ2PI / (0.5 + tau / 8.0),
                      floor_factor_theta100_n40=(3.0 + 2984.0 / (tau ** 0.5 * 100.0 * 40.0 ** 0.5)) ** -0.5)
    L.append(f"N11 Proposition F: c0 (2^(3/2) - 2) = {xF:.5f}; E (g+)^5 = {Eg5:.5f} (quadrature), 4 sqrt(2/pi) = "
             f"{4.0 * math.sqrt(2.0 / math.pi):.5f}; 8 2^(5/2)/(5 pi) = {f4:.4f}; y = 256 times that = {yF:.2f}; "
             f"y/x^2 = {yF / xF ** 2:.1f} < 2984; sqrt(x)/2 = {math.sqrt(xF) / 2.0:.5f} > 0.352. At tau = 1/16: "
             f"C_F = {0.352 * SQ2PI / (0.5 + tau / 8.0):.4f}; the factor (3 + 2984/(tau^(1/2) theta n^(1/2)))^(-1/2) at "
             f"theta = 100, n = 40 is {(3.0 + 2984.0 / (tau ** 0.5 * 100.0 * 40.0 ** 0.5)) ** -0.5:.4f}.")
    out["run"] = runmeta.public(runmeta.finish(meta))
    L.append(f"Runtime {out['run']['seconds']} s.")
    runmeta.write_json(pc.RECORD / "constants.json", out)
    with open(pc.RECORD / "constants.txt", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
