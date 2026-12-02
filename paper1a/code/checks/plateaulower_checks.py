r"""plateaulower_checks.py: numerical checks of a working note. They look for errors in the
proofs; none of them is a proof. Floating point and Monte Carlo (computed and estimated, not certified).

  P1  Lemma G1, the identity f_1(A_w) + f_1(Q minus A_w) = s^+ + sqrt(tau/2)(|<w, h>| - b)^+, on simulated markets,
      for random words w, with the pivot costs computed from eta and x directly. Largest absolute difference.
  P2  Lemma G1, the law: the sample covariance matrix of (h_1, ..., h_a, S/sd(S), x) against the identity block and
      zero cross terms; largest |z|.
  P3  Lemma G3, closed forms: J(b) as 2 int p_r(beta, beta) dr against E_P[c^2] by quadrature over P; iota0 and iota2
      against quadrature of J and b^2 J.
  P4  Lemma G3, mu_1: the closed-form lower bound against mu_1 by double quadrature of the exact density of b, on a
      grid that includes the corners (tau = 4, n = 5, q = 4) and q = n - 1; and against the simulated mean of c^2.
  P5  Theorem G on simulated ventures. For each cell (n, tau, q, T): the two-stage word w* is built, and
        - the venture identity Y_{w*} - Y_{w0} = sqrt(tau/(2T)) * gain is checked with the pivot costs themselves;
        - the mean of the gain Y_{w*} - Y_{w0} (whose mean is that of Y_{w*}, with a smaller variance) is compared
          with the bound of Theorem G (with mu_1 by quadrature and with its closed-form lower bound), and with the
          mean of the second-order bound R|c| - R^2/sqrt(2 pi m2);
        - the mean of Y_{w0} is compared with zero;
        - for q <= 12 the two-block maximum (enumeration) and the cover deficit W_T (linear program) of the same
          venture are computed: Y_{w*} <= two-block maximum <= cover deficit must hold in every venture.
  P6  Theorem G evaluated on a grid (best split), beside Theorem B evaluated, Proposition F and Theorem D of the
      note a working note, and the explicit constants of Corollary G against Theorem G evaluated.

Seeds: numpy.random.default_rng([20261123, part, cell, repetition]); written into the record.
Record: paper1a/results/plateau-finite-lower/checks.json, checks.txt and scheme.jsonl (one line per venture).
Run: python paper1a/code/checks/plateaulower_checks.py     (about seven minutes on one core)
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
from scipy.integrate import quad

import plateaulower_common as fc
import plateau_common as pc
import runmeta

VERSION = "1.1"

P1_CELLS = [(5, 1 / 16, 4), (5, 4.0, 4), (9, 0.5, 8), (13, 1.0, 12), (33, 1 / 16, 16), (17, 1 / 16, 16), (40, 1.9, 30)]
P4_CELLS = [(5, 4.0, 4), (5, 1 / 16, 4), (9, 4.0, 8), (9, 1.0, 8), (17, 1 / 16, 16), (17, 4.0, 16), (32, 1 / 16, 16),
            (64, 1 / 16, 32), (33, 1.9, 32), (129, 1 / 16, 128), (256, 1 / 16, 128), (200, 0.5, 20), (13, 2.0, 12)]
P5_CELLS = [
    (8, 1 / 16, 4, 11.6, 400, True), (16, 1 / 16, 8, 11.6, 400, True), (24, 1 / 16, 12, 11.6, 200, True),
    (16, 1 / 16, 8, "theta100", 200, True), (24, 1 / 16, 12, "theta100", 100, True),
    (5, 4.0, 4, 11.6, 400, True), (9, 4.0, 8, 11.6, 400, True), (9, 1.0, 8, 11.6, 400, True),
    (32, 1 / 16, 16, 11.6, 400, False), (17, 1 / 16, 16, 11.6, 400, False), (64, 1 / 16, 32, 3.0, 400, False),
    (64, 1 / 16, 32, 11.6, 400, False), (64, 1 / 16, 32, 47.0, 100, False), (64, 1 / 16, 32, 200.0, 40, False),
    (32, 1.0, 16, 11.6, 400, False), (128, 1 / 16, 64, 11.6, 100, False), (65, 1 / 16, 64, 11.6, 100, False),
    (256, 1 / 16, 128, 11.6, 40, False), (28, 1 / 16, 14, 11.6, 400, False), (60, 0.5, 30, 11.6, 200, False),
]


def all_subset_pivot_sums(x, eta, n, q):
    """f_T(A) = sum_t (eta_t(A) - (n - |A|) x_t)^+ for every subset of Q, in bitmask order (f[0] = 0)."""
    T = x.size
    full = 1 << q
    f = np.zeros(full)
    size = pc.popcounts(q)
    step = 512
    for lo in range(1, full, step):
        masks = np.arange(lo, min(full, lo + step))
        bits = ((masks[:, None] >> np.arange(q)[None, :]) & 1).astype(float)
        eA = bits @ eta
        f[masks] = np.maximum(eA - (n - size[masks])[:, None] * x[None, :], 0.0).sum(1)
    return f


def main():
    fc.RECORD.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=fc.MASTER,
                         seeds="numpy.random.default_rng([20261123, part, cell, repetition])",
                         settings=dict(arithmetic="double precision", quadrature="scipy.integrate.quad",
                                       lp="plateau_common.cover_deficit (HiGHS through scipy)"))
    out, L = {}, []
    L.append(f"plateaulower_checks.py version {VERSION}, {meta['started']}. Computed and estimated; nothing here is certified.")
    t0 = time.time()

    worst, rows = 0.0, []
    for ci, (n, tau, q) in enumerate(P1_CELLS):
        rng = np.random.default_rng([fc.MASTER, 1, ci, 0])
        x, eta = fc.sample_reduced(rng, n, tau, q, 4000)
        a, u = q // 2, n - q // 2
        S = eta.sum(0)
        s = S - 2 * u * x
        b = np.abs(s) / math.sqrt(2 * tau)
        h = (eta[0:q:2] - eta[1:q:2]) / math.sqrt(2 * tau)
        cell = 0.0
        for k in range(21):
            w = np.ones(a) if k == 0 else rng.choice([-1.0, 1.0], a)
            A = fc.halfset(w)
            mask = np.zeros(q, dtype=bool)
            mask[A] = True
            direct = np.maximum(eta[mask].sum(0) - u * x, 0) + np.maximum(eta[~mask].sum(0) - u * x, 0)
            red = np.maximum(s, 0) + math.sqrt(tau / 2) * np.maximum(np.abs(w @ h) - b, 0)
            cell = max(cell, float(np.abs(direct - red).max()))
        active = int((direct > 0).sum())
        rows.append(dict(n=n, tau=tau, q=q, markets=4000, words=21, max_abs_diff=cell, active_markets_last_word=active))
        worst = max(worst, cell)
    out["P1"] = dict(cells=rows, worst=worst)
    L.append(f"P1 identity of Lemma G1: {len(P1_CELLS)} cells, 4000 markets and 21 words each; largest absolute "
             f"difference {worst:.2e} (rounding). Markets with a positive cost for the last word: "
             + ", ".join(str(r["active_markets_last_word"]) for r in rows) + ".")

    rows, worstz = [], 0.0
    for ci, (n, tau, q) in enumerate([(9, 0.5, 8), (17, 1 / 16, 16), (5, 4.0, 4)]):
        rng = np.random.default_rng([fc.MASTER, 2, ci, 0])
        M = 400000
        x, eta = fc.sample_reduced(rng, n, tau, q, M)
        a = q // 2
        h = (eta[0:q:2] - eta[1:q:2]) / math.sqrt(2 * tau)
        S = eta.sum(0) / math.sqrt(tau * q * (1 - q / n))
        xc = (x - x.mean()) / x.std()
        V = np.vstack([h, S[None, :], xc[None, :]])
        C = V @ V.T / M
        target = np.eye(a + 2)
        se = np.where(np.eye(a + 2) > 0, math.sqrt(2.0 / M), math.sqrt(1.0 / M))
        Z = (C - target) / se
        Z[a + 1, a + 1] = 0.0
        zmax = float(np.abs(Z).max())
        rows.append(dict(n=n, tau=tau, q=q, markets=M, max_abs_z=zmax, entries=int((a + 2) * (a + 3) / 2 - 1)))
        worstz = max(worstz, zmax)
    out["P2"] = dict(cells=rows, worst_z=worstz)
    L.append("P2 law of Lemma G1 (h standard normal, uncorrelated with S and with x): largest |z| of an entry of the "
             "sample covariance against the identity, " + ", ".join(f"{r['max_abs_z']:.2f} of {r['entries']}" for r in rows)
             + " (400,000 markets per cell).")

    worstJ, nJ = 0.0, 0
    for (m1, m2) in [(1, 1), (2, 2), (1, 3), (3, 1), (4, 4), (5, 8), (16, 16), (10, 54)]:
        a = m1 + m2
        for be in (0.0, 0.1, 0.5, 1.0, 1.7, 2.5, 4.0):
            b = be * math.sqrt(a)
            j1, j2 = fc.J_closed(b, m1, m2), fc.J_direct(b, m1, m2)
            worstJ = max(worstJ, abs(j1 - j2))
            nJ += 1
    worstI, nI = 0.0, 0
    for lam in (0.1, 0.25, 1 / 3, 0.5, 2 / 3, 0.8):
        m1, m2 = lam, 1.0 - lam
        I0 = quad(lambda b: fc.J_closed(b, m1, m2), 0, 12, epsabs=1e-12, epsrel=1e-11, limit=200)[0]
        I2 = quad(lambda b: b * b * fc.J_closed(b, m1, m2), 0, 12, epsabs=1e-12, epsrel=1e-11, limit=200)[0]
        worstI = max(worstI, abs(I0 - fc.iota0(lam)), abs(I2 - fc.iota2(lam)))
        nI += 2
    out["P3"] = dict(J_cases=nJ, J_worst_abs=worstJ, iota_cases=nI, iota_worst_abs=worstI,
                     iota0_half=fc.iota0(0.5), iota2_half=fc.iota2(0.5))
    L.append(f"P3 closed forms of Lemma G3: J as an integral of the diagonal density against quadrature of E_P[c^2], "
             f"{nJ} cases, largest difference {worstJ:.1e}; iota0 and iota2 against quadrature, {nI} cases, largest "
             f"difference {worstI:.1e}. iota0(1/2) = {fc.iota0(0.5):.6f}, iota2(1/2) = {fc.iota2(0.5):.6f}.")

    rows, rmin, rmax = [], math.inf, -math.inf
    for (n, tau, q) in P4_CELLS:
        a = q // 2
        for m1 in sorted({1, max(1, a // 3), max(1, a // 2), a - 1}):
            m2 = a - m1
            if m2 < 1:
                continue
            ex, lo = fc.mu1_exact(n, tau, q, m1, m2), fc.mu1_lower(n, tau, q, m1, m2)
            rows.append(dict(n=n, tau=tau, q=q, m1=m1, m2=m2, mu1_exact=ex, mu1_lower=lo, ratio=lo / ex,
                             rho=fc.rho_factor(n, tau, q, m1 / a)))
            rmin, rmax = min(rmin, lo / ex), max(rmax, lo / ex)
    mc = []
    for ci, (n, tau, q, m1) in enumerate([(9, 1.0, 8, 2), (5, 4.0, 4, 1), (33, 1 / 16, 32, 8)]):
        rng = np.random.default_rng([fc.MASTER, 4, ci, 0])
        M = 2000000
        x, eta = fc.sample_reduced(rng, n, tau, q, M)
        r = fc.two_stage(x, eta, n, tau, q, m1)
        P = r["h"][:m1].sum(0)
        m2 = q // 2 - m1
        from scipy.special import ndtr
        c2 = (ndtr((P - r["b"]) / math.sqrt(m2)) - ndtr((-P - r["b"]) / math.sqrt(m2))) ** 2
        est, se = float(c2.mean()), float(c2.std() / math.sqrt(M))
        ex = fc.mu1_exact(n, tau, q, m1, m2)
        mc.append(dict(n=n, tau=tau, q=q, m1=m1, markets=M, estimate=est, se=se, exact=ex, z=(est - ex) / se))
    out["P4"] = dict(cells=rows, ratio_min=rmin, ratio_max=rmax, monte_carlo=mc)
    L.append(f"P4 mu_1: closed-form lower bound over mu_1 by quadrature, {len(rows)} cases: ratio from {rmin:.4f} to "
             f"{rmax:.6f} (must be <= 1). Smallest ratio at "
             + "; ".join(f"n={r['n']}, tau={r['tau']:g}, q={r['q']}, m1={r['m1']}" for r in rows if r["ratio"] == rmin) + ".")
    L.append("   mu_1 by quadrature against the simulated mean of c^2 (2,000,000 markets): z = "
             + ", ".join(f"{m['z']:+.2f}" for m in mc) + ".")

    L.append("P5 Theorem G on simulated ventures. Values in units of tau^(3/4) n^(-1/2) q^(5/4); standard errors in "
             "brackets. 'G exact' is Theorem G with mu_1 by quadrature, 'G closed' with its closed-form lower bound.")
    L.append("   n   tau     q   m1       T  ventures | G closed  G exact | second-order (se) | gain (se) | Y_w* (se) | "
             "Y_w0 (se) | two-block (se) | W_T (se) | identity")
    cells, viol_order, viol_bound = [], 0, 0
    jl = open(fc.RECORD / "scheme.jsonl", "w", newline="\n", encoding="utf-8")
    with runmeta.Heartbeat(sum(c[4] for c in P5_CELLS)) as hb:
        for ci, (n, tau, q, Tm, V, lp) in enumerate(P5_CELLS):
            a = q // 2
            m1 = a // 2
            m2 = a - m1
            T = int(round(100 * n ** 1.5)) if Tm == "theta100" else int(math.ceil(Tm * fc.T_D(n, tau, q)))
            un = fc.unit(n, tau, q)
            centre = float(pc.phi_stable(q, n, tau) - 2.0 * pc.phi_stable(a, n, tau))
            mu1e, mu1l = fc.mu1_exact(n, tau, q, m1, m2), fc.mu1_lower(n, tau, q, m1, m2)
            Gl, Ge = fc.scheme_bound(tau, T, m2, mu1l) / un, fc.scheme_bound(tau, T, m2, mu1e) / un
            Ys, Y0, sec, gn, tb, WT, iderr = [], [], [], [], [], [], 0.0
            for rep in range(V):
                seed = [fc.MASTER, 5, ci, rep]
                rng = np.random.default_rng(seed)
                x, eta = fc.sample_reduced(rng, n, tau, q, T)
                r = fc.two_stage(x, eta, n, tau, q, m1)
                A = fc.halfset(r["w"])
                A0 = fc.halfset(np.ones(a))
                ys = (fc.pair_gain_sum(x, eta, n, A, q) - T * centre) / math.sqrt(T)
                y0 = (fc.pair_gain_sum(x, eta, n, A0, q) - T * centre) / math.sqrt(T)
                iderr = max(iderr, abs((ys - y0) - math.sqrt(tau / (2 * T)) * r["gain"]) / un)
                rec = dict(cell=ci, n=n, tau=tau, q=q, m1=m1, T=T, seed=seed, Y_star=ys / un, Y_0=y0 / un,
                           gain=r["gain"], c2=r["c2"], R=r["R"], second=r["second"])
                if lp:
                    f = all_subset_pivot_sums(x, eta, n, q)
                    sizes = pc.popcounts(q)
                    g = (f - T * pc.phi_stable(sizes, n, tau)) / math.sqrt(T)
                    g[0] = 0.0
                    t2 = pc.two_block_max(g, q)
                    wt = pc.cover_deficit(g, q)
                    tol = 1e-7 * max(1.0, abs(wt))
                    if ys > t2 + tol or t2 > wt + tol:
                        viol_order += 1
                    rec.update(two_block=t2 / un, W_T=wt / un)
                    tb.append(t2 / un)
                    WT.append(wt / un)
                Ys.append(ys / un)
                Y0.append(y0 / un)
                sec.append(math.sqrt(tau / (2 * T)) * r["second"] / un)
                gn.append(math.sqrt(tau / (2 * T)) * r["gain"] / un)
                jl.write(json.dumps(rec) + "\n")
                hb.tick()
            ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))))
            mY, mY0, mS, mG = ms(Ys), ms(Y0), ms(sec), ms(gn)
            cell = dict(n=n, tau=tau, q=q, m1=m1, m2=m2, T=T, T_over_TD=T / fc.T_D(n, tau, q), ventures=V,
                        G_closed=Gl, G_exact=Ge, second=mS, gain=mG, Y_star=mY, Y_0=mY0, identity_err=iderr,
                        z_gain_minus_G_exact=(mG[0] - Ge) / mG[1],
                        z_gain_minus_second=float(np.mean(np.array(gn) - np.array(sec))
                                                  / (np.std(np.array(gn) - np.array(sec), ddof=1) / math.sqrt(V))),
                        z_second_minus_G_exact=(mS[0] - Ge) / mS[1],
                        z_Y0=mY0[0] / mY0[1])
            if mG[0] < Ge - 2.0 * mG[1]:
                viol_bound += 1
            txt = (f"{n:4d} {tau:6.4f} {q:4d} {m1:3d} {T:8d} {V:5d}    | {Gl:7.4f}  {Ge:7.4f} | {mS[0]:7.4f} ({mS[1]:.4f}) | "
                   f"{mG[0]:7.4f} ({mG[1]:.4f}) | {mY[0]:7.4f} ({mY[1]:.4f}) | {mY0[0]:+7.4f} ({mY0[1]:.4f}) | ")
            if lp:
                mT, mW = ms(tb), ms(WT)
                cell.update(two_block=mT, W_T=mW)
                txt += f"{mT[0]:7.4f} ({mT[1]:.4f}) | {mW[0]:7.4f} ({mW[1]:.4f}) | "
            else:
                txt += "      -         |      -      | "
            txt += f"{iderr:.1e}"
            L.append(txt)
            print(txt, flush=True)
            cells.append(cell)
    jl.close()
    out["P5"] = dict(cells=cells, violations_order=viol_order, cells_below_bound_by_two_se=viol_bound)
    zs = [c["z_gain_minus_G_exact"] for c in cells]
    z0 = [c["z_Y0"] for c in cells]
    zp = [c["z_gain_minus_second"] for c in cells]
    zq = [c["z_second_minus_G_exact"] for c in cells]
    L.append(f"   Ventures with Y_w* > two-block maximum or two-block maximum > W_T (must be 0): {viol_order}. Cells in "
             f"which the mean gain is below 'G exact' by more than two standard errors (must be 0): {viol_bound}. "
             f"(mean gain - G exact)/se: smallest {min(zs):+.2f}, largest {max(zs):+.2f}. Paired, (mean of gain - "
             f"second-order)/se, which tests Step 4: smallest {min(zp):+.2f}, largest {max(zp):+.2f}. (mean second-order - "
             f"G exact)/se, which tests Step 5: smallest {min(zq):+.2f}, largest {max(zq):+.2f}. Mean of Y_w0 over its standard "
             f"error: from {min(z0):+.2f} to {max(z0):+.2f}, root mean square {math.sqrt(np.mean(np.square(z0))):.2f}. "
             f"Largest error of the venture identity, in the same units: {max(c['identity_err'] for c in cells):.1e}.")

    L.append("P6 Theorem G evaluated (best split, closed-form mu_1), in units of tau^(3/4) n^(-1/2) q^(5/4), n = 2q, "
             "tau = 1/16, beside the bounds of a working note.")
    L.append("     q   | G at 11.6 T_D (m1) | G at 47 T_D | G at 1000 T_D | G limit | B evaluated (limit only) | "
             "F at 11.6 T_D | D (upper, T >= 11.6 T_D)")
    rows = []
    tau = 1 / 16
    for q in (4, 6, 8, 10, 12, 16, 20, 32, 40, 64, 100, 128, 256, 400, 1000, 1024):
        n = 2 * q
        un = fc.unit(n, tau, q)
        TD = fc.T_D(n, tau, q)
        g1, s1 = fc.theorem_G(n, tau, q, 11.6 * TD)
        g2, _ = fc.theorem_G(n, tau, q, 47 * TD)
        g3, _ = fc.theorem_G(n, tau, q, 1000 * TD)
        a = q // 2
        glim = max(math.sqrt(tau / math.pi) * (a - mm) * math.sqrt(fc.mu1_lower(n, tau, q, mm, a - mm)) for mm in range(1, a))
        Bv = pc.W_lower(n, tau, q)[0]
        Fv = 0.352 * (q // 4) * tau ** 0.75 * n ** -0.5 * (3 + 2984 * n / (math.sqrt(tau) * 11.6 * TD)) ** -0.5
        rows.append(dict(q=q, n=n, G_116=g1 / un, split_116=s1, G_47=g2 / un, G_1000=g3 / un, G_limit=glim / un,
                         B_evaluated=Bv / un, F_116=Fv / un, D_upper=2.49))
        L.append(f"  {q:5d}  |  {g1 / un:7.4f} ({s1:3d})    |  {g2 / un:7.4f}    |  {g3 / un:7.4f}      | {glim / un:7.4f} |"
                 f"   {Bv / un:7.4f}                |  {Fv / un:7.4f}      |  2.49")
    worst4, cases = math.inf, 0
    for n in (5, 6, 8, 9, 12, 13, 17, 24, 33, 64, 65, 129, 500, 2000):
        for tau_ in (1 / 64, 1 / 16, 0.5, 1.0, 1.9, 4.0):
            for q in (4, 8, 12, 16, 32, 64, 128, 256, 1024):
                if q > n - 1:
                    continue
                a = q // 2
                for mult, const in ((11.6, 0.0267), (47.0, 0.0357)):
                    T = mult * fc.T_D(n, tau_, q)
                    val = fc.scheme_bound(tau_, T, a // 2, fc.mu1_lower(n, tau_, q, a // 2, a // 2)) / fc.unit(n, tau_, q)
                    worst4 = min(worst4, val / const)
                    cases += 1
    out["P6"] = dict(rows=rows, corollary_cases=cases, corollary_smallest_ratio=worst4)
    L.append(f"   Corollary G (0.0267 at 11.6 T_D and 0.0357 at 47 T_D, q divisible by four) against Theorem G evaluated "
             f"with m1 = m2 = q/4: {cases} cases with tau <= 4, smallest ratio {worst4:.4f} (must be >= 1).")

    out["run"] = runmeta.public(runmeta.finish(meta))
    L.append(f"Runtime {out['run']['seconds']} s.")
    runmeta.write_json(fc.RECORD / "checks.json", out)
    with open(fc.RECORD / "checks.txt", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    bad = viol_order + viol_bound + (rmax > 1.0 + 1e-9) + (worst4 < 1.0)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
