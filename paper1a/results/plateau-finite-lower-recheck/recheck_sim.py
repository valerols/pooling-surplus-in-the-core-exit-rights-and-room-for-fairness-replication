"""Independent check of a working note: an independent small simulation and grid evaluation.

Recheckor's own code (the author's r17f_*.py were not used or imported). Master seed 20261124 (the independent checker's, documented
here and in the output); every draw uses numpy SeedSequence([MASTER, part, cell, rep]) and the entropy is written into
the record. Estimates only: nothing here is certified, and the mathematics decides.

Parts:
  S1  Lemma G1 from the positions of the model (z_i = a + eps_i): the identity (b) in every market, and the sample
      correlations of h with S, x and the noises outside the class.
  S2  mu_1 by Monte Carlo against the closed-form bounds of Lemma G3.
  S3  Theorem G on simulated ventures: the gain of the two-stage word against the right side of (4.1), with mu_1
      replaced by the closed-form lower bound of Lemma G3 (a proved lower bound of the mean gain), the mean of Y_{w_0}
      against zero, and Y_{w*} <= the two-block maximum over all nonempty proper subsets in every venture (q <= 8).
  S4  Corollary G(a) against Theorem G evaluated with m_1 = m_2 = q/4 and mu_1 at its closed-form lower bound, on a
      grid of n, tau, q and T/T_D (computed).
Run: python3 recheck_sim.py   (about two minutes; writes recheck_sim.txt and recheck_sim.json next to this file).
"""
import itertools
import json
import math
import os
import time

import numpy as np
from scipy.special import ndtr

MASTER = 20261124
HERE = os.path.dirname(os.path.abspath(__file__))


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence([MASTER, *key]))


def markets(g, n, tau, T):
    """T markets from the positions: z_i = a + eps_i. Returns x (T,), eta (T, n)."""
    a = g.standard_normal(T)
    eps = math.sqrt(tau) * g.standard_normal((T, n))
    m = a + eps.mean(axis=1)
    sgn = np.where(m >= 0, 1.0, -1.0)
    eta = (eps - eps.mean(axis=1, keepdims=True)) * sgn[:, None]
    return np.abs(m), eta


def pivot(eta_sum, size, n, x):
    return np.maximum(eta_sum - (n - size) * x, 0.0)


def phi_mean(a, n, tau):
    def eps(s):
        return (tau * tau / 4) / (s + tau / 2 + math.sqrt(s * s + s * tau))
    return (a * tau / (2 * n) + (n - a) * eps(n) / n - eps(n - a)) / math.sqrt(2 * math.pi)


def iota0(l):
    return (math.sqrt(1 + l) - math.sqrt(1 - l)) / math.sqrt(math.pi)


def iota2(l):
    return (4 * (math.sqrt(1 + l) - math.sqrt(1 - l)) - (2 / 3) * ((1 + l) ** 1.5 - (1 - l) ** 1.5)) / (4 * math.sqrt(math.pi))


def mu_bounds(n, tau, q, m1):
    a = q // 2
    lam, u, v = m1 / a, n - a, 1 + tau / n
    up = (1 / u) * math.sqrt(tau * a / (math.pi * v)) * iota0(lam)
    rho = 1 - (tau * q / (4 * u * u * v)) * (1 - q / n + iota2(lam) / iota0(lam))
    return rho * up, up


def G_rhs(tau, T, m2, mu1):
    """Right side of (4.1)."""
    mu = T * mu1
    return math.sqrt(tau / (2 * T)) * (math.sqrt(2 / math.pi) * m2 * (math.sqrt(mu) - 1 / (2 * math.sqrt(mu)))
                                       - ((2 / math.pi) * m2 * m2 + (1 - 2 / math.pi) * m2) / math.sqrt(2 * math.pi * m2))


def dpsi(p, b, m2):
    s = math.sqrt(m2)
    return ndtr((p - b) / s) - ndtr((-p - b) / s)


def part_S1(out, lines):
    lines.append("S1 Lemma G1 from the positions of the model (identity and correlations):")
    for cell, (n, tau, q) in enumerate([(5, 4.0, 4), (11, 0.0625, 6), (30, 1.0, 20), (9, 1.9, 8)]):
        g = rng(1, cell)
        T = 200000
        x, eta = markets(g, n, tau, T)
        a = q // 2
        S = eta[:, :q].sum(axis=1)
        s = S - 2 * (n - a) * x
        b = np.abs(s) / math.sqrt(2 * tau)
        h = (eta[:, 0:q:2] - eta[:, 1:q:2]) / math.sqrt(2 * tau)
        maxdiff = 0.0
        for w in itertools.islice(itertools.product((1, -1), repeat=a), 16):
            w = np.array(w)
            A = np.where(w > 0, np.arange(0, q, 2), np.arange(1, q, 2))
            Ac = np.setdiff1d(np.arange(q), A)
            lhs = pivot(eta[:, A].sum(axis=1), a, n, x) + pivot(eta[:, Ac].sum(axis=1), a, n, x)
            rhs = np.maximum(s, 0) + math.sqrt(tau / 2) * np.maximum(np.abs(h @ w) - b, 0)
            maxdiff = max(maxdiff, float(np.max(np.abs(lhs - rhs))))
        others = [S, x] + ([eta[:, q]] if q < n else [])
        zmax = 0.0
        for j in range(a):
            hj = h[:, j]
            zmax = max(zmax, abs((hj.var() - 1) / math.sqrt(2 / T)))
            for o in others:
                r = np.corrcoef(hj, o)[0, 1]
                zmax = max(zmax, abs(r) * math.sqrt(T))
            for k in range(j + 1, a):
                zmax = max(zmax, abs(np.corrcoef(hj, h[:, k])[0, 1]) * math.sqrt(T))
        r_in = float(np.corrcoef(h[:, 0], eta[:, 0])[0, 1])
        lines.append("   n=%d tau=%g q=%d, %d markets: largest |difference| in (b) over 16 words %.1e; largest |z| of"
                     " var(h_j)-1 and corr(h_j, S / x / eta_outside / h_k) %.2f; corr(h_1, eta_1) = %.3f (not zero, as it"
                     " must not be)" % (n, tau, q, T, maxdiff, zmax, r_in))
        out.setdefault("S1", []).append(dict(n=n, tau=tau, q=q, T=T, maxdiff=maxdiff, zmax=zmax, corr_h1_eta1=r_in))


def part_S2(out, lines):
    lines.append("S2 mu_1 by Monte Carlo (2,000,000 draws of (b, P)) against the closed-form bounds of Lemma G3:")
    for cell, (n, tau, q, m1) in enumerate([(5, 4.0, 4, 1), (9, 4.0, 8, 2), (21, 0.0625, 20, 5), (13, 1.0, 12, 2), (41, 0.5, 16, 6)]):
        g = rng(2, cell)
        N = 2_000_000
        a = q // 2
        m2 = a - m1
        v = 1 + tau / n
        S = math.sqrt(tau * q * (1 - q / n)) * g.standard_normal(N)
        x = np.abs(math.sqrt(v) * g.standard_normal(N))
        b = np.abs(S - 2 * (n - a) * x) / math.sqrt(2 * tau)
        P = math.sqrt(m1) * g.standard_normal(N)
        c2 = dpsi(P, b, m2) ** 2
        mu, se = float(c2.mean()), float(c2.std(ddof=1) / math.sqrt(N))
        lo, up = mu_bounds(n, tau, q, m1)
        lines.append("   n=%d tau=%g q=%d m1=%d: mu_1 = %.6f (%.6f); bounds [%.6f, %.6f]; z(lo) = %+.1f, z(up) = %+.1f"
                     % (n, tau, q, m1, mu, se, lo, up, (mu - lo) / se, (up - mu) / se))
        out.setdefault("S2", []).append(dict(n=n, tau=tau, q=q, m1=m1, mu=mu, se=se, lo=lo, up=up))


def part_S3(out, lines):
    lines.append("S3 Theorem G on simulated ventures (unit tau^(3/4) n^(-1/2) q^(5/4)); 'G lo' is (4.1) with mu_1 at its"
                 " closed-form lower bound, a proved lower bound of the mean gain:")
    cells = [(5, 4.0, 4, 1, 11.6, 300), (6, 0.0625, 4, 1, 3.0, 300), (9, 1.0, 8, 2, 11.6, 300),
             (13, 0.0625, 6, 1, 11.6, 300), (13, 0.0625, 6, 2, 11.6, 300), (24, 0.5, 12, 3, 30.0, 150),
             (40, 0.0625, 16, 4, 11.6, 150)]
    for cell, (n, tau, q, m1, ratio, V) in enumerate(cells):
        a = q // 2
        m2 = a - m1
        TD = math.sqrt(1 + tau / n) / math.sqrt(tau) * n * math.sqrt(q)
        T = int(math.ceil(ratio * TD))
        unit = tau ** 0.75 / math.sqrt(n) * q ** 1.25
        lo, up = mu_bounds(n, tau, q, m1)
        Glo = G_rhs(tau, T, m2, lo) / unit
        cent = math.sqrt(T) * (phi_mean(q, n, tau) - 2 * phi_mean(a, n, tau))
        gains, y0s, viol = [], [], 0
        words = np.array(list(itertools.product((1, -1), repeat=a))) if q <= 8 else None
        for rep in range(V):
            g = rng(3, cell, rep)
            x, eta = markets(g, n, tau, T)
            S = eta[:, :q].sum(axis=1)
            s = S - 2 * (n - a) * x
            b = np.abs(s) / math.sqrt(2 * tau)
            h = (eta[:, 0:q:2] - eta[:, 1:q:2]) / math.sqrt(2 * tau)
            P = h[:, :m1].sum(axis=1)
            c = dpsi(P, b, m2)
            chat = c / np.linalg.norm(c)
            gam = chat @ h[:, m1:]
            w = np.concatenate([np.ones(m1), -np.sign(gam)])
            fQ = pivot(S, q, n, x)

            def Y(wv):
                A = np.where(wv > 0, np.arange(0, q, 2), np.arange(1, q, 2))
                Ac = np.setdiff1d(np.arange(q), A)
                tot = fQ - pivot(eta[:, A].sum(axis=1), a, n, x) - pivot(eta[:, Ac].sum(axis=1), a, n, x)
                return tot.sum() / math.sqrt(T) - cent

            ys, y0 = Y(w), Y(np.ones(a))
            gains.append((ys - y0) / unit)
            y0s.append(y0 / unit)
            if words is not None:
                best = -1e300
                for mask in range(1, 2 ** (q - 1)):
                    A = [i for i in range(q) if mask >> i & 1]
                    Ac = [i for i in range(q) if not mask >> i & 1]
                    k1 = len(A)
                    tot = fQ - pivot(eta[:, A].sum(axis=1), k1, n, x) - pivot(eta[:, Ac].sum(axis=1), q - k1, n, x)
                    val = tot.sum() / math.sqrt(T) - math.sqrt(T) * (phi_mean(q, n, tau) - phi_mean(k1, n, tau)
                                                                   - phi_mean(q - k1, n, tau))
                    best = max(best, val)
                if ys > best + 1e-9:
                    viol += 1
        gm, gse = float(np.mean(gains)), float(np.std(gains, ddof=1) / math.sqrt(V))
        ym, yse = float(np.mean(y0s)), float(np.std(y0s, ddof=1) / math.sqrt(V))
        lines.append("   n=%d tau=%g q=%d m1=%d T=%d (%.1f T_D) %d ventures: gain %.4f (%.4f) vs G lo %.4f, z = %+.2f;"
                     " Y_w0 %+.4f (%.4f), z = %+.2f; Y_w* above the two-block maximum: %s"
                     % (n, tau, q, m1, T, ratio, V, gm, gse, Glo, (gm - Glo) / gse, ym, yse, ym / yse,
                        viol if words is not None else "not computed"))
        out.setdefault("S3", []).append(dict(n=n, tau=tau, q=q, m1=m1, T=T, ventures=V, gain=gm, se=gse, G_lo=Glo,
                                             Y_w0=ym, Y_w0_se=yse, chain_violations=viol if words is not None else None,
                                             seed=[MASTER, 3, cell]))


def part_S4(out, lines):
    cnt, worst, worst_case, neg = 0, 1e9, None, 0
    for tau in (1e-3, 0.0625, 0.5, 1.0, 2.0, 3.0, 4.0):
        for q in (4, 8, 12, 16, 24, 40, 64, 128, 400):
            for n in sorted({q + 1, q + 2, 2 * q, 5 * q, 50 * q}):
                for rho in (2.8, 3.0, 5.0, 11.6, 20.0, 47.0, 200.0, 1e4):
                    a = q // 2
                    m2 = a // 2
                    TD = math.sqrt(1 + tau / n) / math.sqrt(tau) * n * math.sqrt(q)
                    T = rho * TD
                    lo, _ = mu_bounds(n, tau, q, m2)
                    unit = tau ** 0.75 / math.sqrt(n) * q ** 1.25
                    thm = G_rhs(tau, T, m2, lo) / unit
                    cor = 0.0421 * (1 - 0.8361 / math.sqrt(rho) - 1.398 / rho)
                    cnt += 1
                    if cor > 0:
                        r = thm / cor
                        if r < worst:
                            worst, worst_case = r, (tau, q, n, rho)
                    if thm < cor - 1e-15:
                        neg += 1
    lines.append("S4 Corollary G(a) against Theorem G evaluated (m1 = m2 = q/4, closed-form mu_1), %d cases with tau <= 4:"
                 " cases where the corollary exceeds the theorem: %d; smallest ratio theorem/corollary %.4f at"
                 " (tau, q, n, T/T_D) = %s (computed)." % (cnt, neg, worst, worst_case))
    out["S4"] = dict(cases=cnt, exceed=neg, smallest_ratio=worst, at=worst_case)


def main():
    t0 = time.time()
    out = {"master_seed": MASTER, "numpy": np.__version__}
    lines = ["recheck_sim.py (recheckor's own code), master seed %d, numpy %s. Estimated and computed; nothing here is"
             " certified." % (MASTER, np.__version__)]
    part_S1(out, lines)
    part_S2(out, lines)
    part_S3(out, lines)
    part_S4(out, lines)
    lines.append("Runtime %.1f s." % (time.time() - t0))
    open(os.path.join(HERE, "recheck_sim.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(HERE, "recheck_sim.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
