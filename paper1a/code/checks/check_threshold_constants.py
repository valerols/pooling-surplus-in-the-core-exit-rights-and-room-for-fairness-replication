"""Numerical checks of the constants behind Theorem B and Proposition C (smooth model, working note of 16 October).

Each constant is computed two independent ways where possible (quadrature against Monte Carlo):
  1. J1 = integral over y of ln(1/P(|Z| <= |y|)) and the first-moment threshold T/n^{3/2} = ln 2/(phi(0) J1)
     for mirroring cuts (the note reports J1 = 2.945 and 0.59).
  2. First-moment thresholds for other balanced collections with zero gains from trade: the co-parts of an equal
     k-way partition (each co-part on the grand coalition's side in every market), k = 2..8, and single half-size groups
     with zero slack at the market split (where an anchor at the market split stops working).
  3. Step 3 of Proposition C: Mehler's identity for p2(kappa, r) and the bounds a(kappa) <= 1/2 and
     p2 <= p^2 + r^2 c2^2/2 + r^4 p(1 - p), on a grid, against scipy's bivariate normal probability.
  4. The union-bound inequality of Theorem B, Step 3: sqrt(k) ln(e n/k) <= 2 sqrt(n/e) for 1 <= k <= n/2.
  2b. Collections with up to 48 parts, and zero-slack single groups of every size. Where the Monte Carlo of p_k has
      fewer than 2,000 hits, ln(1/p_k) is bracketed by the exact simplex bounds (as in make_threshold_tex.py). Before
      19 October this section clipped p_k at 1e-6 instead, which overstated the thresholds for many parts (1.76 at
      k = 48, against at most 0.71). That was the disagreement with C7's families.py, whose peak is 0.82.
  5. The second-moment ratio of Proposition C, Step 2, computed from the exact overlap distribution, for
     n = 100, 200, 400 and T/n^{3/2} = 0.2, 0.4, 0.6, 0.8, over several independent draws of the markets
     (the note reports one draw per point: 1.08 to 1.29 at 0.2 and 0.4).

Run: python checks/check_threshold_constants.py   (a few minutes; seed 16102026 for all Monte Carlo draws)
"""
import math

import numpy as np
from scipy import integrate, special, stats

PHI0 = 1 / math.sqrt(2 * math.pi)
LN2 = math.log(2)


def p_mirror(k):
    return special.erf(np.asarray(k) / math.sqrt(2))


def section(title):
    print("\n" + title)


def check_J1(rng):
    section("1. J1 and the mirroring-cut threshold")
    f = lambda y: -math.log(max(p_mirror(y), 1e-300))
    q1 = 2 * (integrate.quad(f, 0, 1, limit=400, points=[1e-8, 1e-4, 1e-2])[0] + integrate.quad(f, 1, 60, limit=400)[0])
    ys = rng.exponential(2.0, size=4_000_000)
    vals = np.where(ys > 0, -np.log(np.maximum(p_mirror(ys), 1e-300)), 0) / (np.exp(-ys / 2) / 2)
    q2, se = 2 * vals.mean(), 2 * vals.std() / math.sqrt(vals.size)
    print(f"  J1 quadrature = {q1:.5f},  Monte Carlo = {q2:.5f} +- {se:.5f}   (note: 2.945)")
    print(f"  threshold ln2/(phi0 J1) = {LN2 / (PHI0 * q1):.4f}   (note: 0.59)")
    return q1


def p_copart(c, k, rng, M=2_000_000):
    """P(max_j (W_j - mean W) < c) for k iid standard normals, by Monte Carlo (sorted sample, all c at once)."""
    W = rng.standard_normal((M, k))
    gmax = np.sort((W - W.mean(1, keepdims=True)).max(1))
    return np.searchsorted(gmax, c) / M


def check_collections(rng):
    section("2. First-moment thresholds of zero-gain collections (smooth model, equal parts)")
    ys = np.concatenate([np.linspace(1e-4, 0.3, 300), np.linspace(0.3, 14, 1400)[1:]])
    for k in range(2, 9):
        vals = []
        for rep in range(3):
            pk = np.clip(p_copart(ys * (k - 1) / math.sqrt(k), k, rng), 1 / 2_000_000, 1)
            J = 2 * np.trapezoid(-np.log(pk), ys)
            vals.append(math.log(k) / (PHI0 * J))
        print(f"  co-parts of a {k}-way partition: threshold {np.mean(vals):.3f} (spread over 3 replicates {np.ptp(vals):.3f})")
    f = lambda y: -math.log(0.5 * (1 + math.erf(y / math.sqrt(2))))
    J = 2 * integrate.quad(f, 0, 60, limit=400)[0]
    print(f"  single half-size group with zero slack at the market split: threshold {LN2 / (PHI0 * J):.3f}")


def check_large_k_and_group_sizes(rng):
    section("2b. Collections with many parts, and zero-slack groups of every size (first moment, smooth model)")
    ys = np.concatenate([np.logspace(-7, -1, 600), np.linspace(0.1, 14, 2800)[1:]])
    for k in [12, 16, 24, 32, 48]:
        gmax = np.empty(1_000_000)
        for a in range(0, gmax.size, 100_000):
            W = rng.standard_normal((100_000, k)).astype(np.float32)
            gmax[a:a + 100_000] = (W - W.mean(1, keepdims=True)).max(1)
        gmax.sort()
        c = ys * (k - 1) / math.sqrt(k)
        cnt = np.searchsorted(gmax, c)
        lnvol = (k - 0.5) * math.log(k) - special.gammaln(k) - (k - 1) / 2 * math.log(2 * math.pi)
        ln_ub = np.minimum((k - 1) * np.log(c) + lnvol, 0)
        ln_lb = (k - 1) * np.log(c) + lnvol - c * c * k * (k - 1) / (2 * (k + 1))
        lnmc, use = np.log(np.maximum(cnt, 1) / gmax.size), cnt >= 2000
        J_hi = 2 * np.trapezoid(-np.where(use, lnmc, ln_lb), ys)
        J_lo = 2 * np.trapezoid(-np.where(use, lnmc, ln_ub), ys)
        print(f"  co-parts of a {k}-way partition: threshold between {math.log(k) / (PHI0 * J_hi):.3f} and "
              f"{math.log(k) / (PHI0 * J_lo):.3f}")
    Jp = 2 * integrate.quad(lambda y: -math.log(0.5 * (1 + math.erf(y / math.sqrt(2)))), 0, 60, limit=400)[0]
    H = lambda t: -t * math.log(t) - (1 - t) * math.log(1 - t)
    th = np.linspace(0.005, 0.5, 2000)
    tau = np.array([H(t) * math.sqrt((1 - t) / t) / (PHI0 * Jp) for t in th])
    i = int(np.argmax(tau))
    print(f"  zero-slack groups holding a share 1 - theta of the members: largest threshold {tau[i]:.3f} at "
          f"theta = {th[i]:.3f}. Below it, an anchor at the market split cannot certify F > 0.")


def check_mehler():
    section("3. Mehler identity and the Step 3 bounds")
    worst_id, worst_b, worst_a = 0.0, -1.0, 0.0
    for kap in [0.05, 0.2, 0.5, 1.0, 1.5, 2.5, 4.0]:
        p = float(p_mirror(kap))
        phi = math.exp(-kap * kap / 2) * PHI0
        c2 = -2 * kap * phi
        a = c2 * c2 / (2 * p * p)
        worst_a = max(worst_a, a)
        for r in [-0.9, -0.5, -0.1, 0.1, 0.3, 0.6, 0.9]:
            mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
            p2 = (mvn.cdf([kap, kap]) - mvn.cdf([-kap, kap]) - mvn.cdf([kap, -kap]) + mvn.cdf([-kap, -kap]))
            series = p2_mehler(np.array([kap]), r)[0]
            worst_id = max(worst_id, abs(series - p2))
            bound = p * p + 0.5 * r * r * c2 * c2 + r ** 4 * p * (1 - p)
            worst_b = max(worst_b, p2 - bound)
    print(f"  max |Mehler series - bivariate normal| = {worst_id:.2e}")
    print(f"  max (p2 - bound) = {worst_b:.2e}   (should be <= 0)")
    print(f"  max a(kappa) on grid = {worst_a:.4f}   (should be <= 0.5)")


def p2_mehler(kappa, r, K=3000):
    """P(|Z1| <= kappa, |Z2| <= kappa) for correlation r, by Mehler's series with normalized Hermite functions."""
    kappa = np.asarray(kappa, dtype=float)
    phi = np.exp(-kappa ** 2 / 2) * PHI0
    p = p_mirror(kappa)
    total = p ** 2
    h_prev, h = np.zeros_like(kappa), np.ones_like(kappa)
    rk = 1.0
    for j in range(1, K):
        h_prev, h = h, (kappa * h - math.sqrt(j - 1) * h_prev) / math.sqrt(j) if j > 1 else kappa * h
        kk = j + 1
        if kk % 2 == 0:
            rk = r ** kk
            total = total + rk * 4 * phi ** 2 * h ** 2 / kk
            if abs(rk) < 1e-18:
                break
    return total


def check_union_bound():
    section("4. Union bound of Theorem B, Step 3")
    worst = 0.0
    for n in [4, 10, 50, 200, 1000, 10000]:
        k = np.arange(1, n // 2 + 1)
        worst = max(worst, float(np.max(np.sqrt(k) * np.log(math.e * n / k) / math.sqrt(n))))
    print(f"  max over n, k of sqrt(k) ln(en/k)/sqrt(n) = {worst:.4f}   (claim: <= 2/sqrt(e) = {2 / math.sqrt(math.e):.4f})")


def second_moment_ratio(n, tau, rng):
    """E[N^2|R]/E[N|R]^2 for balanced cuts of n equal-type members, one draw of T = tau n^{3/2} markets."""
    T = int(round(tau * n ** 1.5))
    a = rng.standard_normal(T)
    xi = rng.standard_normal(T)
    kappa = np.abs(math.sqrt(n) * a + xi)
    near = kappa < 9.0
    kap = kappa[near]
    p = p_mirror(kap)
    h = n // 2
    kk = np.arange(0, h + 1)
    logw = special.gammaln(h + 1) * 2 - special.gammaln(kk + 1) - special.gammaln(h - kk + 1) \
        - special.gammaln(h - kk + 1) - special.gammaln(kk + 1) - (special.gammaln(n + 1) - 2 * special.gammaln(h + 1))
    rho = (4 * kk - n) / n
    log_terms = []
    for r in rho:
        if abs(abs(r) - 1) < 1e-12:
            psi = float(np.sum(np.log(1 / p)))
        else:
            psi = float(np.sum(np.log(p2_mehler(kap, r) / p ** 2)))
        log_terms.append(psi)
    return float(np.exp(special.logsumexp(np.array(log_terms) + logw))), float(LN2 * n / n - np.sum(np.log(1 / p)) / n)


def check_second_moment(rng):
    section("5. Second-moment ratio of Proposition C (exact overlap distribution)")
    print("  n    tau   ratio over 5 independent draws of the markets                   (note, one draw)")
    note = {(100, 0.2): 1.08, (100, 0.4): 1.29, (200, 0.2): 1.10, (200, 0.4): 1.24, (400, 0.2): 1.10, (400, 0.4): 1.23}
    for n in [100, 200, 400]:
        for tau in [0.2, 0.4, 0.6, 0.8]:
            ratios = [second_moment_ratio(n, tau, rng)[0] for _ in range(5)]
            shown = "  ".join(f"{x:.3g}" for x in ratios)
            print(f"  {n:4d} {tau:4.1f}   {shown:60s} {note.get((n, tau), '')}")


def main():
    rng = np.random.default_rng(16102026)
    check_J1(rng)
    check_collections(rng)
    check_large_k_and_group_sizes(rng)
    check_mehler()
    check_union_bound()
    check_second_moment(rng)


if __name__ == "__main__":
    main()
