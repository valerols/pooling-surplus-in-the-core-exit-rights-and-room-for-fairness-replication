"""Numerical check of the slack bound on every cut at the market split (Theorem 7 (thm:floor), Step 3 of its proof in
Appendix C.4 (app:threshold)): under Assumption 2 (ass:markets), every proper coalition S has slack
iota_{x*}(S) >= c T side(S) / n with c = f0 sigma0^2 / 8, so the cut constant over all cuts,
rho°(x*) = min_S iota_{x*}(S) / side(S), is at least c T / n.

The script tries to break the bound. For each instance it draws T two-sided markets with positions
z_it = a_t + b_i + eps_it, shocks uniform on [-A, A] (so f0 = f1 = 1/(2A) and a_f = A), with A set to the smallest value
that condition (B5) allows, A = b_max + 2 sigma1 sqrt(2 C4), and enumerates every proper coalition of n members.

1. Lemma 28 (lem:slack): the slack x*(S) - v(S) computed from the market split and the coalition's value agrees with the
   sum over markets of |Z_t(S)| 1{Z_t(S) Z_t(N) < 0}, on the first markets of each instance.
2. Step 1: the mean slack per market of each coalition, n iota(S) / (T side(S)), against the floor f0 sigma0^2 / 4.
3. Step 3: the cut constant over all cuts, rho°(x*), against c T / n, at three numbers of markets.

Types: zero, two opposite types +-b_max, and types drawn uniformly on [-b_max, b_max]. Noise: normal, Laplace and
uniform, with member-specific standard deviations in [sigma0, sigma1]. The bound is proved only for T above a
constant times n (sqrt n + ln(n / delta) + 1 / delta), with a constant that is not explicit, so a ratio below one at a
small T would not contradict the theorem. A ratio below one is printed with the word BELOW.

Seed: numpy default_rng([20261207, n, instance]).
Run: python paper1a/code/checks/floor_slack_every_cut.py   (about one minute)
Reads nothing and writes nothing; it prints a table.
"""
import itertools
import math

import numpy as np

MASTER = 20261207
SIGMA0, SIGMA1, BMAX = 0.8, 1.2, 0.5
NOISES = {"normal": 3.0, "laplace": 6.0, "uniform": 1.8}


def draw_noise(rng, kind, sig, size):
    if kind == "normal":
        return rng.normal(0.0, 1.0, size) * sig
    if kind == "laplace":
        return rng.laplace(0.0, 1.0 / math.sqrt(2.0), size) * sig
    return rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size) * sig


def masks(n):
    """Every proper coalition as a 0/1 column, and the size of its smaller side."""
    cols = [m for m in range(1, 2 ** n - 1)]
    M = np.array([[(m >> i) & 1 for i in range(n)] for m in cols], dtype=float).T
    s = M.sum(axis=0)
    side = np.minimum(s, n - s)
    return M, side


def slack_by_lemma(z, M, chunk=4000):
    """sum_t |Z_t(S)| 1{Z_t(S) Z_t(N) < 0} for every column S of M."""
    total = np.zeros(M.shape[1])
    for k in range(0, z.shape[0], chunk):
        zc = z[k:k + chunk]
        ZS = zc @ M
        ZN = zc.sum(axis=1, keepdims=True)
        total += np.where(ZS * ZN < 0, np.abs(ZS), 0.0).sum(axis=0)
    return total


def slack_direct(z, M):
    """x*(S) - v(S) from the market split and v(S) = sum_t min{Z+_t(S), Z-_t(S)}."""
    zp, zm = np.maximum(z, 0.0), np.maximum(-z, 0.0)
    ZN = z.sum(axis=1)
    xstar = np.where((ZN < 0)[:, None], zp, zm)
    xS = (xstar @ M).sum(axis=0)
    vS = np.minimum(zp @ M, zm @ M).sum(axis=0)
    return xS - vS


def main():
    worst_lemma = 0.0
    rows = []
    for n in (4, 6, 8, 10):
        M, side = masks(n)
        for inst, (tkind, nkind) in enumerate(itertools.product(("zero", "opposite", "uniform"), NOISES)):
            rng = np.random.default_rng([MASTER, n, inst])
            mu4 = NOISES[nkind]
            C4 = (1.0 + math.sqrt(max(mu4, 3.0))) ** 2
            A = BMAX + 2.0 * SIGMA1 * math.sqrt(2.0 * C4)
            f0 = 1.0 / (2.0 * A)
            c = f0 * SIGMA0 ** 2 / 8.0
            if tkind == "zero":
                b = np.zeros(n)
            elif tkind == "opposite":
                b = np.where(np.arange(n) % 2 == 0, BMAX, -BMAX)
            else:
                b = rng.uniform(-BMAX, BMAX, n)
            sig = np.where(np.arange(n) % 2 == 0, SIGMA0, SIGMA1)
            Tmax = 200_000
            a = rng.uniform(-A, A, Tmax)
            z = a[:, None] + b[None, :] + draw_noise(rng, nkind, sig[None, :], (Tmax, n))
            d = np.abs(slack_direct(z[:2000], M) - slack_by_lemma(z[:2000], M)).max()
            worst_lemma = max(worst_lemma, d)
            for T in (2_000, 20_000, 200_000):
                iota = slack_by_lemma(z[:T], M)
                mean_ratio = (n * iota / (T * side)).min() / (f0 * SIGMA0 ** 2 / 4.0)
                rho_circ = (iota / side).min()
                ratio = rho_circ / (c * T / n)
                rows.append((n, tkind, nkind, T, mean_ratio, ratio))
    print(f"Lemma lem:slack, largest difference between the two computations of the slack: {worst_lemma:.2e}")
    print(f"{'n':>3} {'types':>9} {'noise':>8} {'T':>7} {'Step1 min ratio':>16} {'rho°/(cT/n)':>12}")
    below = 0
    for n, tk, nk, T, mr, r in rows:
        flag = "  BELOW" if r < 1 else ""
        below += r < 1
        print(f"{n:>3} {tk:>9} {nk:>8} {T:>7} {mr:>16.3f} {r:>12.3f}{flag}")
    print(f"instances: {len(rows)}, with rho°(x*) below c T / n: {below}")
    print(f"smallest rho°/(cT/n): {min(r for *_, r in rows):.3f}; smallest Step 1 ratio: {min(mr for *_, mr, _ in rows):.3f}")


if __name__ == "__main__":
    main()
