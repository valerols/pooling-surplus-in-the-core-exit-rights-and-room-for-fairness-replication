"""Evidence only (computed, not certified) for the independent check a working note.

R1. The sizes of Part II ("Rates, second part"): the smallest ln ln n on a grid of step 1/4 at which the sum of the bounds of
    Steps 3 to 5 and of the moment terms of Step 6 of the proof of Lemma 71 (lem:rate-parameters) (d = 1, x_- = 0.9 x_inf,
    x_+ = 1.1 x_inf, Lambda_0 = 44.8) is below 1/2, with the ratio-of-moments term read in two ways: (i) 16 e^(2y + nubar)
    n^(-1/2), as check A2 sums it; (ii) 16 e^(nubar) n^(1/8) n^(-1/2), as Step 6 of the paper bounds it with constant one.
    Also (iii) without that term. Detects a dependence of the printed sizes on the reading of the definition.
R2. Scalar facts: iota_n = (27/n) ln(n/3) + 8/n^2 decreases for n >= 9; 1 - e^(-1) and 1/(1 - e^(-1)) <= 1.6; e^(27/12) <= 9.5;
    sqrt(12) <= 4; c_* of Lemma 71 (lem:rate-parameters) is the same function for d = 1 and d = 2.
No random draw is made; the seed is fixed for form only.
"""
import math
import numpy as np
from scipy import integrate, special, stats

SEED = 20261208
np.random.seed(SEED)
S0 = 1 / math.sqrt(2 * math.pi)


def P(k):
    return 2 * stats.norm.cdf(k) - 1


def w(k):
    return -2 * k * stats.norm.pdf(k) / P(k)


J2 = integrate.quad(lambda y: w(y) ** 2, 0, 40, limit=400)[0]


def sizes(theta, reading):
    d, Lam = 1, 8 * 4 * 1.4
    x = 2 * theta * S0 * J2
    xm, xp = 0.9 * x, 1.1 * x
    Vbar = -0.5 * math.log(1 - xp)
    Vmin = xm / 2
    a = 1 / (math.e * Vbar * xm * math.log(1 / xp))
    for lnln in np.arange(2.0, 60.0, 0.25):
        L = math.exp(lnln)
        y = (L / (16 * a * math.log(L))) ** 0.25
        if y < 1:
            continue
        m = math.floor(y * y / (2 * math.e * Vbar))
        if m < 1:
            continue
        K = math.ceil((y * y / (2 * math.e * Vbar) + 2 * y) / math.log(1 / xp))
        J = math.ceil(max(math.e ** 3 * Vbar, y * y / (4 * Vmin) + y + Vbar + math.log(4)))
        s = 2 * K * J
        logE = math.log(3) + s * math.log(Lam) + 4 * s * math.log(s)
        t = [1 - y * y / (2 * math.e * Vbar),
             2 * y + 2 * Vbar + math.log(16 * d * d / (1 - xp)) + K * math.log(xp),
             2 * y + 2 * Vbar + math.log(16) - 2 * (J + 1),
             math.log(48) + 2 * y + 2 * Vbar + 2 * d * K + logE - L,
             2 * m * math.log(d * K) + logE - L]
        if reading == "i":
            t.append(2 * y + Vbar + math.log(16) - 0.5 * L)
        elif reading == "ii":
            t.append(Vbar + math.log(16) + L / 8 - 0.5 * L)
        if special.logsumexp(t) < math.log(0.5):
            return float(lnln)
    return None


def main():
    print("seed", SEED, "J2", round(J2, 7))
    for th in (0.1, 0.2, 0.3):
        print("R1 theta", th, {r: sizes(th, r) for r in ("i", "ii", "iii")})
    iota = [(27 / n) * math.log(n / 3) + 8 / n ** 2 for n in range(9, 5000)]
    print("R2 iota decreasing for 9 <= n < 5000:", all(b < a for a, b in zip(iota, iota[1:])))
    print("R2 1/(1-e^-1) =", 1 / (1 - math.exp(-1)), "e^(27/12) =", math.exp(27 / 12), "sqrt12 =", math.sqrt(12))
    xm, xp = 0.27, 0.33
    c1 = 1 / 8 * math.sqrt(xm * math.log(1 / xp) / (math.e * (-0.5 * math.log(1 - xp))))
    c2 = 2 / 8 * math.sqrt(xm * math.log(1 / xp) / (math.e * 4 * (-0.5 * math.log(1 - xp))))
    print("R2 c_* d=1, d=2:", c1, c2)


if __name__ == "__main__":
    main()
