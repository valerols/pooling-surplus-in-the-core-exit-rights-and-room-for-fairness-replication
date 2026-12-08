"""Review of Proposition 24 (prop:finite-savings) (Appendix H.8): numerical falsification of the statement as printed.

Written for a working note. Master seed 20261118; family k uses
numpy default_rng([20261118, k]). Everything is computed (floating point, exact enumeration over all H^n
communities with multiplicity), not certified.

A. Part (a): Pi_t of eq. (Equation 8 (eq:Pi)) against sum_i |Y_{-i}| w_i with the weights 1, 1/2, 0 as printed, for every
   community (integer hours, so ties Y = 0 occur), and against the closed-interval formula of the measurement
   paragraph (which must fail at ties).
B. Part (b): E min{Z+, Z-} = (n E|x| - E|Y|)/2 <= n v, strictly, and n v - E min <= sqrt(n) sigma / 2.
C. Part (c): delta_t = sqrt(n) sigma psi(sqrt(n)|m|) against quadrature of (E|W| - n|mu|)/2.
D. Part (d): sum_t delta_t <= c kappa~_n Xi with c = 1/2 + 2 phi(0), on sets of hours including atoms at balance
   and clusters near n^{-1/2}; and the exact overstatement against delta_t + K r sigma / 2 with K = 127.8 (the
   ratio (exact - delta)/(r sigma) is printed: the claim needs it <= C_1/2).
E. The order: with the hours fixed and none exactly balanced, n times the exact share of the overstatement.
"""
import itertools, math
import numpy as np
from scipy import integrate
from scipy.stats import norm

SEED = 20261118
phi0 = 1 / math.sqrt(2 * math.pi)
psi = lambda a: norm.pdf(a) - a * norm.cdf(-a)


def pi_eqPi(x):
    Y = sum(x); e = abs(Y)
    Zp = sum(-v for v in x if v < 0); Zm = sum(v for v in x if v > 0)
    if e == 0:
        return Zp
    long_side = [v for v in x if (v > 0) == (Y > 0) and v != 0]
    return sum(max(abs(v) - e, 0) for v in long_side)


def pi_weights(x, closed=False):
    Y = sum(x); tot = 0.0
    for v in x:
        Ym = Y - v
        lo, hi = min(-v, 0), max(-v, 0)
        if lo < Ym < hi:
            w = 1.0
        elif Ym == -v:
            w = 1.0 if closed else 0.5
        else:
            w = 0.0
        tot += abs(Ym) * w
    return tot


def partA():
    rng = np.random.default_rng([SEED, 1]); worst = 0.0; worst_closed = 0.0; ties = 0; cases = 0
    for _ in range(60):
        H = int(rng.integers(2, 6)); xs = rng.integers(-4, 5, H).tolist()
        for n in (2, 3, 4):
            for com in itertools.product(xs, repeat=n):
                a = pi_eqPi(com); cases += 1
                worst = max(worst, abs(a - pi_weights(com)))
                worst_closed = max(worst_closed, abs(a - pi_weights(com, closed=True)))
                ties += (sum(com) == 0)
    print(f"A. communities {cases}, with Y = 0: {ties}; max |Pi - weights 1, 1/2, 0| = {worst:.1e}; "
          f"max |Pi - closed intervals| = {worst_closed:.3g}")


def law_of_sum(xs, n):
    """Exact law of Y for integer positions: dict value -> probability."""
    law = {0: 1.0}
    for _ in range(n):
        new = {}
        for y, p in law.items():
            for v in xs:
                new[y + v] = new.get(y + v, 0.0) + p / len(xs)
        law = new
    return law


def hour_stats(xs):
    xs = np.asarray(xs, float); mu = xs.mean(); sg = xs.std()
    r = np.mean(np.abs(xs - mu) ** 3) / sg ** 3
    v = (np.mean(np.abs(xs)) - abs(mu)) / 2
    return mu, sg, r, v


def partBCD():
    rng = np.random.default_rng([SEED, 2])
    hours = []
    while len(hours) < 40:
        H = int(rng.integers(2, 9)); xs = rng.integers(-6, 7, H).tolist()
        if min(xs) < 0 < max(xs):
            hours.append(xs)
    hours += [[1, -1], [-1, 9], [-9, 1, 1, 1], [0, 0, 0, 1, -1], [-10] + [1] * 10, [5] + [-1] * 12]
    wb = 0.0; wstrict = 1e9; wlim = -1e9; wc = 0.0; wbe = -1e9; n_pairs = 0
    for xs in hours:
        mu, sg, r, v = hour_stats(xs)
        for n in (2, 3, 5, 10, 20, 40):
            law = law_of_sum(xs, n); EabsY = sum(abs(y) * p for y, p in law.items())
            Emin = (n * np.mean(np.abs(xs)) - EabsY) / 2
            if n <= 4:
                direct = np.mean([min(sum(-u for u in c if u < 0), sum(u for u in c if u > 0))
                                  for c in itertools.product(xs, repeat=n)])
                wb = max(wb, abs(direct - Emin))
            over = n * v - Emin
            wstrict = min(wstrict, over); wlim = max(wlim, over - math.sqrt(n) * sg / 2)
            M, s = n * mu, math.sqrt(n) * sg
            delta = s * psi(abs(M) / s)
            q = integrate.quad(lambda w: abs(w) * norm.pdf(w, M, s), M - 12 * s, M + 12 * s, points=[0.0],
                               limit=400)[0]
            wc = max(wc, abs(delta - (q - abs(M)) / 2))
            wbe = max(wbe, (over - delta) / (r * sg)); n_pairs += 1
    print(f"B. identity of part (b) by enumeration: max error {wb:.1e}; min of n v - E min over {n_pairs} pairs "
          f"= {wstrict:.3g} (> 0: strict); max of (n v - E min) - sqrt(n) sigma/2 = {wlim:.3g} (<= 0)")
    print(f"C. delta_t closed form against quadrature: max error {wc:.1e}")
    print(f"D2. max (exact overstatement - delta_t)/(r sigma) = {wbe:.4f} (claim: <= C_1/2, C_1 <= 127.8)")


def kappa_tilde(m, w, n):
    """Sup over x >= n^{-1/2} of H([-x, x])/(2x): attained at x = n^{-1/2} or at an atom |m_t| >= n^{-1/2}."""
    a = np.abs(m); h0 = n ** -0.5
    cand = np.concatenate([[h0], a[a >= h0]])
    return max(w[a <= x].sum() / (2 * x) for x in cand)


def partD():
    rng = np.random.default_rng([SEED, 3]); c = 0.5 + 2 * phi0; worst = 0.0; rows = []
    T = 2000
    fams = {"uniform": lambda n: rng.uniform(-2, 2, T), "normal": lambda n: rng.normal(0, 1, T),
            "atom at 0 (5%)": lambda n: np.where(rng.random(T) < 0.05, 0.0, rng.uniform(-2, 2, T)),
            "cluster at 1.01/sqrt(n)": lambda n: np.where(rng.random(T) < 0.5, 1.01 / math.sqrt(n),
                                                          rng.uniform(-2, 2, T)),
            "far from balance": lambda n: rng.uniform(1, 2, T) * rng.choice([-1, 1], T)}
    for name, f in fams.items():
        for n in (2, 5, 30, 1000, 100000):
            m = f(n); sg = rng.uniform(0.2, 2, T); w = sg / sg.sum(); Xi = sg.sum()
            sd = (math.sqrt(n) * sg * psi(math.sqrt(n) * np.abs(m))).sum()
            kt = kappa_tilde(m, w, n); ratio = sd / (c * kt * Xi); worst = max(worst, ratio)
            rows.append((name, n, kt, ratio))
    print(f"D1. c = {c:.5f}; max of sum delta / (c kappa~ Xi) over {len(rows)} cases = {worst:.3f} (<= 1)")
    for name, n, kt, ratio in rows:
        if n in (30, 100000):
            print(f"    {name:26s} n = {n:6d}  kappa~ = {kt:8.2f}  ratio = {ratio:.3f}")


def partE():
    xs_hours = [[-3, 1, 2, 2], [-1, -1, 4], [2, -5, 1, 1, 3]]
    print("E. hours fixed, none exactly balanced: n, exact share 1 - E V/(n sum v), n times it, normal share")
    for n in (5, 10, 20, 40, 80, 160):
        num = den = dn = 0.0
        for xs in xs_hours:
            mu, sg, r, v = hour_stats(xs); law = law_of_sum(xs, n)
            EabsY = sum(abs(y) * p for y, p in law.items())
            num += n * v - (n * np.mean(np.abs(xs)) - EabsY) / 2; den += n * v
            dn += math.sqrt(n) * sg * psi(math.sqrt(n) * abs(mu) / sg)
        print(f"    {n:4d}  {num / den:.3e}  {n * num / den:.3e}  {dn / den:.3e}")


if __name__ == "__main__":
    partA(); partBCD(); partD(); partE()
