"""Checks for the delta-free upper half of Corollary 1 (cor:rate) (Section 4.3, Appendix C.4 (app:threshold)).

The new proof bounds the pivotal surplus by counting markets near balance. With positions bounded, |z_it| <= B,
  Pi_t = sum over the long side of (|z_it| - e_t)^+,   e_t = |Z_t(N)|       (Theorem 3(c) (thm:trade(c)), price gap one)
so Pi_t = 0 when |Z_t(N)| >= B and Pi_t <= n B always, hence Pi <= n B K with K = #{t : |Z_t(N)| < B}. Given types
and noises, |Z_t(N)| < B needs the shock in an interval of length 2B/n, so K is dominated by a binomial (T, 2 B f1/n).

Checks:
  1. the formula for Pi_t against brute force over all groups (marginal contributions from exact group values),
     in random small markets with integer positions;
  2. Pi <= n B K in every simulated venture of the corollary's setting;
  3. K n / T is close to its mean bound 2 B f1 (equal to it here, since the uniform shock has density f1 near
     balance) and far below the Chernoff threshold 4 B f1, and Pi / T stays bounded as n grows.

Setting of the simulation: shocks uniform on [-A0, A0] (density f1 = 1/(2 A0)), types uniform on [-beta, beta],
noise uniform on [-E0, E0], so B = A0 + beta + E0. Seeds: numpy.random.default_rng([20261019, n, rep]).
Run: python checks/check_rate_bound.py   (under a minute)
"""
import numpy as np

MASTER = 20261019
A0, BETA, E0 = 1.0, 0.3, 1.0
B = A0 + BETA + E0
F1 = 1 / (2 * A0)


def pi_formula(z):
    """Pivotal surplus of one two-sided market with price gap one."""
    Z = z.sum()
    if Z > 0:
        return np.maximum(z[z > 0] - Z, 0).sum()
    if Z < 0:
        return np.maximum(-z[z < 0] + Z, 0).sum()
    return 0.0


def pi_brute(z):
    n = len(z)
    def v(S):
        s = sum(max(z[i], 0) for i in S); d = sum(max(-z[i], 0) for i in S)
        return min(s, d)
    V = v(range(n))
    M = [V - v([j for j in range(n) if j != i]) for i in range(n)]
    return sum(M) - V


def check_formula(trials=3000):
    rng = np.random.default_rng([MASTER, 0])
    worst = 0.0
    for _ in range(trials):
        n = int(rng.integers(2, 8))
        z = rng.integers(-5, 6, size=n).astype(float)
        if z.sum() == 0:
            continue
        worst = max(worst, abs(pi_formula(z) - pi_brute(z)))
    return worst


def simulate(n, T, rep):
    rng = np.random.default_rng([MASTER, n, rep])
    b = rng.uniform(-BETA, BETA, n)
    a = rng.uniform(-A0, A0, T)
    eps = rng.uniform(-E0, E0, (T, n))
    z = a[:, None] + b[None, :] + eps
    Pi = sum(pi_formula(z[t]) for t in range(T))
    K = int((np.abs(z.sum(1)) < B).sum())
    return Pi, K


def main():
    print(f"1. formula for Pi_t against brute force: largest difference {check_formula():.2e}")
    T = 4000
    print(f"2-3. bounded setting, B = {B}, f1 = {F1}, T = {T} markets, 2 B f1 = {2 * B * F1:.2f}")
    for n in (10, 40, 160, 640):
        rows = [simulate(n, T, rep) for rep in range(3)]
        ok = all(Pi <= n * B * K + 1e-9 for Pi, K in rows)
        print(f"  n = {n:4d}: Pi <= n B K in all draws: {ok};  K n / T = "
              + ", ".join(f"{K * n / T:.2f}" for _, K in rows)
              + ";  Pi / T = " + ", ".join(f"{Pi / T:.3f}" for Pi, _ in rows))


if __name__ == "__main__":
    main()
