"""Check of Proposition 35 (prop:glove) (glove ventures, Section 4.3): brute force over all groups.

Glove ventures as in the scan (Appendix R3 (app:scan)): member i owns one unit of supply in market t with probability
clip(a_t + het q_i, 0, 1) and one unit of demand otherwise, a_t uniform on [0, 1], q_i uniform on [-1/2, 1/2].
For n = 5 to 8 and several T, it computes every group's value exactly, the marginal contributions M_i, the pivotal
surplus Pi, the market split x* (midpoint price in balanced markets) and the number K0 of exactly balanced markets,
and checks:
  (a) n odd:  Pi = 0, so x* = M is the only stable split;
  (b) n even: Pi = (n/2) K0 and every member's headroom M_i - x*_i equals K0/2.
Seeds: numpy.random.default_rng([20261019, 9, n, T, rep]). Run: python checks/check_glove.py   (seconds)
"""
import numpy as np

MASTER = 20261019


def venture(n, T, rep, het=0.9):
    rng = np.random.default_rng([MASTER, 9, n, T, rep])
    q = rng.uniform(-0.5, 0.5, n)
    a = rng.uniform(0, 1, T)
    prob = np.clip(a[:, None] + het * q[None, :], 0, 1)
    return np.where(rng.uniform(size=(T, n)) < prob, 1.0, -1.0)


def check(z):
    T, n = z.shape
    def v(S):
        if not S:
            return 0.0
        zs = z[:, list(S)]
        return np.minimum(np.maximum(zs, 0).sum(1), np.maximum(-zs, 0).sum(1)).sum()
    N = tuple(range(n))
    V = v(N)
    M = np.array([V - v(tuple(j for j in N if j != i)) for i in N])
    Pi = M.sum() - V
    Z = z.sum(1)
    x = np.zeros(n)
    for t in range(T):
        if Z[t] < 0:
            x += np.maximum(z[t], 0)
        elif Z[t] > 0:
            x += np.maximum(-z[t], 0)
        else:
            x += 0.5 * np.abs(z[t])
    K0 = int((Z == 0).sum())
    return Pi, M - x, K0, abs(x.sum() - V)


def main():
    worst = 0.0
    for n in (5, 6, 7, 8):
        for T in (10, 40, 160):
            for rep in range(5):
                Pi, head, K0, err = check(venture(n, T, rep))
                worst = max(worst, err)
                if n % 2:
                    assert abs(Pi) < 1e-9 and np.all(np.abs(head) < 1e-9), (n, T, rep, Pi)
                else:
                    assert abs(Pi - n / 2 * K0) < 1e-9 and np.all(np.abs(head - K0 / 2) < 1e-9), (n, T, rep, Pi, K0)
        print(f"n = {n}: {'Pi = 0 and no headroom' if n % 2 else 'Pi = (n/2) K0 and headroom K0/2'} "
              f"in all 15 ventures")
    print(f"largest error in x*(N) = V: {worst:.1e}")


if __name__ == "__main__":
    main()
