"""usable_core.py: shared functions of the study of usable constants for the pivotal bound.

Model (Proposition 60 (prop:tight) of Paper 1A): positions z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau),
price gap one, no storage. tau is the noise VARIANCE. All groups are enumerated, so n <= 22 or so.

Functions
  phi(n, s, tau)        expected isolation cost per market of a group of size s (closed form, Proposition 56 (prop:isolation-exact))
  m2(n, s, tau)         exact second moment per market of the isolation cost of a group of size s (note, Lemma 2)
  hval(s, tau)          h(s) of Lemma 134(a) (lem:gn(a))
  draw(n, T, tau, seed) positions, T x n
  tables(z)             iota(S) for every group S (bit mask), market split x*, V
  subset_sums(x)        x(S) for every group S
  budget(iota, g)       exact fairness budget F by cutting planes over the full table (HiGHS through scipy)

Master seed of the study: MASTER = 20261117. Every draw uses numpy.random.default_rng([MASTER, tag, n, T, rep]).
Truth source of each number: iota, x*, V, Pi, L are exact sums in double precision. F is a linear program solved by
HiGHS with all 2^(n+1) - 2 constraints separated by full enumeration, so it is exact up to the solver tolerance 1e-9.
"""
import math
import numpy as np
from scipy.optimize import linprog

MASTER = 20261117
SQ2PI = math.sqrt(2.0 * math.pi)


def hval(s, tau):
    return (s * math.sqrt(1.0 + tau) - math.sqrt(s * s + s * tau)) / SQ2PI


def phi(n, s, tau):
    """Expected isolation cost per market: s h(n)/n - h(s) = c0 (1 - s/n) kappa_s."""
    return s * hval(n, tau) / n - hval(s, tau)


def phi_closed(n, s, tau):
    c0 = tau / (2.0 * SQ2PI)
    kappa = 2.0 / (math.sqrt(1.0 + tau / s) + math.sqrt(1.0 + tau / n))
    return c0 * (1.0 - s / n) * kappa


def rho_corr(n, s, tau):
    return math.sqrt((1.0 + tau / n) / (1.0 + tau / s))


def m2(n, s, tau):
    """E Y^2 for Y = |Z(S)| 1{Z(S) Z(N) < 0}: sigma_S^2 (arccos rho - rho sqrt(1 - rho^2)) / pi."""
    r = rho_corr(n, s, tau)
    var_s = s * s + s * tau
    return var_s * (math.acos(r) - r * math.sqrt(max(0.0, 1.0 - r * r))) / math.pi


def draw(n, T, tau, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(T)
    eps = rng.standard_normal((T, n)) * math.sqrt(tau)
    return a[:, None] + eps


def subset_sums(x):
    """x(S) for all S, index = bit mask (member i is bit i)."""
    out = np.zeros(1)
    for xi in x:
        out = np.concatenate([out, out + xi])
    return out


def sizes(n):
    out = np.zeros(1, dtype=np.int16)
    for _ in range(n):
        out = np.concatenate([out, out + 1])
    return out


def tables(z, chunk_bytes=2 ** 27):
    """Return iota (2^n), xstar (n), V. iota(S) = sum_t (-Z_t(S) sign Z_t(N))^+ (Lemma 28 (lem:slack))."""
    T, n = z.shape
    Z = z.sum(axis=1)
    sgn = np.sign(Z)
    zm = np.maximum(-z * sgn[:, None], 0.0)
    xstar = zm.sum(axis=0)
    V = xstar.sum()
    mixed = zm.max(axis=1) > 0
    zz = (-z * sgn[:, None])[mixed]
    iota = np.zeros(2 ** n)
    m = max(1, chunk_bytes // (8 * 2 ** n))
    for lo in range(0, zz.shape[0], m):
        blk = zz[lo:lo + m]
        arr = np.zeros((blk.shape[0], 1))
        for i in range(n):
            arr = np.concatenate([arr, arr + blk[:, i:i + 1]], axis=1)
        np.maximum(arr, 0.0, out=arr)
        iota += arr.sum(axis=0)
    return iota, xstar, V


def budget(iota, g, tol=1e-9, max_rounds=400, add=40):
    """Exact budget F and its certificate.

    Unknowns: u = (1 - F)(r - x*) in R^n and F. The anchor r is stable iff u(S) >= -(1 - F) iota(S), the mix
    r + F (p - r) is stable iff u(S) + F g(S) >= -iota(S), with g = p - x*, u(N) = 0. Maximise F.
    Returns F, u, rounds.
    """
    n = len(g)
    full = 2 ** n - 1
    gS = subset_sums(g)
    idx = np.arange(2 ** n)
    proper = (idx > 0) & (idx < full)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(float) if n <= 16 else None

    def row(mask):
        return np.array([(mask >> i) & 1 for i in range(n)], dtype=float)

    rowsA, rhs = [], []

    def add_anchor(mask):
        rowsA.append(np.concatenate([-row(mask), [iota[mask]]]))
        rhs.append(iota[mask])

    def add_mix(mask):
        rowsA.append(np.concatenate([-row(mask), [-gS[mask]]]))
        rhs.append(iota[mask])

    for i in range(n):
        add_anchor(1 << i); add_mix(1 << i)
        add_anchor(full ^ (1 << i)); add_mix(full ^ (1 << i))
    scale = max(1.0, float(np.max(iota)))
    seen = set()
    for rnd in range(max_rounds):
        c = np.zeros(n + 1); c[-1] = -1.0
        res = linprog(c, A_ub=np.array(rowsA), b_ub=np.array(rhs), A_eq=np.concatenate([np.ones(n), [0.0]])[None, :],
                      b_eq=[0.0], bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs")
        if res.status != 0:
            raise RuntimeError("LP failed: " + res.message)
        u, F = res.x[:n], res.x[-1]
        uS = subset_sums(u)
        s1 = uS + (1.0 - F) * iota
        s2 = uS + F * gS + iota
        s1[~proper] = np.inf; s2[~proper] = np.inf
        worst = min(s1.min(), s2.min())
        if worst >= -tol * scale:
            return F, u, rnd + 1
        new = 0
        for sl, fn, tag in ((s1, add_anchor, 0), (s2, add_mix, 1)):
            k = min(add, len(sl) - 1)
            cand = np.argpartition(sl, k)[:k]
            for mask in cand:
                if sl[mask] < -tol * scale and (tag, int(mask)) not in seen:
                    seen.add((tag, int(mask))); fn(int(mask)); new += 1
        if new == 0:
            return F, u, rnd + 1
    raise RuntimeError("no convergence")
