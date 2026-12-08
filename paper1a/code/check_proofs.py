"""Numerical checks of the solutions to Conjectures 2 and 3 (problem statement, Section 4).

1. (Moved to a companion paper.) The check of Conjecture 1, the four axioms of the separable needs rules,
   tests Proposition prop:family of a companion paper. It left this script with its record, item D-23 of
   a working note (border map row M14, the author's word). a companion paper keeps the whole script, as
   the companion's folder-core-choice/code/check_proofs.py, with the record results/check_proofs.json of the run before the move, and
   reports the check in its Appendix app:alg:checks. Part 1 was drawn last, so parts 2 to 4 here are unchanged.
2. Conjecture 2 (one hour): the subset-sum reduction of a separate run (weak hardness).
3. Conjecture 2 (hours in the input): an exact-cover-by-3-sets reduction (strong hardness).
4. Conjecture 3(a): the dynamic program over hourly totals equals brute force.
"""
import itertools, json
import numpy as np
from paths import RESULTS

rng = np.random.default_rng(20261006)
OUT = {}


def coalitions(n):
    for r in range(1, n):
        for S in itertools.combinations(range(n), r):
            yield S


def value(Z, S, g=None):
    Z = np.asarray(Z, float)
    g = np.ones(Z.shape[1]) if g is None else g
    if len(S) == 0:
        return 0.0
    P = np.maximum(Z[list(S)], 0).sum(0); Q = np.maximum(-Z[list(S)], 0).sum(0)
    return float(g @ np.minimum(P, Q))


def core_constraints(Z):
    n = Z.shape[0]
    V = value(Z, tuple(range(n)))
    rows = [(S, value(Z, S)) for S in coalitions(n)]
    return V, rows


def subset_sum_reduction(a, B):
    A = sum(a); D = A - B
    Z = np.array([[ai] for ai in a] + [[-B], [-D]], float)
    x = np.array([ai / 2 for ai in a] + [(B - 1) / 2, (D + 1) / 2])
    return Z, x


def max_excess(Z, x):
    n = Z.shape[0]
    best = -np.inf
    for S in coalitions(n):
        best = max(best, value(Z, S) - x[list(S)].sum())
    return best


def check_subset_sum(trials=300):
    bad = 0
    for _ in range(trials):
        m = int(rng.integers(2, 8))
        a = [int(v) for v in rng.integers(1, 9, size=m)]
        A = sum(a); B = int(rng.integers(2, A + 1))
        yes = any(sum(c) == B for r in range(1, m + 1) for c in itertools.combinations(a, r))
        Z, x = subset_sum_reduction(a, B)
        assert abs(x.sum() - value(Z, tuple(range(len(x))))) < 1e-9
        unstable = max_excess(Z, x) > 1e-9
        bad += unstable != yes
    OUT["subset_sum"] = {"trials": trials, "mismatches": bad}
    print("subset-sum reduction: mismatches", bad, "of", trials)


def x3c_reduction(q, sets):
    m = len(sets); U = 3 * q
    c = np.zeros(U)
    for s in sets:
        for t in s:
            c[t] += 1
    Z = np.zeros((m + 2, U))
    for j, s in enumerate(sets):
        Z[j, list(s)] = 1.0
    Z[m, :] = -1.0
    Z[m + 1, :] = -(c - 1)
    d = 1.0 / (2 * m)
    x = np.r_[np.full(m, 3 - d), d * (q - 0.5), d * (m - q + 0.5)]
    return Z, x, c


def check_x3c(trials=300):
    bad = 0; yes_count = 0
    for _ in range(trials):
        q = int(rng.integers(1, 4)); U = 3 * q
        m = int(rng.integers(q, q + 5))
        sets = [tuple(sorted(rng.choice(U, size=3, replace=False))) for _ in range(m)]
        Z, x, c = x3c_reduction(q, sets)
        if (c == 0).any():
            continue
        assert abs(x.sum() - value(Z, tuple(range(m + 2)))) < 1e-9
        yes = any(len(set().union(*cmb)) == U for cmb in itertools.combinations(sets, q))
        yes_count += yes
        unstable = max_excess(Z, x) > 1e-12
        bad += unstable != yes
    OUT["x3c"] = {"trials": trials, "mismatches": bad, "yes_instances": yes_count}
    print("X3C reduction: mismatches", bad, "; yes-instances", yes_count)


def dp_max_excess(Z, c, g):
    """Max over nonempty S (including N) of sum_t g_t min(s_t, d_t) - c(S) by DP over totals."""
    Zi = Z.astype(int)
    states = {}
    for i in range(Z.shape[0]):
        new = dict(states)
        add = np.r_[np.maximum(Zi[i], 0), np.maximum(-Zi[i], 0)]
        cand = [(tuple(add), c[i])] + [(tuple(np.array(st) + add), cost + c[i]) for st, cost in states.items()]
        for s2, val in cand:
            if s2 not in new or new[s2] > val:
                new[s2] = val
        states = new
    T = Z.shape[1]
    best = -np.inf
    for st, cost in states.items():
        s = np.array(st[:T]); d = np.array(st[T:])
        best = max(best, float(g @ np.minimum(s, d)) - cost)
    return best


def check_dp(trials=200):
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(2, 7)); T = int(rng.integers(1, 4))
        Z = rng.integers(-3, 4, size=(n, T)).astype(float)
        c = rng.uniform(0, 3, size=n); g = rng.uniform(0.5, 1.5, size=T)
        brute = max(value(Z, S, g) - c[list(S)].sum()
                    for r in range(1, n + 1) for S in itertools.combinations(range(n), r))
        bad += abs(brute - dp_max_excess(Z, c, g)) > 1e-9
    OUT["dp"] = {"trials": trials, "mismatches": bad}
    print("dynamic program: mismatches", bad, "of", trials)


VERSION = 3


if __name__ == "__main__":
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=20261006,
                         seeds="one stream numpy.random.default_rng(20261006), drawn in the order subset sum, "
                               "exact cover, dynamic program",
                         repetitions={"subset_sum": 300, "x3c": 300, "dp": 200})
    check_subset_sum(); check_x3c(); check_dp()
    OUT["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(RESULTS / "check_proofs.json", OUT)
