"""Numerical checks of the solutions to Conjectures 1-3 (problem statement, Section 4).

1. Conjecture 1 is false: every separable rule  psi_u(C, w) = argmax_{x in C} sum_i w_i u(x_i / w_i)
   (u strictly concave) satisfies the four axioms; on nonconvex energy communities with every
   household positive in some stable split, the Nash rule (u = ln), the weighted projection
   (u(s) = -s^2) and the rule u(s) = -1/s differ.
2. Conjecture 2 (one hour): the subset-sum reduction of a separate run (weak hardness).
3. Conjecture 2 (hours in the input): an exact-cover-by-3-sets reduction (strong hardness).
4. Conjecture 3(a): the dynamic program over hourly totals equals brute force.
"""
import itertools, json
import numpy as np
import cvxpy as cp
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


def solve_rule(n, V, rows, w, rule, extra=None):
    x = cp.Variable(n)
    cons = [cp.sum(x) == V] + [cp.sum(x[list(S)]) >= vS for S, vS in rows]
    if extra is not None:
        a, b = extra
        cons.append(a @ x >= b)
    if rule == "nash":
        obj = cp.Maximize(cp.sum(cp.multiply(w, cp.log(x))))
    elif rule == "proj":
        obj = cp.Minimize(cp.sum(cp.multiply(1 / w, cp.square(x))))
    elif rule == "inv":
        obj = cp.Minimize(cp.sum(cp.multiply(w ** 2, cp.inv_pos(x))))
    prob = cp.Problem(obj, cons)
    prob.solve(solver="CLARABEL")
    return np.asarray(x.value).ravel(), prob.status


def positive_core(n, V, rows):
    """True if every coordinate is positive at some core point."""
    for i in range(n):
        x = cp.Variable(n)
        cons = [cp.sum(x) == V] + [cp.sum(x[list(S)]) >= vS for S, vS in rows]
        pr = cp.Problem(cp.Maximize(x[i]), cons); pr.solve(solver="HIGHS")
        if pr.value is None or pr.value < 1e-6:
            return False
    return True


def is_convex(Z):
    n = Z.shape[0]
    vals = {(): 0.0}
    for r in range(1, n + 1):
        for S in itertools.combinations(range(n), r):
            vals[S] = value(Z, S)
    for i in range(n):
        for r in range(0, n):
            for S in itertools.combinations([j for j in range(n) if j != i], r):
                for k in [j for j in range(n) if j != i and j not in S]:
                    T = tuple(sorted(S + (k,)))
                    if vals[tuple(sorted(S + (i,)))] - vals[S] > vals[tuple(sorted(T + (i,)))] - vals[T] + 1e-9:
                        return False
    return True


def conj1():
    found, axiom_fail, tried = [], 0, 0
    max_contr, max_mono = 0.0, 0.0
    while len(found) < 3 and tried < 4000:
        tried += 1
        n = int(rng.integers(3, 5)); T = int(rng.integers(2, 5))
        Z = rng.integers(-3, 4, size=(n, T)).astype(float)
        V, rows = core_constraints(Z)
        if V <= 0 or not positive_core(n, V, rows):
            continue
        w = rng.integers(1, 4, size=n).astype(float)
        p = V * w / w.sum()
        if all(p[list(S)].sum() >= vS - 1e-9 for S, vS in rows):
            continue
        xs = {r: solve_rule(n, V, rows, w, r)[0] for r in ("nash", "proj", "inv")}
        gap = max(np.abs(xs["nash"] - xs["proj"]).max(), np.abs(xs["nash"] - xs["inv"]).max())
        for r, x in xs.items():
            a = rng.normal(size=n); b = float(a @ x) - abs(rng.normal())
            x2, _ = solve_rule(n, V, rows, w, r, extra=(a, b))
            max_contr = max(max_contr, float(np.abs(x2 - x).max()) / V)
            if np.abs(x2 - x).max() > 1e-3 * V:
                axiom_fail += 1
            for j in range(n):
                w2 = w.copy(); w2[j] *= 1.7
                x3, _ = solve_rule(n, V, rows, w2, r)
                max_mono = max(max_mono, float(x[j] - x3[j]) / V)
                if x3[j] < x[j] - 1e-3 * V:
                    axiom_fail += 1
        if gap > 1e-3:
            found.append({"Z": Z.tolist(), "w": w.tolist(), "V": V, "convex": is_convex(Z),
                          "nash": np.round(xs["nash"], 5).tolist(), "proj": np.round(xs["proj"], 5).tolist(),
                          "inv": np.round(xs["inv"], 5).tolist()})
    p_checks = 0
    for _ in range(200):
        n = 3; Z = rng.integers(-3, 4, size=(n, 3)).astype(float)
        V, rows = core_constraints(Z)
        if V <= 0:
            continue
        w = rng.integers(1, 4, size=n).astype(float); p = V * w / w.sum()
        if all(p[list(S)].sum() >= vS - 1e-9 for S, vS in rows):
            for r in ("nash", "proj", "inv"):
                x, _ = solve_rule(n, V, rows, w, r)
                assert np.abs(x - p).max() < 1e-3 * V, (r, x, p)
            p_checks += 1
    Z = np.array([[1, 0], [-1, 0], [0, -1]], float)
    V, rows = core_constraints(Z)
    OUT["conj1"] = {"instances_where_rules_differ": found, "tried": tried, "axiom_violations": axiom_fail, "max_contraction_discrepancy_rel_V": max_contr,
                    "max_monotonicity_drop_rel_V": max_mono,
                    "p_in_core_checks": p_checks,
                    "other_session_example": {"V": V, "rows": [(list(S), v) for S, v in rows]}}
    print("Conjecture 1:", len(found), "energy communities with differing rules; axiom violations (>1e-3 V):", axiom_fail,
          "max contraction discrepancy/V", max_contr, "max monotonicity drop/V", max_mono,
          "; p-in-core checks:", p_checks)
    for f in found:
        print("  ", f)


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


VERSION = 2


if __name__ == "__main__":
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=20261006,
                         seeds="one stream numpy.random.default_rng(20261006), drawn in the order subset sum, "
                               "exact cover, dynamic program, Conjecture 1",
                         repetitions={"subset_sum": 300, "x3c": 300, "dp": 200,
                                      "conj1": "until 3 differing instances, at most 4000"},
                         settings={"cvxpy_solver": "CLARABEL (default tolerances)"})
    check_subset_sum(); check_x3c(); check_dp(); conj1()
    OUT["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(RESULTS / "check_proofs.json", OUT)
