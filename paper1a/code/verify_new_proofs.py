"""
verify_new_proofs.py -- numerical checks of the results that replace or settle
Conjectures 1-3 and Theorem 8(b) of the problem statement.

  A. Subset-sum reduction (one hour): x unstable  <=>  a subset of sellers sums to B.
  B. Exact-cover reduction (hours part of the input): x unstable <=> exact cover exists,
     with all positions bounded by the number of sets (strong hardness).
  C. Dynamic-programming separation oracle for a fixed number of hours equals brute force.
  D, E. (Moved to a companion paper.) Part D, the axioms of the separable needs rules and the
     characterization of the Nash core rule, and part E, the derivative of F in a battery's capacity, test
     Proposition prop:family and Theorem thm:storage(b) of a companion paper. They left this script with their records, item
     D-23 of a working note (border map row M14, the author's word). a companion paper keeps the whole
     script, as the companion's folder-core-choice/code/verify_new_proofs.py, with the record of the run before the move,
     results/verify_new_proofs.json, and the earlier battery record verify_new_proofs_alone_without_battery.json, and
     reports both checks in its Appendix R1 (app:alg). Parts D and E were drawn last, so parts A to C here are unchanged.

Run:  python verify_new_proofs.py      (about 2-4 minutes before the move, which kept the short parts)
Out:  ../results/verify_new_proofs.json
"""
from __future__ import annotations

import itertools
import json
import os
import random
import time
from fractions import Fraction as Fr

import numpy as np

from game_small import Setup, values_no_battery, needs_budget

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261006)
nrng = np.random.default_rng(20261006)
report = {}


def exact_stable_fraction(n, value_fn, x):
    """Brute-force stability with exact rational arithmetic. value_fn(mask) -> Fraction."""
    full = (1 << n) - 1
    worst, arg = Fr(-10**9), None
    for S in range(1, full):
        xs = sum(x[i] for i in range(n) if (S >> i) & 1)
        sh = value_fn(S) - xs
        if sh > worst:
            worst, arg = sh, S
    return worst, arg


def check_subset_sum(trials=400):
    agree = 0
    yes_count = 0
    budget_checks = 0
    for _ in range(trials):
        m = rng.randint(2, 7)
        a = [rng.randint(1, 9) for _ in range(m)]
        A = sum(a)
        B = rng.randint(2, A)
        D = A - B
        sellers = list(range(m))
        b0, b1 = m, m + 1
        n = m + 2
        supply = a + [0, 0]
        demand = [0] * m + [B, D]

        def val(S):
            s = sum(supply[i] for i in range(n) if (S >> i) & 1)
            d = sum(demand[i] for i in range(n) if (S >> i) & 1)
            return Fr(min(s, d))

        x = [Fr(ai, 2) for ai in a] + [Fr(B - 1, 2), Fr(D + 1, 2)]
        assert sum(x) == A
        worst, arg = exact_stable_fraction(n, val, x)
        unstable = worst > 0
        has = any(sum(c) == B for r in range(1, m + 1) for c in itertools.combinations(a, r))
        yes_count += has
        if unstable == has:
            agree += 1
        if unstable:
            members = [i for i in range(n) if (arg >> i) & 1]
            assert b0 in members and b1 not in members
            assert sum(a[i] for i in members if i < m) == B
        if n <= 9 and budget_checks < 120:
            st = Setup(n)
            Z = np.zeros((n, 1))
            for i in range(n):
                Z[i, 0] = supply[i] - demand[i]
            v = values_no_battery(st, Z)
            F = needs_budget(st, v, np.array([float(t) for t in x]))
            assert (F > 1 - 1e-9) == (not has), (F, has)
            budget_checks += 1
    return {"trials": trials, "agree": agree, "yes_instances": yes_count, "budget_checks": budget_checks}


def check_x3c(trials=150):
    agree = 0
    yes_count = 0
    used = 0
    max_position = 0
    for _ in range(trials):
        q = rng.choice([2, 2, 3])
        U = list(range(3 * q))
        m = rng.randint(q, q + 4)
        sets = []
        if rng.random() < 0.5:
            perm = U[:]
            rng.shuffle(perm)
            sets = [tuple(sorted(perm[3 * k:3 * k + 3])) for k in range(q)]
        while len(sets) < m:
            sets.append(tuple(sorted(rng.sample(U, 3))))
        rng.shuffle(sets)
        c = [sum(1 for s in sets if t in s) for t in U]
        if min(c) == 0:
            continue
        n = m + 2
        Bp, Bq = m, m + 1
        T = len(U)
        Z = np.zeros((n, T), dtype=int)
        for j, s in enumerate(sets):
            for t in s:
                Z[j, t] = 1
        Z[Bp, :] = -1
        for t in U:
            Z[Bq, t] = -(c[t] - 1)
        max_position = max(max_position, int(np.abs(Z).max()))
        delta = Fr(1, 2 * m)
        x = [3 - delta] * m + [delta * (q - Fr(1, 2)), delta * (m - q + Fr(1, 2))]
        V = sum(min(int(np.maximum(Z[:, t], 0).sum()), int(np.maximum(-Z[:, t], 0).sum())) for t in U)
        assert V == 3 * m and sum(x) == V

        def val(S):
            idx = [i for i in range(n) if (S >> i) & 1]
            tot = 0
            for t in U:
                s = sum(max(Z[i, t], 0) for i in idx)
                d = sum(max(-Z[i, t], 0) for i in idx)
                tot += min(s, d)
            return Fr(tot)

        worst, arg = exact_stable_fraction(n, val, x)
        unstable = worst > 0
        used += 1
        has = any(len(set(itertools.chain(*cmb))) == 3 * q for cmb in itertools.combinations(sets, q))
        yes_count += has
        agree += (unstable == has)
        if unstable:
            members = [i for i in range(n) if (arg >> i) & 1]
            assert Bp in members and Bq not in members
            chosen = [sets[i] for i in members if i < m]
            assert len(chosen) == q and len(set(itertools.chain(*chosen))) == 3 * q
    return {"trials_used": used, "agree": agree, "yes_instances": yes_count,
            "max_abs_position": max_position}


def dp_oracle(Z, gamma, c):
    """Max over nonempty S of sum_t gamma_t min(sigma_t(S), delta_t(S)) - c(S), by dynamic
    programming over hourly (supply, demand) totals; Z integer (n x T). The state also records
    whether the group is nonempty, so a nonempty group with zero totals is not confused with the
    empty group (for separation one may instead compare the maximum with 0, the empty group)."""
    n, T = Z.shape
    pos = np.maximum(Z, 0)
    neg = np.maximum(-Z, 0)
    states = {(0,) + tuple([0] * (2 * T)): 0.0}
    for i in range(n):
        new = dict(states)
        add = tuple(int(v) for pair in zip(pos[i], neg[i]) for v in pair)
        for key, cost in states.items():
            k2 = (1,) + tuple(a + b for a, b in zip(key[1:], add))
            cc = cost + c[i]
            if k2 not in new or cc < new[k2]:
                new[k2] = cc
        states = new
    best = -np.inf
    for key, cost in states.items():
        if key[0] == 0:
            continue
        val = sum(gamma[t] * min(key[1 + 2 * t], key[2 + 2 * t]) for t in range(T))
        best = max(best, val - cost)
    return best, len(states)


def check_dp(trials=200):
    worst_err = 0.0
    max_states = 0
    for _ in range(trials):
        n = rng.randint(3, 9)
        T = rng.randint(1, 3)
        Z = nrng.integers(-3, 4, size=(n, T))
        gamma = nrng.random(T) * 2
        c = nrng.random(n) * 3
        st = Setup(n)
        vals = values_no_battery(st, Z, g=gamma)
        brute = max(vals[S] - st.member[S] @ c for S in range(1, 1 << n))
        dp, ns = dp_oracle(Z, gamma, c)
        worst_err = max(worst_err, abs(dp - brute))
        max_states = max(max_states, ns)
    return {"trials": trials, "max_abs_error": worst_err, "max_states": max_states}


VERSION = 3


if __name__ == "__main__":
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=20261006,
                         seeds="random.Random(20261006) and numpy.random.default_rng(20261006), one stream each, "
                               "drawn in the order A, B, C",
                         repetitions={"A_subset_sum": 400, "B_exact_cover": 150, "C_dynamic_programming": 200},
                         settings={"lp": "scipy.optimize.linprog, method highs (in game_small.needs_budget)"})
    t0 = time.time()
    report["A_subset_sum"] = check_subset_sum()
    print("A", report["A_subset_sum"], flush=True)
    report["B_exact_cover"] = check_x3c()
    print("B", report["B_exact_cover"], flush=True)
    report["C_dynamic_programming"] = check_dp()
    print("C", report["C_dynamic_programming"], flush=True)
    report["seconds"] = time.time() - t0
    report["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(os.path.join(OUT, "verify_new_proofs.json"), report)
    print("done in %.1f s" % report["seconds"])
