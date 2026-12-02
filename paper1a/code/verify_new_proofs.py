"""
verify_new_proofs.py -- numerical checks of the results that replace or settle
Conjectures 1-3 and Theorem 8(b) of the problem statement.

  A. Subset-sum reduction (one hour): x unstable  <=>  a subset of sellers sums to B.
  B. Exact-cover reduction (hours part of the input): x unstable <=> exact cover exists,
     with all positions bounded by the number of sets (strong hardness).
  C. Dynamic-programming separation oracle for a fixed number of hours equals brute force.
  D. Axioms of Conjecture 1: every separable rule psi_u satisfies them; an energy
     community with every member able to get a positive stable share in which the
     Nash core rule and the weighted projection differ; KKT / proportional-fairness
     characterization of the Nash core rule.
  E. Battery capacity: right derivative of F equals the minimum over binding
     balanced collections of (E' - F D') / D, with no uniqueness assumption. In the current version the owner goes
     alone with its battery (library 0.5, alone_with_battery=True), as in a companion paper's Definition def:storage; the earlier
     record is ../results/verify_new_proofs_alone_without_battery.json.

Run:  python verify_new_proofs.py      (about 2-4 minutes)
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
from scipy.optimize import linprog

from game_small import (Setup, values_no_battery, values_battery, needs_budget, in_core,
                        max_shortfall, separable_rule_cvx as separable_rule, nash_kkt_certificate,
                        minimal_balanced_collections, duality_budget, core_coordinate_range,
                        is_convex)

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


def check_axioms(n_inst=300):
    st = Setup(4)
    kinds = ["nash", "quad", "alpha2", "sqrt"]
    n_p_in_core = 0
    ok_ii = 0
    mono_checks = 0
    mono_viol = {k: 0 for k in kinds}
    differ = []
    kkt_max = 0.0
    pf_max = -np.inf
    used = 0
    for it in range(n_inst):
        T = rng.randint(2, 4)
        Z = nrng.integers(-3, 4, size=(4, T))
        v = values_no_battery(st, Z)
        if v[st.full] <= 0:
            continue
        rng_ = core_coordinate_range(st, v)
        if rng_ is None:
            continue
        lo, hi = rng_
        w = nrng.integers(1, 4, size=4).astype(float)
        p = v[st.full] * w / w.sum()
        used += 1
        sols = {}
        for k in kinds:
            sols[k], N0 = separable_rule(st, v, w, k)
        if in_core(st, v, p):
            n_p_in_core += 1
            if all(np.allclose(sols[k], p, atol=1e-5) for k in kinds):
                ok_ii += 1
        j = rng.randrange(4)
        w2 = w.copy()
        w2[j] *= 1.5
        for k in kinds:
            x2, _ = separable_rule(st, v, w2, k)
            mono_checks += 1
            if x2[j] < sols[k][j] - 1e-6:
                mono_viol[k] += 1
        if len(N0) == 0:
            d = float(np.max(np.abs(sols["nash"] - sols["quad"])))
            if d > 1e-4 and not is_convex(st, v):
                differ.append({"Z": Z.tolist(), "w": w.tolist(), "nash": sols["nash"].round(6).tolist(),
                               "quad": sols["quad"].round(6).tolist(), "diff": d})
            x = sols["nash"]
            kkt_max = max(kkt_max, nash_kkt_certificate(st, v, w, x))
            for _ in range(20):
                cdir = nrng.normal(size=4)
                r = linprog(cdir, A_ub=-st.member[st.proper], b_ub=-v[st.proper], A_eq=[np.ones(4)],
                            b_eq=[v[st.full]], bounds=[(None, None)] * 4, method="highs")
                y = r.x
                pf_max = max(pf_max, float(np.sum(w * (y - x) / x)))
    differ.sort(key=lambda d: -d["diff"])
    return {"instances_used": used, "p_in_core": n_p_in_core, "rules_pick_p_when_stable": ok_ii,
            "monotonicity_checks": mono_checks, "monotonicity_violations": mono_viol,
            "nash_vs_projection_differ_count": len(differ), "examples": differ[:3],
            "max_kkt_residual": kkt_max, "max_proportional_fairness_gap": pf_max}


def street_like_example():
    """A hand-checkable four-household example in which Nash and the weighted projection differ
    while every household can receive a positive stable share (searched over small integers)."""
    st = Setup(4)
    best = None
    for _ in range(4000):
        T = 2
        Z = nrng.integers(-2, 3, size=(4, T))
        v = values_no_battery(st, Z)
        if v[st.full] <= 0 or is_convex(st, v):
            continue
        r = core_coordinate_range(st, v)
        if r is None or np.min(r[1]) <= 1e-9:
            continue
        w = np.array([1.0, 1.0, 1.0, 2.0])
        xn, _ = separable_rule(st, v, w, "nash")
        xq, _ = separable_rule(st, v, w, "quad")
        d = float(np.max(np.abs(xn - xq)))
        if d > 1e-3 and (best is None or np.abs(Z).sum() < np.abs(np.array(best["Z"])).sum()):
            best = {"Z": Z.tolist(), "w": w.tolist(), "v": {format(S, "04b")[::-1]: float(v[S]) for S in range(16)},
                    "nash": xn.round(6).tolist(), "quad": xq.round(6).tolist(), "diff": d}
    return best


def check_battery_derivative(trials=60, h=1e-5):
    st = Setup(3)
    mbc = minimal_balanced_collections(3)
    max_err = 0.0
    used = 0
    multi_binding = 0
    for _ in range(trials * 4):
        if used >= trials:
            break
        T = rng.randint(2, 4)
        Z = nrng.integers(-3, 4, size=(3, T)).astype(float)
        w = nrng.integers(1, 4, size=3).astype(float)
        k0 = float(nrng.uniform(0.3, 2.5))

        def budget_at(K):
            v = values_battery(st, Z, [K, 0.0, 0.0], 1.0, alone_with_battery=True)
            p = v[st.full] * w / w.sum()
            F = needs_budget(st, v, p)
            return v, p, F

        v0, p0, F0 = budget_at(k0)
        if F0 is None or F0 >= 1 - 1e-7 or F0 <= 1e-7:
            continue
        v1, p1, F1 = budget_at(k0 + h)
        if F1 is None:
            continue
        V0, V1 = v0[st.full], v1[st.full]
        pS0, pS1 = st.sums(p0), st.sums(p1)
        derivs = []
        nbind = 0
        for lam in mbc:
            E0 = V0 - sum(l * v0[S] for S, l in lam.items())
            D0 = sum(l * max(pS0[S] - v0[S], 0) for S, l in lam.items())
            if D0 <= 1e-9:
                continue
            if abs(E0 / D0 - F0) > 1e-7:
                continue
            nbind += 1
            E1 = V1 - sum(l * v1[S] for S, l in lam.items())
            D1 = sum(l * max(pS1[S] - v1[S], 0) for S, l in lam.items())
            dE, dD = (E1 - E0) / h, (D1 - D0) / h
            derivs.append((dE - F0 * dD) / D0)
        if not derivs:
            continue
        used += 1
        multi_binding += nbind > 1
        pred = min(derivs)
        fd = (F1 - F0) / h
        max_err = max(max_err, abs(pred - fd))
    return {"cases": used, "cases_with_several_binding": multi_binding, "max_abs_error": max_err}


VERSION = 2


if __name__ == "__main__":
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=20261006,
                         seeds="random.Random(20261006) and numpy.random.default_rng(20261006), one stream each, "
                               "drawn in the order A, B, C, D, E",
                         repetitions={"A_subset_sum": 400, "B_exact_cover": 150, "C_dynamic_programming": 200,
                                      "D_axioms": 300, "E_battery_derivative": 60},
                         settings={"lp": "scipy.optimize.linprog, method highs",
                                   "nash_rule": "cvxpy with CLARABEL, tol_gap_abs = tol_gap_rel = tol_feas = 1e-12"})
    t0 = time.time()
    report["A_subset_sum"] = check_subset_sum()
    print("A", report["A_subset_sum"], flush=True)
    report["B_exact_cover"] = check_x3c()
    print("B", report["B_exact_cover"], flush=True)
    report["C_dynamic_programming"] = check_dp()
    print("C", report["C_dynamic_programming"], flush=True)
    report["D_axioms"] = check_axioms()
    print("D", {k: v for k, v in report["D_axioms"].items() if k != "examples"}, flush=True)
    report["D_example"] = street_like_example()
    print("D example", report["D_example"], flush=True)
    report["E_battery_derivative"] = check_battery_derivative()
    print("E", report["E_battery_derivative"], flush=True)
    report["seconds"] = time.time() - t0
    report["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(os.path.join(OUT, "verify_new_proofs.json"), report)
    print("done in %.1f s" % report["seconds"])
