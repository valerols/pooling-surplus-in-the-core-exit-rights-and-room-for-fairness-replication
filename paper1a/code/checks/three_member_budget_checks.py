"""three_member_budget_checks.py: checks of the closed form of the claims budget with three members, of the bound
that the same terms give with any number of members, and of what holds with four members.

Run from paper1a:   python code/checks/three_member_budget_checks.py
Reads nothing. Writes results/three-member-budget/checks.json. Master seed 20261203; each check uses the generator
numpy.random.default_rng([20261203, k]) with its own integer k. Takes about two minutes.

Notation: v_i = v({i}), the cap M_i = V - v(N minus i), the pivotal surplus Pi = sum_i M_i - V, the excess claim
e_i = (p_i - M_i)^+. The box is {x : v_i <= x_i <= M_i, x(N) = V}; it contains the core, and with three members it is
the core. The box bound is the budget of the box:
    min{1, min_{p_i > M_i} (M_i - v_i)/(p_i - v_i), min_{p_i < v_i} (M_i - v_i)/(M_i - p_i),
        (V - sum_i v_i)/sum_i (p_i - v_i)^+, Pi/sum_i (M_i - p_i)^+},
a ratio left out when its denominator is zero.

What is computed, and how.
  K1  The minimal balanced collections of proper coalitions for three and four members, by exhaustive enumeration in
      exact rational arithmetic, and their classes up to a relabelling of the members.
  K2  Three members: the box bound against the duality formula over all minimal balanced collections, both in exact
      rational arithmetic, and against the budget's linear program (HiGHS, floating point), on random integer games
      with a nonempty core and on random two-sided games with integer positions; with v_i = 0, the form
      min{1, min_{p_i > M_i} M_i/p_i, Pi/(Pi + sum_i e_i)}.
  K3  Three members, v_i = 0, exactly one over-claimed member: the member binds alone if and only if M_i <= Pi.
  K4  Four and five members: the box bound is an upper bound on the budget (exact duality minimum with four members,
      linear program with five); with four members the budget equals the box bound for every claims split when every
      pair value is at most max{v_i + v_j, V - M_k - M_l}, and for some claims split in the box it is below the box
      bound when not; a member that binds alone has M_i - v_i <= Pi; which classes of collections attain the minimum.
  K5  Four-member two-sided examples in exact rational arithmetic: equal caps, surplus and claims with budgets 1 and
      0; one over-claimed member with M_i <= Pi that binds alone in one game and not in another.
  K6  The two-market example of the paper: caps, pivotal surplus, budget and binding collection; and a three-member
      game with v({1}) = 1 in which the form written for v_i = 0 gives 1 and the budget is 2/3.
  K7  Four members, v_i = 0: the budget as the minimum of one and the ratios of seven classes written with caps, Pi
      and pair values, against the duality formula over all 41 collections, exact.
The checks look for errors in the proofs; the proofs do not rest on them.
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog

SEED = 20261203
OUT = Path(__file__).resolve().parents[2] / "results" / "three-member-budget" / "checks.json"
LP_TOL = 1e-8


def members(mask, n):
    return [i for i in range(n) if mask >> i & 1]


def two_sided(Z, g):
    """The two-sided game of integer positions Z (members by markets) and price gaps g, equation (Equation 6 (eq:value))."""
    n, T = len(Z), len(Z[0])
    v = {}
    for mask in range(1, 2 ** n):
        tot = Fr(0)
        for t in range(T):
            sup = sum(max(Z[i][t], 0) for i in members(mask, n))
            dem = sum(max(-Z[i][t], 0) for i in members(mask, n))
            tot += g[t] * min(sup, dem)
        v[mask] = Fr(tot)
    return v


def caps(v, n):
    full = 2 ** n - 1
    return [v[full] - v[full ^ (1 << i)] for i in range(n)]


def psum(p, mask, n):
    return sum((p[i] for i in members(mask, n)), Fr(0))


def solve_exact(cols, n):
    """The unique solution of sum_S lam_S 1_S = 1 if the columns are independent and it exists, else None."""
    k = len(cols)
    A = [[Fr(1) if cols[j] >> i & 1 else Fr(0) for j in range(k)] + [Fr(1)] for i in range(n)]
    row, piv = 0, []
    for c in range(k):
        r = next((r for r in range(row, n) if A[r][c] != 0), None)
        if r is None:
            return None
        A[row], A[r] = A[r], A[row]
        A[row] = [x / A[row][c] for x in A[row]]
        for r2 in range(n):
            if r2 != row and A[r2][c] != 0:
                A[r2] = [x - A[r2][c] * y for x, y in zip(A[r2], A[row])]
        piv.append(c)
        row += 1
    if any(A[r][k] != 0 for r in range(row, n)):
        return None
    return [A[j][k] for j in range(k)]


def minimal_balanced(n):
    """All minimal balanced collections of proper coalitions: independent columns and positive weights."""
    proper = list(range(1, 2 ** n - 1))
    out = []
    for k in range(1, n + 1):
        for cols in itertools.combinations(proper, k):
            lam = solve_exact(cols, n)
            if lam is not None and all(x > 0 for x in lam):
                out.append((cols, lam))
    return out


def canon(cols, n):
    best = None
    for perm in itertools.permutations(range(n)):
        img = tuple(sorted(sum(1 << perm[i] for i in members(m, n)) for m in cols))
        img = tuple(sorted(img, key=lambda m: (bin(m).count("1"), m)))
        if best is None or img < best:
            best = img
    return best


def name(cols, n):
    return "{" + ", ".join("".join(str(i + 1) for i in members(m, n)) for m in cols) + "}"


def k1():
    res, store = {}, {}
    for n in (3, 4):
        L = minimal_balanced(n)
        classes = {}
        for cols, lam in L:
            classes.setdefault(canon(cols, n), []).append((cols, lam))
        store[n] = (L, {cols: canon(cols, n) for cols, _ in L})
        res[f"K1_n{n}_collections"] = len(L)
        res[f"K1_n{n}_classes"] = len(classes)
        res[f"K1_n{n}_class_list"] = [
            dict(representative=name(c, n), weights=[str(x) for x in classes[c][0][1]] if classes[c][0][0] == c
                 else [str(x) for x in next(l for cc, l in classes[c] if cc == c)], members_of_class=len(classes[c]))
            for c in sorted(classes, key=lambda c: (len(c), c))]
    return res, store


def budget_dual(v, p, n, L):
    """The duality formula (Theorem 1 (thm:duality)) over the minimal balanced collections L, exact. Returns F and a minimizer."""
    V = v[2 ** n - 1]
    best, arg = Fr(1), None
    for cols, lam in L:
        E = V - sum(l * v[m] for m, l in zip(cols, lam))
        D = sum(l * max(psum(p, m, n) - v[m], Fr(0)) for m, l in zip(cols, lam))
        if D > 0 and E / D < best:
            best, arg = E / D, cols
    return best, arg


def minimizers(v, p, n, L, F):
    """Every collection of L with D > 0 and E/D = F (none when F = 1 is attained by no collection)."""
    V = v[2 ** n - 1]
    out = []
    for cols, lam in L:
        E = V - sum(l * v[m] for m, l in zip(cols, lam))
        D = sum(l * max(psum(p, m, n) - v[m], Fr(0)) for m, l in zip(cols, lam))
        if D > 0 and E / D == F:
            out.append(cols)
    return out


def box_point_min_pair(v, n, S):
    """A point of the box {v_i <= x_i <= M_i, x(N) = V} at which x(S) is smallest: S at its lower bounds, raised
    only as far as the rest of the members' caps force. Exact."""
    V = v[2 ** n - 1]
    M = caps(v, n)
    x = [v[1 << i] for i in range(n)]
    rest = V - sum(x)
    for i in [j for j in range(n) if not S >> j & 1] + [j for j in range(n) if S >> j & 1]:
        step = min(rest, M[i] - x[i])
        x[i] += step
        rest -= step
    assert rest == 0
    return x


def budget_lp(v, p, n):
    """The budget's linear program in the variables y = (1 - alpha) r and alpha, floating point (HiGHS)."""
    V = float(v[2 ** n - 1])
    A, b = [], []
    for mask in range(1, 2 ** n - 1):
        ind = [1.0 if mask >> i & 1 else 0.0 for i in range(n)]
        vS, pS = float(v[mask]), float(psum(p, mask, n))
        A.append([-x for x in ind] + [-vS]); b.append(-vS)
        A.append([-x for x in ind] + [-pS]); b.append(-vS)
    r = linprog([0.0] * n + [-1.0], A_ub=A, b_ub=b, A_eq=[[1.0] * n + [V]], b_eq=[V],
                bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs")
    return None if r.status != 0 else -r.fun


def core_nonempty_lp(v, n):
    V = float(v[2 ** n - 1])
    A = [[-1.0 if mask >> i & 1 else 0.0 for i in range(n)] for mask in range(1, 2 ** n - 1)]
    b = [-float(v[mask]) for mask in range(1, 2 ** n - 1)]
    r = linprog([0.0] * n, A_ub=A, b_ub=b, A_eq=[[1.0] * n], b_eq=[V], bounds=[(None, None)] * n, method="highs")
    return r.status == 0


def box_formula(v, p, n):
    """The box bound: the budget of the box {v_i <= x_i <= M_i, x(N) = V}. Exact."""
    V = v[2 ** n - 1]
    M = caps(v, n)
    lo = [v[1 << i] for i in range(n)]
    terms = [Fr(1)]
    for i in range(n):
        if p[i] > M[i]:
            terms.append((M[i] - lo[i]) / (p[i] - lo[i]))
        if p[i] < lo[i]:
            terms.append((M[i] - lo[i]) / (M[i] - p[i]))
    d_low = sum(max(p[i] - lo[i], Fr(0)) for i in range(n))
    if d_low > 0:
        terms.append((V - sum(lo)) / d_low)
    d_up = sum(max(M[i] - p[i], Fr(0)) for i in range(n))
    if d_up > 0:
        terms.append((sum(M) - V) / d_up)
    return min(terms)


def zero_normalized_formula(v, p, n):
    """The printed three-member form: min{1, min_{p_i > M_i} M_i/p_i, Pi/(Pi + sum_i (p_i - M_i)^+)}."""
    V = v[2 ** n - 1]
    M = caps(v, n)
    Pi = sum(M) - V
    e = [max(p[i] - M[i], Fr(0)) for i in range(n)]
    terms = [Fr(1)] + [M[i] / p[i] for i in range(n) if p[i] > M[i]]
    if Pi + sum(e) > 0:
        terms.append(Pi / (Pi + sum(e)))
    return min(terms)


def random_claims(rng, V, n, kind):
    """A claims split p >= 0 with p(N) = V: proportional to integer weights (kind 0) or with zeros allowed (kind 1)."""
    if kind == 0:
        w = [int(x) for x in rng.integers(1, 10, size=n)]
    else:
        w = [int(x) for x in rng.integers(0, 6, size=n)]
        if sum(w) == 0:
            w[0] = 1
    return [V * Fr(x, sum(w)) for x in w]


def random_two_sided(rng, n):
    T = int(rng.choice([1, 2, 3, 5, 8]))
    Z = rng.integers(-4, 5, size=(n, T)).tolist()
    g = [int(x) for x in rng.integers(1, 4, size=T)]
    return two_sided(Z, g)


def random_general(rng, n):
    """Integer values, not necessarily superadditive or zero-normalized; the caller keeps those with a core."""
    full = 2 ** n - 1
    v = {mask: Fr(int(rng.integers(0, 4 if bin(mask).count("1") == 1 else 13))) for mask in range(1, full)}
    v[full] = Fr(int(rng.integers(1, 25)))
    return v


def k2_k3(store):
    n = 3
    L = store[3][0]
    rng = np.random.default_rng([SEED, 2])
    out = {}
    for label, draw, planned in (("two_sided", random_two_sided, 4000), ("general", random_general, 12000)):
        kept = no_surplus = no_core = 0
        mis_formula = mis_zero = lp_fail = 0
        worst_lp = 0.0
        one_over = one_over_ok = ties = 0
        which = {"one": 0, "single member": 0, "member below its own value": 0, "three singletons": 0,
                 "three pairs": 0}
        for rep in range(planned):
            v = draw(rng, n)
            V = v[7]
            if V <= 0:
                no_surplus += 1
                continue
            M = caps(v, n)
            lo = [v[1], v[2], v[4]]
            if not (all(lo[i] <= M[i] for i in range(n)) and sum(lo) <= V <= sum(M)):
                assert not core_nonempty_lp(v, n)
                no_core += 1
                continue
            assert core_nonempty_lp(v, n)
            kept += 1
            p = random_claims(rng, V, n, rep % 2)
            Fd, _ = budget_dual(v, p, n, L)
            Fb = box_formula(v, p, n)
            mis_formula += Fd != Fb
            if all(x == 0 for x in lo):
                mis_zero += zero_normalized_formula(v, p, n) != Fd
            Fl = budget_lp(v, p, n)
            if Fl is None:
                lp_fail += 1
            else:
                worst_lp = max(worst_lp, abs(Fl - float(Fd)))
            Pi = sum(M) - V
            cands = [("one", Fr(1))]
            cands += [("single member", (M[i] - lo[i]) / (p[i] - lo[i])) for i in range(n) if p[i] > M[i]]
            cands += [("member below its own value", (M[i] - lo[i]) / (M[i] - p[i])) for i in range(n) if p[i] < lo[i]]
            dl = sum(max(p[i] - lo[i], Fr(0)) for i in range(n))
            if dl > 0:
                cands.append(("three singletons", (V - sum(lo)) / dl))
            du = sum(max(M[i] - p[i], Fr(0)) for i in range(n))
            if du > 0:
                cands.append(("three pairs", Pi / du))
            which[min(cands, key=lambda c: c[1])[0]] += 1
            over = [i for i in range(n) if p[i] > M[i]]
            if all(x == 0 for x in lo) and len(over) == 1:
                i = over[0]
                one_over += 1
                binds = Fd == M[i] / p[i]
                one_over_ok += binds == (M[i] <= Pi)
                ties += M[i] == Pi
        out[f"K2_{label}"] = dict(planned=planned, no_surplus=no_surplus, no_core=no_core, compared=kept,
                                  closed_form_differs_from_duality=mis_formula,
                                  printed_zero_normalized_form_differs=mis_zero,
                                  lp_failed=lp_fail, max_abs_lp_minus_exact=worst_lp, minimizing_term=which)
        out[f"K3_{label}"] = dict(games_with_exactly_one_over_claimed_member=one_over,
                                  binds_alone_iff_cap_at_most_pivotal_surplus=one_over_ok,
                                  of_which_cap_equals_pivotal_surplus=ties)
    return out


CLASS_NAMES_4 = None


def k4(store):
    L4, canon4 = store[4]
    rng = np.random.default_rng([SEED, 4])
    out = {}
    reps = {}
    for cols, _ in L4:
        reps.setdefault(canon4[cols], name(canon4[cols], 4))
    box_classes = {c for c in reps if sorted(bin(m).count("1") for m in c) in ([1, 3], [1, 1, 1, 1], [3, 3, 3, 3])}
    for label, draw, planned in (("two_sided", random_two_sided, 3000), ("general", random_general, 20000)):
        kept = no_surplus = no_core = 0
        bound_viol = eq_box = crit = crit_and_eq = notcrit = notcrit_eq = lp_fail = 0
        worst_lp = 0.0
        alone = alone_ok = one_over_cap_le_pi = one_over_cap_le_pi_binds = 0
        binding, attains, only = {}, {}, {}
        conv_tested = conv_ok = 0
        for rep in range(planned):
            v = draw(rng, 4)
            V = v[15]
            if V <= 0:
                no_surplus += 1
                continue
            if not core_nonempty_lp(v, 4):
                no_core += 1
                continue
            kept += 1
            M = caps(v, 4)
            lo = [v[1 << i] for i in range(4)]
            Pi = sum(M) - V
            p = random_claims(rng, V, 4, rep % 2)
            Fd, arg = budget_dual(v, p, 4, L4)
            Fb = box_formula(v, p, 4)
            bound_viol += Fd > Fb
            eq_box += Fd == Fb
            Fl = budget_lp(v, p, 4)
            if Fl is None:
                lp_fail += 1
            else:
                worst_lp = max(worst_lp, abs(Fl - float(Fd)))
            ok = True
            for i, j in itertools.combinations(range(4), 2):
                k, l = [x for x in range(4) if x not in (i, j)]
                ok &= v[(1 << i) | (1 << j)] <= max(lo[i] + lo[j], V - M[k] - M[l])
            crit += ok
            crit_and_eq += ok and Fd == Fb
            notcrit += not ok
            notcrit_eq += (not ok) and Fd == Fb
            if not ok:
                S = next((1 << i) | (1 << j) for i, j in itertools.combinations(range(4), 2)
                         if v[(1 << i) | (1 << j)] > max(lo[i] + lo[j],
                                                       V - sum(M[x] for x in range(4) if x not in (i, j))))
                q = box_point_min_pair(v, 4, S)
                conv_tested += 1
                conv_ok += box_formula(v, q, 4) == 1 and budget_dual(v, q, 4, L4)[0] < 1 and min(q) >= 0
            key = "F = 1" if arg is None else reps[canon4[arg]]
            binding[key] = binding.get(key, 0) + 1
            if arg is not None:
                cl = {reps[canon4[c]] for c in minimizers(v, p, 4, L4, Fd)}
                for c in cl:
                    attains[c] = attains.get(c, 0) + 1
                if len(cl) == 1:
                    (c,) = cl
                    only[c] = only.get(c, 0) + 1
            over = [i for i in range(4) if p[i] > M[i]]
            for i in over:
                if Fd == (M[i] - lo[i]) / (p[i] - lo[i]):
                    alone += 1
                    alone_ok += (M[i] - lo[i]) <= Pi
            if len(over) == 1 and all(x == 0 for x in lo) and M[over[0]] <= Pi:
                one_over_cap_le_pi += 1
                one_over_cap_le_pi_binds += Fd == M[over[0]] / p[over[0]]
        out[f"K4_n4_{label}"] = dict(
            planned=planned, no_surplus=no_surplus, no_core=no_core, compared=kept, lp_failed=lp_fail,
            max_abs_lp_minus_exact=worst_lp, budget_above_box_bound=bound_viol, budget_equals_box_bound=eq_box,
            pair_criterion_holds=crit, pair_criterion_holds_and_budget_equals_box_bound=crit_and_eq,
            pair_criterion_fails=notcrit, pair_criterion_fails_but_budget_equals_box_bound_at_this_p=notcrit_eq,
            members_binding_alone=alone, of_which_cap_minus_own_value_at_most_pivotal_surplus=alone_ok,
            zero_normalized_one_over_claimed_member_with_cap_at_most_pivotal_surplus=one_over_cap_le_pi,
            of_which_that_member_binds_alone=one_over_cap_le_pi_binds,
            pair_criterion_fails_and_a_box_claims_split_has_budget_below_box_bound_one=dict(
                tested=conv_tested, confirmed=conv_ok),
            first_minimizing_collection_by_class=dict(sorted(binding.items(), key=lambda kv: -kv[1])),
            games_with_F_below_1_where_class_attains_minimum=dict(sorted(attains.items(), key=lambda kv: -kv[1])),
            games_with_F_below_1_where_class_is_the_only_minimizing_class=dict(
                sorted(only.items(), key=lambda kv: -kv[1])))
    out["K4_n4_box_classes"] = sorted(reps[c] for c in box_classes)
    rng = np.random.default_rng([SEED, 5])
    for label, draw, planned in (("two_sided", random_two_sided, 1500), ("general", random_general, 6000)):
        kept = no_surplus = no_core = viol = lp_fail = equal = alone = alone_ok = 0
        worst = 0.0
        for rep in range(planned):
            v = draw(rng, 5)
            V = v[31]
            if V <= 0:
                no_surplus += 1
                continue
            if not core_nonempty_lp(v, 5):
                no_core += 1
                continue
            kept += 1
            p = random_claims(rng, V, 5, rep % 2)
            Fl = budget_lp(v, p, 5)
            if Fl is None:
                lp_fail += 1
                continue
            Fb = float(box_formula(v, p, 5))
            viol += Fl > Fb + LP_TOL
            worst = max(worst, Fl - Fb)
            equal += abs(Fl - Fb) <= LP_TOL
            M = caps(v, 5)
            lo = [v[1 << i] for i in range(5)]
            Pi = sum(M) - V
            for i in range(5):
                if p[i] > M[i] and abs(Fl - float((M[i] - lo[i]) / (p[i] - lo[i]))) <= LP_TOL:
                    alone += 1
                    alone_ok += (M[i] - lo[i]) <= Pi
        out[f"K4_n5_{label}"] = dict(planned=planned, no_surplus=no_surplus, no_core=no_core, compared=kept,
                                     lp_failed=lp_fail, budget_above_box_bound_by_more_than_tolerance=viol,
                                     max_budget_minus_box_bound=worst, budget_equals_box_bound_within_tolerance=equal,
                                     members_binding_alone=alone,
                                     of_which_cap_minus_own_value_at_most_pivotal_surplus=alone_ok,
                                     tolerance=LP_TOL)
    return out


def describe(v, p, n, L):
    V = v[2 ** n - 1]
    M = caps(v, n)
    F, arg = budget_dual(v, p, n, L)
    lam = None if arg is None else next(l for c, l in L if c == arg)
    return dict(V=str(V), caps=[str(x) for x in M], pivotal_surplus=str(sum(M) - V), p=[str(x) for x in p],
                pair_values={name((m,), n)[1:-1]: str(v[m]) for m in range(1, 2 ** n) if bin(m).count("1") == 2},
                F=str(F), box_bound=str(box_formula(v, p, n)), lp=budget_lp(v, p, n),
                first_minimizing_collection=None if arg is None else name(arg, n),
                its_weights=None if lam is None else [str(x) for x in lam])


def k5(store):
    L4 = store[4][0]
    one = [1, 1]
    A = two_sided([[1, 0], [-1, 0], [0, 1], [0, -1]], one)
    A2 = two_sided([[1, 0], [0, 1], [-1, 0], [0, -1]], one)
    p = [Fr(4, 5), Fr(1, 5), Fr(4, 5), Fr(1, 5)]
    B1 = two_sided([[0, -1], [0, -1], [-1, 1], [1, 1]], one)
    B2 = two_sided([[-1, 0], [1, 0], [-1, -1], [1, 1]], one)
    q = [Fr(3, 2), Fr(1, 2), Fr(1, 2), Fr(1, 2)]
    q2 = [Fr(7, 5), Fr(1, 5), Fr(1, 5), Fr(1, 5)]
    res = dict(K5_c_game_A=describe(A, p, 4, L4), K5_c_game_A_relabelled=describe(A2, p, 4, L4),
               K5_d_game_B1=describe(B1, q, 4, L4), K5_d_game_B2=describe(B2, q, 4, L4),
               K5_d_game_A_one_over_claimed=describe(A, q2, 4, L4))
    a, a2, b1, b2 = res["K5_c_game_A"], res["K5_c_game_A_relabelled"], res["K5_d_game_B1"], res["K5_d_game_B2"]
    res["K5_c_same_caps_surplus_claims"] = a["caps"] == a2["caps"] and a["V"] == a2["V"]
    res["K5_c_budgets"] = [a["F"], a2["F"]]
    res["K5_c_over_claimed_members"] = [i + 1 for i in range(4) if p[i] > Fr(a["caps"][i])]
    res["K5_d_same_caps_surplus_claims"] = b1["caps"] == b2["caps"] and b1["V"] == b2["V"]
    res["K5_d_budgets"] = [b1["F"], b2["F"]]
    res["K5_d_single_member_ratio"] = str(Fr(b1["caps"][0]) / q[0])
    return res


def k6(store):
    """The two-market example of the paper (gap 1; market a: member 1 sells 2, member 2 buys 1; market b: member 3
    sells 4, members 1 and 2 buy 4 each), equal needs."""
    L3 = store[3][0]
    v = two_sided([[2, -4], [-1, -4], [0, 4]], [1, 1])
    p = [v[7] / 3] * 3
    d = describe(v, p, 3, L3)
    M = caps(v, 3)
    d["closed_form"] = str(zero_normalized_formula(v, p, 3))
    d["over_claimed_members"] = [i + 1 for i in range(3) if p[i] > M[i]]
    d["single_member_ratios"] = [str(M[i] / p[i]) for i in range(3) if p[i] > M[i]]
    w = {1: Fr(1), 2: Fr(0), 4: Fr(0), 3: Fr(1), 5: Fr(1), 6: Fr(1), 7: Fr(3)}
    q = [Fr(1, 2), Fr(5, 4), Fr(5, 4)]
    e = describe(w, q, 3, L3)
    e["own_values"] = [str(w[1]), str(w[2]), str(w[4])]
    e["form_with_zero_own_values"] = str(zero_normalized_formula(w, q, 3))
    e["core_nonempty"] = core_nonempty_lp(w, 3)
    return dict(K6_two_market_example=d, K6_own_value_example=e)


def seven_class_formula(v, p):
    """Four members with v_i = 0: min{1, ratios of seven classes} written with V, the caps, Pi and pair values only.
    Returns F and the names of the classes whose ratio attains it (empty when F = 1 is attained by no ratio)."""
    n, V = 4, v[15]
    M = caps(v, n)
    Pi = sum(M) - V
    pos = lambda x: max(x, Fr(0))
    w = lambda i, j: v[(1 << i) | (1 << j)]
    d = lambda i, j: pos(p[i] + p[j] - w(i, j))
    rat = []
    for i in range(4):
        rat.append(("{i, jkl}", M[i], max(p[i], M[i])))
    for i, j, k, l in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
        rat.append(("{ij, kl}", V - w(i, j) - w(k, l), d(i, j) + d(k, l)))
    for i, j in itertools.combinations(range(4), 2):
        rat.append(("{ij, ikl, jkl}", M[i] + M[j] - w(i, j), d(i, j) + pos(M[i] - p[i]) + pos(M[j] - p[j])))
    for i in range(4):
        j, k, l = [x for x in range(4) if x != i]
        rat.append(("{i, jk, jl, kl}", 2 * V - w(j, k) - w(j, l) - w(k, l), 2 * p[i] + d(j, k) + d(j, l) + d(k, l)))
    for i in range(4):
        for j in range(4):
            if j != i:
                k, l = [x for x in range(4) if x not in (i, j)]
                rat.append(("{i, jk, jl, ikl}", V + M[j] - w(j, k) - w(j, l),
                            p[i] + d(j, k) + d(j, l) + pos(M[j] - p[j])))
    for i in range(4):
        js = [x for x in range(4) if x != i]
        rat.append(("{ij, ik, il, jkl}", V + 2 * M[i] - sum(w(i, j) for j in js),
                    sum(d(i, j) for j in js) + 2 * pos(M[i] - p[i])))
    rat.append(("{ijk, ijl, ikl, jkl}", Pi, Pi + sum(pos(p[i] - M[i]) for i in range(4))))
    F = min([Fr(1)] + [E / D for _, E, D in rat if D > 0])
    return F, sorted({c for c, E, D in rat if D > 0 and E / D == F})


def random_zero_normalized(rng, n):
    """v_i = 0, integer pair and larger values; the caller keeps those with a core."""
    full = 2 ** n - 1
    v = {}
    for mask in range(1, full):
        k = bin(mask).count("1")
        v[mask] = Fr(0) if k == 1 else Fr(int(rng.integers(0, 4 * k)))
    v[full] = Fr(int(rng.integers(1, 4 * n + 1)))
    return v


def k7(store):
    L4 = store[4][0]
    rng = np.random.default_rng([SEED, 7])
    out = {}
    for label, draw, planned in (("two_sided", random_two_sided, 3000), ("zero_normalized", random_zero_normalized,
                                                                          6000)):
        kept = no_surplus = no_core = differs = 0
        attains = {}
        for rep in range(planned):
            v = draw(rng, 4)
            V = v[15]
            if V <= 0:
                no_surplus += 1
                continue
            if not core_nonempty_lp(v, 4):
                no_core += 1
                continue
            kept += 1
            p = random_claims(rng, V, 4, rep % 2)
            Fd, _ = budget_dual(v, p, 4, L4)
            F7, cl = seven_class_formula(v, p)
            differs += F7 != Fd
            for c in cl:
                attains[c] = attains.get(c, 0) + 1
        out[f"K7_{label}"] = dict(planned=planned, no_surplus=no_surplus, no_core=no_core, compared=kept,
                                  seven_class_formula_differs_from_duality=differs,
                                  games_where_class_attains_the_minimum=dict(
                                      sorted(attains.items(), key=lambda kv: -kv[1])))
    return out


def main():
    t0 = time.time()
    res = dict(script="code/checks/three_member_budget_checks.py", master_seed=SEED,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    r1, store = k1()
    res.update(r1)
    print("k1 done", round(time.time() - t0, 1), "s", flush=True)
    for f in (k2_k3, k4, k5, k6, k7):
        res.update(f(store))
        print(f.__name__, "done", round(time.time() - t0, 1), "s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
