r"""approach_structure.py: the tie structure at the limit game, checked beyond the sizes where every collection can be listed.

Step 3 of the study of note: a working note. Deterministic evaluation, no randomness except
the seeded draw of test profiles. Nothing here is a proof. Lemma B of the note says: when F_inf < 1, the minimal
balanced collections that attain the duality formula at the limit game are exactly the partitions {Q, N minus Q} with
Q a top-t group that ends a class of equal weights, and these Q form a chain. Three checks.

Check 1, the optimal dual face by linear programs, n = 6..11. For each profile with F_inf < 1 and one active size t,
with Q the t heaviest members, g_S = h(|S|) + F_inf (p(S) - h(|S|))^+ and lambda ranging over all balanced weight
vectors on the 2^n - 2 proper groups:
  (a) max sum_S lambda_S g_S must equal h(n) (this is F_inf D <= E with equality somewhere: strong duality);
  (b) the same maximum under the extra constraint lambda_Q + lambda_{N-Q} <= 1 must be strictly below h(n).
A minimal balanced collection other than {Q, N-Q} cannot contain both Q and N-Q (it would contain a balanced proper
subcollection), so it satisfies the extra constraint. Hence (b) fails exactly when a second collection attains the
minimum. The script reports the smallest relative gap (h(n) - max)/h(n) of (b) over the profiles.
What it would detect: any second binding collection at the limit game, overlapping or not.
Profiles: weights from {1, 2}, every number k of heavy members, n = 6..11; 60 seeded profiles from {1, 2, 3} and 30
with distinct real weights, n = 6..10; tau in {1/16, 1, 4}. Solver: scipy HiGHS (truth source: a linear program).

Check 2, Proposition 58(a) (prop:gnw(a)) on large grids. For every profile, the minimum over all sizes t is located and the
script records whether the minimizing size is unique and ends a class of equal weights, the gap to the second-best
size, and the distance of every target from the boundary cases (P_t = h(n) - h(n-t), and w_i = mean weight).
Profiles: {1, 2}, every k, n = 2..60; {1, 2, 3}, every composition, n = 3..24; {1, 2, 5} and {1, 3, 4}, every
composition, n = 3..16; tau in {1/16, 1/4, 1, 4}.
What it would detect: a profile whose binding cut splits a class of equal weights (Lemma B says none exists), and the
profiles of the simulations' law that are tie or boundary cases (the note's Corollary 2 needs none). The distance to
a boundary case is reported for the profiles with F_inf = 1, where it is the distance of the stable target from the
boundary of the core. In a profile with F_inf < 1 a group that is worth exactly its target changes nothing in
Theorem 1, and such coincidences are only counted (one occurs at tau = 4, where h(1), h(5) and h(16) are rational
multiples of one another).

Check 3, the two-level law of the stored simulations (weights uniform on {1, 2}, sigma = 0.25, tau = 1/16), n = 2..40:
for every k the regime of Theorem 1, the margin |p_H - psi_n(k)| / h(n) of the boundary case, and whether a kink
occurs for 1 <= k <= n-1.

Seed: default_rng([20261116, 3, n]) for the random profiles of check 1.
Output: paper1a/results/fixed-n-approach/structure.json and structure.txt.
Run from the repository root:  python paper1a/code/checks/approach_structure.py      (about 3 minutes)
"""
from __future__ import annotations

import itertools
import sys

import approach_common as c
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


TAUS1 = (1.0 / 16, 1.0, 4.0)
TAUS2 = (1.0 / 16, 0.25, 1.0, 4.0)


def face_gap(w, tau, member, sizes):
    """Returns (F_inf, strong-duality error, uniqueness gap) for one profile, or None when F_inf = 1 or several
    sizes are active. Members are taken in decreasing weight order, member 0 heaviest."""
    cs = c.limit_case(w, tau)
    if cs["F_inf"] >= 1 - 1e-11 or len(cs["active"]) != 1:
        return None
    n = cs["n"]
    full = (1 << n) - 1
    hs = c.h(sizes, tau)
    p = cs["hn"] * cs["w"] / cs["W"]
    pS = member @ p
    g = hs + cs["F_inf"] * np.maximum(pS - hs, 0.0)
    proper = np.arange(1, full)
    A = csr_matrix(member[proper].T)
    opts = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
    r1 = linprog(-g[proper], A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs", options=opts)
    t = cs["active"][0]
    Q = (1 << t) - 1
    row = np.zeros(len(proper))
    row[Q - 1] = 1.0
    row[(full ^ Q) - 1] = 1.0
    r2 = linprog(-g[proper], A_eq=A, b_eq=np.ones(n), A_ub=row[None, :], b_ub=[1.0], bounds=(0, None),
                 method="highs", options=opts)
    if r1.status != 0 or r2.status != 0:
        raise RuntimeError(f"linear program failed: {r1.status}, {r2.status}")
    return cs["F_inf"], abs(-r1.fun - cs["hn"]) / cs["hn"], (cs["hn"] + r2.fun) / cs["hn"]


def check1():
    rows = []
    for n in range(6, 12):
        member = c.membership(n)
        sizes = member.sum(1)
        profiles = [("two-level", [2.0] * k + [1.0] * (n - k)) for k in range(1, n)]
        if n <= 10:
            rng = np.random.default_rng([c.MASTER, 3, n])
            profiles += [("three-level", list(rng.integers(1, 4, size=n).astype(float))) for _ in range(60)]
            profiles += [("distinct", list(1.0 + rng.random(n) * 2.0)) for _ in range(30)]
        for kind, w in profiles:
            for tau in TAUS1:
                res = face_gap(w, tau, member, sizes)
                if res is None:
                    rows.append(dict(n=n, kind=kind, tau=tau, w=sorted(w, reverse=True), skipped=True))
                    continue
                F, sd_err, gap = res
                rows.append(dict(n=n, kind=kind, tau=tau, w=sorted(w, reverse=True), skipped=False, F_inf=F,
                                 strong_duality_error=sd_err, uniqueness_gap=gap))
    done = [r for r in rows if not r["skipped"]]
    return dict(profiles=len(rows), with_F_below_one=len(done),
                max_strong_duality_error=max(r["strong_duality_error"] for r in done),
                min_uniqueness_gap=min(r["uniqueness_gap"] for r in done),
                min_gap_row=min(done, key=lambda r: r["uniqueness_gap"]),
                by_n={n: dict(tested=sum(1 for r in done if r["n"] == n),
                              min_gap=min(r["uniqueness_gap"] for r in done if r["n"] == n)) for n in range(6, 12)},
                seed_note="default_rng([20261116, 3, n])")


def compositions(n, parts):
    if parts == 1:
        yield (n,)
        return
    for a in range(n + 1):
        for rest in compositions(n - a, parts - 1):
            yield (a,) + rest


def check2():
    out = {}
    laws = [((1.0, 2.0), range(2, 61)), ((1.0, 2.0, 3.0), range(3, 25)), ((1.0, 2.0, 5.0), range(3, 17)),
            ((1.0, 3.0, 4.0), range(3, 17))]
    for values, ns in laws:
        tot = below = split = multi = coincide = 0
        example = None
        min_gap2 = np.inf
        min_boundary = np.inf
        min_gap_row = None
        for n in ns:
            for comp in compositions(n, len(values)):
                if max(comp) == n:
                    continue
                w = np.repeat(values, comp)
                for tau in TAUS2:
                    cs = c.limit_case(w, tau)
                    tot += 1
                    hn = cs["hn"]
                    t = np.arange(1, n)
                    P = hn * np.cumsum(cs["w"])[:-1] / cs["W"]
                    Mt = hn - c.h(n - t, tau)
                    dist = float(np.abs(P - Mt).min() / hn)
                    if cs["F_inf"] >= 1 - 1e-11:
                        min_boundary = min(min_boundary, dist)
                    elif dist <= 1e-13:
                        coincide += 1
                        if example is None:
                            example = dict(n=n, composition=list(comp), tau=tau, F_inf=cs["F_inf"],
                                           size_t=int(t[np.argmin(np.abs(P - Mt))]))
                    if cs["F_inf"] < 1 - 1e-11:
                        below += 1
                        if not all(cs["active_is_upper"]):
                            split += 1
                        if len(cs["active"]) > 1:
                            multi += 1
                        r = np.sort(cs["ratio"][np.isfinite(cs["ratio"])])
                        if len(r) > 1 and r[1] - r[0] < min_gap2:
                            min_gap2 = float(r[1] - r[0])
                            min_gap_row = dict(n=n, composition=list(comp), tau=tau, F_inf=cs["F_inf"])
        out[str(values)] = dict(profiles=tot, with_F_below_one=below, binding_cut_splits_a_class=split,
                                several_active_sizes=multi, min_gap_to_second_best_size=min_gap2,
                                min_gap_row=min_gap_row,
                                min_relative_distance_to_boundary_case_when_F_inf_is_one=min_boundary,
                                profiles_with_F_below_one_and_a_group_worth_exactly_its_target=coincide,
                                example_of_such_a_profile=example)
    return out


def check3(tau=1.0 / 16):
    rows = []
    for n in range(2, 41):
        regimes = {}
        margin = np.inf
        gap2 = np.inf
        kink_inside = False
        capped = 0
        for k in range(0, n + 1):
            w = [2.0] * k + [1.0] * (n - k)
            cs = c.limit_case(w, tau)
            reg = c.regime(cs)
            regimes[reg] = regimes.get(reg, 0) + 1
            if 1 <= k <= n - 1:
                kink_inside = kink_inside or bool(cs["kinks"])
                pH = 2.0 * cs["hn"] / (n + k)
                psi = (cs["hn"] - float(c.h(n - k, tau))) / k
                margin = min(margin, abs(pH - psi) / cs["hn"])
                capped += cs["F_inf"] >= 1 - 1e-11
                if cs["F_inf"] < 1 - 1e-11:
                    if cs["active"] != [k]:
                        raise RuntimeError(f"n = {n}, k = {k}: the active size is {cs['active']}, not k")
                    r = np.sort(cs["ratio"][np.isfinite(cs["ratio"])])
                    if len(r) > 1:
                        gap2 = min(gap2, float(r[1] - r[0]))
        rows.append(dict(n=n, regimes=regimes, kink_for_some_interior_k=kink_inside,
                         interior_k_with_F_inf_one=int(capped),
                         min_boundary_margin_over_h=float(margin), min_gap_to_second_best_size=float(gap2)))
    return dict(tau=tau, rows=rows)


def main():
    sw = c.Stopwatch()
    r1 = check1()
    r2 = check2()
    r3 = check3()
    ok1 = r1["max_strong_duality_error"] < 1e-8 and r1["min_uniqueness_gap"] > 1e-7
    ok2 = all(v["binding_cut_splits_a_class"] == 0 for v in r2.values())
    ok3 = all(set(r["regimes"]) <= {"regular", "kink"} and r["regimes"].get("kink", 0) == 2
              and not r["kink_for_some_interior_k"] for r in r3["rows"])
    out = dict(script="approach_structure.py", master_seed=c.MASTER, check1=r1, check2=r2, check3=r3,
               verdict=dict(check1_unique_binding_collection=bool(ok1), check2_no_cut_splits_a_class=bool(ok2),
                            check3_two_level_law_regular_except_equal_weights=bool(ok3)),
               timing=sw.done(), versions=c.versions(), git_commit=c.git_commit())
    c.write_json(c.RECORD / "structure.json", out)
    L = ["approach_structure.py. Deterministic evaluation, not a proof.", "",
         "Check 1. Optimal dual face at the limit game by linear programs, n = 6..11.",
         f"  profiles x tau: {r1['profiles']}; with F_inf < 1 and one active size: {r1['with_F_below_one']}",
         f"  largest strong-duality error (relative): {r1['max_strong_duality_error']:.2e}",
         f"  smallest uniqueness gap (relative to h(n)): {r1['min_uniqueness_gap']:.3e}  at n = {r1['min_gap_row']['n']}, "
         f"tau = {r1['min_gap_row']['tau']}, kind {r1['min_gap_row']['kind']}",
         "  by n: " + ", ".join(f"{n}: {v['tested']} tested, min gap {v['min_gap']:.2e}" for n, v in r1["by_n"].items()),
         f"  verdict: a unique binding collection in every tested profile: {ok1}", "",
         "Check 2. Proposition prop:gnw(a), the minimizing size over all t."]
    for law, v in r2.items():
        L.append(f"  weights {law}: {v['profiles']} profiles x tau, {v['with_F_below_one']} with F_inf < 1; binding cut "
                 f"splits a class: {v['binding_cut_splits_a_class']}; several active sizes: {v['several_active_sizes']}; "
                 f"smallest gap to the second-best size {v['min_gap_to_second_best_size']:.2e} at {v['min_gap_row']}; "
                 f"smallest relative distance to a boundary case among the profiles with F_inf = 1: "
                 f"{v['min_relative_distance_to_boundary_case_when_F_inf_is_one']:.2e}; profiles with F_inf < 1 in which "
                 f"some top-t complement is worth exactly its target (no effect on Theorem 1): "
                 f"{v['profiles_with_F_below_one_and_a_group_worth_exactly_its_target']}, for example "
                 f"{v['example_of_such_a_profile']}")
    L += [f"  verdict: no binding cut splits a class of equal weights: {ok2}", "",
          "Check 3. Weights uniform on {1, 2}, tau = 1/16 (the stored simulations), n = 2..40.",
          "  n: regimes over k = 0..n | interior k with F_inf = 1 | smallest boundary margin |p_H - psi|/h(n) | "
          "smallest gap to the second-best size"]
    for r in r3["rows"]:
        L.append(f"  {r['n']:>2}: {r['regimes']} | {r['interior_k_with_F_inf_one']} | {r['min_boundary_margin_over_h']:.3e} | "
                 f"{r['min_gap_to_second_best_size']:.3e}")
    L += [f"  verdict: every profile with 1 <= k <= n-1 is regular and the two equal-weight profiles are kinks: {ok3}",
          "", f"Runtime {out['timing']['seconds']} s."]
    (c.RECORD / "structure.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
