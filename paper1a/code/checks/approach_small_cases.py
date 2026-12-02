r"""approach_small_cases.py: known values first. The limit budget and the first-order law for n = 2, 3, 4 (and 5 in part A).

Step 2 of the study of note: a working note. Nothing here is a proof. Two parts.

Part A, exact evaluation at the limit game (no randomness). For every multiset of needs weights from {1, 2, 3} with
n = 2..5 members, for tau in {1/16, 1/4, 1, 4}, and for two constructed cases (a tie of two cuts, a target on the
boundary of the core), the limit budget F_inf is computed three ways:
  (1) the linear program of the budget on the limit game, over all groups (lib.game_small.needs_budget, HiGHS);
  (2) the duality formula (Theorem 2 (thm:duality)) over every minimal balanced collection (5, 41 and 1,291 of them for
      n = 3, 4, 5, enumerated by lib.game_small.minimal_balanced_collections);
  (3) Proposition 42(a) (prop:gnw(a)), the minimum over group sizes (approach_common.limit_case).
It then lists every minimal balanced collection that attains the minimum and compares the list with Lemma B of the
note: when F_inf < 1 the list must consist of the two-group partitions {Q, N minus Q} with Q the top-t members for
the sizes t that limit_case reports, and each such Q must end a class of equal weights.
What it would detect: a collection of overlapping groups, or a cut through a class of equal weights, that ties with
the binding cut at the limit game. Either would falsify Lemma B.

Part B, simulation against the first-order law of Theorem 1. For eleven cases (regular, kink, tie, boundary) and
T = 10^3, 10^4, 10^5 markets, R = 2,000 seeded ventures each: the mean and standard deviation of
sqrt(T) (F - F_inf) and sqrt(T) (r - r_inf), against the mean and standard deviation of the predicted limits
Phi'(G) and r'(G). The budget of each realized venture is computed by the duality formula over every minimal balanced
collection (exact, Theorem 2 (thm:duality)), and checked against the linear program on the first 50 ventures of each cell.
What it would detect: a wrong sign, a wrong derivative, a wrong covariance or a missing term in Theorem 1 would show
as a mean off by many standard errors or a standard deviation off by more than a few percent at T = 10^5.

Seeds: default_rng([20261116, 1, case index, T]) for the ventures, [20261116, 2, case index] for the covariance of
the prediction (10^6 markets), and that seed with a trailing 1 for the normal draws of a nonlinear limit.
Output: paper1a/results/fixed-n-approach/small_cases.json and small_cases.txt.
Run from the repository root:  python paper1a/code/checks/approach_small_cases.py [workers]     (about 4 minutes on 4 cores)
"""
from __future__ import annotations

import itertools
import math
import multiprocessing as mp
import sys

import approach_common as c
import numpy as np
from scipy.optimize import brentq

from lib import game_small as gs

TAUS = (1.0 / 16, 0.25, 1.0, 4.0)
T_GRID = (1000, 10000, 100000)
REPS = 2000
COV_MARKETS = 1000000


def tie_weights(tau=1.0):
    """n = 4, weights (3, b, 1, 1) with b such that the cuts {1} and {1, 2} have the same ratio at the limit game."""
    def gap(b):
        cs = c.limit_case([3.0, b, 1.0, 1.0], tau)
        return cs["ratio"][0] - cs["ratio"][1]
    b = brentq(gap, 1.0 + 1e-9, 3.0 - 1e-9, xtol=1e-15, rtol=1e-15)
    return [3.0, b, 1.0, 1.0]


def boundary_weights(tau=1.0):
    """n = 4, weights (omega, omega, 1, 1) with the two light members worth exactly their target at the limit game."""
    q = float(c.h(2, tau) / c.h(4, tau))
    om = (1.0 - q) / q
    return [om, om, 1.0, 1.0]


def part_a():
    rows = []
    worst = 0.0
    failures = []
    counts = {}
    for n in (2, 3, 4, 5):
        st = gs.Setup(n)
        sizes = st.member.sum(1)
        mbc = gs.minimal_balanced_collections(n)
        counts[n] = len(mbc)
        profiles = sorted({tuple(sorted(p, reverse=True)) for p in itertools.product((1.0, 2.0, 3.0), repeat=n)})
        extra = []
        if n == 4:
            extra = [("tie", tuple(tie_weights(1.0)), 1.0), ("boundary", tuple(boundary_weights(1.0)), 1.0)]
        todo = [("grid", p, tau) for p in profiles for tau in TAUS] + extra
        for kind, w, tau in todo:
            w = np.array(w)
            cs = c.limit_case(w, tau)
            v = c.h(sizes, tau)
            p = v[st.full] * cs["w"] / cs["W"]
            pS = st.sums(p)
            F_lp = gs.needs_budget(st, v, p)
            ratios = []
            for lam in mbc:
                E = v[st.full] - sum(l * v[S] for S, l in lam.items())
                D = sum(l * max(pS[S] - v[S], 0.0) for S, l in lam.items())
                ratios.append(E / D if D > 1e-13 else math.inf)
            F_dual = min(1.0, min(ratios))
            diff = max(abs(F_lp - F_dual), abs(F_dual - cs["F_inf"]))
            worst = max(worst, diff)
            active = [lam for lam, r in zip(mbc, ratios) if abs(r - F_dual) <= 1e-10] if F_dual < 1 - 1e-10 else []
            expect = set()
            for t in cs["active"]:
                Q = (1 << t) - 1
                expect.add(frozenset({Q, st.full ^ Q}))
            got = {frozenset(lam.keys()) for lam in active}
            ok = (got == expect) and all(cs["active_is_upper"]) and diff < 1e-8
            if F_dual < 1 - 1e-10 and kind == "grid":
                ok = ok and len(cs["active"]) == 1
            if kind == "tie":
                ok = ok and cs["active"] == [1, 2]
            if kind == "boundary":
                ok = ok and cs["F_inf"] >= 1 - 1e-11 and cs["boundary"] == [2]
            row = dict(n=n, kind=kind, w=[float(x) for x in cs["w"]], tau=tau, F_lp=F_lp, F_dual=F_dual,
                       F_gnw=cs["F_inf"], active_sizes=cs["active"], boundary_sizes=cs["boundary"],
                       kinks=cs["kinks"], n_active_collections=len(active), regime=c.regime(cs), ok=bool(ok))
            rows.append(row)
            if not ok:
                failures.append(row)
    return dict(rows=rows, max_abs_difference_three_routes=worst, failures=failures, collections=counts)


def cases_b():
    return [
        ("n2 regular (cap)", [2.0, 1.0], 1.0),
        ("n2 kink (equal)", [1.0, 1.0], 1.0),
        ("n3 regular (F<1)", [3.0, 1.0, 1.0], 1.0),
        ("n3 regular (cap)", [2.0, 1.0, 1.0], 1.0),
        ("n3 kink (equal)", [1.0, 1.0, 1.0], 1.0),
        ("n4 regular (F<1)", [3.0, 1.0, 1.0, 1.0], 1.0),
        ("n4 regular (cap)", [2.0, 2.0, 1.0, 1.0], 1.0),
        ("n4 kink (equal)", [1.0, 1.0, 1.0, 1.0], 1.0),
        ("n4 kink (F<1)", [3.0, 2.0, 2.0, 1.0], 0.25),
        ("n4 tie of two cuts", tie_weights(1.0), 1.0),
        ("n4 boundary", boundary_weights(1.0), 1.0),
    ]


def collection_matrix(n, mbc):
    Lam = np.zeros((len(mbc), 1 << n))
    for k, lam in enumerate(mbc):
        for S, l in lam.items():
            Lam[k, S] = l
    return Lam


def budget_dual(v, p, Lam, member):
    """Duality formula, Theorem 2 (thm:duality), for one game v (all group values) and target p."""
    pS = member @ p
    full = len(v) - 1
    E = v[full] - Lam @ v
    D = Lam @ np.maximum(pS - v, 0.0)
    ok = D > 1e-13 * max(v[full], 1e-300)
    return float(min(1.0, (E[ok] / D[ok]).min())) if ok.any() else 1.0


def run_cell(args):
    idx, name, w, tau, T = args
    w = np.array(w)
    n = len(w)
    cs = c.limit_case(w, tau)
    ws = cs["w"]
    st = gs.Setup(n)
    member = st.member
    mbc = gs.minimal_balanced_collections(n) if n >= 3 else [{1: 1.0, 2: 1.0}]
    Lam = collection_matrix(n, mbc)
    rng = np.random.default_rng([c.MASTER, 1, idx, T])
    dF = np.empty(REPS)
    dr = np.empty(REPS)
    lp_gap = 0.0
    bad = 0
    below = 0
    for j in range(REPS):
        v, x = c.sim_means(rng, n, T, tau, member)
        p = v[st.full] * ws / cs["W"]
        F = budget_dual(v, p, Lam, member)
        if j < 50:
            lp_gap = max(lp_gap, abs(F - gs.needs_budget(st, v, p)))
        L = float(np.abs(p - x).sum())
        Pi = float((n - 1) * v[st.full] - sum(v[st.full ^ (1 << i)] for i in range(n)))
        if Pi <= 0:
            bad += 1
            r = 0.0
        else:
            r = F * L / (2.0 * Pi)
        dF[j] = math.sqrt(T) * (F - cs["F_inf"])
        below += F < cs["F_inf"] - 1e-9
        dr[j] = math.sqrt(T) * (r - cs["r_inf"])
    se = lambda a: float(a.std(ddof=1) / math.sqrt(len(a)))
    return dict(case=idx, name=name, T=T, reps=REPS, seed=[c.MASTER, 1, idx, T],
                mean_F=float(dF.mean()), se_F=se(dF), sd_F=float(dF.std(ddof=1)),
                mean_r=float(dr.mean()), se_r=se(dr), sd_r=float(dr.std(ddof=1)),
                share_F_below_Finf=below / REPS, lp_gap_first_50=lp_gap, ventures_with_Pi_zero=bad)


def part_b(workers):
    cases = cases_b()
    preds = []
    for idx, (name, w, tau) in enumerate(cases):
        cs = c.limit_case(w, tau)
        pr = c.predicted_law(cs, COV_MARKETS, [c.MASTER, 2, idx])
        pr.update(case=idx, name=name, w=[float(x) for x in cs["w"]], tau=tau, F_inf=cs["F_inf"], r_inf=cs["r_inf"],
                  active_sizes=cs["active"], boundary_sizes=cs["boundary"], kinks=cs["kinks"])
        preds.append(pr)
    jobs = [(idx, name, w, tau, T) for T in T_GRID for idx, (name, w, tau) in enumerate(cases)]
    jobs.sort(key=lambda a: -a[4] * len(a[2]))
    with mp.Pool(workers) as pool:
        cells = pool.map(run_cell, jobs, chunksize=1)
    cells.sort(key=lambda d: (d["case"], d["T"]))
    for d in cells:
        pr = preds[d["case"]]
        d["z_mean_F"] = (d["mean_F"] - pr["mean_F"]) / d["se_F"] if d["se_F"] > 0 else 0.0
        d["z_mean_r"] = (d["mean_r"] - pr["mean_r"]) / d["se_r"] if d["se_r"] > 0 else 0.0
        d["sd_ratio_r"] = d["sd_r"] / pr["sd_r"] if pr["sd_r"] > 0 else math.inf
        if pr["sd_F"] > 0:
            d["sd_ratio_F"] = d["sd_F"] / pr["sd_F"]
        else:
            d["z_mean_F"] = None
            d["sd_ratio_F"] = None
    return dict(predictions=preds, cells=cells)


def verdict_b(b):
    """At the largest T: every mean within 3.5 standard errors of its prediction and every sd ratio in [0.93, 1.07].
    Where the predicted limit of sqrt(T)(F - F_inf) is the constant zero, at most 1% of the ventures have F < 1."""
    bad = []
    for d in b["cells"]:
        if d["T"] != max(T_GRID):
            continue
        ok = abs(d["z_mean_r"]) <= 3.5 and 0.93 <= d["sd_ratio_r"] <= 1.07
        if d["z_mean_F"] is None:
            ok = ok and d["share_F_below_Finf"] <= 0.01
        else:
            ok = ok and abs(d["z_mean_F"]) <= 3.5 and 0.93 <= d["sd_ratio_F"] <= 1.07
        if not ok:
            bad.append((d["name"], d["T"]))
    return bad


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    sw = c.Stopwatch()
    a = part_a()
    b = part_b(workers)
    bad = verdict_b(b)
    out = dict(script="approach_small_cases.py", master_seed=c.MASTER, part_a=a, part_b=b,
               part_b_cells_outside_tolerance_at_largest_T=bad, timing=sw.done(), versions=c.versions(),
               git_commit=c.git_commit())
    c.write_json(c.RECORD / "small_cases.json", out)
    lines = ["approach_small_cases.py. Evaluation and simulation, not a proof.", "",
             f"Part A. Limit budget three ways (linear program, duality formula over all minimal balanced collections, "
             f"Proposition prop:gnw(a)).",
             f"  minimal balanced collections: {a['collections']}",
             f"  cases: {len(a['rows'])}; largest difference between the three routes: {a['max_abs_difference_three_routes']:.2e}",
             f"  cases with F_inf < 1: {sum(1 for r in a['rows'] if r['F_gnw'] < 1 - 1e-10)}; "
             f"with more than one active collection: {sum(1 for r in a['rows'] if r['n_active_collections'] > 1)} "
             f"(the constructed tie is the only one expected)",
             f"  cases that disagree with Lemma B: {len(a['failures'])}", ""]
    for r in a["rows"]:
        if r["kind"] != "grid":
            lines.append(f"  constructed {r['kind']}: w = {[round(x, 6) for x in r['w']]}, tau = {r['tau']}, F_inf = "
                         f"{r['F_gnw']:.6f}, active sizes {r['active_sizes']}, boundary sizes {r['boundary_sizes']}, "
                         f"active collections {r['n_active_collections']}, ok = {r['ok']}")
    lines += ["", "Part B. sqrt(T)(F - F_inf) and sqrt(T)(r - r_inf): simulated mean (standard error) and sd, against the "
              "predicted mean and sd of the limit.", ""]
    for pr in b["predictions"]:
        lines.append(f"{pr['name']}: w = {[round(x, 4) for x in pr['w']]}, tau = {pr['tau']}, regime {pr['regime']}, "
                     f"F_inf = {pr['F_inf']:.5f}, r_inf = {pr['r_inf']:.5f}")
        lines.append(f"   predicted: F mean {pr['mean_F']:+.4f} sd {pr['sd_F']:.4f};  r mean {pr['mean_r']:+.4f} sd {pr['sd_r']:.4f}")
        for d in b["cells"]:
            if d["case"] == pr["case"]:
                ftag = (f"[share of ventures with F < 1: {d['share_F_below_Finf']:.4f}]" if d["z_mean_F"] is None else
                        f"[z {d['z_mean_F']:+.1f}, sd ratio {d['sd_ratio_F']:.3f}]")
                lines.append(f"   T = {d['T']:>6}: F mean {d['mean_F']:+.4f} ({d['se_F']:.4f}) sd {d['sd_F']:.4f} "
                             f"{ftag};  r mean {d['mean_r']:+.4f} "
                             f"({d['se_r']:.4f}) sd {d['sd_r']:.4f} [z {d['z_mean_r']:+.1f}, sd ratio {d['sd_ratio_r']:.3f}]; "
                             f"LP gap {d['lp_gap_first_50']:.1e}")
    lines += ["", f"Cells outside tolerance at T = {max(T_GRID)} (|z| > 3.5, or sd ratio outside [0.93, 1.07], or more than 1% "
              f"of ventures with F < 1 where the predicted limit of F is the constant one): {bad}",
              f"Runtime {out['timing']['seconds']} s."]
    (c.RECORD / "small_cases.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0 if (not a["failures"] and not bad) else 1


if __name__ == "__main__":
    sys.exit(main())
