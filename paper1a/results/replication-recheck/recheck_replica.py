"""Independent check of the replica replication note: independent exact recomputation.

Written by the independent checker, without the author's replica_common.py. Exact rationals (fractions.Fraction) throughout.

LP solver: min c.x s.t. G x >= g, x free, solved through its dual  max g.mu s.t. G^T mu = c, mu >= 0  by a two-phase
dense simplex with Bland's rule. The simplex multipliers of the final basis give the primal x. A result is accepted
only if x is exactly feasible, mu is exactly feasible, and c.x == g.mu (weak duality then certifies the value).

Usage: python3 recheck_replica.py <path to paper1a/results/replication> <output json>
"""
import itertools
import json
import random
import sys
from fractions import Fraction as Fr

ZERO, ONE = Fr(0), Fr(1)


def lp_min(G, g, c):
    m = len(c)
    N = len(G)
    sign = [(-1 if c[j] < 0 else 1) for j in range(m)]
    T = [[Fr(sign[j] * G[i][j]) for i in range(N)] + [ONE if r == j else ZERO for r in range(m)] + [Fr(sign[j] * c[j])]
         for j in range(m)]
    basis = [N + j for j in range(m)]
    ncol = N + m

    def run(cost, allowed):
        while True:
            cb = [cost[b] for b in basis]
            enter = None
            for col in range(ncol):
                if not allowed(col) or col in basis:
                    continue
                rc = cost[col] - sum(cb[r] * T[r][col] for r in range(m))
                if rc < 0:
                    enter = col
                    break
            if enter is None:
                return True
            best = None
            for r in range(m):
                if T[r][enter] > 0:
                    ratio = T[r][-1] / T[r][enter]
                    if best is None or ratio < best[0] or (ratio == best[0] and basis[r] < basis[best[1]]):
                        best = (ratio, r)
            if best is None:
                return False
            r = best[1]
            piv = T[r][enter]
            T[r] = [v / piv for v in T[r]]
            for rr in range(m):
                if rr != r and T[rr][enter] != 0:
                    f = T[rr][enter]
                    T[rr] = [a - f * b for a, b in zip(T[rr], T[r])]
            basis[r] = enter

    cost1 = [ZERO] * N + [ONE] * m
    run(cost1, lambda col: True)
    if sum(T[r][-1] for r in range(m) if basis[r] >= N) != 0:
        raise RuntimeError("primal unbounded or dual infeasible")
    cost2 = [-Fr(gi) for gi in g] + [ZERO] * m
    if not run(cost2, lambda col: col < N):
        raise RuntimeError("dual unbounded: primal infeasible")
    mu = [ZERO] * N
    for r in range(m):
        if basis[r] < N:
            mu[basis[r]] = T[r][-1]
    rows = []
    for r in range(m):
        b = basis[r]
        if b < N:
            rows.append(([Fr(sign[j] * G[b][j]) for j in range(m)], -Fr(g[b])))
        else:
            rows.append(([ONE if j == b - N else ZERO for j in range(m)], ZERO))
    pi = solve(rows, m)
    x = [-sign[j] * pi[j] for j in range(m)]
    assert all(v >= 0 for v in mu)
    for j in range(m):
        assert sum(G[i][j] * mu[i] for i in range(N) if mu[i]) == c[j]
    for i in range(N):
        assert sum(G[i][j] * x[j] for j in range(m)) >= g[i], "primal infeasible"
    val_p = sum(c[j] * x[j] for j in range(m))
    val_d = sum(g[i] * mu[i] for i in range(N) if mu[i])
    assert val_p == val_d
    return val_p, x, mu


def solve(rows, m):
    A = [list(a) + [b] for a, b in rows]
    for col in range(m):
        piv = next(r for r in range(col, m) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        p = A[col][col]
        A[col] = [v / p for v in A[col]]
        for r in range(m):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [a - f * b for a, b in zip(A[r], A[col])]
    return [A[r][-1] for r in range(m)]



def make_h(blocks):
    """Blocks: list of (A, Psi): A has one row per member (resources), Psi one row per shadow-price vertex.
    h(n) = sum over blocks of min_q Psi_q . (sum_i n_i A_i), the worth of Equation 5 (eq:minpsi)."""
    def h(n):
        tot = 0
        for A, Psi in blocks:
            a = [sum(n[i] * A[i][r] for i in range(len(n))) for r in range(len(A[0]))]
            tot += min(sum(q[r] * a[r] for r in range(len(a))) for q in Psi)
        return Fr(tot)
    return h


def two_sided_blocks(z, g):
    n = len(z)
    blocks = []
    for t in range(len(g)):
        A = [[max(z[i][t], 0), max(-z[i][t], 0)] for i in range(n)]
        blocks.append((A, [[g[t], 0], [0, g[t]]]))
    return blocks


def budget_of_polytope(rows, p, V):
    """F(C, p) for C = {y : y(N) = V, a.y >= b for (a, b) in rows}. Variables (beta, y_1..y_n), y = beta * anchor."""
    n = len(p)
    G, gg = [], []
    for a, b in rows:
        G.append([-Fr(b)] + [Fr(v) for v in a]); gg.append(ZERO)
        ap = sum(Fr(a[i]) * p[i] for i in range(n))
        G.append([-ap] + [Fr(v) for v in a]); gg.append(Fr(b) - ap)
    G.append([-Fr(V)] + [ONE] * n); gg.append(ZERO)
    G.append([Fr(V)] + [-ONE] * n); gg.append(ZERO)
    G.append([ONE] + [ZERO] * n); gg.append(ZERO)
    G.append([-ONE] + [ZERO] * n); gg.append(-ONE)
    c = [ONE] + [ZERO] * n
    beta, x, mu = lp_min(G, gg, c)
    return 1 - beta


def profile_rows(h, n, k):
    rows = []
    for prof in itertools.product(range(k + 1), repeat=n):
        if all(v == 0 for v in prof) or all(v == k for v in prof):
            continue
        rows.append((list(prof), h(prof)))
    return rows


def replica_budget_profiles(h, p, V, k):
    return budget_of_polytope(profile_rows(h, len(p), k), p, V)


def replica_budget_literal(h, p, V, k):
    """Budget of the replica on all its nk players and every coalition, no symmetry used."""
    n = len(p)
    players = [(i, c) for c in range(k) for i in range(n)]
    P = len(players)
    rows = []
    for mask in range(1, 2 ** P - 1):
        a = [1 if mask >> j & 1 else 0 for j in range(P)]
        prof = [0] * n
        for j in range(P):
            if a[j]:
                prof[players[j][0]] += 1
        rows.append((a, h(prof)))
    pk = [p[i] for (i, c) in players]
    return budget_of_polytope(rows, pk, k * V)


def budget_from_generators(gens, p):
    """F(D, p) for D = conv(gens): max alpha s.t. sum_g w_g G_g - sum_g u_g G_g - alpha p = 0, sum w = 1,
    sum u + alpha = 1, w, u >= 0. Variables x = (alpha, u_1..u_m, w_1..w_m)."""
    m, n = len(gens), len(p)
    G, gg = [], []
    nv = 1 + 2 * m
    def eq(coef, rhs):
        G.append(coef); gg.append(rhs)
        G.append([-v for v in coef]); gg.append(-rhs)
    for i in range(n):
        eq([-p[i]] + [-Fr(gens[q][i]) for q in range(m)] + [Fr(gens[q][i]) for q in range(m)], ZERO)
    eq([ZERO] + [ZERO] * m + [ONE] * m, ONE)
    eq([ONE] + [ONE] * m + [ZERO] * m, ONE)
    for j in range(nv):
        G.append([ONE if jj == j else ZERO for jj in range(nv)]); gg.append(ZERO)
    c = [-ONE] + [ZERO] * (2 * m)
    val, x, mu = lp_min(G, gg, c)
    return -val


def dual_price_generators(blocks, n):
    """Generators of D: per block, the splits A psi at the shadow-price vertices optimal for the grand coalition;
    D is the Minkowski sum over blocks (the min over the polyhedron is at a vertex, Equation 5 (eq:minpsi))."""
    per_block = []
    for A, Psi in blocks:
        tot = [sum(A[i][r] for i in range(n)) for r in range(len(A[0]))]
        vals = [sum(q[r] * tot[r] for r in range(len(tot))) for q in Psi]
        best = min(vals)
        per_block.append({tuple(sum(A[i][r] * q[r] for r in range(len(tot))) for i in range(n))
                          for q, v in zip(Psi, vals) if v == best})
    gens = {tuple([0] * n)}
    for pts in per_block:
        gens = {tuple(a + b for a, b in zip(x, y)) for x in gens for y in pts}
    return sorted(gens)


def frs(v):
    return str(v)


def main():
    rec_dir, out = sys.argv[1], sys.argv[2]
    result = {"script": "paper1a/results/replication-recheck/recheck_replica.py", "arithmetic": "exact rationals"}

    exA = dict(z=[[5], [-4]], g=[1], w=[7, 1], K=7,
               F=["1", "6/7", "4/7", "2/7", "0", "0", "0"], FD="0")
    exB = dict(z=[[2, 3], [-2, -1]], g=[1, 1], w=[5, 1], K=7,
               F=["1"] + ["4/5"] * 6, FD="4/5")
    exC = dict(z=[[3, -1, 1], [-4, 1, -1], [1, 4, 0]], g=[3, 1, 2], w=[60, 1, 1], K=6,
               F=["62/75", "186/295", "62/145", "62/285", "124/793", "124/793"], FD="124/793")
    examples = {}
    for name, ex in (("A", exA), ("B", exB), ("C", exC)):
        blocks = two_sided_blocks(ex["z"], ex["g"])
        h = make_h(blocks)
        n = len(ex["z"])
        V = h([1] * n)
        W = sum(ex["w"])
        p = [V * Fr(wi, W) for wi in ex["w"]]
        F = [replica_budget_profiles(h, p, V, k) for k in range(1, ex["K"] + 1)]
        gens = dual_price_generators(blocks, n)
        FD = budget_from_generators(gens, p)
        lit = {}
        for k in range(1, ex["K"] + 1):
            if n * k <= 10:
                lit[k] = replica_budget_literal(h, p, V, k)
        examples[name] = {
            "V": frs(V), "p": [frs(v) for v in p], "F_profiles": [frs(v) for v in F],
            "F_literal": {str(k): frs(v) for k, v in lit.items()},
            "D_generators": [list(gg) for gg in gens], "F_D": frs(FD),
            "matches_note": [frs(v) for v in F] == ex["F"] and frs(FD) == ex["FD"]
                            and all(lit[k] == F[k - 1] for k in lit),
            "nonincreasing": all(F[i + 1] <= F[i] for i in range(len(F) - 1)),
        }
        print(name, examples[name]["F_profiles"], "F_D", examples[name]["F_D"], "literal", examples[name]["F_literal"],
              "match", examples[name]["matches_note"], flush=True)
    pC = [Fr(450, 31), Fr(15, 62), Fr(15, 62)]
    facets = [([0, 0, 1], 0), ([0, 0, -1], -3), ([1, 0, -3], 1), ([-1, 0, 3], -3)]
    examples["C"]["F_D_from_facets"] = frs(budget_of_polytope(facets, pC, 15))
    print("C F_D from facets", examples["C"]["F_D_from_facets"], flush=True)
    result["examples"] = examples

    counts = {}
    for plan in ("main", "wide"):
        recs = [json.loads(line) for line in open(f"{rec_dir}/search_{plan}.jsonl")]
        c = {"games": len(recs), "budgets": 0, "pairs": 0, "pairs_up": 0, "below_FD": 0, "criterion_fail": 0,
             "nonconstant": 0, "strict_nondividing": 0, "strict_consecutive": {}, "FD_strictly_between": 0,
             "FK_ne_FD": 0, "zero_entry_targets": 0, "aff_asked": 0, "failed_games": 0,
             "coalition_checks": 0, "profile_checks": 0, "literal_budgets": 0}
        for r in recs:
            F = [Fr(v) for v in r["F"]]
            FD = Fr(r["F_D"])
            K = len(F)
            c["budgets"] += K
            for k in range(K):
                for j in range(k + 1, K):
                    c["pairs"] += 1
                    if F[j] > F[k]:
                        c["pairs_up"] += 1
            c["below_FD"] += sum(1 for v in F if v < FD)
            gens = [[Fr(x) for x in gg] for gg in r["D_generators"]]
            p = [Fr(x) for x in r["p"]]
            in_aff = in_affine_hull(gens, p)
            pos_pred = (in_aff and (len(gens) > 1 or p == gens[0]))
            if (FD > 0) != pos_pred:
                c["criterion_fail"] += 1
            if len(set(F)) > 1:
                c["nonconstant"] += 1
            if any(F[j - 1] < F[i - 1] for i in range(2, K + 1) for j in range(i + 1, K + 1) if j % i != 0):
                c["strict_nondividing"] += 1
            for i in range(2, K):
                if F[i] < F[i - 1]:
                    key = f"{i}->{i + 1}"
                    c["strict_consecutive"][key] = c["strict_consecutive"].get(key, 0) + 1
            if 0 < FD < 1:
                c["FD_strictly_between"] += 1
            if F[-1] != FD:
                c["FK_ne_FD"] += 1
            if any(v == 0 for v in p):
                c["zero_entry_targets"] += 1
            if r["target"] == "aff":
                c["aff_asked"] += 1
            for q in r["per_k"]:
                c["coalition_checks"] += q.get("coalitions_checked", 0)
                c["profile_checks"] += q.get("profiles_checked", 0)
                if q.get("coalitions_checked"):
                    c["literal_budgets"] += 1
        counts[plan] = c
        print(plan, c, flush=True)
    result["record_counts"] = counts

    rng = random.Random(20261123)
    sample = {}
    for plan, size in (("main", 40), ("wide", 30)):
        recs = [json.loads(line) for line in open(f"{rec_dir}/search_{plan}.jsonl")]
        nonconst = [r for r in recs if len(set(r["F"])) > 1]
        picks = rng.sample(recs, size // 2) + rng.sample(nonconst, size - size // 2)
        rows = []
        mism = 0
        for r in picks:
            blocks = [(b["A"], b["Psi"]) for b in r["blocks"]]
            n = len(r["p"])
            h = make_h(blocks)
            V = h([1] * n)
            p = [Fr(x) for x in r["p"]]
            assert V == r["V"] and sum(p) == V
            kmax = len(r["F"]) if n <= 3 else 5
            F = [replica_budget_profiles(h, p, V, k) for k in range(1, kmax + 1)]
            gens = dual_price_generators(blocks, n)
            FD = budget_from_generators(gens, p)
            ok = [frs(v) for v in F] == r["F"][:kmax] and frs(FD) == r["F_D"] \
                and sorted(map(tuple, r["D_generators"])) == gens
            mism += not ok
            rows.append({"seed": r["seed"], "family": r["family"], "target": r["target"], "n": n,
                         "sizes": kmax, "agrees": ok})
        sample[plan] = {"checked_games": len(picks), "disagreements": mism, "games": rows}
        print(plan, "sample", len(picks), "disagreements", mism, flush=True)
    result["sample_recheck"] = sample
    with open(out, "w", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")


def in_affine_hull(gens, p):
    base = gens[0]
    dirs = [[a - b for a, b in zip(g, base)] for g in gens[1:]]
    return rank(dirs + [[a - b for a, b in zip(p, base)]]) == rank(dirs)


def rank(rows):
    A = [list(r) for r in rows if any(r)]
    if not A:
        return 0
    rk, ncol = 0, len(A[0])
    for col in range(ncol):
        piv = next((r for r in range(rk, len(A)) if A[r][col] != 0), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        for r in range(len(A)):
            if r != rk and A[r][col] != 0:
                f = A[r][col] / A[rk][col]
                A[r] = [a - f * b for a, b in zip(A[r], A[rk])]
        rk += 1
    return rk


if __name__ == "__main__":
    main()
