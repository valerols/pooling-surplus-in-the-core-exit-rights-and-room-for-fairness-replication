"""Independent check g5g7: recheck of the simulation record of a working note, Section 6.1.

Part 1 reads paper1a/results/gauss-universality/g7_compare_sim.jsonl and recomputes every number the note prints from it:
counts, D1 to D4, the informative games and the range of the bound over F, and the means of r with Monte Carlo
standard errors (sample standard deviation over the 8 games, divided by sqrt 8).
Part 2 regenerates, with the author's seed lists and the author's samplers (imported from g7_compare_sim.py, so that
the draws are the same), one game per law (n = 8, every theta, repetition 0: 24 games) and recomputes v, x*, V, Pi, L
and the budget F with this recheck's own code: F is found by bisection on the share alpha, each step a feasibility
linear program in the anchor r alone (r in the core, (1 - alpha) r + alpha p in the core), a formulation different
from the author's. Its result is compared with the record.
Output: recheck_sim.txt
"""
import json, math, os, sys
import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "gauss-universality")

def part1(lines):
    recs = [json.loads(l) for l in open(os.path.join(SRC, "g7_compare_sim.jsonl"))]
    P = lines.append
    P("Part 1: records %d; failed %d" % (len(recs), sum("failed" in r for r in recs)))
    for k in ("D1", "D2", "D3", "D4"):
        P("  %s pass: %d of %d" % (k, sum(bool(r[k]) for r in recs), len(recs)))
    inf = [r for r in recs if r["informative"]]
    P("  informative: %d (at theta = 400: %d); bound over F from %.4f to %.4f" % (
        len(inf), sum(r["theta"] == 400 for r in inf), min(r["bound_over_F"] for r in inf),
        max(r["bound_over_F"] for r in inf)))
    P("  F = 0: %d; Pi = 0: %d" % (sum(r["F"] == 0 for r in recs), sum(r["Pi"] == 0 for r in recs)))
    cells = {}
    for r in recs:
        cells.setdefault((r["law"], r["n"], r["theta"]), []).append(r["r"])
    for th in (400,):
        for n in (8, 12):
            P("  means of r at n = %d, theta = %d (8 games each):" % (n, th))
            for (law, nn, t), v in cells.items():
                if nn == n and t == th:
                    v = np.array(v)
                    P("    %-42s %.4f (%.4f)" % (law, v.mean(), v.std(ddof=1) / math.sqrt(len(v))))
    return recs

def budget_bisect(B, v, p, V, n):
    proper = (B.sum(1) > 0) & (B.sum(1) < n)
    Bp, vp, pS = B[proper], v[proper], (B @ p)[proper]
    def feasible(al):
        A = np.vstack([-Bp, -(1 - al) * Bp]); b = np.r_[-vp, -(vp - al * pS)]
        res = linprog(np.zeros(n), A_ub=A, b_ub=b, A_eq=np.ones((1, n)), b_eq=[V], bounds=[(None, None)] * n,
                      method="highs")
        return res.status == 0
    if feasible(1.0): return 1.0
    lo, hi = 0.0, 1.0
    assert feasible(0.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    return lo

def part2(lines, recs):
    sys.path.insert(0, SRC)
    import g7_compare_sim as G
    P = lines.append
    P("Part 2: own recomputation of 24 games (n = 8, repetition 0, every law and theta)")
    n = 8
    B = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    worst = 0.0
    for law_id in range(len(G.LAWS)):
        name, shock, noise, f0 = G.LAWS[law_id]
        for j, th in enumerate(G.THETAS):
            seed = [G.MASTER, law_id, n, j, 0]
            rng = np.random.default_rng(seed)
            T = int(round(th * n ** 1.5))
            a = shock(rng, T); eps = noise(rng, (n, T)); z = a[None, :] + eps
            ZS = B @ z
            v = np.minimum(np.where(B[:, :, None] > 0, np.maximum(z, 0)[None], 0).sum(1),
                           np.where(B[:, :, None] > 0, np.maximum(-z, 0)[None], 0).sum(1)).sum(1)
            ZN = z.sum(0)
            xstar = np.where(z * ZN[None, :] < 0, np.abs(z), 0.0).sum(1)
            V = v[-1]
            w = np.array([2.0] * (n // 2) + [1.0] * (n - n // 2)); p = V * w / w.sum()
            iota = B @ xstar - v
            Pi = sum(iota[(1 << n) - 1 - (1 << i)] for i in range(n))
            L = np.abs(p - xstar).sum()
            F = budget_bisect(B, v, p, V, n)
            r = F * L / (2 * Pi)
            rec = next(x for x in recs if x["seed"] == seed)
            dev = max(abs(F - rec["F"]), abs(r - rec["r"]), abs(Pi - rec["Pi"]) / rec["Pi"], abs(L - rec["L"]) / rec["L"],
                      abs(V - rec["V"]) / rec["V"])
            worst = max(worst, dev)
            P("  %-42s theta=%3d  F=%.6f (record %.6f)  r=%.6f (record %.6f)  V/T=%.5f sum x*=V: %s" % (
                name, th, F, rec["F"], r, rec["r"], V / T, abs(xstar.sum() - V) < 1e-8 * V))
    P("  largest deviation from the record (F, r absolute; Pi, L, V relative): %.2e" % worst)

def main():
    lines = []
    recs = part1(lines)
    part2(lines, recs)
    open(os.path.join(HERE, "recheck_sim.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
