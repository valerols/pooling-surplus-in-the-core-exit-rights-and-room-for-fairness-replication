"""Write theory/fig-replica-data.tex and results/replication/fig_replica.json: the figure of the shrinking sets C_k.

  python code/make_fig_replica.py        (from paper1a, or from anywhere; about fifteen seconds)

What it shows (Figure 12 (fig:replica), beside Proposition 14 (prop:replica) in a-proofs-general.tex): for one production game
with three members, the sets

    C_k = { y : y(N) = V,  n . y >= h(n) for every profile 0 <= n <= k },   h(n) = worth of a coalition of copies
                                                                            with n_i copies of member i,

of the splits that, paid to every copy of a member alike, are stable in the k-fold production replica, for
k = 1, ..., K, their limit D (the set of dual-price splits), the target p, and for every k one best anchor r_k with
its mix x_k = (1 - F_k) r_k + F_k p, where F_k is the budget of the k-fold replica.

The game is Example C of a working note (Section 4), the game with index 41 of the cell (tsb, 3
members, skew) of the replica search: three markets with price gaps (3, 1, 2), positions (3, -1, 1), (-4, 1, -1) and
(1, 4, 0) of members 1, 2 and 3, weights (60, 1, 1), so V = 15 and p = (450/31, 15/62, 15/62).

How (no random draw, exact rational arithmetic throughout, in code/checks/replica_common.py):
  - F_k: the exact program on member types (replica_common.replica_budget), whose primal and dual solutions are then
    checked against every coalition of the k-fold replica (replica_common.literal_certificate). Equal objectives of a
    feasible primal and a feasible dual solution certify the budget by weak duality.
  - C_k: the vertices of the polygon in the plane y(N) = V, as the feasible intersection points of pairs of the
    profile constraints, in exact rationals. Checked: C_{k+1} lies in C_k (every vertex of C_{k+1} meets every
    constraint of C_k); r_k and x_k lie in C_k; x_k = (1 - F_k) r_k + F_k p; from the size KD on, the vertices of
    C_k are the generators of D.
  - D and F(D, p): replica_common.dual_price_splits and replica_common.polytope_budget (exact program on the generators).
  - The budgets agree with results/replication/examples.json (Example C, written by checks/replica_examples.py).

The picture uses the coordinates (y_1, y_3) of a split, with y_2 = V - y_1 - y_3. This is an affine image of the
plane y(N) = V, so it keeps straight lines and the ratios of lengths along a line: the budget F_k is the length of
the segment from r_k to x_k over the length from r_k to p, in the picture as in the plane.

Printed numbers: each budget is printed with two decimals, rounded once from its exact value in the record, and as
the exact fraction. The run is documented with runmeta.py in the record (key "run").
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction as Fr
from itertools import combinations
from pathlib import Path

CODE = Path(__file__).resolve().parent
PAPER = CODE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "checks"))
import runmeta  # noqa: E402
import replica_common as rc  # noqa: E402

VERSION = 1
OUT_TEX = PAPER / "theory" / "fig-replica-data.tex"
OUT_JSON = PAPER / "results" / "replication" / "fig_replica.json"
EXAMPLES = PAPER / "results" / "replication" / "examples.json"

Z = [[3, -1, 1], [-4, 1, -1], [1, 4, 0]]
G = [3, 1, 2]
W = [60, 1, 1]
K = 6
LETTERS = "abcdef"


def two_sided(z, g, weights):
    """A two-sided game without storage, as in checks/replica_examples.py: one block per market."""
    import numpy as np
    z = np.array(z)
    blocks = []
    for t in range(z.shape[1]):
        A = np.stack([np.maximum(z[:, t], 0), np.maximum(-z[:, t], 0)], axis=1)
        blocks.append((A, np.array([[g[t], 0], [0, g[t]]])))
    return rc.Game(blocks, weights=weights, meta={"z": z.tolist(), "g": list(g)})


def constraints(game, k):
    """The profile constraints of C_k in the coordinates (y_1, y_2), with y_3 = V - y_1 - y_2:
    (n_1 - n_3) y_1 + (n_2 - n_3) y_2 >= h(n) - n_3 V."""
    V = game.V
    out = []
    for q in rc.profiles(3, k):
        a, b, c = Fr(q[0] - q[2]), Fr(q[1] - q[2]), Fr(game.hc(q) - q[2] * V)
        if a == 0 and b == 0:
            assert c <= 0, "a profile on the diagonal is violated"
            continue
        out.append((a, b, c))
    return out


def inside(cons, y):
    return all(a * y[0] + b * y[1] >= c for a, b, c in cons)


def polygon(game, k):
    """Exact vertices of C_k, as splits (y_1, y_2, y_3), in counterclockwise order in the plane (y_1, y_3)."""
    cons = constraints(game, k)
    pts = set()
    for (a1, b1, c1), (a2, b2, c2) in combinations(cons, 2):
        det = a1 * b2 - a2 * b1
        if det == 0:
            continue
        y = ((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det)
        if inside(cons, y):
            pts.add(y)
    V = game.V
    verts = [(y1, y2, V - y1 - y2) for y1, y2 in pts]
    cx = sum(v[0] for v in verts) / len(verts)
    cz = sum(v[2] for v in verts) / len(verts)
    verts.sort(key=lambda v: math.atan2(float(v[2] - cz), float(v[0] - cx)))
    return verts, cons


def coords(points):
    """Pgfplots coordinates in the plane (y_1, y_3); the numbers are picture coordinates, not printed numbers."""
    return " ".join(f"({float(v[0]):.4f},{float(v[2]):.4f})" for v in points)


def two(x):
    return f"{float(x):.2f}"


def main():
    meta = runmeta.start(__file__, VERSION, settings={"arithmetic": "exact rationals (fractions.Fraction)",
                                                       "draws": "none", "sizes": f"1 to {K}"})
    game = two_sided(Z, G, W)
    V, p = game.V, game.p
    assert V == 15 and p == [Fr(450, 31), Fr(15, 62), Fr(15, 62)]
    gens = game.dual_price_splits()
    FD = rc.polytope_budget(gens, p)
    per_k, polys = [], []
    for k in range(1, K + 1):
        sol = rc.replica_budget(game, k)
        ncoal = rc.literal_certificate(game, sol)
        F = sol["F"]
        assert sol["beta"] > 0
        r = [t / sol["beta"] for t in sol["y"]]
        x = [t + F * (pp - t) for t, pp in zip(r, p)]
        verts, cons = polygon(game, k)
        assert inside(cons, (r[0], r[1])) and inside(cons, (x[0], x[1])), "anchor or mix outside C_k"
        assert sum(r) == V and sum(x) == V
        if polys:
            assert all(inside(polys[-1][1], (v[0], v[1])) for v in verts), "C_k+1 is not inside C_k"
        polys.append((verts, cons))
        per_k.append({"k": k, "F": str(F), "anchor": [str(t) for t in r], "mix": [str(t) for t in x],
                      "C_k_vertices": [[str(t) for t in v] for v in verts], "profile_constraints": len(cons),
                      "coalitions_checked": ncoal})
    Fs = [Fr(e["F"]) for e in per_k]
    assert all(Fs[j] <= Fs[i] for i in range(K) for j in range(i, K)) and all(f >= FD for f in Fs)
    gen_set = {tuple(Fr(t) for t in g) for g in gens}
    KD = next(k for k in range(1, K + 1) if {tuple(v) for v in polys[k - 1][0]} == gen_set)
    assert all({tuple(v) for v in polys[k - 1][0]} == gen_set for k in range(KD, K + 1))
    assert Fs[KD - 1] == FD
    ex = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    exC = next(e for e in ex["examples"] if e["name"] == "C")
    assert exC["F"] == [str(f) for f in Fs] and exC["F_D"] == str(FD)
    assert [list(map(int, g)) for g in exC["D_generators"]] == [list(map(int, g)) for g in gens]

    m = {}
    for k in range(1, KD + 1):
        L = LETTERS[k - 1]
        m[f"figrepC{L}"] = coords(polys[k - 1][0])
        e = per_k[k - 1]
        m[f"figrepR{L}"] = coords([[Fr(t) for t in e["anchor"]]])
        m[f"figrepX{L}"] = coords([[Fr(t) for t in e["mix"]]])
        m[f"figrepF{L}"] = two(Fs[k - 1])
        m[f"figrepF{L}ex"] = f"\\tfrac{{{Fs[k - 1].numerator}}}{{{Fs[k - 1].denominator}}}"
    m["figrepD"] = coords(polys[KD - 1][0])
    m["figrepP"] = coords([p])
    m["figrepFD"] = two(FD)
    m["figrepFDex"] = f"\\tfrac{{{FD.numerator}}}{{{FD.denominator}}}"
    m["figrepKD"] = str(KD)
    m["figrepK"] = str(K)
    m["figrepFk"] = " ".join(f"({k},{float(Fs[k - 1]):.4f})" for k in range(1, K + 1))
    m["figrepV"] = str(V)
    m["figrepPex"] = "(" + ", ".join(f"\\tfrac{{{t.numerator}}}{{{t.denominator}}}" for t in p) + ")"
    m["figrepCoal"] = f"{sum(e['coalitions_checked'] for e in per_k):,}".replace(",", "{,}")
    lines = ["% generated by code/make_fig_replica.py from the exact computation recorded in "
             "results/replication/fig_replica.json; do not edit",
             "% coordinates are (y_1, y_3), with y_2 = V - y_1 - y_3; letters a, b, c, ... are the sizes k = 1, 2, 3, ..."]
    lines += [f"\\newcommand{{\\{name}}}{{{val}}}" for name, val in m.items()]
    with open(OUT_TEX, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    record = {"what": "Figure fig:replica: the sets C_k of the k-fold production replica, their limit D, the target "
                      "and the budgets, for Example C of a working note",
              "words": "every budget certified (exact primal and dual solutions checked on every coalition of the "
                       "replica); the vertices of C_k and D computed in exact rational arithmetic",
              **game.describe(), "D_generators": [list(map(int, g)) for g in gens], "F_D": str(FD),
              "first_size_with_C_k_equal_D": KD, "per_k": per_k,
              "checks": ["C_k+1 inside C_k for k = 1..K-1", "anchor and mix in C_k", "x_k = (1 - F_k) r_k + F_k p",
                         "vertices of C_k equal the generators of D for k >= KD",
                         "budgets and D agree with examples.json, Example C"],
              "outputs": [str(OUT_TEX.relative_to(PAPER)), str(OUT_JSON.relative_to(PAPER))]}
    record["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(OUT_JSON, record)
    print("V =", V, "p =", [str(t) for t in p], "F_k =", [str(f) for f in Fs], "F(D,p) =", FD, "C_k = D from k =", KD,
          "coalitions checked:", sum(e["coalitions_checked"] for e in per_k))


if __name__ == "__main__":
    main()
