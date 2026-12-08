"""Replica: the three exact examples of the note replication.md.

No random draw. Everything is exact rational arithmetic (replica_common.py). For every example and every replica size
k = 1..K the budget F_k = F(v^k, p^k) is certified by a primal and a dual solution of Program 3 (prog:budget) checked
against every coalition of the replica (replica_common.literal_certificate), and the budget F(D, p) of the set of
dual-price splits is computed by an exact program on the generators of D.

Example A. One market, two members with positions (5, -4), price gap 1, weights (7, 1).
Example B. Two markets, two members: positions (2, -2) and (3, -1), price gaps 1, weights (5, 1).
Example C. The game with index 41 of the cell (tsb, n = 3, skew) of the main search, restated here in full.

Writes paper1a/results/replication/examples.json. The values asserted at the end are the ones the note prints;
an AssertionError means the note and the computation disagree.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replica_common as rc  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "replication"


def two_sided(z, g, weights):
    z = np.array(z)
    blocks = []
    for t in range(z.shape[1]):
        A = np.stack([np.maximum(z[:, t], 0), np.maximum(-z[:, t], 0)], axis=1)
        blocks.append((A, np.array([[g[t], 0], [0, g[t]]])))
    return rc.Game(blocks, weights=weights, meta={"z": z.tolist(), "g": list(g)})


def interval_core(game, k):
    """For two members: the set C_k of the note as an interval of y_1, from the profile constraints."""
    V = game.V
    lo, hi = Fr(0), Fr(V)
    for q in rc.profiles(2, k):
        c = q[0] - q[1]
        rhs = Fr(game.hc(q) - q[1] * V)
        if c > 0:
            lo = max(lo, rhs / c)
        elif c < 0:
            hi = min(hi, rhs / c)
        else:
            assert rhs <= 0
    assert lo <= hi
    return [lo, hi]


def run(name, game, K):
    gens = game.dual_price_splits()
    out = {"name": name, **game.describe(), "K": K, "per_k": []}
    Fs = []
    for k in range(1, K + 1):
        sol = rc.replica_budget(game, k)
        ncoal = rc.literal_certificate(game, sol)
        Fs.append(sol["F"])
        e = {"k": k, "F": str(sol["F"]), "anchor_part_y": [str(t) for t in sol["y"]],
             "mu_a": {" ".join(map(str, q)): str(w) for q, w in sol["ma"].items()},
             "mu_m": {" ".join(map(str, q)): str(w) for q, w in sol["mm"].items()},
             "mu_N": str(sol["muN"]), "tau": str(sol["tau"]), "coalitions_checked": ncoal}
        if sol["beta"] > 0:
            r = [t / sol["beta"] for t in sol["y"]]
            e["best_anchor"] = [str(t) for t in r]
            e["mix"] = [str(t + sol["F"] * (pp - t)) for t, pp in zip(r, game.p)]
        if game.n == 2:
            e["C_k_interval_of_y1"] = [str(t) for t in interval_core(game, k)]
        out["per_k"].append(e)
    FD = rc.polytope_budget(gens, game.p)
    dim, in_aff = rc.positivity_criterion(gens, game.p)
    out.update({"F": [str(f) for f in Fs], "D_generators": [list(d) for d in gens], "F_D": str(FD), "dim_D": dim,
                "p_in_aff_D": bool(in_aff)})
    assert all(Fs[j] <= Fs[k] for k in range(K) for j in range(k, K)), "monotonicity fails"
    assert all(f >= FD for f in Fs)
    return out, Fs, FD


def main():
    res = []
    A, FA, FDA = run("A", two_sided([[5], [-4]], [1], [7, 1]), 7)
    assert FA == [Fr(1), Fr(6, 7), Fr(4, 7), Fr(2, 7), Fr(0), Fr(0), Fr(0)] and FDA == 0
    assert [e["C_k_interval_of_y1"] for e in A["per_k"]][:5] == [["0", "4"], ["0", "3"], ["0", "2"], ["0", "1"],
                                                                  ["0", "0"]]
    res.append(A)
    B, FB, FDB = run("B", two_sided([[2, 3], [-2, -1]], [1, 1], [5, 1]), 7)
    assert FB == [Fr(1)] + [Fr(4, 5)] * 6 and FDB == Fr(4, 5)
    assert B["per_k"][1]["C_k_interval_of_y1"] == ["0", "2"] and B["D_generators"] == [[0, 3], [2, 1]]
    res.append(B)
    C, FC, FDC = run("C", two_sided([[3, -1, 1], [-4, 1, -1], [1, 4, 0]], [3, 1, 2], [60, 1, 1]), 6)
    assert FC == [Fr(62, 75), Fr(186, 295), Fr(62, 145), Fr(62, 285), Fr(124, 793), Fr(124, 793)]
    assert FDC == Fr(124, 793)
    res.append(C)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples.json").write_text(json.dumps({"script": "paper1a/code/checks/replica_examples.py",
                                                   "arithmetic": "exact rationals", "examples": res}, indent=1)
                                       + "\n", newline="\n")
    for ex, Fs, FD in ((A, FA, FDA), (B, FB, FDB), (C, FC, FDC)):
        print(ex["name"], "V =", ex["V"], "p =", ex["p"], "F_k =", [str(f) for f in Fs], "F(D,p) =", FD,
              "coalitions checked:", sum(e["coalitions_checked"] for e in ex["per_k"]))
    print("all assertions hold")


if __name__ == "__main__":
    main()
