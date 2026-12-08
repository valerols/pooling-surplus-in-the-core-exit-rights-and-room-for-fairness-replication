"""Welfare: the limit game. Budget, best anchors, the maximizer of Phi and the welfare shares, by size and profile.

Deterministic: closed forms, linear programs (HiGHS) and one small convex program per cell (CLARABEL). No random
numbers. Cross-checks, each of which stops the run if it fails:
  * the reduced programs against programs over all 2^n groups, for n <= 10;
  * Fact L4 of the note (upper bound on the gain from the market split) and Fact L5 (closed form for two levels);
  * Fact L3 (the proved lower bound on every best anchor's payoffs) against the least payoff found by the programs.
What a failure would mean: an error in the symmetry reduction, or a false statement in Section 2 of the note.

Run from paper1a/code:  python checks/welfare_limit_game.py     (about two minutes)
Writes ../results/welfare-two-sided/limit_game.json and limit_game.txt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import welfare_common as C  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "welfare-two-sided"
TAUS = [1.0 / 16.0, 1.0]
PROFILES = ["two-equal", "two-skew", "three", "one-high"]
SIZES = [3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 48, 64, 96]
TOL = 1e-5


def brute(name, n, tau):
    levels, sizes = C.profile(name, n)
    w = C.weights_vector(levels, sizes)
    Mb, _ = C.mask_matrix(n)
    hv = C.h(np.arange(n + 1), tau)
    vS = hv[Mb.sum(axis=1).astype(int)]
    V = hv[n]
    p = V * w / w.sum()
    F, _ = C.lp_budget(Mb, vS, V, p)
    res = dict(F=F)
    if F < 1 - 1e-9:
        mins = []
        for i in range(n):
            c = np.zeros(n)
            c[i] = 1
            r = C.lp_anchor(Mb, vS, V, p, F, c)
            mins.append(None if r is None else r[i])
        res["anchor_min"] = min(m for m in mins if m is not None)
    x, st = C.phi_max_core(Mb, vS, V, w)
    res["gain"] = C.phi(x, w) - C.phi(np.full(n, V / n), w)
    return res


def main():
    rows, lines, worst = [], [], 0.0
    for tau in TAUS:
        for name in PROFILES:
            for n in SIZES:
                if name == "three" and n > 64:
                    continue
                s = C.limit_summary(name, n, tau)
                if n <= 10:
                    b = brute(name, n, tau)
                    d = abs(b["F"] - s["F"])
                    d = max(d, abs(b["gain"] - s["gain_market"]) / max(1.0, abs(s["gain_market"])))
                    if "anchor_min" in b and s["anchor_min_over_vbar"] is not None:
                        d = max(d, abs(b["anchor_min"] / s["vbar"] - s["anchor_min_over_vbar"]))
                    s["brute_force_max_discrepancy"] = d
                    worst = max(worst, d)
                    assert d < TOL, (name, n, tau, d, b, s)
                assert s["gain_market"] <= s["upper_L4"] + TOL, s
                if "gain_market_L5" in s:
                    assert abs(s["gain_market"] - s["gain_market_L5"]) < TOL, s
                if "L3_bound_min_over_vbar" in s and s["anchor_min_over_vbar"] is not None:
                    assert s["anchor_min_over_vbar"] >= s["L3_bound_min_over_vbar"] - 20 * TOL, s
                rows.append(s)
                f = lambda v: "   -   " if v is None else f"{v:7.4f}"
                lines.append(f"tau={tau:<6.4f} {name:9s} n={n:3d} F={s['F']:.5f} t={str(s['t_min']):>4s} nF={s['nF']:7.3f} "
                             f"min r*/vbar={f(s.get('anchor_min_over_vbar'))} L3 bound={f(s.get('L3_bound_min_over_vbar'))} "
                             f"n*share(x*)={s['n_share_market']:7.3f} const={s['limit_const_market']:7.3f} "
                             f"n*share(r*)={f(s.get('n_share_anchor'))} const={f(s.get('limit_const_anchor'))}")
                print(lines[-1], flush=True)
    lines.append(f"largest discrepancy against the programs over all groups (n <= 10): {worst:.2e}")
    print(lines[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "limit_game.json").write_text(json.dumps(rows, indent=1) + "\n")
    (OUT / "limit_game.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
