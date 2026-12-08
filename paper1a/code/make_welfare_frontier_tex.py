"""Write theory/welfare-frontier-data.tex and results/welfare-frontier/welfare_frontier.json: the best welfare that
stability allows at each share, in the three-member example of Remark 3(e) (rem:welfare-frontier(e)) (Figure
Figure 4 (fig:welfare-frontier)).

  python code/make_welfare_frontier_tex.py        (from paper1a, or from anywhere; under a second)

The game. Three members, v({3}) = v({1, 3}) = v({2, 3}) = 2, every other proper coalition worth zero, V = 6, needs
weights (1, 4, 1), so that the needs-based split is p = (1, 4, 1). Welfare is Phi(x) = -sum_i (x_i - p_i)^2, which is
highest at p.

What is computed, in exact rational arithmetic (fractions.Fraction), with no random draw and no solver:
  - for a share alpha in [0, 1), the set D_alpha of stable mixes of share alpha: the splits x = (1 - alpha) r + alpha p
    with r and x stable. Writing r = (x - alpha p)/(1 - alpha), both conditions are lower bounds on x(S) for every
    proper coalition S, so D_alpha = {x : x(N) = V, x(S) >= b_S(alpha)} with
    b_S(alpha) = max{v(S), alpha p(S) + (1 - alpha) v(S)};
  - the budget F, the largest alpha with D_alpha nonempty: D_alpha is nonempty exactly when its vertices (the feasible
    intersections of two tight constraints in the plane x(N) = V) exist. F is found by exact bisection to 2^-60,
    rounded to the nearest fraction with a denominator of at most 1000, and checked: D_F is nonempty and
    D_(F + 10^-9) is empty;
  - the frontier Phi-bar(alpha) = max{Phi(x) : x in D_alpha}, the squared distance from p to the polygon D_alpha. The
    nearest point lies in the relative interior of a face of the polygon (the polygon itself, an edge or a vertex),
    so it is the projection of p onto the affine hull of that face. Every set of at most two tight constraints is
    tried, its projection is kept when it is feasible, and the nearest kept point is the maximizer;
  - the closed form of the remark, Phi-bar = -3/2 on [0, 1/2] and -(2 alpha^2 - 2 alpha + 2) on [1/2, 4/5], is
    checked against the computation at every point of the grid, exactly.
The grid is alpha = k/200, k = 0, ..., 160, so it ends at F = 4/5. The data file writes the frontier as pgfplots
coordinates with four decimals (positions of the curve, not printed numbers) and the printed numbers as exact
fractions. The run is documented with runmeta.py in the record (key "run").
"""
from __future__ import annotations

import sys
from fractions import Fraction as Fr
from itertools import combinations
from pathlib import Path

CODE = Path(__file__).resolve().parent
PAPER = CODE.parent
sys.path.insert(0, str(CODE))
import runmeta  # noqa: E402

VERSION = 1
OUT_TEX = PAPER / "theory" / "welfare-frontier-data.tex"
OUT_JSON = PAPER / "results" / "welfare-frontier" / "welfare_frontier.json"

N = (0, 1, 2)
PROPER = [frozenset(c) for k in (1, 2) for c in combinations(N, k)]
V = Fr(6)
VALUE = {S: (Fr(2) if 2 in S else Fr(0)) for S in PROPER}
WEIGHTS = (Fr(1), Fr(4), Fr(1))
P = tuple(V * w / sum(WEIGHTS) for w in WEIGHTS)
GRID = [Fr(k, 200) for k in range(161)]


def tot(x, S):
    return sum(x[i] for i in S)


def bound(S, a):
    return max(VALUE[S], a * tot(P, S) + (1 - a) * VALUE[S])


def feasible(x, a):
    return sum(x) == V and all(tot(x, S) >= bound(S, a) for S in PROPER)


def phi(x):
    return -sum((xi - pi) ** 2 for xi, pi in zip(x, P))


def solve(rows, rhs):
    """Exact solution of a square linear system (Gauss-Jordan), or None if it is singular."""
    m = [list(r) + [b] for r, b in zip(rows, rhs)]
    k = len(m)
    for c in range(k):
        piv = next((r for r in range(c, k) if m[r][c] != 0), None)
        if piv is None:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(k):
            if r != c and m[r][c] != 0:
                f = m[r][c] / m[c][c]
                m[r] = [u - f * w for u, w in zip(m[r], m[c])]
    return [m[r][k] / m[r][r] for r in range(k)]


def project(active, a):
    """Projection of p onto {x(N) = V, x(S) = b_S for S in active}, by the Lagrange system."""
    cons = [((Fr(1),) * 3, V)] +[(tuple(Fr(1) if i in S else Fr(0) for i in N), bound(S, a)) for S in active]
    k = len(cons)
    rows, rhs = [], []
    for i in N:
        rows.append([Fr(1) if r == i else Fr(0) for r in N] + [-c[0][i] for c in cons])
        rhs.append(P[i])
    for c in cons:
        rows.append(list(c[0]) + [Fr(0)] * k)
        rhs.append(c[1])
    sol = solve(rows, rhs)
    return None if sol is None else tuple(sol[:3])


def frontier(a):
    """Phi-bar(a) and its maximizer, or None when D_a is empty."""
    best = None
    for k in (0, 1, 2):
        for active in combinations(PROPER, k):
            x = project(active, a)
            if x is not None and feasible(x, a) and (best is None or phi(x) > phi(best)):
                best = x
    return None if best is None else (phi(best), best)


def vertices(a):
    out = set()
    for S1, S2 in combinations(PROPER, 2):
        rows = [[Fr(1)] * 3, [Fr(1) if i in S1 else Fr(0) for i in N], [Fr(1) if i in S2 else Fr(0) for i in N]]
        x = solve(rows, [V, bound(S1, a), bound(S2, a)])
        if x is not None and feasible(tuple(x), a):
            out.add(tuple(x))
    return sorted(out)


def budget():
    """F: the largest share with D_alpha nonempty, by exact bisection, rounded to a fraction with a small
    denominator, and checked exactly on both sides."""
    lo, hi = Fr(0), Fr(1, 1)
    assert vertices(lo)
    for _ in range(60):
        mid = (lo + hi) / 2
        if vertices(mid):
            lo = mid
        else:
            hi = mid
    F = lo.limit_denominator(1000)
    assert vertices(F), "D_F is empty"
    assert not vertices(F + Fr(1, 10 ** 9)), "D_alpha is not empty above F"
    return F


def closed_form(a):
    return Fr(-3, 2) if a <= Fr(1, 2) else -(2 * a * a - 2 * a + 2)


def dec(q, d=4):
    s = f"{float(q):.{d}f}"
    return "0.0000" if s == "-0.0000" else s


def main():
    meta = runmeta.start(__file__, VERSION, settings={"arithmetic": "exact rationals (fractions.Fraction)",
                                                       "draws": "none", "grid": "alpha = k/200, k = 0..160"})
    assert P == (Fr(1), Fr(4), Fr(1))
    F = budget()
    assert F == Fr(4, 5)
    rows = []
    for a in GRID:
        val, x = frontier(a)
        assert val == closed_form(a), (a, val)
        rows.append({"alpha": str(a), "phi_bar": str(val), "maximizer": [str(t) for t in x]})
    flat_end = max(Fr(r["alpha"]) for r in rows if Fr(r["phi_bar"]) == Fr(-3, 2))
    assert flat_end == Fr(1, 2)
    vals = [Fr(r["phi_bar"]) for r in rows]
    assert all(u >= w for u, w in zip(vals, vals[1:]))
    end = vals[-1]
    assert end == Fr(-42, 25)
    xhat = tuple(Fr(t) for t in rows[0]["maximizer"])
    m = {"wfF": "4/5", "wfKink": "1/2", "wfFlat": "-3/2", "wfEnd": "-42/25",
         "wfFdec": dec(F, 1), "wfKinkdec": dec(Fr(1, 2), 1), "wfFlatdec": dec(Fr(-3, 2), 2), "wfEnddec": dec(end, 2),
         "wfCoords": " ".join(f"({dec(Fr(r['alpha']))},{dec(Fr(r['phi_bar']))})" for r in rows)}
    lines = ["% generated by code/make_welfare_frontier_tex.py from the exact computation recorded in "
             "results/welfare-frontier/welfare_frontier.json; do not edit",
             "% wf: the frontier of Remark rem:welfare-frontier(e) and Figure fig:welfare-frontier. wfCoords are "
             "positions of the curve (four decimals), not printed numbers"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    with open(OUT_TEX, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    meta = runmeta.finish(meta)
    rec = {"game": {"members": 3, "V": str(V), "values": {"".join(str(i + 1) for i in sorted(S)): str(VALUE[S])
                                                          for S in PROPER},
                    "needs_weights": [str(w) for w in WEIGHTS], "target": [str(t) for t in P],
                    "welfare": "Phi(x) = -sum_i (x_i - p_i)^2"},
           "budget": str(F), "core_vertices": [[str(t) for t in v] for v in vertices(Fr(0))],
           "core_maximizer": [str(t) for t in xhat], "flat_until": str(flat_end), "phi_bar_at_F": str(end),
           "frontier": rows,
           "checks": ["D_F nonempty and D_(F + 1e-9) empty", "Phi-bar equals the closed form of the remark at every "
                      "grid point", "Phi-bar nonincreasing on the grid", "flat exactly up to 1/2"],
           "outputs": [str(OUT_TEX.relative_to(PAPER)), str(OUT_JSON.relative_to(PAPER))],
           "run": runmeta.public(meta)}
    runmeta.write_json(OUT_JSON, rec)
    print(f"F = {F}, Phi-bar flat at -3/2 up to {flat_end}, Phi-bar(F) = {end}; wrote {OUT_TEX.name} and "
          f"{OUT_JSON.relative_to(PAPER)}")


if __name__ == "__main__":
    main()
