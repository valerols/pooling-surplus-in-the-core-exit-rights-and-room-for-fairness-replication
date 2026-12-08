"""Write theory/intro-example-data.tex and results/intro-example/intro_example.json: the two-market example of
Section 2.6 (sec:model:example) (Figure 2 (fig:intro-example)) and the symmetric three-member game considered beside the
characterization of Section 3.2 (sec:room:axioms).

  python code/make_intro_example.py        (from paper1a, or from anywhere; under a second)

The two-market game. Three members, two markets, price gap 1 in each. A coalition's value is the trade it can carry
out inside itself, v(S) = sum over markets of g_t min(supply in S, demand in S) (Lemma 1 (lem:value)). Market a: member 1
can sell 2 units, member 2 wants to buy 1. Market b: member 3 can sell 4 units, members 1 and 2 each want to buy 4.
Equal needs weights, so the target p is the equal split.

The symmetric game. Three members, v(i) = 0, v(ij) = 1/2, V = 1, needs weights (4, 1, 1).

What is computed, for each game, in exact rational arithmetic (fractions.Fraction), with no random draw:
  - v(S) for every coalition, V, the target p, the marginal contributions M_i = V - v(N - i) and Pi = sum M_i - V;
  - the core: its vertices in the plane x(N) = V, as the feasible intersection points of pairs of the constraints
    x(S) >= v(S), checked against every coalition;
  - for the two-market game, the market split x* of Equation 7 (eq:market) (the short side of each market keeps the gap), checked
    to be a dual-price split (dual feasible prices whose value of the grand coalition's resources equals V, which is
    optimal by weak duality) and to be stable;
  - the secession threshold of an anchor r by Theorem 5(a) (thm:band(a)), min{1, min over S with r(S) > p(S) of
    (r(S) - v(S)) / (r(S) - p(S))}, checked by testing the mix at the threshold against every coalition;
  - the budget F by an exact linear program: the variables (s_1, s_2, alpha) with s = (1 - alpha) r and
    s_3 = (1 - alpha) V - s_1 - s_2, the constraints s(S) >= (1 - alpha) v(S) (anchor stable) and
    s(S) + alpha p(S) >= v(S) (mix stable) for every proper coalition, and 0 <= alpha <= 1; every vertex of this
    polytope is enumerated (the feasible solutions of every triple of tight constraints) and F is the largest alpha;
  - F again by the duality formula of Theorem 1 (thm:duality), over every minimal balanced collection of proper
    coalitions (enumerated: every family whose balancing weights are unique and positive), and by the closed form for
    three members of Theorem 1(c) (thm:duality(c)); the three must agree. The binding collections are recorded;
  - the set of best anchors {r in C : (1 - F) r + F p in C}, by its vertices, and the mix at a best anchor;
  - L = |p - x*|_1, far(p, C) = max over the core of |p - x|_1 (attained at a vertex), 2 Pi / L, 2 Pi / far and the
    ratios F L / (2 Pi) and F far / (2 Pi) of Theorem 4(b) (thm:pivot(b));
  - for the symmetric game, the Shapley value (all orders), the equal split, and the nucleolus's first step: the
    stable splits that maximize the smallest excess over proper coalitions (vertex enumeration of that program); a
    unique maximizer is the nucleolus.

Printed numbers are exact fractions, written with a slash as the paper's prose writes them. Picture coordinates are barycentric weights (x_1, x_2, x_3) written with four
decimals; they are positions in the triangle, not printed numbers. The run is documented with runmeta.py in the
record (key "run").
"""
from __future__ import annotations

import sys
from fractions import Fraction as Fr
from itertools import combinations, permutations
from pathlib import Path

CODE = Path(__file__).resolve().parent
PAPER = CODE.parent
sys.path.insert(0, str(CODE))
import runmeta  # noqa: E402

VERSION = 1
OUT_TEX = PAPER / "theory" / "intro-example-data.tex"
OUT_JSON = PAPER / "results" / "intro-example" / "intro_example.json"

N = (0, 1, 2)
COALITIONS = [frozenset(c) for k in (1, 2, 3) for c in combinations(N, k)]
PROPER = [S for S in COALITIONS if len(S) < len(N)]

MARKETS = {"a": {"gap": Fr(1), "z": [Fr(2), Fr(-1), Fr(0)]},
           "b": {"gap": Fr(1), "z": [Fr(-4), Fr(-4), Fr(4)]}}
TM_WEIGHTS = [Fr(1), Fr(1), Fr(1)]
SYM_WEIGHTS = [Fr(4), Fr(1), Fr(1)]


def name(S):
    return "".join(str(i + 1) for i in sorted(S))


def tot(x, S):
    return sum((x[i] for i in S), Fr(0))


def two_market_value(S):
    """Lemma 1 (lem:value) without storage: v(S) = sum_t g_t min(Z+_t(S), Z-_t(S))."""
    val = Fr(0)
    for m in MARKETS.values():
        sup = sum((max(m["z"][i], 0) for i in S), Fr(0))
        dem = sum((max(-m["z"][i], 0) for i in S), Fr(0))
        val += m["gap"] * min(sup, dem)
    return val


def market_split():
    """Eq:market: the short side of each market keeps the whole gap. Returns x* and the per-market unit prices
    (price of a unit of supply, price of a unit of demand), which are dual prices of the grand coalition's program."""
    x = [Fr(0)] * 3
    prices = {}
    for t, m in MARKETS.items():
        sup = sum((max(z, 0) for z in m["z"]), Fr(0))
        dem = sum((max(-z, 0) for z in m["z"]), Fr(0))
        assert sup != dem, "a balanced market: the internal price is not fixed"
        ps, pd = (m["gap"], Fr(0)) if dem > sup else (Fr(0), m["gap"])
        prices[t] = {"state": "short" if dem > sup else "long", "supply_unit": ps, "demand_unit": pd,
                     "supply": sup, "demand": dem, "excess": abs(sup - dem)}
        for i, z in enumerate(m["z"]):
            x[i] += ps * max(z, 0) + pd * max(-z, 0)
    return x, prices


def pivotal_by_market():
    """Eq:Pi: in each market the members of the long side are pivotal by (|z_it| - e_t)^+, times the gap."""
    out = {}
    for t, m in MARKETS.items():
        sup = sum((max(z, 0) for z in m["z"]), Fr(0))
        dem = sum((max(-z, 0) for z in m["z"]), Fr(0))
        e = abs(sup - dem)
        long_side = [i for i, z in enumerate(m["z"]) if (z > 0 if sup > dem else z < 0)]
        out[t] = {i: m["gap"] * max(abs(m["z"][i]) - e, Fr(0)) for i in long_side}
    return out


def solve(A, b):
    """Exact Gaussian elimination for a square system; None if singular."""
    n = len(A)
    M = [list(map(Fr, A[i])) + [Fr(b[i])] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * bb for a, bb in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def rank(rows):
    M = [list(map(Fr, r)) for r in rows]
    rk, cols = 0, len(M[0]) if M else 0
    for c in range(cols):
        piv = next((r for r in range(rk, len(M)) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        for r in range(len(M)):
            if r != rk and M[r][c] != 0:
                f = M[r][c] / M[rk][c]
                M[r] = [a - f * bb for a, bb in zip(M[r], M[rk])]
        rk += 1
    return rk


class Game:
    def __init__(self, label, v, weights):
        self.label, self.v = label, v
        self.V = v[frozenset(N)]
        W = sum(weights)
        self.weights = weights
        self.p = [self.V * w / W for w in weights]
        self.M = [self.V - v[frozenset(N) - {i}] for i in N]
        self.Pi = sum(self.M) - self.V

    def stable(self, x):
        return tot(x, N) == self.V and all(tot(x, S) >= self.v[S] for S in PROPER)

    def core_vertices(self):
        """Vertices of the core in the plane x(N) = V: coordinates (x_1, x_2), x_3 = V - x_1 - x_2."""
        cons = []
        for S in PROPER:
            a1 = Fr(1 if 0 in S else 0) - Fr(1 if 2 in S else 0)
            a2 = Fr(1 if 1 in S else 0) - Fr(1 if 2 in S else 0)
            c = self.v[S] - (self.V if 2 in S else 0)
            cons.append((a1, a2, c))
        pts = set()
        for (a1, b1, c1), (a2, b2, c2) in combinations(cons, 2):
            det = a1 * b2 - a2 * b1
            if det == 0:
                continue
            y = ((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det)
            x = [y[0], y[1], self.V - y[0] - y[1]]
            if self.stable(x):
                pts.add(tuple(x))
        return sorted(pts)

    def threshold(self, r):
        """Theorem 5(a) (thm:band(a)), checked by testing the mix at the threshold against every coalition."""
        assert self.stable(r)
        cand = [Fr(1)] + [(tot(r, S) - self.v[S]) / (tot(r, S) - tot(self.p, S))
                          for S in PROPER if tot(r, S) > tot(self.p, S)]
        a = min(cand)
        assert self.stable(self.mix(r, a))
        return a

    def mix(self, r, a):
        return [(1 - a) * ri + a * pi for ri, pi in zip(r, self.p)]

    def budget_lp(self):
        """Exact LP by vertex enumeration in (s_1, s_2, alpha). Each constraint: c . (s1, s2, alpha) >= d."""
        V, p, v = self.V, self.p, self.v
        cons = []
        for S in PROPER:
            k3 = 1 if 2 in S else 0
            cs1 = Fr(1 if 0 in S else 0) - k3
            cs2 = Fr(1 if 1 in S else 0) - k3
            ca, c0 = -Fr(k3) * V, Fr(k3) * V
            cons.append(((cs1, cs2, ca + v[S]), v[S] - c0))
            cons.append(((cs1, cs2, ca + tot(p, S)), v[S] - c0))
        cons.append(((Fr(0), Fr(0), Fr(1)), Fr(0)))
        cons.append(((Fr(0), Fr(0), Fr(-1)), Fr(-1)))
        verts = set()
        for tri in combinations(cons, 3):
            sol = solve([c for c, _ in tri], [d for _, d in tri])
            if sol is None:
                continue
            if all(sum(ci * si for ci, si in zip(c, sol)) >= d for c, d in cons):
                verts.add(tuple(sol))
        best = max(a for _, _, a in verts)
        anchors = []
        for s1, s2, a in verts:
            if a == best and a < 1:
                s = [s1, s2, (1 - a) * V - s1 - s2]
                anchors.append([si / (1 - a) for si in s])
        return best, len(verts), anchors

    def minimal_balanced(self):
        """Every family of proper coalitions whose balancing weights are unique and positive."""
        out = []
        for k in range(1, len(PROPER) + 1):
            for fam in combinations(PROPER, k):
                rows = [[Fr(1 if i in S else 0) for S in fam] for i in N]
                if rank(rows) < k:
                    continue
                sel = None
                for idx in combinations(range(3), k):
                    sub = [rows[i] for i in idx]
                    if rank(sub) == k:
                        sel = idx
                        break
                lam = solve([rows[i] for i in sel], [1] * k)
                if lam is None or any(l <= 0 for l in lam):
                    continue
                if all(sum(r[j] * lam[j] for j in range(k)) == 1 for r in rows):
                    out.append(list(zip(fam, lam)))
        return out

    def duality(self):
        rows = []
        for coll in self.minimal_balanced():
            E = self.V - sum(l * self.v[S] for S, l in coll)
            D = sum(l * max(tot(self.p, S) - self.v[S], Fr(0)) for S, l in coll)
            rows.append({"collection": [[name(S), str(l)] for S, l in coll], "E": E, "D": D,
                         "ratio": (E / D) if D > 0 else None})
        F = min([Fr(1)] + [r["ratio"] for r in rows if r["ratio"] is not None])
        binding = [r for r in rows if r["ratio"] == F] if F < 1 else []
        return F, rows, binding

    def closed_form_three(self):
        """Theorem 1(c) (thm:duality(c))."""
        V, p, v = self.V, self.p, self.v
        U = self.single_coalition_bound()
        terms = [U]
        d1 = sum(max(p[i] - v[frozenset({i})], Fr(0)) for i in N)
        if d1 > 0:
            terms.append((V - sum(v[frozenset({i})] for i in N)) / d1)
        pairs = [S for S in PROPER if len(S) == 2]
        d2 = sum(max(tot(p, S) - v[S], Fr(0)) for S in pairs)
        if d2 > 0:
            terms.append((2 * V - sum(v[S] for S in pairs)) / d2)
        return min(terms)

    def single_coalition_bound(self):
        """Eq:U."""
        cand = [Fr(1)]
        for Q in PROPER:
            MQ = self.V - self.v[frozenset(N) - Q]
            if tot(self.p, Q) > MQ:
                cand.append((MQ - self.v[Q]) / (tot(self.p, Q) - self.v[Q]))
        return min(cand)

    def best_anchor_set(self, F):
        """Vertices of {r in C : (1 - F) r + F p in C} in the plane r(N) = V."""
        cons = []
        for S in PROPER:
            a1 = Fr(1 if 0 in S else 0) - Fr(1 if 2 in S else 0)
            a2 = Fr(1 if 1 in S else 0) - Fr(1 if 2 in S else 0)
            c = self.v[S] - (self.V if 2 in S else 0)
            cons.append((a1, a2, c))
            cons.append(((1 - F) * a1, (1 - F) * a2, self.v[S] - F * tot(self.p, S) - (1 - F) * (self.V if 2 in S else 0)))
        pts = set()
        for (a1, b1, c1), (a2, b2, c2) in combinations(cons, 2):
            det = a1 * b2 - a2 * b1
            if det == 0:
                continue
            y = ((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det)
            if all(a * y[0] + b * y[1] >= c for a, b, c in cons):
                pts.add((y[0], y[1], self.V - y[0] - y[1]))
        return sorted(pts)

    def far(self, verts):
        return max(sum(abs(pi - xi) for pi, xi in zip(self.p, x)) for x in verts)

    def shapley(self):
        phi = [Fr(0)] * 3
        orders = list(permutations(N))
        for o in orders:
            S = set()
            for i in o:
                before = self.v[frozenset(S)] if S else Fr(0)
                S.add(i)
                phi[i] += self.v[frozenset(S)] - before
        return [f / len(orders) for f in phi]

    def max_min_excess(self):
        """Max t s.t. x(S) - v(S) >= t for every proper S, x(N) = V: vertex enumeration in (x_1, x_2, t)."""
        cons = []
        for S in PROPER:
            k3 = 1 if 2 in S else 0
            a1 = Fr(1 if 0 in S else 0) - k3
            a2 = Fr(1 if 1 in S else 0) - k3
            cons.append(((a1, a2, Fr(-1)), self.v[S] - k3 * self.V))
        verts = set()
        for tri in combinations(cons, 3):
            sol = solve([c for c, _ in tri], [d for _, d in tri])
            if sol is None:
                continue
            if all(sum(ci * si for ci, si in zip(c, sol)) >= d for c, d in cons):
                verts.add(tuple(sol))
        t = max(s[2] for s in verts)
        top = [(s[0], s[1], self.V - s[0] - s[1]) for s in verts if s[2] == t]
        return t, top


def frs(x):
    return [str(t) for t in x]


def tex_fr(q):
    q = Fr(q)
    if q.denominator == 1:
        return str(q.numerator)
    s = "-" if q < 0 else ""
    return f"{s}{abs(q.numerator)}/{q.denominator}"


def tex_vec(x):
    return "(" + ", ".join(tex_fr(t) for t in x) + ")"


def bary(x):
    return ",".join(f"{k}={float(t):.4f}" for k, t in zip("ABC", x))


def main():
    meta = runmeta.start(__file__, VERSION, settings={"arithmetic": "exact rationals (fractions.Fraction)",
                                                       "draws": "none", "programs": "vertex enumeration, exact"})
    vt = {S: two_market_value(S) for S in COALITIONS}
    g = Game("two-market", vt, TM_WEIGHTS)
    one, two, three = (frozenset({i}) for i in N)
    v12, v13, v23 = vt[frozenset({0, 1})], vt[frozenset({0, 2})], vt[frozenset({1, 2})]
    assert all(vt[frozenset({i})] == 0 for i in N)
    assert g.V == 5 and v12 == 1 and v13 == 4 and v23 == 4
    xs, prices = market_split()
    assert sum(xs) == g.V and g.stable(xs)
    for t, m in MARKETS.items():
        q = prices[t]
        assert q["supply_unit"] >= 0 and q["demand_unit"] >= 0 and q["supply_unit"] + q["demand_unit"] >= m["gap"]
    dual_value = sum(prices[t]["supply_unit"] * prices[t]["supply"] + prices[t]["demand_unit"] * prices[t]["demand"]
                     for t in MARKETS)
    assert dual_value == g.V, "the prices are not optimal for the grand coalition"
    assert xs == [0, 1, 4]
    verts = g.core_vertices()
    assert set(verts) == {(1, 1, 3), (0, 1, 4), (1, 0, 4)}
    assert g.M == [1, 1, 4] and g.Pi == 1
    grid = [Fr(k, 12) * g.V for k in range(13)]
    for a in grid:
        for b in grid:
            x = [a, b, g.V - a - b]
            if x[2] < 0:
                continue
            assert g.stable(x) == all(0 <= xi <= Mi for xi, Mi in zip(x, g.M))
    thr_xs = g.threshold(xs)
    F_lp, nverts, anchors_lp = g.budget_lp()
    F_dual, dual_rows, binding = g.duality()
    F_cf = g.closed_form_three()
    U = g.single_coalition_bound()
    assert F_lp == F_dual == F_cf == Fr(3, 7)
    F = F_lp
    best = g.best_anchor_set(F)
    assert len(best) == 1, "the best anchor is not unique"
    rstar = list(best[0])
    assert all(list(a) == rstar for a in anchors_lp)
    assert g.threshold(rstar) == F
    mix = g.mix(rstar, F)
    assert g.stable(mix) and mix == [1, 1, 3]
    assert len(binding) == 1
    bind = binding[0]
    assert sorted(c for c, _ in bind["collection"]) == ["12", "13", "23"]
    assert all(w == "1/2" for _, w in bind["collection"])
    for c, _ in bind["collection"]:
        S = frozenset(int(ch) - 1 for ch in c)
        assert tot(mix, S) == vt[S] + F * max(tot(g.p, S) - vt[S], Fr(0))
    L = sum(abs(pi - xi) for pi, xi in zip(g.p, xs))
    far = g.far(verts)
    piv = pivotal_by_market()
    pi_from = {i: sum(piv[t].get(i, Fr(0)) for t in piv) for i in N}
    assert sum(pi_from.values()) == g.Pi and pi_from == {0: 1, 1: 0, 2: 0}
    assert [g.M[i] - xs[i] for i in N] == [1, 0, 0]
    assert L == Fr(14, 3) and 2 * g.Pi / L == F and F * L / (2 * g.Pi) == 1 and far == L
    assert xs[1] == g.M[1] and g.p[1] > g.M[1] and thr_xs == 0
    line1 = [(g.M[0], g.V - g.M[0], Fr(0)), (g.M[0], Fr(0), g.V - g.M[0])]
    line2 = [(g.V - g.M[1], g.M[1], Fr(0)), (Fr(0), g.M[1], g.V - g.M[1])]
    meet = (g.M[0], g.M[1], g.V - g.M[0] - g.M[1])
    assert list(meet) == mix

    vs = {S: (Fr(0) if len(S) == 1 else Fr(1, 2) if len(S) == 2 else Fr(1)) for S in COALITIONS}
    h = Game("symmetric", vs, SYM_WEIGHTS)
    assert h.p == [Fr(2, 3), Fr(1, 6), Fr(1, 6)] and h.M == [Fr(1, 2)] * 3 and h.Pi == Fr(1, 2)
    hverts = h.core_vertices()
    sh = h.shapley()
    eq = [h.V / 3] * 3
    t_nu, top = h.max_min_excess()
    assert len(top) == 1, "the max-min excess program has several solutions"
    nu = list(top[0])
    assert sh == eq == nu == [Fr(1, 3)] * 3
    thr_sym = h.threshold(sh)
    hF_lp, hnverts, hanchors = h.budget_lp()
    hF_dual, hrows, hbinding = h.duality()
    hF_cf = h.closed_form_three()
    assert hF_lp == hF_dual == hF_cf == Fr(3, 4) and thr_sym == Fr(1, 2)
    hbest = h.best_anchor_set(hF_lp)
    assert [list(b) for b in hbest] == [[0, Fr(1, 2), Fr(1, 2)]]
    hfar = h.far(hverts)
    assert hfar == Fr(4, 3) and 2 * h.Pi / hfar == hF_lp
    assert sorted(sorted(c for c, _ in b["collection"]) for b in hbinding) == [["1", "23"], ["12", "13", "23"]]
    hL_eq = sum(abs(pi - xi) for pi, xi in zip(h.p, sh))

    m = {}
    za, zb = MARKETS["a"]["z"], MARKETS["b"]["z"]
    m["tmxGap"] = tex_fr(MARKETS["a"]["gap"])
    assert MARKETS["a"]["gap"] == MARKETS["b"]["gap"]
    m["tmxSellA"] = tex_fr(za[0])
    m["tmxBuyA"] = tex_fr(-za[1])
    m["tmxSellB"] = tex_fr(zb[2])
    assert zb[0] == zb[1]
    m["tmxBuyB"] = tex_fr(-zb[0])
    m["tmxV"] = tex_fr(g.V)
    m["tmxVtwelve"] = tex_fr(v12)
    assert v13 == v23
    m["tmxVpair"] = tex_fr(v13)
    m["tmxPone"] = tex_fr(g.p[0])
    m["tmxP"] = tex_vec(g.p)
    m["tmxXstar"] = tex_vec(xs)
    m["tmxXstarTwo"] = tex_fr(xs[1])
    m["tmxXstarThree"] = tex_fr(xs[2])
    m["tmxMone"] = tex_fr(g.M[0])
    assert g.M[0] == g.M[1]
    m["tmxMthree"] = tex_fr(g.M[2])
    m["tmxM"] = tex_vec(g.M)
    m["tmxCoreLow"] = tex_fr(g.V - g.M[0] - g.M[1])
    m["tmxThrXstar"] = tex_fr(thr_xs)
    m["tmxF"] = tex_fr(F)
    m["tmxRstar"] = tex_vec(rstar)
    m["tmxMix"] = tex_vec(mix)
    m["tmxMixThree"] = tex_fr(mix[2])
    m["tmxLambda"] = tex_fr(Fr(bind["collection"][0][1]))
    m["tmxE"] = tex_fr(bind["E"])
    m["tmxD"] = tex_fr(bind["D"])
    m["tmxU"] = tex_fr(U)
    m["tmxPi"] = tex_fr(g.Pi)
    m["tmxL"] = tex_fr(L)
    m["tmxBound"] = tex_fr(2 * g.Pi / L)
    excess = [max(pi - Mi, Fr(0)) for pi, Mi in zip(g.p, g.M)]
    assert excess[0] == excess[1] > 0 and excess[2] == 0
    assert g.Pi / (g.Pi + sum(excess)) == F, "the last ratio of thm:duality(c) is not the budget"
    m["tmxExcess"] = tex_fr(excess[0])
    m["tmxExcessSum"] = tex_fr(sum(excess))
    m["tmxRatio"] = tex_fr(F * L / (2 * g.Pi))
    for key, pt in [("Xs", xs), ("P", g.p), ("R", rstar), ("Mix", mix),
                    ("Ca", verts[0]), ("Cb", verts[1]), ("Cc", verts[2]),
                    ("LoneA", line1[0]), ("LoneB", line1[1]), ("LtwoA", line2[0]), ("LtwoB", line2[1])]:
        m[f"tmxc{key}"] = bary(pt)
    m["smxVpair"] = tex_fr(vs[frozenset({0, 1})])
    m["smxP"] = tex_vec(h.p)
    m["smxShapley"] = tex_vec(sh)
    m["smxThr"] = tex_fr(thr_sym)
    m["smxF"] = tex_fr(hF_lp)
    m["smxRstar"] = tex_vec(hbest[0])
    m["smxPi"] = tex_fr(h.Pi)
    m["smxFar"] = tex_fr(hfar)
    m["smxBound"] = tex_fr(2 * h.Pi / hfar)

    lines = ["% generated by code/make_intro_example.py from the exact computation recorded in "
             "results/intro-example/intro_example.json; do not edit",
             "% tmx: the two-market example of Section sec:model:example and Figure fig:intro-example; smx: the "
             "symmetric game (computed, not printed)",
             "% tmxc...: barycentric weights (x_1, x_2, x_3) of points of the figure, positions and not printed numbers"]
    lines += [f"\\newcommand{{\\{k}}}{{{val}}}" for k, val in m.items()]
    with open(OUT_TEX, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    def game_record(gm, verts_, F_, nv, rows_, bind_, Fcf, Ubound, best_):
        return {"values": {name(S): str(gm.v[S]) for S in COALITIONS}, "V": str(gm.V),
                "needs_weights": frs(gm.weights), "target_p": frs(gm.p), "M": frs(gm.M), "Pi": str(gm.Pi),
                "core_vertices": [frs(x) for x in verts_], "F": str(F_), "F_lp_vertices_enumerated": nv,
                "F_closed_form_three_members": str(Fcf), "single_coalition_bound_U": str(Ubound),
                "best_anchors": [frs(b) for b in best_],
                "minimal_balanced_collections": [{**r, "E": str(r["E"]), "D": str(r["D"]),
                                                  "ratio": None if r["ratio"] is None else str(r["ratio"])}
                                                 for r in rows_],
                "binding_collections": [r["collection"] for r in bind_],
                "far_p_core_l1": str(gm.far(verts_)), "two_Pi_over_far": str(2 * gm.Pi / gm.far(verts_))}

    record = {"what": "The two-market example of Section sec:model:example (Figure fig:intro-example), and the "
                      "symmetric game considered for Section sec:room:axioms",
              "words": "every number exact (rational arithmetic): values, core vertices, thresholds, budgets (exact "
                       "program by vertex enumeration, the duality formula over every minimal balanced collection, "
                       "and the closed form for three members, all equal), M, Pi, L and far",
              "two_market": {"markets": {t: {"gap": str(mk["gap"]), "positions": frs(mk["z"]),
                                             **{k: (str(val) if isinstance(val, Fr) else val)
                                                for k, val in prices[t].items()}}
                                         for t, mk in MARKETS.items()},
                             **game_record(g, verts, F, nverts, dual_rows, binding, F_cf, U, best),
                             "market_split_x_star": frs(xs), "threshold_of_x_star": str(thr_xs),
                             "mix_at_best_anchor": frs(mix), "L": str(L), "two_Pi_over_L": str(2 * g.Pi / L),
                             "F_L_over_two_Pi": str(F * L / (2 * g.Pi)),
                             "excess_claims_over_caps": frs([max(pi - Mi, Fr(0)) for pi, Mi in zip(g.p, g.M)]),
                             "box_bound_Pi_over_Pi_plus_excess":
                                 str(g.Pi / (g.Pi + sum(max(pi - Mi, Fr(0)) for pi, Mi in zip(g.p, g.M)))),
                             "pivotal_by_market": {t: {str(i + 1): str(val) for i, val in d.items()}
                                                   for t, d in piv.items()},
                             "Pi_by_member_M_minus_x_star": [str(g.M[i] - xs[i]) for i in N],
                             "binding_lines": {"x_1 = M_1": [frs(pt) for pt in line1],
                                               "x_2 = M_2": [frs(pt) for pt in line2]}},
              "symmetric": {**game_record(h, hverts, hF_lp, hnverts, hrows, hbinding, hF_cf,
                                          h.single_coalition_bound(), hbest),
                            "shapley": frs(sh), "equal_split": frs(eq),
                            "max_min_excess": str(t_nu), "nucleolus": frs(nu),
                            "threshold_of_shapley": str(thr_sym), "l1_p_to_shapley": str(hL_eq),
                            "in_paper": "no (Figure fig:competitors already shows "
                                        "a fixed anchor, the nucleolus, stopping short of the budget, and the "
                                        "two-market example shows the market split at a zero threshold)"},
              "checks": ["v(S) from Lemma lem:value matches the stated values", "x* stable, its prices dual feasible "
                         "with value V", "core vertices against every coalition", "core equals the box x <= M, "
                         "x >= 0 on a grid of 91 splits", "each threshold: the mix at it is stable",
                         "F by the exact program = F by duality = F by the closed form",
                         "best anchor unique (vertices of the set of best anchors)",
                         "binding collection receives v(S) + F (p(S) - v(S))^+ at the mix",
                         "Pi from eq:Pi by market equals sum M - V", "F L / (2 Pi) = 1, far = L",
                         "Pi / (Pi + sum (p_i - M_i)^+) equals F (Theorem thm:duality(c), Proposition prop:box-bound)",
                         "symmetric game: Shapley = equal split = unique max-min-excess split"],
              "outputs": [str(OUT_TEX.relative_to(PAPER)), str(OUT_JSON.relative_to(PAPER))]}
    record["run"] = runmeta.public(runmeta.finish(meta))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    runmeta.write_json(OUT_JSON, record)
    print("two-market: V =", g.V, "x* =", frs(xs), "threshold(x*) =", thr_xs, "F =", F, "r* =", frs(rstar),
          "mix =", frs(mix), "Pi =", g.Pi, "L =", L, "FL/2Pi =", F * L / (2 * g.Pi), "U =", U)
    print("symmetric: Shapley =", frs(sh), "threshold =", thr_sym, "F =", hF_lp, "r* =", frs(hbest[0]),
          "far =", hfar, "2Pi/far =", 2 * h.Pi / hfar)


if __name__ == "__main__":
    main()
