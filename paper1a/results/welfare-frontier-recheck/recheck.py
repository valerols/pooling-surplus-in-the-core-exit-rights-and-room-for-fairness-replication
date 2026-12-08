"""recheck.py: independent recheck, by the independent checker, of a working note

Run from paper1a:   python results/welfare-frontier-recheck/recheck.py
Writes results/welfare-frontier-recheck/recheck.json. Master seed 20261202; generator
numpy.random.default_rng([20261202, family, k]) for game k of family 1 or 2. The example of the author's record is
regenerated from the author's documented generator, numpy.random.default_rng([20261203, 1]).

Everything that decides a sign is done in exact rational arithmetic (fractions.Fraction): the data of each game are
the exact rationals of the drawn doubles, p is formed exactly so that p(N) = V, the budget F and the frontier values
are exact optima, each certified by its Karush-Kuhn-Tucker conditions checked in exact arithmetic (feasibility,
stationarity, signs of the multipliers). Floating point (scipy HiGHS) is used only to guess the active set of a
linear program; the guess is then certified or rejected exactly.

Welfare functions: Phi_2(x) = -|x - p|^2 and Phi_1(x) = -max_i |x_i - p_i|, as in the note.
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog, minimize

MASTER = 20261202
OUT = Path(__file__).resolve().parent / "recheck.json"


def solve(M, b):
    """Solve M y = b exactly (M square, list of lists of Fractions). None if singular."""
    m = len(M)
    A = [list(M[i]) + [b[i]] for i in range(m)]
    for c in range(m):
        piv = next((r for r in range(c, m) if A[r][c] != 0), None)
        if piv is None:
            return None
        A[c], A[piv] = A[piv], A[c]
        inv = 1 / A[c][c]
        A[c] = [a * inv for a in A[c]]
        for r in range(m):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [a - f * bb for a, bb in zip(A[r], A[c])]
    return [A[i][m] for i in range(m)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def proper(n):
    return [S for k in range(1, n) for S in itertools.combinations(range(n), k)]


def ind(n, S):
    return [Q(1) if i in S else Q(0) for i in range(n)]


def game_market(rng, n, k):
    A = rng.uniform(0.0, 1.0, (k, n))
    v = {S: min(sum(Q(float(A[j, i])) for i in S) for j in range(k)) for S in proper(n)}
    V = min(sum(Q(float(A[j, i])) for i in range(n)) for j in range(k))
    w = [Q(float(t)) for t in rng.uniform(0.2, 1.0, n)]
    p = [V * wi / sum(w) for wi in w]
    return v, V, p


def game_scaled(rng, n):
    """v(S) = u_S x0(S) with u_S uniform on [0, 1]: x0 is in the core, the game is not totally balanced in general."""
    x0 = [Q(float(t)) for t in rng.uniform(0.0, 1.0, n)]
    v = {S: Q(float(rng.uniform(0.0, 1.0))) * sum(x0[i] for i in S) for S in proper(n)}
    V = sum(x0)
    w = [Q(float(t)) for t in rng.uniform(0.2, 1.0, n)]
    p = [V * wi / sum(w) for wi in w]
    return v, V, p


def lower(v, p, S, alpha):
    pS = sum(p[i] for i in S)
    return max(v[S], alpha * pS + (1 - alpha) * v[S])


def exact_lp(c, Aeq, beq, Aub, bub):
    """Min c.z s.t. Aeq z = beq, Aub z <= bub (all Fractions). Float HiGHS guesses the active set, which is then
    certified exactly (primal feasibility, dual feasibility, complementary slackness). Returns (value, z) or None."""
    f = lambda M: np.array([[float(a) for a in row] for row in M])
    res = linprog([float(t) for t in c], A_ub=f(Aub), b_ub=[float(t) for t in bub], A_eq=f(Aeq),
                  b_eq=[float(t) for t in beq], bounds=[(None, None)] * len(c), method="highs")
    if res.status != 0:
        return None
    zf = res.x
    slack = [float(b) - float(np.dot(f([row])[0], zf)) for row, b in zip(Aub, bub)]
    act = [i for i in sorted(range(len(Aub)), key=lambda i: slack[i]) if slack[i] < 1e-7]
    d = len(c)
    need = d - len(Aeq)
    marg = np.abs(res.ineqlin.marginals)
    P = [i for i in act if marg[i] > 1e-9]
    rest = [i for i in act if i not in P]

    def candidates():
        if len(P) <= need:
            for T in itertools.combinations(rest, need - len(P)):
                yield tuple(P) + T
        yield from itertools.combinations(act, need)

    for sub in candidates():
        M = [list(r) for r in Aeq] + [list(Aub[i]) for i in sub]
        z = solve(M, list(beq) + [bub[i] for i in sub])
        if z is None:
            continue
        if any(dot(row, z) > b for row, b in zip(Aub, bub)):
            continue
        MT = [[M[r][col] for r in range(d)] for col in range(d)]
        y = solve(MT, [-t for t in c])
        if y is None:
            continue
        mu = y[len(Aeq):]
        if all(m >= 0 for m in mu):
            return dot(c, z), z
    return None


def budget(v, V, p, n):
    """F = max alpha over D, exactly. Variables z = (x_1..x_n, alpha)."""
    Aub, bub = [], []
    for S in proper(n):
        a = ind(n, S)
        pS = sum(p[i] for i in S)
        Aub.append([-t for t in a] + [Q(0)]); bub.append(-v[S])
        Aub.append([-t for t in a] + [pS - v[S]]); bub.append(-v[S])
    Aub.append([Q(0)] * n + [Q(1)]); bub.append(Q(1))
    Aub.append([Q(0)] * n + [Q(-1)]); bub.append(Q(0))
    r = exact_lp([Q(0)] * n + [Q(-1)], [[Q(1)] * n + [Q(0)]], [V], Aub, bub)
    return None if r is None else (-r[0], r[1])


def W_linf(v, V, p, n, alpha):
    """Max -max_i |x_i - p_i| over D_alpha, exactly. Variables z = (x, s)."""
    Aub, bub = [], []
    for S in proper(n):
        Aub.append([-t for t in ind(n, S)] + [Q(0)]); bub.append(-lower(v, p, S, alpha))
    for i in range(n):
        e = [Q(0)] * (n + 1); e[i] = Q(1); e[n] = Q(-1); Aub.append(e); bub.append(p[i])
        e = [Q(0)] * (n + 1); e[i] = Q(-1); e[n] = Q(-1); Aub.append(e); bub.append(-p[i])
    r = exact_lp([Q(0)] * n + [Q(1)], [[Q(1)] * n + [Q(0)]], [V], Aub, bub)
    return None if r is None else (-r[0], r[1][:n])


def W_quad(v, V, p, n, alpha):
    """Max -|x - p|^2 over D_alpha, exactly: enumerate active sets by size, return the first that passes the exact KKT
    conditions (feasible projection, nonnegative multipliers); KKT is sufficient for this convex program."""
    Ss = proper(n)
    rows = [(ind(n, S), lower(v, p, S, alpha)) for S in Ss]
    A = np.array([[float(t) for t in a] for a, _ in rows]); b = np.array([float(t) for _, t in rows])
    pf = np.array([float(t) for t in p])
    hint = minimize(lambda x: ((x - pf) ** 2).sum(), pf * 0 + float(V) / n, jac=lambda x: 2 * (x - pf),
                    constraints=[dict(type="ineq", fun=lambda x: A @ x - b, jac=lambda x: A),
                                 dict(type="eq", fun=lambda x: x.sum() - float(V), jac=lambda x: np.ones(n))],
                    method="SLSQP", options=dict(ftol=1e-15, maxiter=1000)).x
    near = [i for i in np.argsort(A @ hint - b) if (A @ hint - b)[i] < 1e-6][:n + 4]
    hinted = [sub for k in range(0, n) for sub in itertools.combinations(sorted(int(i) for i in near), k)]
    full = (sub for k in range(0, n) for sub in itertools.combinations(range(len(rows)), k))
    for sub in itertools.chain(hinted, full):
        if True:
            M = [[Q(1)] * n] + [rows[i][0] for i in sub]
            c = [V] + [rows[i][1] for i in sub]
            G = [[dot(a, b) for b in M] for a in M]
            nu = solve(G, [ci - dot(a, p) for a, ci in zip(M, c)])
            if nu is None:
                continue
            x = [p[i] + sum(nu[j] * M[j][i] for j in range(len(M))) for i in range(n)]
            if any(dot(a, x) < b for a, b in rows):
                continue
            if all(t >= 0 for t in nu[1:]):
                return -sum((xi - pi) ** 2 for xi, pi in zip(x, p)), x
    return None


def in_D_direct(v, V, p, n, alpha, x):
    """Direct definition: x in C and, for alpha < 1, r = (x - alpha p)/(1 - alpha) in C; for alpha = 1, x = p."""
    inC = lambda y: sum(y) == V and all(sum(y[i] for i in S) >= v[S] for S in proper(n))
    if not inC(x):
        return False
    if alpha == 1:
        return list(x) == list(p)
    return inC([(xi - alpha * pi) / (1 - alpha) for xi, pi in zip(x, p)])


def analyse(v, V, p, n, grid=21, linf=True):
    bF = budget(v, V, p, n)
    if bF is None:
        return dict(status="budget not certified")
    F, zF = bF
    out = dict(F=F, F_float=float(F))
    out["budget_maximizer_direct"] = in_D_direct(v, V, p, n, F, zF[:n])
    if F == 0:
        out["status"] = "F = 0"
        return out
    alphas = [F * k / (grid - 1) for k in range(grid)]
    Wq, Wl, direct_ok, nested_ok = [], [], True, True
    for a in alphas:
        wq = W_quad(v, V, p, n, a)
        if wq is None:
            return dict(out, status="quadratic frontier not certified")
        Wq.append(wq[0])
        direct_ok &= in_D_direct(v, V, p, n, a, wq[1])
        nested_ok &= all(in_D_direct(v, V, p, n, b, wq[1]) for b in alphas if b < a)
        if linf:
            wl = W_linf(v, V, p, n, a)
            if wl is None:
                return dict(out, status="L-infinity frontier not certified")
            Wl.append(wl[0])
            direct_ok &= in_D_direct(v, V, p, n, a, wl[1])
    out.update(status="ok", direct_ok=direct_ok, nested_ok=nested_ok)
    for name, W in (("quad", Wq), ("linf", Wl)):
        if not W:
            continue
        inc = [W[k + 1] - W[k] for k in range(len(W) - 1)]
        sec = [W[k] - 2 * W[k + 1] + W[k + 2] for k in range(len(W) - 2)]
        out[name] = dict(W0=W[0], WF=W[-1], fall=W[0] - W[-1], max_increase=max(inc), max_second_difference=max(sec))
    return out


def fmt(x):
    return dict(exact=str(x), float=float(x)) if isinstance(x, Q) else x


def summarise(results):
    s = dict(games=len(results))
    ok = [r for r in results if r.get("status") == "ok"]
    s["status_counts"] = {k: sum(r.get("status") == k for r in results) for k in sorted({r.get("status") for r in results})}
    s["F_strictly_between_0_and_1"] = sum(0 < r["F"] < 1 for r in results if "F" in r)
    s["F_equal_1"] = sum(r["F"] == 1 for r in results if "F" in r)
    s["budget_maximizer_direct_failures"] = sum(not r["budget_maximizer_direct"] for r in results if "F" in r)
    s["direct_definition_failures"] = sum(not r["direct_ok"] for r in ok)
    s["nesting_failures"] = sum(not r["nested_ok"] for r in ok)
    for name in ("quad", "linf"):
        rs = [r[name] for r in ok if name in r]
        if not rs:
            continue
        s[name] = dict(
            games=len(rs),
            any_increase=sum(t["max_increase"] > 0 for t in rs),
            any_positive_second_difference=sum(t["max_second_difference"] > 0 for t in rs),
            strict_fall_WF_below_W0=sum(t["fall"] > 0 for t in rs),
            strict_fall_with_F_below_1=sum(t["fall"] > 0 for r, t in zip([r for r in ok if name in r], rs) if r["F"] < 1),
            smallest_positive_fall=fmt(min((t["fall"] for t in rs if t["fall"] > 0), default=None)),
            largest_fall=fmt(max((t["fall"] for t in rs), default=None)),
        )
    return s


def author_games():
    """Regenerate the author's 300 games from his documented generator (seed [20261203, 1]), exactly as rationals."""
    rng = np.random.default_rng([20261203, 1])
    games = []
    for g in range(300):
        n = int(rng.integers(3, 6))
        A = rng.uniform(0.0, 1.0, (3, n))
        w = rng.uniform(0.2, 1.0, n)
        v = {S: min(sum(Q(float(A[j, i])) for i in S) for j in range(3)) for S in proper(n)}
        V = min(sum(Q(float(A[j, i])) for i in range(n)) for j in range(3))
        Vf = float(min(A[j].sum() for j in range(3)))
        pf = Vf * w / w.sum()
        games.append(dict(n=n, v=v, V=V, Vf=Vf, pf=[float(t) for t in pf], w=[Q(float(t)) for t in w]))
    return games


def main():
    t0 = time.time()
    out = dict(script="results/welfare-frontier-recheck/recheck.py", master_seed=MASTER,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               arithmetic="exact rationals (fractions.Fraction); every optimum certified by exact KKT conditions")

    ag = author_games()
    res_a, example = [], None
    for k, g in enumerate(ag):
        n, v, V = g["n"], g["v"], g["V"]
        p = [V * wi / sum(g["w"]) for wi in g["w"]]
        r = analyse(v, V, p, n, grid=21, linf=True)
        r["index"] = k
        r["n"] = n
        res_a.append(r)
        print("author game", k, n, r.get("status"), round(time.time() - t0, 1), file=sys.stderr, flush=True)
        if example is None and n == 3 and r.get("status") == "ok" and 0 < r["F"] < 1 and r["quad"]["fall"] > 0:
            example = dict(index=k, v={"".join(str(i + 1) for i in S): fmt(v[S]) for S in proper(n)}, V=fmt(V),
                           p=[fmt(t) for t in p], F=fmt(r["F"]), W0=fmt(r["quad"]["W0"]), WF=fmt(r["quad"]["WF"]),
                           fall=fmt(r["quad"]["fall"]), relative_fall=float(r["quad"]["fall"] / -r["quad"]["W0"]),
                           author_p_float_sum_minus_V=float(Q(sum(Q(t) for t in g["pf"])) - V))
    out["author_game_set"] = summarise(res_a)
    out["author_game_set"]["strict_fall_by_name_F_in_(0,1)"] = {
        name: sum(1 for r in res_a if r.get("status") == "ok" and 0 < r["F"] < 1 and r[name]["fall"] > 0)
        for name in ("quad", "linf")}
    out["author_example_exact"] = example

    pr = {(0,): "0.549", (1,): "0.056", (2,): "0.243", (0, 1): "0.886", (0, 2): "0.875", (1, 2): "0.633"}
    v = {S: Q(t) for S, t in pr.items()}
    V = Q("1.278")
    p = [Q("0.496"), Q("0.523")]
    p.append(V - sum(p))
    r = analyse(v, V, p, 3, grid=5, linf=True)
    out["printed_example_three_decimals"] = dict(p3_used=str(p[2]), F=fmt(r["F"]), W0=fmt(r["quad"]["W0"]),
                                                 WF=fmt(r["quad"]["WF"]), fall=fmt(r["quad"]["fall"]),
                                                 linf_fall=fmt(r["linf"]["fall"]))

    v = {(0,): Q(0), (1,): Q(0), (2,): Q(2), (0, 1): Q(0), (0, 2): Q(2), (1, 2): Q(2)}
    V, p = Q(6), [Q(1), Q(4), Q(1)]
    hb = budget(v, V, p, 3)
    grid = [Q(k, 20) * hb[0] for k in range(21)]
    formula = lambda a: Q(-3, 2) if a <= Q(1, 2) else -(2 * a * a - 2 * a + 2)
    out["hand_example"] = dict(F=fmt(hb[0]), W0=fmt(W_quad(v, V, p, 3, Q(0))[0]), WF=fmt(W_quad(v, V, p, 3, hb[0])[0]),
                               WF_maximizer=[str(t) for t in W_quad(v, V, p, 3, hb[0])[1]],
                               formula_matches_on_21_point_grid=all(W_quad(v, V, p, 3, a)[0] == formula(a)
                                                                    for a in grid))

    own = {}
    for fam in (1, 2):
        res = []
        for k in range(150):
            rng = np.random.default_rng([MASTER, fam, k])
            n = 3 + k % 3
            v, V, p = game_market(rng, n, 2 + k % 3) if fam == 1 else game_scaled(rng, n)
            r = analyse(v, V, p, n, grid=11, linf=(n <= 4))
            r["n"] = n
            res.append(r)
            print("own game", fam, k, n, r.get("status"), round(time.time() - t0, 1), file=sys.stderr, flush=True)
        own["family_%d" % fam] = summarise(res)
    own["family_1"]["description"] = "v = min of 2 to 4 additive measures (nonempty core); n = 3, 4, 5"
    own["family_2"]["description"] = "v(S) = u_S x0(S), u_S uniform on [0, 1] (x0 in the core); n = 3, 4, 5"
    out["own_games"] = own
    out["seconds"] = round(time.time() - t0, 1)

    def conv(o):
        if isinstance(o, Q):
            return dict(exact=str(o), float=float(o))
        if isinstance(o, dict):
            return {str(k): conv(t) for k, t in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(t) for t in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o

    OUT.write_text(json.dumps(conv(out), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(conv(out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
