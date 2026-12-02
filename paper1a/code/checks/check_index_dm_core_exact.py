"""Index (note section 20): the Davis-Maschler reduced game at core points, as a candidate lower-bound mechanism.

Exact rational arithmetic only (fractions.Fraction). No LP or MILP solver, no floating point, no random draws.
F of reduced ventures (2 or 3 members) is computed from the duality formula. U~ is computed from exact core vertices.
Run from paper1a:  python code/checks/check_index_dm_core_exact.py
Runtime: a few seconds.

For each venture tested (the Proposition 6 venture; the three-member example of Section 3.1; the one-dimensional
I_low example of Section 15.1) and each core point x in {optimal anchor r, optimal mix s, the core vertices}, the
script builds the DM reduced game (M, v^x_M) for every M with 2 <= |M| <= n-1, with
  v^x_M(M) = v(N) - x(N\\M) = x(M),  v^x_M(S) = max_{T subset N\\M} [v(S u T) - x(T)].
It checks that the reduced core is nonempty and that x_M lies in it, then applies three target rules:
  restrict : p_M (admissible only if p(M) = x(M));
  prop     : p_M * x(M) / p(M) (the needs-based split recomputed in the reduced venture; needs p(M) > 0);
  shift    : p_M + (x(M) - p(M)) / |M| (admissible only if >= 0).
It computes F of every admissible reduced venture and compares it with F(v,p).
"""
import os
import sys
from fractions import Fraction as Fr
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_index_exact import F_duality, U_tilde, check, core_vertices, g, in_core  # noqa: E402


def reduced(v, n, x, M):
    N = frozenset(range(n)); M = sorted(M); idx = {i: k for k, i in enumerate(M)}; rest = sorted(N - set(M))
    w = {}
    for k in range(1, len(M)):
        for S in combinations(M, k):
            best = None
            for m in range(len(rest) + 1):
                for T in combinations(rest, m):
                    val = v.get(frozenset(S) | frozenset(T), Fr(0)) - sum(x[i] for i in T)
                    best = val if best is None else max(best, val)
            w[frozenset(idx[i] for i in S)] = best
    return w, sum(x[i] for i in M), [x[i] for i in M]


def targets(p, x, M):
    pM = [p[i] for i in M]; xM = sum(x[i] for i in M); pm = sum(pM); out = {}
    out["restrict"] = pM if pm == xM else None
    out["prop"] = [q * xM / pm for q in pM] if pm > 0 else None
    sh = [q + (xM - pm) / len(M) for q in pM]
    out["shift"] = sh if min(sh) >= 0 else None
    return out


def run(name, v, n, V, p, points):
    F0, _ = F_duality(v, p, n, V)
    U0, _ = U_tilde(core_vertices(v, n, V), p, n)
    print(f"\n=== {name}: F = {F0}, U~ = {U0}")
    summary = {}
    for xname, x in points.items():
        assert in_core(x, v, n, V), xname
        for k in range(2, n):
            for M in combinations(range(n), k):
                w, W, xM = reduced(v, n, x, M)
                vt = core_vertices(w, k, W)
                assert vt and in_core(xM, w, k, W), (xname, M)
                for rule, q in targets(p, x, M).items():
                    key = (xname, rule)
                    summary.setdefault(key, {"n_adm": 0, "n_tot": 0, "vals": []})
                    summary[key]["n_tot"] += 1
                    if q is None:
                        continue
                    Fr_, _ = F_duality(w, q, k, W)
                    summary[key]["n_adm"] += 1
                    summary[key]["vals"].append(("".join(str(i + 1) for i in M), Fr_))
    for (xname, rule), d in summary.items():
        vals = d["vals"]
        lo = min((f for _, f in vals), default=None)
        hi = max((f for _, f in vals), default=None)
        lo2 = min((f for m, f in vals if len(m) == 2), default=None)
        print(f"  x={xname:6s} rule={rule:8s} admissible {d['n_adm']}/{d['n_tot']}  min F_red={lo}  "
              f"min over pairs={lo2}  max F_red={hi}")
    return F0, U0, summary


V = Fr(1)
v4 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(1, 4): Fr(3, 5), g(2, 3, 4): Fr(1, 2)}
p4 = [Fr(55, 100), Fr(22, 100), Fr(22, 100), Fr(1, 100)]
pts4 = {"r*": [Fr(3, 7), Fr(6, 35), Fr(6, 35), Fr(8, 35)], "s*": [Fr(1, 2), Fr(1, 5), Fr(1, 5), Fr(1, 10)]}
for k, vx in enumerate(core_vertices(v4, 4, V)):
    pts4[f"vert{k}"] = list(vx)
F4, U4, S4 = run("Proposition 6 venture", v4, 4, V, p4, pts4)

v3 = {g(1, 2): Fr(3, 5), g(1, 3): Fr(3, 5), g(2, 3): Fr(3, 5)}
p3 = [Fr(3, 5), Fr(1, 5), Fr(1, 5)]
pts3 = {"r": [Fr(1, 5), Fr(2, 5), Fr(2, 5)], "s": [Fr(2, 5), Fr(3, 10), Fr(3, 10)]}
for k, vx in enumerate(core_vertices(v3, 3, V)):
    pts3[f"vert{k}"] = list(vx)
F3, U3, S3 = run("three-member example", v3, 3, V, p3, pts3)

vl = {g(1): Fr(3, 10), g(3): Fr(1, 5), g(1, 2): Fr(4, 5)}
pl = [Fr(1, 10), Fr(7, 10), Fr(1, 5)]
rl = [Fr(4, 5), Fr(0), Fr(1, 5)]
Fl0, _ = F_duality(vl, pl, 3, V)
sl = [(1 - Fl0) * rl[i] + Fl0 * pl[i] for i in range(3)]
ptsl = {"r": rl, "s": sl}
Fl, Ul, Sl = run("I_low one-dimensional example", vl, 3, V, pl, ptsl)

check("Prop. 6 baseline F = 10/17", F4 == Fr(10, 17))
check("three-member baseline F = 1/2", F3 == Fr(1, 2))
check("I_low example baseline F = 5/7, mix at x1 = 3/10", Fl == Fr(5, 7) and sl[0] == Fr(3, 10))


def holds(summary, F0, xname, rule, direction, pairs_only=False):
    vals = [f for m, f in summary[(xname, rule)]["vals"] if (len(m) == 2 or not pairs_only)]
    if not vals:
        return None
    if direction == "F>=all":
        return all(F0 >= f for f in vals)
    if direction == "F<=all":
        return all(F0 <= f for f in vals)
    if direction == "F>=min":
        return F0 >= min(vals)


print("\nConsistency inequalities for F (True = F satisfies it for that x and rule):")
for label, S, F0 in (("Prop6", S4, F4), ("3-member", S3, F3), ("I_low ex.", Sl, Fl)):
    for (xname, rule) in S:
        res = {d: holds(S, F0, xname, rule, d) for d in ("F>=all", "F<=all", "F>=min")}
        print(f"  {label:9s} x={xname:6s} rule={rule:8s} {res}")
print("all checks passed")
