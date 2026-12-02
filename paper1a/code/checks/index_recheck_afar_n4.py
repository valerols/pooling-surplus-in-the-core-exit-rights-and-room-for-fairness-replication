"""index_recheck_afar_n4.py: independent check of a working note, Lemma E, step (E6).

The independent check found that the counterexample of (E6) (the farthest-anchor index A_far violates core monotonicity N4) uses the
tie rule of A_far: in the raised venture two vertices tie as farthest from p, with thresholds 0 and 33/62, and the
violation appears only under the rule "largest threshold among tied farthest vertices". This script searches for a
counterexample that holds under every tie rule: the smallest threshold among the farthest vertices of the raised
venture exceeds the largest threshold among the farthest vertices of the original one, so whichever farthest vertex a
rule selects in each venture, the index rises. It re-checks the instance with code that does not use the menu library.
It also reports how many violations it saw with a unique farthest vertex in both ventures (an observation only).

Search: three-member ventures from index_push_lib.random_venture and random_target; the raised venture v' >= v pointwise
(same V) is built as in index_menu_axioms.raise_values (values moved toward a core point, so C(v') is nonempty). An instance
is kept when min over the farthest vertices of v' of the threshold > max over the farthest vertices of v.
Independent re-check (no menu-library code): vertices by Cramer's rule over all pairs of the six coalition constraints,
l1 distances, the farthest vertices, thresholds by the ratio test written out again, v' >= v pointwise.
Exact rational arithmetic throughout (fractions.Fraction); the float screen of the vertex enumeration in the search is
confirmed exactly and is not used by the re-check.
Run from the Research root:  python3 paper1a/code/checks/index_recheck_afar_n4.py
Master seed 20261110 (one stream). Deterministic, not resumable; under a minute.
"""
import os, sys, json, random
from fractions import Fraction as Fr
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import Venture, core_vertices_fast, alpha_bar, random_venture, random_target, vsum  # noqa

SEED = 20261110
FAILS = []


def check(label, ok):
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        FAILS.append(label)


def raise_values(rng, ven, verts):
    n = ven.n
    c = tuple(sum(x[i] for x in verts) / len(verts) for i in range(n))
    v = dict(ven.v)
    for S in ven.groups:
        if rng.random() < 0.4:
            th = Fr(rng.choice([1, 2, 3, 4]), 4)
            v[S] = ven.v[S] + th * (vsum(c, S) - ven.v[S])
    return Venture(n, v, ven.V)


def far_info(ven, verts, p):
    d = [sum(abs(x[i] - p[i]) for i in range(ven.n)) for x in verts]
    dm = max(d)
    far = [x for x, dd in zip(verts, d) if dd == dm]
    return far, dm


COALS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]


def det3(M):
    return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))


def vertices3(vals, V):
    cons = [(g, vals[g]) for g in COALS]
    out = set()
    for (g1, b1), (g2, b2) in combinations(cons, 2):
        A = [[Fr(1)] * 3, [Fr(1) if i in g1 else Fr(0) for i in range(3)], [Fr(1) if i in g2 else Fr(0) for i in range(3)]]
        b = [V, b1, b2]
        D = det3(A)
        if D == 0:
            continue
        x = []
        for col in range(3):
            M = [row[:] for row in A]
            for r in range(3):
                M[r][col] = b[r]
            x.append(det3(M) / D)
        if all(sum(x[i] for i in g) >= bb for g, bb in cons):
            out.add(tuple(x))
    return sorted(out), cons


def threshold3(r, p, cons):
    a = Fr(1)
    for g, b in cons:
        rS = sum(r[i] for i in g); pS = sum(p[i] for i in g)
        if pS < rS:
            a = min(a, (rS - b) / (rS - pS))
    return a


def recheck(vals, vals2, V, p):
    res = {}
    for name, vv in (("v", vals), ("raised", vals2)):
        verts, cons = vertices3(vv, V)
        d = [sum(abs(x[i] - p[i]) for i in range(3)) for x in verts]
        dm = max(d)
        far = [x for x, dd in zip(verts, d) if dd == dm]
        th = [threshold3(x, p, cons) for x in far]
        res[name] = dict(vertices=[[str(t) for t in x] for x in verts], farthest=[[str(t) for t in x] for x in far],
                         distance=str(dm), unique=(len(far) == 1), thresholds=[str(t) for t in th],
                         lo=str(min(th)), hi=str(max(th)))
    res["pointwise"] = all(vals2[g] >= vals[g] for g in COALS)
    return res


def main():
    rng = random.Random(SEED * 1000 + 1)
    found = None
    tried = unique_viol = 0
    for k in range(5000):
        ven = random_venture(rng, 3); p = random_target(rng, ven)
        verts = core_vertices_fast(ven)
        vr = raise_values(rng, ven, verts)
        try:
            verts2 = core_vertices_fast(vr)
        except AssertionError:
            continue
        tried += 1
        f1, _ = far_info(ven, verts, p); f2, _ = far_info(vr, verts2, p)
        lo2 = min(alpha_bar(vr, x, p) for x in f2); hi1 = max(alpha_bar(ven, x, p) for x in f1)
        if len(f1) == 1 and len(f2) == 1 and alpha_bar(vr, f2[0], p) > alpha_bar(ven, f1[0], p):
            unique_viol += 1
        if lo2 > hi1 and found is None:
            found = (k, ven, vr, p, hi1, lo2)
    print(f"admissible pairs: {tried}; violations with a unique farthest vertex in both ventures: {unique_viol} (observation)")
    check(f"a counterexample to N4 for A_far valid under every tie rule exists among {tried} admissible pairs", found is not None)
    if found is None:
        print("RESULT", json.dumps(dict(found=False, tried=tried, unique_violations=unique_viol, fails=FAILS)))
        return 1
    k, ven, vr, p, hi1, lo2 = found
    vals = {g: ven.v[frozenset(g)] for g in COALS}
    vals2 = {g: vr.v[frozenset(g)] for g in COALS}
    rc = recheck(vals, vals2, ven.V, p)
    check("re-check: v' >= v on every coalition (same V)", rc["pointwise"])
    check(f"re-check: largest threshold over the farthest vertices of v = {rc['v']['hi']} equals the search value {hi1}", rc["v"]["hi"] == str(hi1))
    check(f"re-check: smallest threshold over the farthest vertices of v' = {rc['raised']['lo']} equals the search value {lo2}", rc["raised"]["lo"] == str(lo2))
    check("re-check: every selection among farthest vertices gives A_far(v', p) > A_far(v, p) (N4 violated under every tie rule)",
          Fr(rc["raised"]["lo"]) > Fr(rc["v"]["hi"]))
    inst = dict(draw=k, V=str(ven.V), p=[str(x) for x in p],
                v={",".join(str(i + 1) for i in g): str(vals[g]) for g in COALS},
                v_raised={",".join(str(i + 1) for i in g): str(vals2[g]) for g in COALS}, recheck=rc)
    print(json.dumps(inst, indent=1))
    print("all checks passed" if not FAILS else "SOME CHECKS FAILED")
    print("RESULT", json.dumps(dict(found=True, tried=tried, unique_violations=unique_viol, A_far_v_max=str(hi1),
                                    A_far_raised_min=str(lo2), fails=FAILS)))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
