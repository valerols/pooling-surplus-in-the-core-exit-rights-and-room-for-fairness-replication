"""index_push_route1_consistency.py: route 1 of the index final push. Reduced games crossed with target rules, tested on F.

Reduced games on a coalition S (2 <= |S| <= n - 1) at an efficient point x:
  DM    Davis-Maschler (max):  v_S(T) = max_{Q subset of N\\S} [v(T u Q) - x(Q)],  v_S(S) = x(S)
  CO    complement (Moulin):   v_S(T) = v(T u (N\\S)) - x(N\\S),                 v_S(S) = x(S)
  PR    projection:            v_S(T) = v(T),                                   v_S(S) = x(S)
The Hart-Mas-Colell reduced game is relative to a single-valued solution; with the claims split as that solution it
is CO at x = p, and with the optimal mix it is circular. It is therefore covered by CO at p and not listed separately.
Reduction points x:  p (the claims split), r* (an optimal anchor), s* (the optimal mix). The "market split" of the
energy model is not defined for an abstract game and is not used.
Target rules q on S (must have q >= 0 and q(S) = x(S), the reduced grand worth):
  restrict  q = p_S, admissible only when p(S) = x(S);
  rescale   q = p_S x(S) / p(S) (the claims split recomputed inside S), admissible when p(S) > 0;
  shift     q = p_S + (x(S) - p(S)) / |S|, the members of S bear the leaving members' net payment equally.
Admissibility of the reduced game: values >= 0, grand worth > 0, nonempty core.
For every (game, point, rule) the script records, over all admissible reductions, how often F(v, p) >= F(reduced),
<= F(reduced), and = F(reduced). A universally quantified consistency axiom that F violates once is dead.
Run from the Research root:  python3 paper1a/code/checks/index_push_route1_consistency.py
Master seed 20261108 (stream 1). Exact arithmetic (duality formula for |S| <= 5).
"""
import os, sys, time, random, json
from fractions import Fraction as Fr
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_push_lib import *  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "..", "results", "index-final-push", "cache")
fails = []


def subsets(S):
    S = sorted(S)
    for k in range(0, len(S) + 1):
        for c in combinations(S, k):
            yield frozenset(c)


def reduced(ven, S, x, kind):
    """Returns (the reduced game on |S| members, an object of index_push_lib, with members relabelled 0..|S|-1, list of
    original members) or None."""
    S = sorted(S); m = len(S); comp = ven.N - frozenset(S)
    xS = vsum(x, S)
    if xS <= 0:
        return None
    w = {}
    for T in proper_groups(m):
        Torig = frozenset(S[i] for i in T)
        if kind == "DM":
            val = max(ven.val(Torig | Q) - vsum(x, Q) for Q in subsets(comp))
        elif kind == "CO":
            val = ven.val(Torig | comp) - vsum(x, comp)
        else:
            val = ven.val(Torig)
        if val < 0:
            return None
        w[T] = val
    red = Venture(m, w, xS)
    st, _, _ = lp_exact([Fr(0)] * m, [[-(Fr(1) if i in T else Fr(0)) for i in range(m)] for T in red.groups],
                        [-red.v[T] for T in red.groups], [[Fr(1)] * m], [red.V])
    if st != 'optimal':
        return None
    return red, S


def target_rule(p, S, xS, rule):
    pS = [p[i] for i in S]
    tot = sum(pS, Fr(0))
    if rule == "restrict":
        if tot != xS:
            return None
        q = pS
    elif rule == "rescale":
        if tot <= 0:
            return None
        q = [t * xS / tot for t in pS]
    else:
        q = [t + (xS - tot) / len(S) for t in pS]
    if any(t < 0 for t in q):
        return None
    return tuple(q)


GAMES = ["DM", "CO", "PR"]; POINTS = ["p", "anchor", "mix"]; RULES = ["restrict", "rescale", "shift"]


def main():
    t0 = time.time()
    stats = {(g, pt, ru): dict(instances=0, admissible=0, ge=0, le=0, eq=0, viol_ge_example=None, viol_le_example=None)
             for g in GAMES for pt in POINTS for ru in RULES}
    rng = random.Random(20261108 * 1000 + 100)
    examples = [("three-member", *branch_three()), ("four-member", *branch_four()), ("one-dimensional", *branch_onedim())]
    counts = {3: 400, 4: 400, 5: 150}
    instances = list(examples)
    for n, cnt in counts.items():
        for k in range(cnt):
            ven = random_venture(rng, n); p = random_target(rng, ven)
            instances.append((f"rand n={n} #{k}", ven, p))
    n_used = 0
    for label, ven, p in instances:
        Fv, r = F_lp(ven, p)
        if not (0 < Fv < 1):
            continue
        n_used += 1
        s = tuple((1 - Fv) * ri + Fv * pi for ri, pi in zip(r, p))
        pts = {"p": tuple(p), "anchor": r, "mix": s}
        for S in ven.groups:
            if len(S) < 2:
                continue
            for g in GAMES:
                for pt in POINTS:
                    x = pts[pt]
                    red = reduced(ven, S, x, g)
                    for ru in RULES:
                        st = stats[(g, pt, ru)]
                        st["instances"] += 1
                        if red is None:
                            continue
                        redv, Sl = red
                        q = target_rule(p, Sl, redv.V, ru)
                        if q is None:
                            continue
                        st["admissible"] += 1
                        Fr_ = F_dual(redv, q, CACHE) if redv.n <= 5 else F_lp(redv, q)[0]
                        if Fv >= Fr_:
                            st["ge"] += 1
                        elif st["viol_ge_example"] is None:
                            st["viol_ge_example"] = dict(label=label, S=sorted(S), F=str(Fv), F_red=str(Fr_))
                        if Fv <= Fr_:
                            st["le"] += 1
                        elif st["viol_le_example"] is None:
                            st["viol_le_example"] = dict(label=label, S=sorted(S), F=str(Fv), F_red=str(Fr_))
                        if Fv == Fr_:
                            st["eq"] += 1
    print(f"ventures with 0 < F < 1 used: {n_used} of {len(instances)}  ({time.time()-t0:.1f}s)")
    print(f"{'game':4} {'point':6} {'rule':8} {'reductions':>10} {'admissible':>10} {'F>=red':>8} {'F<=red':>8} {'F=red':>8}  verdict")
    table = []
    for key, st in stats.items():
        g, pt, ru = key
        adm = st["admissible"]
        if adm == 0:
            verdict = "ill-defined (no admissible reduction)"
        else:
            parts = []
            if st["ge"] == adm: parts.append("F >= reduced always")
            if st["le"] == adm: parts.append("F <= reduced always")
            if st["eq"] == adm: parts.append("F = reduced always")
            verdict = "; ".join(parts) if parts else "F violates >= and <=: dead in both directions"
            if pt in ("anchor", "mix"):
                verdict += " [reduction point built from F: circular]"
        print(f"{g:4} {pt:6} {ru:8} {st['instances']:>10} {adm:>10} {st['ge']:>8} {st['le']:>8} {st['eq']:>8}  {verdict}")
        table.append(dict(game=g, point=pt, rule=ru, **{k: (v if not isinstance(v, dict) else v) for k, v in st.items()}, verdict=verdict))
    ven4, p4 = branch_four()
    Fv, r = F_lp(ven4, p4)
    red = reduced(ven4, frozenset({0, 3}), tuple(p4), "DM")
    ok = red is not None
    if ok:
        redv, Sl = red
        q = tuple(p4[i] for i in Sl)
        ok = (F_dual(redv, q, CACHE) == Fr(12, 17))
    check("branch §19.2 value re-derived: DM at p on S = {1,4} of the four-member venture has F = 12/17 > 10/17", ok, fails)
    print("RESULT", json.dumps(dict(n_used=n_used, table=table, fails=fails), default=str))
    print("all checks passed" if not fails else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
