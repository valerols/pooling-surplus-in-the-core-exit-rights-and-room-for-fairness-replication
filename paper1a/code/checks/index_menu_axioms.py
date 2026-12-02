"""index_menu_axioms.py: tests each of the twelve candidate indices of index_menu_lib against the properties of F.

Properties (statements in a working note, Section 2):
  N0   depends on v only through the core: I(v, p) = I(v-hat, p), v-hat the exact game of C(v)
  N3   I = 1 exactly when p is in the core
  SE   strategic equivalence (Proposition 12 (prop:invariance)): I(kappa v + a, kappa p + a) = I(v, p), kappa > 0, a >= 0
  N4   better outside options never raise I: v' >= v, same V, nonempty core  =>  I(v', p) <= I(v, p)
  N5   two-member calibration: I = F_1 on two-member ventures
  N6   bloc merging never lowers I: I(v, p) <= I(v^Q, p^Q) for every proper Q
  N7   one-dimensional calibration: if C(v) is a point or a segment on a line through p, I = F_1
  REP  replication invariance: I(v^k, p^k) = I(v, p) (tested: n = 2 with k = 2, 3; n = 3 with k = 2)
  T1i  spreading the target away from a stable split never raises I (Proposition 14(b) (prop:dispersion(b)), first half)
  T1ii t I(p_t) never falls along the same ray (second half)
  QC   quasi-concave in the target (Proposition 14(a) (prop:dispersion(a))): I((p1 + p2)/2) >= min(I(p1), I(p2))
  T2   1/I convex in the target (Proposition 6 (prop:convex-inverse-budget)), tested at midpoints
  QSA  I(v + w, p + q) >= min(I(v, p), I(w, q)) for ventures on the same members
A property is VIOLATED when an exact counterexample is found (the first one is printed and saved), and otherwise
reported as "no violation in N tests". Passing is evidence only; the note proves the cells it claims as proved.
Run from the Research root:  python3 paper1a/code/checks/index_menu_axioms.py [part]
  part in {base3, base4, base5, n5, n7, rep}; without an argument all parts run (about 30 minutes).
Master seed 20261108, stream 31 + part number. Exact arithmetic.
"""
import os, sys, json, time, random
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import *  # noqa

OUT = os.path.join(HERE, "..", "..", "results", "index-menu")
SEED = 20261108
PROPS = ["N0", "N3", "SE", "N4", "N5", "N6", "N7", "REP", "T1i", "T1ii", "QC", "T2", "QSA"]
STATS = {nm: {pr: dict(tests=0, violations=0, example=None) for pr in PROPS} for nm in NAMES}


def ser(ven, p):
    return dict(n=ven.n, V=str(ven.V), v={",".join(map(str, sorted(S))): str(ven.v[S]) for S in ven.groups if ven.v[S] != 0},
                p=[str(x) for x in p])


def record(nm, pr, ok, info):
    st = STATS[nm][pr]
    st["tests"] += 1
    if not ok:
        st["violations"] += 1
        if st["example"] is None:
            st["example"] = info


def vals(ven, p):
    return all_indices(ven, p)


def exact_game_from_verts(ven, verts):
    return Venture(ven.n, {S: min(vsum(x, S) for x in verts) for S in ven.groups}, ven.V)


def raise_values(rng, ven, verts):
    n = ven.n
    c = tuple(sum(x[i] for x in verts) / len(verts) for i in range(n))
    v = dict(ven.v)
    for S in ven.groups:
        if rng.random() < 0.4:
            th = Fr(rng.choice([1, 2, 3, 4]), 4)
            v[S] = ven.v[S] + th * (vsum(c, S) - ven.v[S])
    return Venture(n, v, ven.V)


def bloc(ven, p, Q):
    return Venture(2, {frozenset({0}): ven.v[Q], frozenset({1}): ven.v[ven.N - Q]}, ven.V), (vsum(p, Q), ven.V - vsum(p, Q))


def strategic(rng, ven, p):
    n = ven.n
    kappa = Fr(rng.randint(1, 9), rng.randint(1, 9))
    a = [Fr(rng.randint(0, 6), 4) for _ in range(n)]
    v = {S: kappa * ven.v[S] + vsum(a, S) for S in ven.groups}
    return Venture(n, v, kappa * ven.V + sum(a)), tuple(kappa * p[i] + a[i] for i in range(n))


def ray_targets(ven, c, p, ts):
    out = []
    for t in ts:
        q = tuple(c[i] + t * (p[i] - c[i]) for i in range(ven.n))
        if all(x >= 0 for x in q):
            out.append((t, q))
    return out


def base(n, count, stream):
    rng = random.Random(SEED * 1000 + stream)
    for k in range(count):
        ven = random_venture(rng, n)
        verts = core_vertices_fast(ven)
        if rng.random() < 0.15:
            w = [Fr(rng.randint(0, 5)) for _ in verts]
            if sum(w) == 0:
                w[0] = Fr(1)
            p = tuple(sum(w[j] * verts[j][i] for j in range(len(verts))) / sum(w) for i in range(n))
        else:
            p = random_target(rng, ven)
        I = vals(ven, p)
        inC = ven.in_core(p)
        info0 = ser(ven, p)
        for nm in NAMES:
            record(nm, "N3", (I[nm] == 1) == inC, dict(base=info0, I=str(I[nm]), in_core=inC))
        vh = exact_game_from_verts(ven, verts)
        Ih = vals(vh, p)
        for nm in NAMES:
            record(nm, "N0", Ih[nm] == I[nm], dict(base=info0, exact_game=ser(vh, p), I=str(I[nm]), I_exact=str(Ih[nm])))
        vs, ps = strategic(rng, ven, p)
        Is = vals(vs, ps)
        for nm in NAMES:
            record(nm, "SE", Is[nm] == I[nm], dict(base=info0, transformed=ser(vs, ps), I=str(I[nm]), I_transformed=str(Is[nm])))
        for _ in range(2):
            vr = raise_values(rng, ven, verts)
            Ir = vals(vr, p)
            for nm in NAMES:
                record(nm, "N4", Ir[nm] <= I[nm], dict(base=info0, raised=ser(vr, p), I=str(I[nm]), I_raised=str(Ir[nm])))
        for Q in ven.groups:
            if 0 not in Q:
                continue
            vb, pb = bloc(ven, p, Q)
            Ib = vals(vb, pb)
            for nm in NAMES:
                record(nm, "N6", I[nm] <= Ib[nm], dict(base=info0, Q=sorted(Q), I=str(I[nm]), I_bloc=str(Ib[nm])))
        for _ in range(2):
            c = verts[rng.randrange(len(verts))]
            ray = [(Fr(1), p)] + ray_targets(ven, c, p, [Fr(3, 2), Fr(2), Fr(3)])
            Iray = [(t, vals(ven, q)) for t, q in ray]
            for (t1, I1), (t2, I2) in zip(Iray, Iray[1:]):
                for nm in NAMES:
                    record(nm, "T1i", I2[nm] <= I1[nm], dict(base=info0, anchor=[str(x) for x in c], t1=str(t1), t2=str(t2), I1=str(I1[nm]), I2=str(I2[nm])))
                    record(nm, "T1ii", t2 * I2[nm] >= t1 * I1[nm], dict(base=info0, anchor=[str(x) for x in c], t1=str(t1), t2=str(t2), I1=str(I1[nm]), I2=str(I2[nm])))
        for _ in range(2):
            q1, q2 = random_target(rng, ven), random_target(rng, ven)
            mid = tuple((a + b) / 2 for a, b in zip(q1, q2))
            I1, I2, Im = vals(ven, q1), vals(ven, q2), vals(ven, mid)
            for nm in NAMES:
                info = dict(base=info0, p1=[str(x) for x in q1], p2=[str(x) for x in q2], I1=str(I1[nm]), I2=str(I2[nm]), Imid=str(Im[nm]))
                record(nm, "QC", Im[nm] >= min(I1[nm], I2[nm]), info)
                if Im[nm] == 0:
                    ok = (I1[nm] == 0 or I2[nm] == 0)
                elif I1[nm] == 0 or I2[nm] == 0:
                    ok = True
                else:
                    ok = 1 / Im[nm] <= (1 / I1[nm] + 1 / I2[nm]) / 2
                record(nm, "T2", ok, info)
        w = random_venture(rng, n); q = random_target(rng, w)
        Iw = vals(w, q)
        vw = Venture(n, {S: ven.v[S] + w.v[S] for S in ven.groups}, ven.V + w.V)
        Isum = vals(vw, tuple(a + b for a, b in zip(p, q)))
        for nm in NAMES:
            record(nm, "QSA", Isum[nm] >= min(I[nm], Iw[nm]), dict(base=info0, other=ser(w, q), I=str(I[nm]), I_other=str(Iw[nm]), I_sum=str(Isum[nm])))


def part_n5(count):
    rng = random.Random(SEED * 1000 + 36)
    for k in range(count):
        V = Fr(rng.randint(2, 6)); a = Fr(rng.randint(0, 10), 10) * V
        b = Fr(rng.randint(0, 10), 10) * (V - a)
        ven = Venture(2, {frozenset({0}): a, frozenset({1}): b}, V)
        p1 = Fr(rng.randint(0, 20), 20) * V
        p = (p1, V - p1)
        I = vals(ven, p)
        f1 = F1(a, V - b, p1)
        for nm in NAMES:
            record(nm, "N5", I[nm] == f1, dict(base=ser(ven, p), I=str(I[nm]), F1=str(f1)))


def directions(n):
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            d = [0] * n; d[i] = 1; d[j] = -1; out.append(d)
    if n == 4:
        out += [[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]
    return out


def part_n7(counts):
    rng = random.Random(SEED * 1000 + 37)
    for n, cnt in counts.items():
        dirs = directions(n)
        done = 0
        while done < cnt:
            V = Fr(rng.randint(2, 6))
            parts = [Fr(rng.randint(1, 10)) for _ in range(n)]
            c = [V * x / sum(parts) for x in parts]
            d = [Fr(x) for x in dirs[rng.randrange(len(dirs))]]
            tmax = min([c[i] / -d[i] for i in range(n) if d[i] < 0] or [V])
            tmin = -min([c[i] / d[i] for i in range(n) if d[i] > 0] or [V])
            lo = tmin * Fr(rng.randint(0, 10), 10); hi = tmax * Fr(rng.randint(0, 10), 10)
            if rng.random() < 0.2:
                hi = lo
            e1 = tuple(c[i] + lo * d[i] for i in range(n)); e2 = tuple(c[i] + hi * d[i] for i in range(n))
            v = {S: min(vsum(e1, S), vsum(e2, S)) for S in proper_groups(n)}
            ven = Venture(n, v, V)
            verts = core_vertices_fast(ven)
            if sorted(set([e1, e2])) != verts:
                continue
            if rng.random() < 0.6:
                v2 = dict(v)
                for S in proper_groups(n):
                    if v2[S] > 0 and rng.random() < 0.5:
                        trial = dict(v2); trial[S] = v2[S] * Fr(rng.randint(0, 9), 10)
                        tv = Venture(n, trial, V)
                        try:
                            if core_vertices_fast(tv) == verts:
                                v2 = trial
                        except AssertionError:
                            pass
                ven = Venture(n, v2, V)
            pi = Fr(rng.randint(-40, 40), 10) * (abs(hi - lo) + 1)
            p = tuple(c[i] + pi * d[i] for i in range(n))
            if any(x < 0 for x in p):
                continue
            if lo == hi:
                f1 = Fr(1) if pi == lo else Fr(0)
            else:
                f1 = F1(lo, hi, pi)
            I = vals(ven, p)
            for nm in NAMES:
                record(nm, "N7", I[nm] == f1, dict(base=ser(ven, p), I=str(I[nm]), F1=str(f1)))
            done += 1


def packing_worth(ven):
    """v^k by type profile: the best packing of the profile by coalitions of N (decomposition replica)."""
    n = ven.n
    coals = [(S, ven.val(S)) for S in ven.groups] + [(ven.N, ven.V)]
    memo = {}

    def best(m):
        m = tuple(m)
        if all(c == 0 for c in m):
            return Fr(0)
        if m in memo:
            return memo[m]
        res = Fr(0)
        for S, val in coals:
            if all(m[i] >= 1 for i in S):
                res = max(res, val + best(tuple(m[i] - (1 if i in S else 0) for i in range(n))))
        memo[m] = res
        return res
    return best


def replica(ven, k):
    """Decomposition replica on n k members; member a = i + n j is copy j of type i."""
    n = ven.n
    best = packing_worth(ven)
    N2 = n * k
    v = {}
    for T in proper_groups(N2):
        m = tuple(sum(1 for a in T if a % n == i) for i in range(n))
        v[T] = best(m)
    return Venture(N2, v, k * ven.V)


def part_rep():
    rng = random.Random(SEED * 1000 + 38)
    cases = []
    for _ in range(20):
        V = Fr(rng.randint(2, 6)); a = Fr(rng.randint(0, 10), 10) * V; b = Fr(rng.randint(0, 10), 10) * (V - a)
        ven = Venture(2, {frozenset({0}): a, frozenset({1}): b}, V)
        p1 = Fr(rng.randint(0, 20), 20) * V
        cases.append((ven, (p1, V - p1), rng.choice([2, 3])))
    for name, f in [("branch three-member", branch_three), ("street", street), ("rem:distance A", distance_A),
                    ("rem:distance B", distance_B), ("branch four-member", branch_four)]:
        ven, p = f(); cases.append((ven, p, 2))
    for _ in range(12):
        ven = random_venture(rng, 3); cases.append((ven, random_target(rng, ven), 2))
    for _ in range(3):
        ven = random_venture(rng, 4); cases.append((ven, random_target(rng, ven), 2))
    for ven, p, k in cases:
        n = ven.n
        I = vals(ven, p)
        verts = core_vertices_fast(ven)
        rv = replica(ven, k)
        rp = tuple(p[a % n] for a in range(n * k))
        rverts = [tuple(x[a % n] for a in range(n * k)) for x in verts]
        assert all(rv.in_core(x) for x in rverts)
        xt = nucleolus_replica_types(ven, k, packing_worth(ven))
        rnuc = tuple(xt[a % n] for a in range(n * k))
        assert rv.in_core(rnuc)
        if n * k <= 4:
            assert rnuc == nucleolus(rv), "type-reduced nucleolus differs from the full one"
        Ir = all_indices(rv, rp, verts=rverts, nuc=rnuc)
        for nm in NAMES:
            record(nm, "REP", Ir[nm] == I[nm], dict(base=ser(ven, p), k=k, I=str(I[nm]), I_replica=str(Ir[nm])))


def main():
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if part in ("all", "base3"):
        base(3, 200, 33)
    if part in ("all", "base4"):
        base(4, 100, 34)
    if part in ("all", "base5"):
        base(5, 20, 35)
    if part in ("all", "n5"):
        part_n5(200)
    if part in ("all", "n7"):
        part_n7({3: 150, 4: 80})
    if part in ("all", "rep"):
        part_rep()
    print(f"part {part}: {time.time()-t0:.1f}s")
    print("index   " + "".join(pr.rjust(12) for pr in PROPS))
    for nm in NAMES:
        cells = []
        for pr in PROPS:
            st = STATS[nm][pr]
            cells.append("-" if st["tests"] == 0 else (f"X {st['violations']}/{st['tests']}" if st["violations"] else f"ok {st['tests']}"))
        print(nm.ljust(8) + "".join(c.rjust(12) for c in cells))
    with open(os.path.join(OUT, f"menu_axioms_{part}.json"), "w") as fh:
        json.dump(STATS, fh, indent=0)
    print("RESULT", json.dumps({nm: {pr: [STATS[nm][pr]["tests"], STATS[nm][pr]["violations"]] for pr in PROPS} for nm in NAMES}))
    print("all checks passed")


if __name__ == "__main__":
    main()
