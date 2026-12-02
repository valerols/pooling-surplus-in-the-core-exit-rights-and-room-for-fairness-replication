"""Independent exhaustive check of Lemma G of sharp (independent check). The independent checker's own code.

For a list of cycle lengths k = (k_1, ..., k_p), a pattern is a pair of set partitions: of the row positions (l, j)
and of the member positions (l, j), with positions of the same cycle in different classes (a labelled cycle has
distinct rows and distinct members). For each pattern: the graph H, the numbers m'_e and q_e, the Hermite supports
R_e of y^{m'}(y^2 - 1)^q (exact integer arithmetic), the smallest admissible |r|, and
  (i)  v <= |k| + |r_min|/2 (then v <= |k| + |r|/2 for every admissible r, since |r| >= |r_min|);
  (ii) every case of equality (only r = r_min can give it) has all components of the kinds (G1) to (G4).
Deterministic; no random draws.
"""
import itertools
import json
import sys
import time
from functools import lru_cache
from multiprocessing import Pool


@lru_cache(maxsize=None)
def hermite_support(mp, q):
    """Set of r with nonzero coefficient of He_r in y^mp (y^2 - 1)^q, exact."""
    poly = [0] * (mp + 1)
    poly[mp] = 1
    for _ in range(q):
        new = [0] * (len(poly) + 2)
        for i, c in enumerate(poly):
            new[i + 2] += c
            new[i] -= c
        poly = new
    deg = len(poly) - 1
    He = [[1], [0, 1]]
    for r in range(2, deg + 1):
        a = [0] + He[r - 1]
        b = He[r - 2] + [0, 0]
        He.append([a[i] - (r - 1) * b[i] for i in range(r + 1)])
    rem = poly[:]
    sup = set()
    for r in range(deg, -1, -1):
        c = rem[r] if r < len(rem) else 0
        if c != 0:
            sup.add(r)
            for i in range(r + 1):
                rem[i] -= c * He[r][i]
    assert all(x == 0 for x in rem)
    return frozenset(sup)


def partitions_constrained(groups):
    """Set partitions of positions 0..N-1 where positions with the same group label are in different blocks.
    Yields lists block_of[pos]."""
    N = len(groups)
    block = [0] * N

    def rec(i, nblocks):
        if i == N:
            yield list(block)
            return
        for b in range(nblocks + 1):
            ok = True
            for j in range(i):
                if block[j] == b and groups[j] == groups[i]:
                    ok = False
                    break
            if ok:
                block[i] = b
                yield from rec(i + 1, max(nblocks, b + 1))

    yield from rec(0, 0)


def check_list(ks):
    pos = [(l, j) for l, k in enumerate(ks) for j in range(k)]
    groups = [l for l, j in pos]
    index = {p: i for i, p in enumerate(pos)}
    rowparts = list(partitions_constrained(groups))
    memparts = list(partitions_constrained(groups))
    K = sum(ks)
    n_pat = viol = eq = bad_eq = 0
    kinds = {"G1": 0, "G2": 0, "G3": 0, "G4": 0}
    for rp in rowparts:
        for mp_ in memparts:
            n_pat += 1
            slots = []
            for l, k in enumerate(ks):
                rows = [rp[index[(l, j)]] for j in range(k)]
                mems = [mp_[index[(l, j)]] for j in range(k)]
                if k == 1:
                    slots.append([(rows[0], mems[0]), (rows[0], mems[0])])
                else:
                    s = []
                    for j in range(k):
                        s.append((rows[j], mems[j]))
                        s.append((rows[j], mems[(j + 1) % k]))
                    slots.append(s)
            mprime, q, cyc_on = {}, {}, {}
            for l, k in enumerate(ks):
                for e in (set(slots[l]) if k == 1 else slots[l]):
                    cyc_on.setdefault(e, []).append(l)
                    if k == 1:
                        q[e] = q.get(e, 0) + 1
                    else:
                        mprime[e] = mprime.get(e, 0) + 1
            edges = list(cyc_on)
            rmin = {e: min(hermite_support(mprime.get(e, 0), q.get(e, 0))) for e in edges}
            verts = {("r", a) for a, i in edges} | {("m", i) for a, i in edges}
            v = len(verts)
            tot = sum(rmin.values())
            if 2 * v > 2 * K + tot:
                viol += 1
                continue
            if 2 * v < 2 * K + tot:
                continue
            eq += 1
            parent = {x: x for x in verts}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, i in edges:
                parent[find(("r", a))] = find(("m", i))
            comp = {}
            for e in edges:
                comp.setdefault(find(("r", e[0])), []).append(e)
            ok_all = True
            for ce in comp.values():
                cyc = sorted({l for e in ce for l in cyc_on[e]})
                lens = [ks[l] for l in cyc]
                ces = set(ce)
                kind = None
                if len(ce) == 1 and all(L == 1 for L in lens):
                    e = ce[0]
                    if len(cyc) == 2 and q[e] == 2 and rmin[e] == 0:
                        kind = "G1"
                    elif len(cyc) == 1 and q[e] == 1 and rmin[e] == 2:
                        kind = "G2"
                elif all(L >= 2 for L in lens) and all(set(slots[l]) == ces for l in cyc):
                    nv = len({("r", a) for a, i in ce} | {("m", i) for a, i in ce})
                    if nv == len(ce):
                        if len(cyc) == 2 and all(rmin[e] == 0 for e in ce):
                            kind = "G3"
                        elif len(cyc) == 1 and all(rmin[e] == 1 for e in ce):
                            kind = "G4"
                if kind is None:
                    ok_all = False
                else:
                    kinds[kind] += 1
            if not ok_all:
                bad_eq += 1
    return {"lengths": list(ks), "patterns": n_pat, "violations": viol, "equality": eq,
            "equality_not_G1_to_G4": bad_eq, "components_by_kind": kinds}


def lists():
    out = []
    for p in range(1, 5):
        for ks in itertools.combinations_with_replacement([1, 2, 3, 4], p):
            if sum(ks) <= 8 and not (p == 4 and max(ks) > 2):
                out.append(ks)
    out.append((3, 3, 3))
    return out


def main():
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(check_list, lists(), chunksize=1)
    tot = {"patterns": sum(r["patterns"] for r in res), "violations": sum(r["violations"] for r in res),
           "equality": sum(r["equality"] for r in res),
           "equality_not_G1_to_G4": sum(r["equality_not_G1_to_G4"] for r in res)}
    json.dump({"lists": res, "total": tot, "seconds": round(time.time() - t0, 1)}, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
