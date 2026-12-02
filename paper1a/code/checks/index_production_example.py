"""index_production_example.py: does the replication witness of index have a counterpart among the paper's own ventures? index's witness that replication is needed is a four-member venture in which the tight single-group
bound U-tilde exceeds the claims budget F (2/3 against 10/17). That venture is not superadditive. This script asks, in
exact rational arithmetic, whether a production venture or a two-sided venture of the paper has U-tilde > F.

Classes (paper1a/theory/t2-model.tex, Section 2.3 (sec:model:production); t2-twosided.tex, Definition 2 (def:value) and Lemma 1 (lem:value)):
  production  v(S) = min_k m_k(S), the minimum of K additive games with nonnegative weights. This is exactly the
              paper's linear production game v(S) = V(a(S)), V(a) = min_k psi_k . a: given the m_k, member i owns the
              resource vector (m_1(i), ..., m_K(i)) and one product needs one unit of every resource.
  two-sided   without storage, v(S) = sum_t g_t min(sigma_t(S), delta_t(S)) (Lemma 1 (lem:value)), with integer positions
              z_it in {-Z, ..., Z} and price gap g_t = 1 in every market. A subclass of the production games.
Targets: the needs-based split p = V w / W for needs weights w in {0, 1, 2, 3}^n, w not zero (all of them, so every
labelling of the members is tried; ventures are therefore enumerated up to a relabelling of the members).
Computed per instance: F (duality formula, minimal balanced collections), U-tilde (the single-group bound on the
core's tight intervals) and U (the paper's single-group bound Equation 3 (eq:U), from the values). A float screen selects the
instances with U-tilde > F + 1e-9; each of them is confirmed exactly with index_menu_lib (exact F, exact core vertices).

  python3 code/checks/index_production_example.py cover
  python3 code/checks/index_production_example.py search <part> [seconds] [restart]     (from paper1a/)
     parts: ts4T1, ts4T2 (two-sided, 4 members, positions in {-2, ..., 2}, 1 or 2 markets), ts4T3 (3 markets,
            positions in {-1, 0, 1}), ts5T1, ts5T2 (5 members, positions in {-1, 0, 1}; defined, not run),
            pr4K2 (production, 4 members, 2 additive games, weights in {0, ..., 3}), pr4K3 (3 games, weights in {0, 1, 2})
  python3 code/checks/index_production_example.py report
Resumable by chunk (one chunk per value of the first market or first additive game); each chunk appends to
candidates_<part>.jsonl and marks itself in progress_<part>.json. Deterministic, no random draws.
"""
import os, sys, json, time
from fractions import Fraction as Fr
from itertools import combinations, combinations_with_replacement, product, permutations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import (Venture, proper_groups, budget, all_indices, core_vertices_fast, minimal_balanced, lp_exact,  # noqa
                         branch_four, CACHE, F1)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "index-production-example")
PARTS = {"ts4T1": ("ts", 4, 1, 2), "ts4T2": ("ts", 4, 2, 2), "ts4T3": ("ts", 4, 3, 1), "ts5T1": ("ts", 5, 1, 1),
         "ts5T2": ("ts", 5, 2, 1), "pr4K2": ("pr", 4, 2, 3), "pr4K3": ("pr", 4, 3, 2)}
TOL = 1e-9


def coalitions(n):
    return [frozenset(c) for k in range(1, n + 1) for c in combinations(range(n), k)]


def game_ts(n, markets):
    co = coalitions(n)
    return {S: sum(min(sum(max(z[i], 0) for i in S), sum(max(-z[i], 0) for i in S)) for z in markets) for S in co}


def game_pr(n, ms):
    co = coalitions(n)
    return {S: min(sum(m[i] for i in S) for m in ms) for S in co}


def canon(n, g):
    """The game's values as a tuple, minimized over relabellings of the members."""
    co = coalitions(n)
    best = None
    for pi in permutations(range(n)):
        t = tuple(g[frozenset(pi[i] for i in S)] for S in co)
        if best is None or t < best:
            best = t
    return best


class Screen:
    """Float evaluation of F, U-tilde and U for one venture and all targets at once."""
    def __init__(self, n):
        self.n = n
        self.groups = proper_groups(n)
        self.colls = minimal_balanced(n, CACHE)
        W = [w for w in product(range(4), repeat=n) if any(w)]
        seen, keep = set(), []
        for w in W:
            from math import gcd
            g = 0
            for t in w: g = gcd(g, t)
            key = tuple(t // g for t in w)
            if key not in seen: seen.add(key); keep.append(key)
        self.ws = keep
        self.Wm = np.array(keep, dtype=float)
        self.Wm /= self.Wm.sum(axis=1, keepdims=True)
        self.ind = np.array([[1.0 if i in S else 0.0 for i in range(n)] for S in self.groups])

    def run(self, v, V):
        n = self.n
        ven = Venture(n, {S: Fr(v[S]) for S in self.groups}, V)
        if V <= 0: return []
        P = self.Wm * float(V)
        PS = P @ self.ind.T
        vS = np.array([float(v[S]) for S in self.groups])
        F = np.ones(len(P))
        gi = {S: k for k, S in enumerate(self.groups)}
        for coll in self.colls:
            E = float(V) - sum(float(w) * float(v[S]) for S, w in coll)
            D = sum(float(w) * np.maximum(PS[:, gi[S]] - float(v[S]), 0) for S, w in coll)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(D > 1e-12, E / np.where(D > 1e-12, D, 1), 1.0)
            F = np.minimum(F, r)
        verts = core_vertices_fast(ven)
        X = np.array([[float(t) for t in x] for x in verts])
        XS = X @ self.ind.T
        lo, hi = XS.min(axis=0), XS.max(axis=0)
        def f1(a, b, pi):
            out = np.ones_like(pi)
            up, dn = pi > b + 1e-12, pi < a - 1e-12
            out[up] = (b - a)[np.nonzero(up)[1]] / (pi[up] - a[np.nonzero(up)[1]]) if up.any() else out[up]
            out[dn] = (b - a)[np.nonzero(dn)[1]] / (b[np.nonzero(dn)[1]] - pi[dn]) if dn.any() else out[dn]
            return out
        Ut = f1(lo, hi, PS).min(axis=1)
        comp = np.array([float(V) - float(v[ven.N - S]) for S in self.groups])
        Uv = f1(vS, comp, PS).min(axis=1)
        hits = np.nonzero((F < 1 - TOL) & (Ut > F + TOL))[0]
        return [(int(h), F[h], Ut[h], Uv[h]) for h in hits], ven


def exact(ven, p):
    vals = all_indices(ven, p, which=["F", "Utilde", "U"])
    return vals


def items(part):
    kind, n, K, A = PARTS[part]
    if kind == "ts":
        markets = [z for z in product(range(-A, A + 1), repeat=n) if any(t > 0 for t in z) and any(t < 0 for t in z)]
        markets = [z for z in markets if z >= tuple(-t for t in z)]
        return n, markets, lambda first, rest: [first] + list(rest), (lambda ms: game_ts(n, ms)), K
    vecs = [m for m in product(range(A + 1), repeat=n) if any(m)]
    return n, vecs, lambda first, rest: [first] + list(rest), (lambda ms: game_pr(n, ms)), K


def search(part, budget_s, restart):
    n, base, mk, gamef, K = items(part)
    os.makedirs(OUT, exist_ok=True)
    pp = os.path.join(OUT, f"progress_{part}.json"); cp = os.path.join(OUT, f"candidates_{part}.jsonl")
    if restart or not os.path.exists(pp):
        prog = dict(part=part, done=[], ventures=0, distinct=0, pairs=0, hits=0, seen=[])
        open(cp, "w").close()
    else:
        prog = json.load(open(pp))
    seen = set(tuple(map(Fr, t)) for t in prog["seen"])
    sc = Screen(n); t0 = time.time()
    co = coalitions(n)
    for a, first in enumerate(base):
        if a in prog["done"]:
            continue
        if time.time() - t0 > budget_s:
            print(f"time budget reached; {len(prog['done'])} of {len(base)} chunks done"); return 2
        rows = []; nv = nd = npairs = 0
        for rest in combinations_with_replacement(base[a:], K - 1):
            ms = mk(first, rest); g = gamef(ms); nv += 1
            V = g[frozenset(range(n))]
            if V <= 0: continue
            c = canon(n, g)
            if c in seen: continue
            seen.add(c); nd += 1
            res = sc.run(g, V)
            if not res: continue
            hits, ven = res; npairs += len(sc.ws)
            for h, Ff, Ut, Uv in hits:
                w = sc.ws[h]; W = sum(w); p = tuple(Fr(V) * Fr(t, W) for t in w)
                ex = exact(ven, p)
                assert ex["Utilde"] > ex["F"], (ms, w, ex)
                rows.append(dict(data=[list(m) for m in ms], w=list(w), V=str(V), p=[str(t) for t in p],
                                 F=str(ex["F"]), Utilde=str(ex["Utilde"]), U=str(ex["U"]),
                                 values={",".join(str(i + 1) for i in sorted(S)): str(g[S]) for S in co if g[S]}))
        with open(cp, "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        prog["done"].append(a); prog["ventures"] += nv; prog["distinct"] += nd; prog["hits"] += len(rows)
        prog["pairs"] += nd * len(sc.ws)
        prog["seen"] = [list(map(str, t)) for t in seen]
        json.dump(prog, open(pp, "w"))
        print(f"chunk {a + 1}/{len(base)}: ventures {nv}, new distinct games {nd}, hits {len(rows)}"); sys.stdout.flush()
    print(f"{part} complete: ventures {prog['ventures']}, distinct games {prog['distinct']}, "
          f"venture-target pairs {prog['pairs']}, instances with U-tilde > F {prog['hits']}")
    return 0





def details(row):
    n = len(row["data"][0]); V = Fr(row["V"])
    g = {frozenset(int(i) - 1 for i in k.split(",")): Fr(x) for k, x in row["values"].items()}
    ven = Venture(n, {S: g.get(S, Fr(0)) for S in proper_groups(n)}, V)
    p = tuple(Fr(t) for t in row["p"])
    vals = exact(ven, p)
    best, arg = Fr(1), None
    for coll in minimal_balanced(n, CACHE):
        E = V - sum(w * ven.v[S] for S, w in coll)
        D = sum(w * max(sum(p[i] for i in S) - ven.v[S], 0) for S, w in coll)
        if D > 0 and E / D < best:
            best, arg = E / D, coll
    assert best == vals["F"]
    verts = core_vertices_fast(ven)
    bloc, ub = None, Fr(1)
    for Q in proper_groups(n):
        xs = [sum(x[i] for i in Q) for x in verts]
        f = F1(min(xs), max(xs), sum(p[i] for i in Q))
        if f < ub: ub, bloc, iv = f, Q, (min(xs), max(xs))
    assert ub == vals["Utilde"]
    nm = lambda S: "{" + "".join(str(i + 1) for i in sorted(S)) + "}"
    print(f"  data {row['data']}, needs weights w = {row['w']}, V = {V}, p = ({', '.join(map(str, p))})")
    print(f"  values: " + ", ".join(f"v{nm(S)} = {g[S]}" for S in sorted(g, key=lambda S: (len(S), sorted(S))) if g[S]))
    print(f"  F = {vals['F']}, tight bound = {vals['Utilde']}, U = {vals['U']}")
    print(f"  binding balanced collection for F: " + ", ".join(f"{w} x {nm(S)}" for S, w in arg)
          + f"; E = {V - sum(w * ven.v[S] for S, w in arg)}, D = {sum(w * max(sum(p[i] for i in S) - ven.v[S], 0) for S, w in arg)}")
    print(f"  bloc attaining the tight bound: {nm(bloc)} against {nm(ven.N - bloc)}, core interval of x{nm(bloc)} = "
          f"[{iv[0]}, {iv[1]}], p{nm(bloc)} = {sum(p[i] for i in bloc)}")
    print(f"  core vertices: " + ", ".join("(" + ", ".join(map(str, x)) + ")" for x in sorted(verts)))


def report():
    for part in PARTS:
        pp = os.path.join(OUT, f"progress_{part}.json")
        if not os.path.exists(pp):
            print(f"{part}: not run"); continue
        prog = json.load(open(pp)); kind, n, K, A = PARTS[part]
        rows = [json.loads(l) for l in open(os.path.join(OUT, f"candidates_{part}.jsonl"))]
        pos = [r for r in rows if all(r["w"])]
        cls = (f"two-sided, {n} members, {K} market(s), positions in {{-{A}, ..., {A}}}, gap 1" if kind == "ts"
               else f"production, {n} members, minimum of {K} additive games with weights in {{0, ..., {A}}}")
        print(f"{part} ({cls}): chunks {len(prog['done'])}, ventures {prog['ventures']}, distinct games {prog['distinct']}, "
              f"venture-target pairs {prog['pairs']}; U-tilde > F in {len(rows)}, of which {len(pos)} with every needs weight positive")
    allrows = []
    for part in PARTS:
        cp = os.path.join(OUT, f"candidates_{part}.jsonl")
        if os.path.exists(cp):
            allrows += [dict(json.loads(l), part=part) for l in open(cp)]
    pos = [r for r in allrows if all(r["w"])]
    key = lambda r: (len(r["data"]), sum(abs(t) for m in r["data"] for t in m), sum(r["w"]), -(Fr(r["Utilde"]) - Fr(r["F"])))
    print("\nbest three with every needs weight positive (fewest markets or additive games, smallest data, smallest weights):")
    for k, r in enumerate(sorted(pos, key=key)[:3], 1):
        print(f"\n{k}. {r['part']}"); details(r)
    print("\nreport complete")



def cover():
    from itertools import combinations as C
    ven, p = branch_four(); n = 4; N = frozenset(range(n)); V = ven.V
    cov = {}
    for size in range(1, n + 1):
        for S in C(range(n), size):
            S = frozenset(S); best = V if size == n else ven.v[S]
            for k in range(1, size):
                for A in C(sorted(S), k):
                    A = frozenset(A)
                    if min(A) == min(S): best = max(best, cov[A] + cov[S - A])
            cov[S] = best
    nm = lambda S: "{" + "".join(str(i + 1) for i in sorted(S)) + "}"
    print("R3's four-member witness: " + ", ".join(f"v{nm(S)} = {ven.v[S]}" for S in proper_groups(n) if ven.v[S])
          + f", V = {V}, p = ({', '.join(map(str, p))})")
    print("superadditive cover changes: " + ", ".join(f"v{nm(S)} from {ven.v[S]} to {cov[S]}" for S in proper_groups(n) if cov[S] != ven.v[S]))
    cores = {}
    for size in range(2, n + 1):
        for T in C(range(n), size):
            m = len(T); A_ub, b_ub = [], []
            for k in range(1, m):
                for S in C(range(m), k):
                    A_ub.append([-(Fr(1) if j in S else Fr(0)) for j in range(m)]); b_ub.append(-cov[frozenset(T[j] for j in S)])
            for j in range(m):
                r = [Fr(0)] * m; r[j] = Fr(-1); A_ub.append(r); b_ub.append(Fr(0))
            st, _, x = lp_exact([Fr(0)] * m, A_ub, b_ub, [[Fr(1)] * m], [cov[frozenset(T)]])
            assert st == "optimal", f"empty core of the subgame {[t + 1 for t in T]}"
            cores[frozenset(T)] = dict(zip(T, x))
    print("PASS the cover is totally balanced: every subgame has a nonempty core")
    ms = [[y.get(i, V) for i in range(n)] for y in cores.values()] + [[Fr(0) if j == i else V for j in range(n)] for i in range(n)]
    allS = [frozenset(S) for k in range(1, n + 1) for S in C(range(n), k)]
    exact_rep = lambda L: all(min(sum(m[i] for i in S) for m in L) == cov[S] for S in allS)
    assert exact_rep(ms)
    changed = True
    while changed:
        changed = False
        for m in list(ms):
            rest = [q for q in ms if q is not m]
            if exact_rep(rest): ms = rest; changed = True; break
    print(f"PASS the cover is the minimum of {len(ms)} additive games, a production game with {len(ms)} resources and one product "
          "that uses one unit of each; member i owns the i-th entry of each vector (scaled by 10):")
    for m in ms: print("     (" + ", ".join(str(t * 10) for t in m) + ")")
    vc = Venture(n, {S: cov[S] for S in proper_groups(n)}, V)
    same = sorted(core_vertices_fast(ven)) == sorted(core_vertices_fast(vc))
    a0, a1 = all_indices(ven, p, which=["F", "Utilde", "U"]), all_indices(vc, p, which=["F", "Utilde", "U"])
    print(f"PASS same core: {same}")
    print(f"original: F = {a0['F']}, tight bound = {a0['Utilde']}, U = {a0['U']}")
    print(f"cover:    F = {a1['F']}, tight bound = {a1['Utilde']}, U = {a1['U']}")
    assert same and a0 == a1 and a1["Utilde"] > a1["F"]
    print("PASS the cover keeps F, the tight bound and U; it is a production venture with the tight bound above F")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["search"]:
        sys.exit(search(a[1], float(a[2]) if len(a) > 2 and a[2] != "restart" else float("inf"), "restart" in a))
    elif a[:1] == ["report"]:
        report()
    elif a[:1] == ["cover"]:
        cover()
    else:
        print(__doc__)
