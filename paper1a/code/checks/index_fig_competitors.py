"""index_fig_competitors.py: exact search for the three-member example of the geometric figure that compares the claims
budget F with three rival indices on one core: A_far (room from the stable split farthest from the claims split), D1
(the distance ratio of Remark 10 (rem:distance), l1 norm) and Lam (uniform coverage)..

Search space, stage A (street variants, for continuity with fig-street.tex): three members, V = 9, singletons worth 0,
pairs worth an integer 0..8, targets p > 0 in multiples of 1/4 with p(N) = 9. Stage B: the same with singletons in
{0, 1, 2}, up to relabelling of the members (singletons in nondecreasing order). Stage C: V = 12, singletons 0, pairs 0..11, targets in multiples of 1/2.

A candidate is kept only if (criteria 4b of the brief):
  (a) the core is a polygon with three to six vertices;
  (b) 0 < F < 1;
  (c) F, A_far, D1 and Lam are pairwise at least 1/20 apart;
  (d) each of the four values has a denominator of at most 20;
  (e) A_far has a unique farthest vertex (no tie rule needed).
The search tallies how often A_far = F with and without a tie and, before any filter on gaps or denominators
("raw"), how often A_far < F and D1 > F occur together. It keeps three families, flagged in the output:
  "four"   all of (a) to (d): F, A_far, D1 and Lam pairwise distinct (with (e) applied in the report);
  "three"  A_far = F with a unique farthest vertex, and F, D1, Lam pairwise at least 1/20 apart;
  "far"    A_far < F by the menu's tie rule (tied farthest vertices), D1 = F, and F, A_far, Lam at least 1/20 apart.

Method: a fast exact screen (integers and fractions.Fraction; for three members the core is the box lo_i <= x_i <= hi_i
on the plane x(N) = V, with lo_i = v(i) and hi_i = V - v(jk)), then kept candidates are recomputed with the
library index_menu_lib (duality formula for F, exact simplex for D1 and Lam) and the two must agree: every candidate of
the families "four" and "three", every 25th of the family "far", and every candidate the report prints. No random draws.

  python3 code/checks/index_fig_competitors.py search A [seconds] [restart]   resumable: one chunk per value of v(12), saved
                                                                           as it goes; restart discards saved progress
  python3 code/checks/index_fig_competitors.py report               ranks the candidates and prints the details of the best
(run from paper1a/). Output: results/index-fig-competitors/candidates_<stage>.jsonl and progress_<stage>.json.
"""
import os, sys, json, time
from fractions import Fraction as Fr
from itertools import product
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import (Venture, proper_groups, budget, uniform_coverage, dist1, alpha_bar, all_indices, F_lp,  # noqa
                         lp_exact, core_vertices_fast, street)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "index-fig-competitors")
GAP = Fr(1, 20); MAXDEN = 20
STAGES = {"A": dict(V=9, singles=[0], pairs=range(0, 9), step=Fr(1, 4)),
          "B": dict(V=9, singles=[0, 1, 2], pairs=range(0, 9), step=Fr(1, 4)),
          "C": dict(V=12, singles=[0], pairs=range(0, 12), step=Fr(1, 2))}
PAIRS = [(0, 1), (0, 2), (1, 2)]


def make(V, s, w):
    v = {frozenset({i}): Fr(s[i]) for i in range(3)}
    for (i, j), x in zip(PAIRS, w):
        v[frozenset({i, j})] = Fr(x)
    return Venture(3, v, V)


def box_vertices(V, lo, hi):
    """Vertices of {x: lo <= x <= hi, x(N) = V} (exact). Empty list if the set is empty."""
    found = set()
    for i, j in PAIRS:
        k = 3 - i - j
        for a in (lo[i], hi[i]):
            for b in (lo[j], hi[j]):
                x = [None] * 3; x[i] = a; x[j] = b; x[k] = V - a - b
                if all(lo[t] <= x[t] <= hi[t] for t in range(3)):
                    found.add(tuple(x))
    return sorted(found)


def F_three(V, s, w, p):
    """Duality formula for three members: min{1, E/D} over the five minimal balanced collections."""
    best = Fr(1)
    colls = [[((0,), 1), ((1,), 1), ((2,), 1)], [((0,), 1), ((1, 2), 1)], [((1,), 1), ((0, 2), 1)], [((2,), 1), ((0, 1), 1)],
             [((0, 1), Fr(1, 2)), ((0, 2), Fr(1, 2)), ((1, 2), Fr(1, 2))]]
    val = {(0,): s[0], (1,): s[1], (2,): s[2], (0, 1): w[0], (0, 2): w[1], (1, 2): w[2]}
    for coll in colls:
        E = V - sum(c * val[S] for S, c in coll)
        D = sum(c * max(sum(p[i] for i in S) - val[S], 0) for S, c in coll)
        if D > 0 and Fr(E) / D < best:
            best = Fr(E) / D
    return best


def thr(V, lo, hi, r, p):
    """Secession threshold of anchor r for the box core: largest a in [0, 1] with r + a (p - r) in the box."""
    a = Fr(1)
    for i in range(3):
        d = p[i] - r[i]
        if d > 0 and r[i] + d > hi[i]:
            a = min(a, Fr(hi[i] - r[i]) / d)
        if d < 0 and r[i] + d < lo[i]:
            a = min(a, Fr(r[i] - lo[i]) / (-d))
    return a


def lam_three(V, lo, hi, p):
    """Uniform coverage for three members, exact: the largest lam in [0, 1] such that the box max(lo, lam p) <= x <= hi
    meets the plane x(N) = V, that is lam p_i <= hi_i for every i and g(lam) = sum_i max(lo_i, lam p_i) <= V."""
    cap = min([Fr(1)] + [Fr(hi[i]) / p[i] for i in range(3)])
    g = lambda lam: sum(max(lo[i], lam * p[i]) for i in range(3))
    if g(cap) <= V:
        return cap
    pts = sorted(set([Fr(0)] + [Fr(lo[i]) / p[i] for i in range(3) if Fr(lo[i]) / p[i] < cap] + [cap]))
    for a, b in zip(pts, pts[1:]):
        if g(a) <= V < g(b):
            return a + (b - a) * (V - g(a)) / (g(b) - g(a))
    raise AssertionError("no crossing")


def dist1_three(V, lo, hi, p):
    """l1 distance from p (with p(N) = V) to the nonempty box core: twice the larger of the total shortfall below lo and
    the total excess above hi (the positive and negative parts of x - p have equal sums on the plane x(N) = V)."""
    return 2 * max(sum(max(lo[i] - p[i], 0) for i in range(3)), sum(max(p[i] - hi[i], 0) for i in range(3)))


def small(x):
    return x.denominator <= MAXDEN


def screen(V, s, w, p, tally):
    """Fast exact screen. Returns None or a dict with F and A_far (criteria a, b and the parts of c, d on F and A_far).
    A_far follows the menu's rule: the threshold at the l1-farthest vertex, and among tied farthest vertices the largest
    threshold; `unique` records whether the farthest vertex is unique (criterion e), which is applied in the report.
    tally counts, among candidates with a polygon core and 0 < F < 1, how often A_far = F with and without a tie."""
    lo = s; hi = [V - w[2], V - w[1], V - w[0]]
    if any(lo[i] > hi[i] for i in range(3)):
        return None
    verts = box_vertices(V, lo, hi)
    if not 3 <= len(verts) <= 6:
        return None
    if all(lo[i] <= p[i] <= hi[i] for i in range(3)):
        return None
    F = F_three(V, s, w, p)
    if not 0 < F < 1:
        return None
    d = [sum(abs(x[i] - p[i]) for i in range(3)) for x in verts]
    dmax = max(d)
    tied = [x for x, dd in zip(verts, d) if dd == dmax]
    ths = [thr(V, lo, hi, x, p) for x in tied]
    Afar = max(ths); far = tied[ths.index(Afar)]
    unique = len(tied) == 1
    tally[("unique" if unique else "tie") + (", A_far = F" if Afar == F else ", A_far < F")] += 1
    D1 = 1 - Fr(dist1_three(V, lo, hi, p)) / dmax
    tally["raw: " + ("A_far < F" if Afar < F else "A_far = F") + (" and D1 > F" if D1 > F else " and D1 = F")] += 1
    if not (small(F) and small(Afar)) or 0 < F - Afar < GAP:
        return None
    if Afar == F and not unique:
        return None
    return dict(F=F, Afar=Afar, far=far, dmax=dmax, verts=verts, unique=unique, n_tied=len(tied))


def targets(V, step):
    m = int(V / step)
    for a in range(1, m - 1):
        for b in range(1, m - a):
            yield (a * step, b * step, (m - a - b) * step)


def search(stage, budget_s, restart=False):
    cfg = STAGES[stage]; V = cfg["V"]
    os.makedirs(OUT, exist_ok=True)
    prog_path = os.path.join(OUT, f"progress_{stage}.json"); cand_path = os.path.join(OUT, f"candidates_{stage}.jsonl")
    fresh = dict(stage=stage, done=[], tested=0, screened=0, kept=0, tally={}, why={}, families={})
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) and not restart else fresh
    if not prog["done"]:
        open(cand_path, "w").close()
    T = list(targets(V, cfg["step"])); t0 = time.time()
    chunks = [(s, w12) for s in product(cfg["singles"], repeat=3) if s[0] <= s[1] <= s[2] for w12 in cfg["pairs"]]
    for s, w12 in chunks:
        key = f"{s}|{w12}"
        if key in prog["done"]:
            continue
        if time.time() - t0 > budget_s:
            print(f"time budget reached; {len(prog['done'])} of {len(chunks)} chunks done"); return 2
        rows = []; tested = screened = 0; tally = Counter(); why = Counter(); fam = Counter()
        for w13, w23 in product(cfg["pairs"], repeat=2):
            w = (w12, w13, w23)
            for p in T:
                tested += 1
                r = screen(V, list(s), w, p, tally)
                if r is None:
                    continue
                screened += 1
                ven = make(V, s, w)
                lo_, hi_ = list(s), [V - w[2], V - w[1], V - w[0]]
                Lam = lam_three(V, lo_, hi_, p)
                d1 = dist1_three(V, lo_, hi_, p)
                if screened % 200 == 0:
                    assert Lam == uniform_coverage(ven, p) and d1 == dist1(ven, p), (s, w, p)
                D1 = 1 - Fr(d1) / r["dmax"]
                F_, A_ = r["F"], r["Afar"]
                if not (small(Lam) and small(D1)):
                    why["a denominator of Lam or D1 above 20"] += 1; continue
                if Lam == F_ or 0 < Lam - F_ < GAP or 0 < D1 - F_ < GAP or (D1 > F_ and abs(Lam - D1) < GAP):
                    why["Lam = F" if Lam == F_ else "a gap among F, D1, Lam below 1/20"] += 1; continue
                if A_ < F_ and D1 > F_:
                    family = "four"
                elif A_ == F_ and D1 > F_:
                    family = "three"
                elif A_ < F_ and D1 == F_:
                    family = "far"
                else:
                    why["A_far = F and D1 = F"] += 1; continue
                fam[family] += 1
                vals = dict(F=F_, Afar=A_, D1=D1, Lam=Lam)
                if family != "far" or fam[family] % 25 == 0:
                    lib = all_indices(ven, p, which=["F", "Afar", "D1", "Lam"])
                    assert all(lib[k] == vals[k] for k in vals), (s, w, p, vals, lib)
                rows.append(dict(V=V, singles=list(s), pairs=list(w), p=[str(x) for x in p],
                                 values={k: str(x) for k, x in vals.items()}, n_vertices=len(r["verts"]),
                                 unique_far=r["unique"], n_tied_far=r["n_tied"], family=family))
        with open(cand_path, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        prog["done"].append(key); prog["tested"] += tested; prog["screened"] += screened; prog["kept"] += len(rows)
        for k, c in tally.items():
            prog["tally"][k] = prog["tally"].get(k, 0) + c
        for k, c in why.items():
            prog["why"][k] = prog["why"].get(k, 0) + c
        for k, c in fam.items():
            prog["families"][k] = prog["families"].get(k, 0) + c
        json.dump(prog, open(prog_path, "w"))
        print(f"chunk singles={s} v12={w12}: tested {tested}, passed the screen {screened}, kept {len(rows)} {dict(fam)}"); sys.stdout.flush()
    print(f"stage {stage} complete: tested {prog['tested']}, passed the screen {prog['screened']}, kept {prog['kept']}")
    print("kept, by family: " + ("; ".join(f"{k}: {c}" for k, c in sorted(prog["families"].items())) or "none"))
    print("passed the screen but dropped: " + "; ".join(f"{k}: {c}" for k, c in sorted(prog["why"].items())))
    print("polygon core and 0 < F < 1, by farthest vertex: " + "; ".join(f"{k}: {c}" for k, c in sorted(prog["tally"].items())))
    return 0




def argmin_dist1(ven, p):
    """A stable split nearest to p in the l1 norm (exact simplex; the nearest split need not be unique)."""
    n = ven.n; A_ub, b_ub = [], []
    for S in ven.groups:
        A_ub.append([-(Fr(1) if i in S else Fr(0)) for i in range(n)] + [Fr(0)] * n); b_ub.append(-ven.v[S])
    for i in range(n):
        r1 = [Fr(0)] * (2 * n); r1[i] = Fr(1); r1[n + i] = Fr(-1); A_ub.append(r1); b_ub.append(p[i])
        r2 = [Fr(0)] * (2 * n); r2[i] = Fr(-1); r2[n + i] = Fr(-1); A_ub.append(r2); b_ub.append(-p[i])
    st, val, x = lp_exact([Fr(0)] * n + [Fr(-1)] * n, A_ub, b_ub, [[Fr(1)] * n + [Fr(0)] * n], [ven.V])
    assert st == 'optimal'
    return tuple(x[:n]), -val


def argmax_lam(ven, p):
    """A stable split x >= Lam p (exact simplex)."""
    n = ven.n; A_ub, b_ub = [], []
    for S in ven.groups:
        A_ub.append([-(Fr(1) if i in S else Fr(0)) for i in range(n)] + [Fr(0)]); b_ub.append(-ven.v[S])
    for i in range(n):
        r = [Fr(0)] * (n + 1); r[i] = Fr(-1); r[n] = p[i]; A_ub.append(r); b_ub.append(Fr(0))
    A_ub.append([Fr(0)] * n + [Fr(1)]); b_ub.append(Fr(1))
    st, val, x = lp_exact([Fr(0)] * n + [Fr(1)], A_ub, b_ub, [[Fr(1)] * n + [Fr(0)]], [ven.V])
    assert st == 'optimal'
    return tuple(x[:n]), val


def tup(x):
    return "(" + ", ".join(str(t) for t in x) + ")"


def details(row):
    V = row["V"]; s = row["singles"]; w = row["pairs"]; p = tuple(Fr(x) for x in row["p"])
    ven = make(V, s, w)
    lib = all_indices(ven, p, which=["F", "Afar", "D1", "Lam", "Anuc", "Acen", "Utilde"])
    assert all(lib[k] == Fr(row["values"][k]) for k in row["values"]), "library disagrees with the stored values"
    verts = core_vertices_fast(ven)
    F, r = F_lp(ven, p); assert F == lib["F"]
    mix = tuple((1 - F) * r[i] + F * p[i] for i in range(3)); assert ven.in_core(mix)
    d = [sum(abs(x[i] - p[i]) for i in range(3)) for x in verts]; dmax = max(d)
    near, dmin = argmin_dist1(ven, p); xl, lam = argmax_lam(ven, p)
    assert ven.in_core(near) and ven.in_core(xl) and lam == lib["Lam"] and 1 - dmin / dmax == lib["D1"]
    print(f"  V = {V}; singletons {tup(s)}; pairs v(12), v(13), v(23) = {tup(w)}; target p = {tup(p)}")
    print(f"  F = {lib['F']}, A_far = {lib['Afar']}, D1 = {lib['D1']}, Lam = {lib['Lam']}"
          f"   (also A_nuc = {lib['Anuc']}, A_cen = {lib['Acen']}, U-tilde = {lib['Utilde']})")
    print(f"  core vertices ({len(verts)}): " + ", ".join(tup(x) for x in verts))
    print(f"  best anchor r* = {tup(r)} (threshold {alpha_bar(ven, r, p)}); mix (1 - F) r* + F p = {tup(mix)}")
    for x, dd in zip(verts, d):
        if dd == dmax:
            print(f"  farthest vertex from p (l1 distance {dd}): {tup(x)}, threshold {alpha_bar(ven, x, p)}")
    print(f"  a nearest stable split to p (l1 distance {dmin}): {tup(near)};  D1 = 1 - {dmin}/{dmax}")
    print(f"  a stable split with x >= Lam p: {tup(xl)};  Lam p = {tup(tuple(lam * t for t in p))}")


def rank_key(row):
    vals = sorted(set(Fr(x) for x in row["values"].values()))
    street_dist = (sum(abs(a - b) for a, b in zip(row["pairs"], (6, 3, 0))) + sum(row["singles"])
                   + sum(abs(Fr(a) - b) for a, b in zip(row["p"], (Fr(9, 4), Fr(9, 4), Fr(9, 2)))))
    return (sum(x.denominator for x in vals), max(x.denominator for x in vals), street_dist, row["n_vertices"])


def report(top=3):
    for stage in STAGES:
        prog_path = os.path.join(OUT, f"progress_{stage}.json")
        if not os.path.exists(prog_path):
            print(f"stage {stage}: not run"); continue
        prog = json.load(open(prog_path)); cfg = STAGES[stage]
        nchunks = len([1 for s in product(cfg["singles"], repeat=3) if s[0] <= s[1] <= s[2] for _ in cfg["pairs"]])
        rows = [json.loads(l) for l in open(os.path.join(OUT, f"candidates_{stage}.jsonl"))]
        print(f"\n===== stage {stage}: {len(prog['done'])} of {nchunks} chunks; tested {prog['tested']}, passed the screen "
              f"{prog['screened']}, kept {prog['kept']} =====")
        print("kept, by family: " + ("; ".join(f"{k}: {c}" for k, c in sorted(prog["families"].items())) or "none"))
        print("passed the screen but dropped: " + "; ".join(f"{k}: {c}" for k, c in sorted(prog["why"].items())))
        print("polygon core and 0 < F < 1: " + "; ".join(f"{k}: {c}" for k, c in sorted(prog["tally"].items())))
        four = [r for r in rows if r["family"] == "four"]
        print(f"family four (the figure of the brief): {len(four)} candidates, {sum(r['unique_far'] for r in four)} with a "
              f"unique farthest vertex (criterion e)")
        for fam_ in ("four", "three", "far"):
            best = sorted([r for r in rows if r["family"] == fam_], key=rank_key)[:top]
            for k, row in enumerate(best, 1):
                print(f"\nstage {stage}, family {fam_}, rank {k} (key {tuple(str(t) for t in rank_key(row))}):")
                details(row)
    print("\nreport complete")


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report(); sys.exit(0)
    if sys.argv[1:2] == ["search"]:
        sys.exit(search(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else float("inf"), restart="restart" in sys.argv))
    print(__doc__)
