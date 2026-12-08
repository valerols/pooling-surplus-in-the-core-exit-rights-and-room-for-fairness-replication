"""The search of small communities behind Figures R10 (fig:zero) and fig:scatter (Sections 3 and 5, Appendix R3.1 (app:small)).

Five families of small energy communities, with integer net positions in kWh and a price gap of one euro:
  one hour, 3 households      every profile, positions -4 to 4           needs (1,1,2), (1,2,3), (1,1,1), (1,1,4)
  two hours, 3 households     every profile, positions -2 to 2           needs (1,1,2), (1,1,1)
  three hours, 3 households   6,000 random profiles, positions -3 to 3   needs (1,1,2)
  two hours, 4 households     3,000 random profiles, positions -3 to 3   needs (1,1,1,2)
  three hours, 3 households   1,500 random profiles, positions -3 to 3,  needs (1,1,2)
    with a 2 kWh battery owned by the first household (charging efficiency 0.9), who goes alone with it
    (library 0.5, alone_with_battery=True; the earlier record, with stand-alone costs taken
    without the battery, is ../results/small_communities_alone_without_battery.json)
Each needs vector is taken in every order. Communities that differ only by the order of households are counted once,
and communities with no savings (V = 0) are dropped. For every pair of a community and a needs profile it computes
the fairness budget F exactly (linear program, game_small.needs_budget), the single-group bound U, and the reason for
a zero budget: a dispensable member (M_j = 0 < p_j, Theorem 2(c) (thm:trade(c))), else a split into two groups that do not
trade (U = 0), else a balanced collection of overlapping groups. In convex communities with 0 < F < 1 it also
computes the secession threshold of the Shapley value and checks Theorem thm:shapley on every pair.

Seeds: the random families use numpy.random.default_rng([20261018, family]) with family = 3, 4, 5 (written out).
Run: python small_communities.py   (about two minutes)
Out: ../results/small_communities.json and ../theory/small-data.tex (macros, do not edit by hand)

Written to bring the problem statement's search (code/search_small_communities.py and
code/search_extras.py at the root, seeded with Python's random) into paper1a with recorded seeds.
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np

from game_small import Setup, is_convex, needs_budget, values_battery, values_no_battery
from paths import RESULTS, TEX

MASTER = 20261018
TOL = 1e-9


def families():
    every = lambda n, T, lo, hi: [np.array(f, float).reshape(n, T) for f in itertools.product(range(lo, hi + 1),
                                                                                              repeat=n * T)]

    def drawn(fam, n, T, count):
        rng = np.random.default_rng([MASTER, fam])
        return [rng.integers(-3, 4, size=(n, T)).astype(float) for _ in range(count)]

    yield dict(fam=1, n=3, T=1, how="all, $-4$ to $4$", seed=None, battery=None,
               needs=[(1, 1, 2), (1, 2, 3), (1, 1, 1), (1, 1, 4)], Zs=every(3, 1, -4, 4))
    yield dict(fam=2, n=3, T=2, how="all, $-2$ to $2$", seed=None, battery=None,
               needs=[(1, 1, 2), (1, 1, 1)], Zs=every(3, 2, -2, 2))
    yield dict(fam=3, n=3, T=3, how="6{,}000 random, $-3$ to $3$", seed=[MASTER, 3], battery=None,
               needs=[(1, 1, 2)], Zs=drawn(3, 3, 3, 6000))
    yield dict(fam=4, n=4, T=2, how="3{,}000 random, $-3$ to $3$", seed=[MASTER, 4], battery=None,
               needs=[(1, 1, 1, 2)], Zs=drawn(4, 4, 2, 3000))
    yield dict(fam=5, n=3, T=3, how="1{,}500 random, $-3$ to $3$, storage",
               seed=[MASTER, 5], battery=dict(K=2.0, eta=0.9), needs=[(1, 1, 2)], Zs=drawn(5, 3, 3, 1500))


def shapley(st: Setup, v) -> np.ndarray:
    n = st.n
    phi = np.zeros(n)
    for S in range(1 << n):
        s = bin(S).count("1")
        for i in range(n):
            if not (S >> i) & 1:
                phi[i] += math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) * (v[S | (1 << i)] - v[S])
    return phi


def alpha_bar(st: Setup, v, r, p) -> float:
    """Secession threshold of r: min{1, min over proper S with r(S) > p(S) of (r(S) - v(S)) / (r(S) - p(S))}."""
    rs, ps = st.sums(r), st.sums(p)
    best = 1.0
    for S in st.proper:
        if rs[S] > ps[S] + TOL:
            best = min(best, (rs[S] - v[S]) / (rs[S] - ps[S]))
    return max(best, 0.0)


def single_group_bound(st: Setup, v, p) -> float:
    """U of equation (Equation 3 (eq:U)): min{1, min over Q with p(Q) > M(Q) of (M(Q) - v(Q)) / (p(Q) - v(Q))}."""
    V = v[st.full]
    ps = st.sums(p)
    best = 1.0
    for Q in st.proper:
        MQ = V - v[st.full & ~Q]
        if ps[Q] > MQ + TOL:
            best = min(best, (MQ - v[Q]) / (ps[Q] - v[Q]))
    return max(best, 0.0)


def fmt(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def main():
    rows, scatter = [], {3: set(), 4: set()}
    tot = dict(communities=0, pairs=0, zero=0, disp=0, split=0, pinned=0, convex_pairs=0, shapley_checked=0)
    worst = dict(ratio=None, slack=None)
    for f in families():
        st, n = Setup(f["n"]), f["n"]
        k = math.comb(n, n // 2)
        seen = set()
        cnt = dict(communities=0, pairs=0, zero=0, disp=0, split=0, pinned=0, convex_pairs=0)
        for Z in f["Zs"]:
            key = tuple(sorted(map(tuple, Z.tolist())))
            if f["battery"] is None and key in seen:
                continue
            if f["battery"] is not None:
                key = (tuple(Z[0].tolist()), tuple(sorted(map(tuple, Z[1:].tolist()))))
                if key in seen:
                    continue
            seen.add(key)
            if f["battery"] is None:
                v = values_no_battery(st, Z)
            else:
                v = values_battery(st, Z, [f["battery"]["K"]] + [0.0] * (n - 1), f["battery"]["eta"], alone_with_battery=True)
            V = v[st.full]
            if V < TOL:
                continue
            cnt["communities"] += 1
            M = np.array([V - v[st.full & ~(1 << j)] for j in range(n)])
            conv = is_convex(st, v)
            phi = shapley(st, v) if conv else None
            for needs in f["needs"]:
                for perm in sorted(set(itertools.permutations(needs))):
                    p = V * np.array(perm, float) / sum(perm)
                    F = needs_budget(st, v, p)
                    assert F is not None
                    U = single_group_bound(st, v, p)
                    assert F <= U + 1e-7, (f["fam"], Z.tolist(), perm, F, U)
                    cnt["pairs"] += 1
                    if F < 1e-6:
                        cnt["zero"] += 1
                        if np.any((M < TOL) & (p > TOL)):
                            cnt["disp"] += 1
                        elif U < 1e-6:
                            cnt["split"] += 1
                        else:
                            cnt["pinned"] += 1
                    if conv:
                        cnt["convex_pairs"] += 1
                        if 1e-6 < F < 1 - 1e-6:
                            a = alpha_bar(st, v, phi, p)
                            slack = a - F / (k - (k - 1) * F)
                            assert slack > -1e-7, (f["fam"], Z.tolist(), perm, F, a)
                            tot["shapley_checked"] += 1
                            worst["slack"] = slack if worst["slack"] is None else min(worst["slack"], slack)
                            worst["ratio"] = a / F if worst["ratio"] is None else min(worst["ratio"], a / F)
                            scatter[n].add((round(F, 3), round(a, 3)))
        for key in cnt:
            tot[key] += cnt[key]
        rows.append(dict(fam=f["fam"], n=n, T=f["T"], how=f["how"], seed=f["seed"], battery=f["battery"],
                         needs=f["needs"], **cnt))
        print(f"family {f['fam']}: {cnt}", flush=True)
    assert tot["zero"] == tot["disp"] + tot["split"] + tot["pinned"]

    out = dict(families=rows, totals=tot, shapley_worst_ratio=worst["ratio"], shapley_min_slack=worst["slack"],
               scatter={str(n): sorted(scatter[n]) for n in scatter})
    with open(RESULTS / "small_communities.json", "w") as fh:
        json.dump(out, fh, indent=1)

    mac = {}
    mac["smallrows"] = "\n".join(
        f"{r['n']} & {r['T']} & {r['how']} & {fmt(r['communities'])} & {fmt(r['pairs'])} & {fmt(r['convex_pairs'])} & "
        f"{fmt(r['zero'])} \\\\" for r in rows)
    for key in ("communities", "pairs", "zero", "disp", "split", "pinned", "convex_pairs"):
        mac["small" + key.replace("_", "")] = fmt(tot[key])
    mac["smallpos"] = "%.1f" % (100 * (tot["pairs"] - tot["zero"]) / tot["pairs"])
    mac["smallzeroshare"] = "%.1f" % (100 * tot["zero"] / tot["pairs"])
    mac["smalldispshare"] = "%.1f" % (100 * tot["disp"] / tot["pairs"])
    mac["smallsplitshare"] = "%.1f" % (100 * tot["split"] / tot["pairs"])
    mac["smallpinnedshare"] = "%.2f" % (100 * tot["pinned"] / tot["pairs"])
    mac["smalldispofzero"] = "%.0f" % (100 * tot["disp"] / tot["zero"])
    mac["scatterthree"] = " ".join("(%s,%s)" % q for q in sorted(scatter[3]))
    mac["scatterfour"] = " ".join("(%s,%s)" % q for q in sorted(scatter[4]))
    mac["scattercount"] = fmt(len(scatter[3]) + len(scatter[4]))
    mac["scatterthreecount"] = fmt(len(scatter[3]))
    mac["scatterfourcount"] = fmt(len(scatter[4]))
    mac["scatterchecked"] = fmt(tot["shapley_checked"])
    mac["scatterbelowhalf"] = fmt(sum(1 for n in scatter for F, a in scatter[n] if a < F / 2 - 1e-9))
    mac["scatterworst"] = "%.2f" % worst["ratio"]
    with open(TEX / "small-data.tex", "w") as fh:
        fh.write("% generated by code/small_communities.py -- do not edit by hand\n")
        for name, val in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (name, val))
    print(f"totals {tot}; Shapley bound checked on {tot['shapley_checked']} convex pairs, smallest slack "
          f"{worst['slack']:.2e}, smallest ratio abar/F {worst['ratio']:.3f}; scatter points "
          f"{len(scatter[3])} + {len(scatter[4])}")


if __name__ == "__main__":
    main()
