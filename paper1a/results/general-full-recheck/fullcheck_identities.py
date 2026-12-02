"""fullcheck_identities.py: exact integer checks of Lemmas gen-form, gen-pair and gen-sandwich (recheck part 1 (iii)).

Master seed 20261201 (fullcheck_common.MASTER); game g of cell (K, n, R) uses default_rng([MASTER, 3, K, n, R, g]).
All arithmetic is in exact integers (numpy int64 on small integers). What it would detect:
  - a wrong sign or a missing case in gen-form(a) (slack = max_k Z^{k*k}(S)) or gen-form(c) (Pi = sum_i iota(N-i)
    and the per-member formula, and Lemma 2 (lem:vertex));
  - a coalition where the pair bound of gen-pair fails for some dual-price split (all optimal systems are tried,
    including grand-coalition ties that the lemma allows);
  - a failure of the sandwich gen-sandwich(a) or of the condition of gen-sandwich(b) when the y_k(N) are distinct.
Small integer ranges R make ties frequent on purpose. Games with ties are kept for gen-form and gen-pair (which allow
them) and counted separately for gen-sandwich (which assumes distinct y_k(N)); for those the script also records
whether the sandwich would fail without its hypothesis.
Usage: python3 fullcheck_identities.py <output.json>
"""
import itertools
import json
import sys
import time

import numpy as np

from fullcheck_common import MASTER


def run():
    out = dict(script="fullcheck_identities.py", master=MASTER, cells=[])
    totals = dict(games=0, coalitions=0, fail_form=0, fail_pi=0, fail_vertex=0, fail_pair=0, pair_checks=0,
                  distinct_games=0, fail_sandwich=0, fail_sandwich_b=0, tie_games=0, tie_sandwich_violations=0)
    for K in (2, 3, 4):
        for n in (2, 3, 4, 5, 6, 7):
            for R in (3, 6, 20):
                cell = dict(K=K, n=n, R=R, games=0, distinct=0, failures=0, tie_sandwich_violations=0)
                for g in range(150):
                    seed = [MASTER, 3, K, n, R, g]
                    rng = np.random.default_rng(seed)
                    y = rng.integers(0, R + 1, size=(n, K)).astype(np.int64)
                    yN = y.sum(axis=0)
                    opt = [k for k in range(K) if yN[k] == yN.min()]
                    distinct = len(set(yN.tolist())) == K
                    subsets = [S for r in range(1, n) for S in itertools.combinations(range(n), r)]
                    fails = 0
                    for ks in opt:
                        for S in subsets:
                            yS = y[list(S)].sum(axis=0)
                            iota = int(yS[ks] - yS.min())
                            if iota != int(max(yS[ks] - yS[k] for k in range(K))) or iota < 0:
                                fails += 1; totals["fail_form"] += 1
                            for j, k in itertools.combinations(range(K), 2):
                                others = [l for l in range(K) if l not in (j, k)]
                                if all(min(yN[j], yN[k]) < yN[l] for l in others):
                                    totals["pair_checks"] += 1
                                    ZS = int(yS[j] - yS[k]); ZN = int(yN[j] - yN[k])
                                    bound = abs(ZS) if ZS * ZN < 0 else 0
                                    if iota < bound:
                                        fails += 1; totals["fail_pair"] += 1
                        M = [int(yN[ks] - (yN - y[i]).min()) for i in range(n)]
                        Pi = sum(M) - int(yN[ks])
                        iotas = [int((yN - y[i])[ks] - (yN - y[i]).min()) for i in range(n)]
                        formula = [max((int(y[i, k] - y[i, ks]) + int(yN[ks] - yN[k])) for k in range(K))
                                   for i in range(n)]
                        vertex = [max(max(0, int(y[i, k] - y[i, ks]) - int(yN[k] - yN[ks])) for k in range(K))
                                  for i in range(n)]
                        if Pi != sum(iotas):
                            fails += 1; totals["fail_pi"] += 1
                        if iotas != formula:
                            fails += 1; totals["fail_form"] += 1
                        if Pi != sum(vertex):
                            fails += 1; totals["fail_vertex"] += 1
                        if any(int(yN[ks] - yN[k]) > 0 for k in range(K)):
                            fails += 1; totals["fail_form"] += 1
                    ks = opt[0]
                    viol_tie = 0
                    for S in subsets:
                        yS = y[list(S)].sum(axis=0)
                        iota = int(yS[ks] - yS.min())
                        low = up = sq = 0
                        for j, k in itertools.combinations(range(K), 2):
                            ZS = int(yS[j] - yS[k]); ZN = int(yN[j] - yN[k])
                            term = abs(ZS) if ZS * ZN < 0 else 0
                            others = [l for l in range(K) if l not in (j, k)]
                            if all(max(yN[j], yN[k]) < yN[l] for l in others):
                                low += term
                            up += term
                            sq += term * term
                        ok_a = (low <= iota <= up) and iota * iota <= sq
                        if distinct:
                            if not ok_a:
                                fails += 1; totals["fail_sandwich"] += 1
                            if iota > low:
                                j = ks
                                found = False
                                for k in range(K):
                                    if k == j:
                                        continue
                                    if int(yS[j] - yS[k]) == iota and yN[j] - yN[k] < 0 < yS[j] - yS[k]:
                                        for l in range(K):
                                            if l in (j, k):
                                                continue
                                            if yN[j] - yN[k] <= yN[j] - yN[l] < 0:
                                                found = True
                                if not found:
                                    fails += 1; totals["fail_sandwich_b"] += 1
                        elif not ok_a:
                            viol_tie += 1
                    totals["games"] += 1
                    totals["coalitions"] += len(subsets)
                    cell["games"] += 1
                    cell["distinct"] += int(distinct)
                    cell["failures"] += fails
                    cell["tie_sandwich_violations"] += viol_tie
                    totals["distinct_games"] += int(distinct)
                    totals["tie_games"] += int(not distinct)
                    totals["tie_sandwich_violations"] += viol_tie
                out["cells"].append(cell)
    out["totals"] = totals
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = run()
    res["seconds"] = round(time.time() - t0, 1)
    res["seed_rule"] = "default_rng([MASTER, 3, K, n, R, g]) for game g of cell (K, n, R)"
    with open(sys.argv[1], "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["totals"]), res["seconds"])
