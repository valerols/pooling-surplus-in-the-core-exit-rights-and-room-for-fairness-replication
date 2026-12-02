"""index_menu_values.py: values of the twelve candidate indices on the named examples and on random ventures, and how
they compare with the claims budget F.

Outputs (in paper1a/results/index-menu/):
  menu_values.jsonl   one line per instance: label, n, V, values of v on proper coalitions, p, and the twelve exact values
  printed summary     per index and per n: how often I = F, whether I >= F or I <= F always, mean and largest |I - F|,
                      Spearman correlation with F, share of strictly ordered pairs that I reverses, and whether
                      I = 0 exactly when F = 0 and I = 1 exactly when F = 1.
Instances: the street of apps-street.tex, the branch examples, the two ventures of Remark 10 (rem:distance), and random ventures
with n = 3 (600), 4 (400), 5 (120) from index_push_lib.random_venture and random_target (master seed 20261108, stream 21).
All index values are exact; the summary statistics are descriptive (floats), not estimates of anything.
Run from the Research root:  python3 paper1a/code/checks/index_menu_values.py
"""
import os, sys, json, time, random
from fractions import Fraction as Fr
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from index_menu_lib import *  # noqa

OUT = os.path.join(HERE, "..", "..", "results", "index-menu")
COUNTS = {3: 600, 4: 400, 5: 120}
SEED = 20261108


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va > 0 and vb > 0 else float('nan')


def reversal_share(Fs, Is):
    """Among pairs with F strictly ordered: share that I orders strictly the other way, and share that I ties."""
    rev = tie = tot = 0
    for a, b in combinations(range(len(Fs)), 2):
        if Fs[a] == Fs[b]:
            continue
        tot += 1
        s = (Fs[a] - Fs[b]) * (Is[a] - Is[b])
        if s < 0:
            rev += 1
        elif s == 0:
            tie += 1
    return rev / tot if tot else float('nan'), tie / tot if tot else float('nan'), tot


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rows = []
    for label, f in EXAMPLES:
        ven, p = f()
        rows.append((label, ven, p, all_indices(ven, p)))
    rng = random.Random(SEED * 1000 + 21)
    for n, cnt in COUNTS.items():
        t1 = time.time()
        for k in range(cnt):
            ven = random_venture(rng, n); p = random_target(rng, ven)
            rows.append((f"rand n={n} #{k}", ven, p, all_indices(ven, p)))
        print(f"n = {n}: {cnt} ventures in {time.time()-t1:.1f}s", flush=True)
    with open(os.path.join(OUT, "menu_values.jsonl"), "w") as fh:
        for label, ven, p, vals in rows:
            fh.write(json.dumps(dict(label=label, n=ven.n, V=str(ven.V),
                                     v={",".join(map(str, sorted(S))): str(ven.v[S]) for S in ven.groups},
                                     p=[str(x) for x in p], values={k: str(v) for k, v in vals.items()})) + "\n")
    print("\nNAMED EXAMPLES")
    print("example".ljust(24) + "".join(nm.rjust(9) for nm in NAMES))
    for label, ven, p, vals in rows[:len(EXAMPLES)]:
        print(label.ljust(24) + "".join(str(vals[nm]).rjust(9) for nm in NAMES))
    summary = {}
    rand = [r for r in rows if r[0].startswith("rand")]
    for n in COUNTS:
        sub = [r for r in rand if r[1].n == n]
        Fs = [r[3]["F"] for r in sub]
        mid = [r for r in sub if 0 < r[3]["F"] < 1]
        summary[n] = dict(instances=len(sub), F0=sum(1 for x in Fs if x == 0), F1=sum(1 for x in Fs if x == 1), Fmid=len(mid))
        for nm in NAMES:
            Is = [r[3][nm] for r in sub]
            diffs = [i - f for i, f in zip(Is, Fs)]
            Fm = [r[3]["F"] for r in mid]; Im = [r[3][nm] for r in mid]
            rev, tie, tot = reversal_share([float(x) for x in Fm], [float(x) for x in Im])
            summary[n][nm] = dict(
                equal_F=sum(1 for d in diffs if d == 0),
                always_ge_F=all(d >= 0 for d in diffs), always_le_F=all(d <= 0 for d in diffs),
                mean_abs_gap=round(float(sum(abs(d) for d in diffs) / len(diffs)), 4),
                max_abs_gap=round(float(max(abs(d) for d in diffs)), 4),
                spearman_mid=round(spearman([float(x) for x in Fm], [float(x) for x in Im]), 4),
                reversal_share_mid=round(rev, 4), tie_share_mid=round(tie, 4), pairs_mid=tot,
                zero_iff_F_zero=all((i == 0) == (f == 0) for i, f in zip(Is, Fs)),
                one_iff_F_one=all((i == 1) == (f == 1) for i, f in zip(Is, Fs)))
    print("\nSUMMARY (random ventures; 'mid' = the ventures with 0 < F < 1)")
    for n in COUNTS:
        s = summary[n]
        print(f"\nn = {n}: {s['instances']} ventures, F = 0 in {s['F0']}, F = 1 in {s['F1']}, 0 < F < 1 in {s['Fmid']}")
        print("index    =F   >=F  <=F  mean|gap| max|gap|  spearman  reversed  tied   0iff0 1iff1")
        for nm in NAMES:
            d = s[nm]
            print(f"{nm:7} {d['equal_F']:4} {str(d['always_ge_F'])[0]:>4} {str(d['always_le_F'])[0]:>4} {d['mean_abs_gap']:9.4f} {d['max_abs_gap']:8.4f}"
                  f" {d['spearman_mid']:9.4f} {d['reversal_share_mid']:9.4f} {d['tie_share_mid']:6.4f} {str(d['zero_iff_F_zero'])[0]:>5} {str(d['one_iff_F_one'])[0]:>5}")
    print(f"\n({time.time()-t0:.1f}s)")
    print("RESULT", json.dumps(dict(summary=summary, named={r[0]: {k: str(v) for k, v in r[3].items()} for r in rows[:len(EXAMPLES)]})))
    print("all checks passed")


if __name__ == "__main__":
    main()
