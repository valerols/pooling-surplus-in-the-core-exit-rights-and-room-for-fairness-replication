"""Independent reading of the general-market record files, to recheck the numbers quoted in Section 7 of the note.
Usage: python3 -I recheck_section7.py <record folder>"""
import json, sys, os, math
from collections import defaultdict
R = sys.argv[1]
L = lambda f: json.load(open(os.path.join(R, f)))

print("== identities")
d = L('general_identities.json')['records']; print(d)

print("== pilimit")
P = L('general_pilimit.json')['records']
print("cells", len(P), "markets per cell", set(r['markets'] for r in P))
keys = sorted(set((r['law'], r['K'], r['types']) for r in P))
for k in keys:
    rows = sorted([r for r in P if (r['law'], r['K'], r['types']) == k], key=lambda r: r['n'])
    print(k)
    for r in rows:
        naive = r['c0_without_top_two']
        rn = r['mean_Pi'] / naive
        print("  n=%3d ratio=%.4f se=%.4f z_c0=%.2f  ratio_naive=%.4f z_naive=%.1f var/n=%.5f c0=%.6f" % (
            r['n'], r['ratio'], r['ratio_se'], (r['ratio'] - 1) / r['ratio_se'], rn, r['z_against_naive'],
            r['var_Pi_over_n'], r['c0']))
def rng(sel, f):
    v = [f(r) for r in P if sel(r)]; return (min(v), max(v)) if v else None
print("n=5 ratio range", rng(lambda r: r['n'] == 5, lambda r: r['ratio']), "max se", rng(lambda r: r['n'] == 5, lambda r: r['ratio_se']))
print("n in 40..160 ratio range", rng(lambda r: r['n'] >= 40, lambda r: r['ratio']), "max se", rng(lambda r: r['n'] >= 40, lambda r: r['ratio_se']))
print("n=160 |z| range", rng(lambda r: r['n'] == 160, lambda r: abs(r['ratio'] - 1) / r['ratio_se']))
print("n=40 ratios", rng(lambda r: r['n'] == 40, lambda r: r['ratio']), "z", rng(lambda r: r['n'] == 40, lambda r: (1 - r['ratio']) / r['ratio_se']))
for k in keys:
    print("naive ratio n>=40", k, rng(lambda r: r['n'] >= 40 and (r['law'], r['K'], r['types']) == k, lambda r: r['mean_Pi'] / r['c0_without_top_two']))
print("min |z_naive| all cells", min(abs(r['z_against_naive']) for r in P))
print("var/n range", rng(lambda r: True, lambda r: r['var_Pi_over_n']))
for k in keys:
    v = [r['var_Pi_over_n'] for r in P if (r['law'], r['K'], r['types']) == k]
    m = sum(v) / len(v); print("var/n rel. spread", k, "max |v/mean-1| = %.3f" % max(abs(x / m - 1) for x in v))

print("== slack")
S = L('general_slack.json')['records']
print("cells", len(S), set(r['markets'] for r in S), sorted(set((r['law'], r['K'], r['n']) for r in S)))
print("s=1 ratio", min(r['ratio'] for r in S if r['s'] == 1), max(r['ratio'] for r in S if r['s'] == 1))
big = [r for r in S if r['s'] >= r['n'] / 2]
print("s>=n/2 ratio", min(r['ratio'] for r in big), max(r['ratio'] for r in big), "max se", max(r['ratio_se'] for r in big))
print("max se all", max(r['ratio_se'] for r in S))
print("second moment ratio", min(r['second_moment_over_s12q32'] for r in S), max(r['second_moment_over_s12q32'] for r in S))
print("sizes per (law,n)", {k: sorted(r['s'] for r in S if (r['law'], r['n']) == k) for k in set((r['law'], r['n']) for r in S)})
for k in sorted(set((r['law'], r['n']) for r in S)):
    rows = sorted([r for r in S if (r['law'], r['n']) == k], key=lambda r: r['s'])
    print(k, [(r['s'], round(r['ratio'], 3), round(r['ratio_se'], 3)) for r in rows])

print("== budget")
B = L('general_budget.json')['records']
print("games", len(B), "status", set(r['lp_status'] for r in B), "pivot viol", sum(r['pivot_bound_violated'] for r in B),
      "band viol", sum(r['band_violated'] for r in B), "min cut n/T", min(r['cut_constant_n_over_T'] for r in B),
      "min slack", min(r['min_slack'] for r in B), "max T", max(r['T'] for r in B))
print("ns", sorted(set(r['n'] for r in B)), "thetas", sorted(set(r['theta'] for r in B)), "settings", sorted(set((r['law'], r['K']) for r in B)))
cells = defaultdict(list)
for r in B: cells[(r['law'], r['K'], r['n'], r['theta'])].append(r)
print("cell sizes", set(len(v) for v in cells.values()), "cells", len(cells))
def ms(v):
    m = sum(v) / len(v); s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)); return m, s
for th in sorted(set(r['theta'] for r in B)):
    a = []; b = []
    for k, v in cells.items():
        if k[3] != th: continue
        a.append(ms([r['FL_over_2Pi'] for r in v])); b.append(ms([r['nF_mad'] / r['limit_2c0_over_vbar'] for r in v]))
    print("theta", th, "FL/2Pi means %.3f..%.3f maxse %.3f" % (min(x[0] for x in a), max(x[0] for x in a), max(x[1] for x in a)),
          " nFmad/lim %.3f..%.3f maxse %.3f" % (min(x[0] for x in b), max(x[0] for x in b), max(x[1] for x in b)))
for k in sorted(cells):
    v = cells[k]
    print(k, "FL/2Pi %.3f" % ms([r['FL_over_2Pi'] for r in v])[0], "nFmad/lim %.3f" % ms([r['nF_mad'] / r['limit_2c0_over_vbar'] for r in v])[0])
bad = [r for r in B if r['F'] * r['L'] > 2 * r['Pi'] * (1 + 1e-7) + 1e-7 or r['F'] < r['alpha_bar_xstar'] - 1e-7]
print("own check F L <= 2 Pi and F >= alpha_bar:", len(bad), "violations")
print("vbar and c0 per setting", sorted(set((r['law'], r['K'], round(r['vbar'], 6), round(r['c0'], 7)) for r in B)))
