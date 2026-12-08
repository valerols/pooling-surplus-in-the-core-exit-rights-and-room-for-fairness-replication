"""fullcheck_record.py: recompute every number that Appendix F.1 (app:general) prints from the record
results/general/ (general-data.tex macros), with the recheck's own code (recheck part 5). Deterministic, no seed.
Usage: python3 fullcheck_record.py <record folder> > fullcheck_record.txt"""
import json
import sys
from collections import defaultdict

import numpy as np

folder = sys.argv[1]
ld = lambda p: json.load(open(f"{folder}/general_{p}.json"))["records"]
idr = ld("identities")
print("identities:", {k: idr[k] for k in ("planned_games", "games", "skipped_ties", "coalitions", "excess_cases")},
      "failures:", sum(idr[k] for k in idr if k.endswith("_fail")))
pi = ld("pilimit")
big = [r for r in pi if r["n"] >= 40]
print(f"pilimit: cells {len(pi)}, settings {len({(r['law'], r['K'], r['types']) for r in pi})}, markets "
      f"{sorted({r['markets'] for r in pi})}; ratio n>=40 min {min(r['ratio'] for r in big):.4f} max "
      f"{max(r['ratio'] for r in big):.4f} max se {max(r['ratio_se'] for r in big):.4f}")
allp = [r for r in big if r["K"] == 3 and r["law"] == "uniform" and not r["types"]]
rat = [r["mean_Pi"] / r["c0_without_top_two"] for r in allp]
se = [r["se"] / r["c0_without_top_two"] for r in allp]
print(f"   all-pairs count (K=3 uniform, n>=40): min {min(rat):.4f} max {max(rat):.4f} max se {max(se):.4f}")
print(f"   Var Pi_t/n over all cells: {min(r['var_Pi_over_n'] for r in pi):.4f} to {max(r['var_Pi_over_n'] for r in pi):.4f}")
print(f"   all ratios by n: " + "; ".join(f"n={n}: {min(r['ratio'] for r in pi if r['n']==n):.3f}-"
                                       f"{max(r['ratio'] for r in pi if r['n']==n):.3f}" for n in sorted({r['n'] for r in pi})))
sl = ld("slack")
half = [r for r in sl if r["s"] >= r["n"] / 2]
print(f"slack: cells {len(sl)}, markets {sorted({r['markets'] for r in sl})}; s >= n/2: min {min(r['ratio'] for r in half):.4f} "
      f"max {max(r['ratio'] for r in half):.4f} max se {max(r['ratio_se'] for r in half):.4f}; all cells "
      f"{min(r['ratio'] for r in sl):.3f} to {max(r['ratio'] for r in sl):.3f}")
bu = ld("budget")
print(f"budget: games {len(bu)}, status 0: {sum(r['lp_status'] == 0 for r in bu)}, violations: "
      f"{sum(bool(r['pivot_bound_violated']) or bool(r['band_violated']) for r in bu)}")
cells = defaultdict(list)
for r in bu:
    cells[(r["law"], r["K"], r["n"], r["theta"])].append(r)
print(f"   cells {len(cells)}, reps {sorted({len(v) for v in cells.values()})}, settings {sorted({(k[0], k[1]) for k in cells})}")
for th in (25, 100, 400):
    m1 = [(np.mean([r["FL_over_2Pi"] for r in v]), np.std([r["FL_over_2Pi"] for r in v], ddof=1) / np.sqrt(len(v)))
          for k, v in cells.items() if k[3] == th]
    m2 = [(np.mean([r["nF_mad"] / r["limit_2c0_over_vbar"] for r in v]),
           np.std([r["nF_mad"] / r["limit_2c0_over_vbar"] for r in v], ddof=1) / np.sqrt(len(v)))
          for k, v in cells.items() if k[3] == th]
    print(f"   theta={th}: FL/2Pi cell means {min(a for a, b in m1):.3f} to {max(a for a, b in m1):.3f} (max se "
          f"{max(b for a, b in m1):.4f}); nF MAD/(2c0/vbar) {min(a for a, b in m2):.3f} to {max(a for a, b in m2):.3f} "
          f"(max se {max(b for a, b in m2):.4f})")
for k in sorted(cells):
    if k[3] == 400:
        v = cells[k]
        print(f"   {k}: FL/2Pi {np.mean([r['FL_over_2Pi'] for r in v]):.3f}, const "
              f"{np.mean([r['nF_mad'] / r['limit_2c0_over_vbar'] for r in v]):.3f}")
