"""fullcheck_summarize_budgets.py: summary of fullcheck_budgets.jsonl (cell means over games, extremes of the checks).
Usage: python3 fullcheck_summarize_budgets.py fullcheck_budgets.jsonl > fullcheck_budgets_summary.txt"""
import json
import sys
from collections import defaultdict

import numpy as np

R = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in R if not r["V_zero"]]
print(f"games {len(R)}, with V = 0 (F = 0 by convention): {len(R) - len(ok)}, solver status nonzero: "
      f"{sum(r['status'] != 0 for r in ok)}")
print(f"max |F_LP - F_bisect| = {max(r['F_diff'] for r in ok):.2e}")
print(f"min alpha(anchor) - F = {min(r['alpha_anchor'] - r['F'] for r in ok):.2e}  (primal certificate, >= -tol)")
print(f"min F - abar(x*) = {min(r['F'] - r['abar_x'] for r in ok):.2e}  (thm:band(a))")
print(f"min abar(x*) - band = {min(r['abar_x'] - r['band'] for r in ok):.2e}  (thm:band(b))")
print(f"min 2Pi/L - F = {min(r['pivot_bound'] - r['F'] for r in ok):.2e}  (thm:pivot(b))")
print(f"min over games of min_S [iota(S) - sum_t Ytilde_t(S)] = {min(r['step1_min'] for r in ok):.2e}  (Step 1)")
print(f"games with F < c/(omega ymax n): {sum(r['nF'] < r['floor_coef'] for r in R)} of {len(R)}")
cells = defaultdict(list)
for r in R:
    cells[(r["model"], r["hb"], r["n"], r["T"])].append(r)
print()
print("model     hb    n    T  games V0  mean nF   (se)      min nF    nF/floor(min)  F=0  Step5-event  H-share  T_needed")
for key in sorted(cells):
    c = cells[key]
    nf = np.array([r["nF"] for r in c])
    okc = [r for r in c if not r["V_zero"]]
    st5 = [r["step5_ratio"] for r in okc if r.get("step5_ratio") is not None]
    print(f"{key[0]:9s} {key[1]:.2f} {key[2]:3d} {key[3]:4d} {len(c):5d} {len(c) - len(okc):2d}  "
          f"{nf.mean():.4f} ({nf.std(ddof=1) / np.sqrt(len(nf)):.4f})  {nf.min():.4f}  "
          f"{min(r['nF'] / r['floor_coef'] for r in c):10.1f}  {int((nf == 0).sum()):3d}  "
          f"{sum(s >= 1 for s in st5):2d}/{len(st5):2d}  "
          f"{np.mean([r['H_share'] for r in okc]):.3f}  {c[0]['T_needed_delta01']:.3g}")
