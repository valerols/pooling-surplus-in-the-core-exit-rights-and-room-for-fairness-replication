r"""glove_scan_summary.py: tables from results\glove_scan.jsonl (written by glove_scan.py).

Run from Research\paper1a\code:
    python glove_scan_summary.py            reads results\glove_scan.jsonl
    python glove_scan_summary.py --test     reads results\glove_scan_test.jsonl
Writes results\glove_scan_summary.txt (also printed) and results\glove_scan_summary.csv.

Table 1, by model, het, T and n: median F, mean n F, median and 10% quantile of F / bound_L and F / bound_d,
share of instances with F = 0, median piv and median piv / n.
Table 2, pooled over everything: F / bound_L by bins of piv / n, the "directions per member".
Check: the largest gap between F and its brute-force value (n <= 10).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent.parent
name = "glove_scan_test" if "--test" in sys.argv else "glove_scan"
SRC = PAPER / "results" / f"{name}.jsonl"
TXT = PAPER / "results" / f"{name}_summary.txt"
CSV = PAPER / "results" / f"{name}_summary.csv"

recs = [json.loads(l) for l in open(SRC) if l.strip()]
ok = [r for r in recs if r.get("ok")]
okkeys = {(r["model"], r["het"], r["T"], r["n"], r["k"]) for r in ok}
still = [r for r in recs if not r.get("ok") and (r["model"], r["het"], r["T"], r["n"], r["k"]) not in okkeys]
stillkeys = {(r["model"], r["het"], r["T"], r["n"], r["k"]) for r in still}
lines = [f"{len(ok)} instances solved, {len(stillkeys)} still failed ({len(still)} failed records), from {SRC.name}", ""]

groups = defaultdict(list)
for r in ok:
    groups[(r["model"], r["het"], r["T"], r["n"])].append(r)


def ratio(r, key):
    return r["F"] / r[key] if r[key] > 1e-12 else np.nan


head = (f"{'model':6s} {'het':>4s} {'T':>5s} {'n':>3s} {'k':>3s} {'med F':>7s} {'n F':>6s} {'F/bL med':>9s} "
        f"{'F/bL p10':>9s} {'F/bd med':>9s} {'F=0':>5s} {'piv':>6s} {'piv/n':>6s}")
lines += ["Table 1. The budget and its bound, by cell", head, "-" * len(head)]
rows = []
for key in sorted(groups):
    g = groups[key]
    F = np.array([r["F"] for r in g])
    rl = np.array([ratio(r, "bound_L") for r in g])
    rd = np.array([ratio(r, "bound_d") for r in g])
    piv = np.array([r["piv"] for r in g])
    n = key[3]
    row = dict(model=key[0], het=key[1], T=key[2], n=n, k=len(g), med_F=np.median(F), mean_nF=n * F.mean(),
               med_ratio_L=np.nanmedian(rl), p10_ratio_L=np.nanquantile(rl, 0.1) if np.isfinite(rl).any() else np.nan,
               med_ratio_d=np.nanmedian(rd), zero_share=float((F < 1e-9).mean()), med_piv=np.median(piv),
               med_piv_per_n=np.median(piv) / n)
    if key[0] == "glove":
        row["med_F_P"] = float(np.median([r.get("F_P", np.nan) for r in g]))
    rows.append(row)
    lines.append(f"{key[0]:6s} {key[1]:4.1f} {key[2]:5d} {n:3d} {len(g):3d} {row['med_F']:7.4f} {row['mean_nF']:6.2f} "
                 f"{row['med_ratio_L']:9.3f} {row['p10_ratio_L']:9.3f} {row['med_ratio_d']:9.3f} "
                 f"{row['zero_share']:5.2f} {row['med_piv']:6.0f} {row['med_piv_per_n']:6.1f}")

edges = [0, 0.5, 1, 2, 5, 10, 20, 50, 100, np.inf]
lines += ["", "Table 2. F / bound_L by directions per member (piv / n), pooled",
          f"{'piv/n':>12s} {'count':>6s} {'median':>7s} {'p10':>6s} {'min':>6s} {'F=0':>5s}"]
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = [r for r in ok if lo <= r["piv"] / r["n"] < hi and r["bound_L"] > 1e-12]
    if not sel:
        continue
    x = np.array([ratio(r, "bound_L") for r in sel])
    lines.append(f"{lo:5g} - {hi:<5g} {len(sel):6d} {np.median(x):7.3f} {np.quantile(x, 0.1):6.3f} {x.min():6.3f} "
                 f"{(x < 1e-9).mean():5.2f}")

chk = [abs(r["F"] - r["F_brute"]) for r in ok if "F_brute" in r]
if chk:
    lines += ["", f"Check: largest |F - F_brute| over {len(chk)} instances with n <= 10: {max(chk):.2e}"]
tol = 1e-7
viol = dict(dist_le_L=sum(r["dist"] > r["L"] * (1 + tol) + tol for r in ok),
            F_le_bound_d=sum(r["F"] > r["bound_d"] + tol for r in ok),
            F_le_bound_L=sum(r["F"] > r["bound_L"] + tol for r in ok),
            F_P_le_F=sum(r["F_P"] > r["F"] + tol for r in ok if "F_P" in r))
lines += ["", "Theory checks (number of violations, all should be 0): "
          + ", ".join(f"{k} {v}" for k, v in viol.items())]
bad = still
if bad:
    lines += ["", "Failures (first 10):"] + [f"  {r['model']} het={r['het']} T={r['T']} n={r['n']} k={r['k']}: "
                                             f"{r.get('error', '')[:120]}" for r in bad[:10]]

text = "\n".join(lines)
print(text)
TXT.write_text(text + "\n", encoding="utf-8")
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(CSV, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
print(f"\nwritten {TXT.name} and {CSV.name}")
