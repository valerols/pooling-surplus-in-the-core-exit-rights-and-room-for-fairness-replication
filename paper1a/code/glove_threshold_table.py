r"""glove_threshold_table.py: when does the budget F vanish? The yardstick T / n^(3/2). (Paper 1, lower bound)

Reads results\glove_scan.jsonl and writes results\glove_threshold_table.txt with two tables:
  1. by bins of T / n^(3/2) (instances with n >= 8): share with F = 0, median of F / bound, smallest F / bound with F > 0
  2. share with F = 0 by n and T, with T / n^(3/2) in brackets
If the shares for different n fall on one curve in T / n^(3/2), that is the right yardstick.
Run from Research\paper1a\code:
    python glove_threshold_table.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


def main():
    recs = {}
    for line in open(RES / "glove_scan.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ok"):
            recs[(r["model"], r["het"], r["T"], r["n"], r["k"])] = r
    recs = list(recs.values())
    bins = [0, 1, 2, 4, 8, 16, 32, np.inf]
    out = [f"{len(recs)} solved instances; table 1 uses those with n >= 8", ""]
    for model in ("glove", "smooth"):
        out.append(f"{model}: T/n^1.5 bin   count  share F=0  median F/bound  min F/bound (F>0)")
        for lo, hi in zip(bins[:-1], bins[1:]):
            g = [r for r in recs if r["model"] == model and r["n"] >= 8 and lo <= r["T"] / r["n"] ** 1.5 < hi]
            if not g:
                continue
            F = np.array([r["F"] for r in g])
            rat = F / np.maximum(np.array([r["bound_L"] for r in g]), 1e-12)
            z = F < 1e-9
            mn = f"{rat[~z].min():.3f}" if (~z).any() else "-"
            out.append(f"   [{lo:3.0f}, {hi:>3})        {len(g):5d}   {z.mean():6.2f}       {np.median(rat):6.2f}          {mn}")
        out.append("")
    for model in ("glove", "smooth"):
        out.append(f"{model}: share of F = 0 by n (rows) and T (columns), T/n^1.5 in brackets")
        for n in sorted({r["n"] for r in recs}):
            cells = []
            for T in sorted({r["T"] for r in recs}):
                g = [r for r in recs if r["model"] == model and r["n"] == n and r["T"] == T]
                if g:
                    cells.append(f"{np.mean([r['F'] < 1e-9 for r in g]):4.2f} ({T / n ** 1.5:5.1f})")
            out.append(f"   n={n:2d}  " + "   ".join(cells))
        out.append("")
    (RES / "glove_threshold_table.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
