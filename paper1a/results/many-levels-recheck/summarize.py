"""Summarize cells.jsonl of the independent check: ratios to the formula and to the rival, n x distance, extrapolations, widths."""
import json, sys
from collections import defaultdict
recs = [json.loads(l) for l in open(sys.argv[1])]
g = defaultdict(list)
for r in recs:
    g[(r["profile"], r["tau"])].append(r)
bad_t = [(r["profile"], r["tau"], r["n"]) for r in recs if r["t_min"] != r["t_hi"]]
gaps = max(r["a_min"][1] - r["a_min"][0] for r in recs)
print(f"cells {len(recs)}; cells with t_min != |N_hi|: {bad_t}; largest certified a_min interval: {gaps:.2e}")
for key in sorted(g):
    rs = sorted(g[key], key=lambda r: r["n"])
    f = rs[0]["formula"]; riv = rs[0]["rival_upper_mean"]
    print(f"\n{key[0]} tau={key[1]:g}: formula {f:.6f}, rival (upper mean) {riv:.6f} = {riv/f:.4f} of formula, w_max cand. {rs[0]['formula_wmax']/f:.4f}")
    print("   n      a_min    a_min/formula  n(1-ratio)  a_min/rival  R2=2a(n)-a(n/2) /formula  index /formula  width(amax_up-amin)/amin  amin/finite-c0v-formula")
    prev = None; prev2 = None
    for r in rs:
        a = r["a_min"][0]; n = r["n"]
        R2 = f"{(2*a - prev)/f:.5f}" if prev is not None else "   -   "
        index = f"{(8*a - 6*prev + prev2)/3/f:.5f}" if prev2 is not None else "   -   "
        w = (r["a_max_upper"] - a)/a if "a_max_upper" in r else float("nan")
        print(f"{n:5d}  {a:10.5f}  {a/f:.5f}     {n*(1-a/f):7.3f}     {a/riv:.5f}     {R2}         {index}     {w:.2e}    {a/r['formula_finite_c0v']:.5f}")
        prev2, prev = prev, a
