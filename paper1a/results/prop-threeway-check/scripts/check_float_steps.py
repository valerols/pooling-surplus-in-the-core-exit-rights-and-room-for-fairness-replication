"""Check 6: two floating-point steps of threeway_cert_lib.angle_extremes, over all 2,688-odd angle cells of the saved
tables (no recomputation of the tables).
 (a) Padding of the infimum of G0 + G1 + G2. The value is min(corner floats) - ex, padded by 1e-12 |val|. The float
     error not covered by the factor (1 + 1e-9) on ex is the rounding to nearest of float(x.lower()) of a corner
     value F, at most 2^-53 F <= 1.12e-16 p3u (G0 + G1 + G2 <= p3 by Parseval); the subtraction min(F) - ex is exact
     to half an ulp of the result, which the padding covers. So the padding covers all when |val| >= 1.12e-4 p3u.
     Reports the smallest |Gsuminf|/p3u and the cells below 1.12e-4.
 (b) Depth of the angle search. Every interval endpoint has been evaluated and enters `best`, so bd - best <= ex and an
     interval settles once Lt w6 (fb - fa)/2 (1 + 1e-9) + 1e-9 Lk hk/2 <= tol. So the depth never exceeds
     d* = ceil(log2(Lt w6/(2 tol n0))) + 1 (with margin), and every visited angle fraction is a multiple of 2^-(3 + d*).
     The exclusion |b| < 1e-9 in _pieces can drop a side wrongly only at fractions within 2.4e-9 of 1, that is at depth
     >= 26. Reports the largest d* over all angle cells."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "checks"))
import certify_threeway_infimum as D
import threeway_cert_lib as C

rows = [r for r in D.load_tables() if r["angles"]]
ratios = [(abs(r["Gsuminf"]) / r["p3"][1], r["i"], r["Gsuminf"]) for r in rows]
small = [x for x in ratios if x[0] < 1.12e-4]
tol = (4e-5, 1e-4, 1e-4, 1e-4)
dmax = 0; worst = None
for r in rows:
    Lt = [float(x.upper()) for x in C.lipschitz_theta(r["kl"], r["kr"])]; Lt.append(sum(Lt))
    for j in range(4):
        d = max(0, math.ceil(math.log2(Lt[j] * math.pi / 6 * (1 + 1e-9) / (2 * tol[j] * 8)))) + 1
        if d > dmax:
            dmax, worst = d, (r["i"], j, Lt[j])
neg = sum(1 for r in rows if r["Gsuminf"] < 0)
res = dict(angle_cells=len(rows), min_abs_Gsuminf_over_p3u=min(ratios)[0], at_cell=min(ratios)[1],
           cells_below_threshold=small[:20], n_cells_below_threshold=len(small), n_negative_Gsuminf=neg,
           max_search_depth_bound=dmax, at=worst)
class Rec(dict):
    used = set()
    def __getitem__(self, k):
        Rec.used.add(k); return dict.__getitem__(self, k)
D._init_cover()
T0, jl, ln3h, m0, r0 = D._COVER
D._COVER = (Rec(T0), jl, ln3h, m0, r0)
for top in D.top_boxes():
    D._cover_task(top)
used = sorted(Rec.used)
uv = [T0[k] for k in used]
res.update(nodes_used_by_C=len(used), min_abs_Jbar_used=min(abs(v) for v in uv), min_Jbar_used=min(uv),
           n_used_nonpositive=sum(1 for v in uv if v <= 0), min_Jbar_all_nodes=min(T0.values()),
           smallest_g_used=min(1 - (max(i1, i2) / D.NG) ** 2 for i1, i2 in used))
res["verdict"] = "pass" if not small and dmax < 26 and res["min_abs_Jbar_used"] >= 0.01 else "FAIL"
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "../outputs/check_float_steps.json", "w"), indent=1)
print(json.dumps(res, indent=1))
