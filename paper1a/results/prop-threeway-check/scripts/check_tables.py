"""Check 4: a sample of the certified tables (results/threeway-infimum-certificate/run/tables) recomputed independently
in floating point, and two floating-point steps of threeway_cert_lib.angle_extremes examined.
 (a) Cells: the cells around kappa = 0.04 and 3.2 where the angle extremes switch on and off, and 30 cells drawn with
     default_rng([MASTER, 4, 0]). At kl, kr, the midpoint and 3 points drawn with default_rng([MASTER, 4, i]), p3, alpha,
     M3, M4, M5 by 2D Gauss-Legendre over T must lie in the saved enclosures; on angle cells G0, G1, G2 on 361 angles in
     [0, pi/6] at the same kappa must lie below G0sup, G1sup, G2sup and the sum above Gsuminf. The saved flag `angles`
     must be kr > 0.04 and kl < 3.2.
 (b) Float padding: on every angle cell, |Gsuminf| must exceed 1.12e-4 p3u, so that the relative
     padding 1e-12 |val| of angle_extremes covers the rounding of float(x.lower()) (see check_float_steps.py).
 (c) The exclusion |b_i| < 1e-9 in _pieces: angle_extremes is rerun on 8 cells with instrumentation; it reports the
     smallest |b_i| > 0 that was excluded (a wrongly excluded active side) and the deepest angle visited."""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.special import erf
from common import *
from common import moments
from check_angle import G
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "checks"))
import certify_threeway_infimum as D
import threeway_cert_lib as C

rows = D.load_tables()
sw = [i for i, r in enumerate(rows) if (r["kl"] < 0.045 and r["kr"] > 0.035) or (r["kl"] < 3.21 and r["kr"] > 3.19)]
g = rng(4, 0)
sample = sorted(set(sw) | set(int(i) for i in g.choice(len(rows), 30, replace=False)))
worst = dict(moment=0.0, angle=0.0); fails = []; flags_ok = True
for i in sample:
    r = rows[i]; kl, kr = r["kl"], r["kr"]
    flags_ok &= r["angles"] == (kr > 0.04 and kl < 3.2)
    gi = rng(4, 1 + i)
    ks = [kl, kr, 0.5 * (kl + kr)] + list(kl + (kr - kl) * gi.uniform(size=3))
    for k in ks:
        m = moments(k)
        for nm, v in zip(("p3", "alpha", "M3", "M4", "M5"), m):
            lo_, hi_ = r[nm]
            exc = max(lo_ - v, v - hi_)
            worst["moment"] = max(worst["moment"], exc)
            if exc > 1e-11:
                fails.append((i, k, nm, v, lo_, hi_))
        if r["angles"]:
            th = np.linspace(0, math.pi / 6, 361)
            V = np.array([G(t, k) for t in th])
            ex = max(V[:, 0].max() - r["G0sup"], V[:, 1].max() - r["G1sup"], V[:, 2].max() - r["G2sup"],
                     r["Gsuminf"] - V.sum(1).min())
            worst["angle"] = max(worst["angle"], ex)
            if ex > 1e-11:
                fails.append((i, k, "angle", ex))
pad = min(abs(r["Gsuminf"]) / max(r["p3"][1], 1e-300) for r in rows if r["angles"])
info = dict(excluded_nonzero_b=[], max_fr_below_1=0.0)
orig = C._pieces


def pieces_traced(fr):
    th = C.PI * C.arb(fr) / 6
    w = (-th.sin(), th.cos())
    for q in C.Q:
        b = float((q[0] * w[0] + q[1] * w[1]).mid())
        if abs(b) <= 1e-9 and fr != 1.0:
            info["excluded_nonzero_b"].append((fr, b))
    if fr < 1:
        info["max_fr_below_1"] = max(info["max_fr_below_1"], fr)
    return orig(fr)


C._pieces = pieces_traced
cells_c = [i for i in range(len(rows)) if rows[i]["angles"]]
pick = [cells_c[0], cells_c[1], cells_c[len(cells_c) // 4], cells_c[len(cells_c) // 2], cells_c[3 * len(cells_c) // 4],
        cells_c[-2], cells_c[-1], 2295]
same = True
for i in pick:
    C._GCACHE.clear()
    r = rows[i]
    ext = C.angle_extremes(r["kl"], r["kr"])
    same &= all(ext[k] == r[k] for k in ext)
C._pieces = orig
res = dict(master_seed=MASTER, cells_checked=sample, switch_cells=sw, flags_ok=bool(flags_ok),
           max_excess_moment=worst["moment"], max_excess_angle=worst["angle"], failures=fails[:20],
           min_Gsuminf_over_p3u=pad, traced_cells=pick, traced_reproduce_saved=bool(same),
           excluded_nonzero_b=info["excluded_nonzero_b"][:10], closest_fr_to_1=1 - info["max_fr_below_1"])
res["verdict"] = "pass" if not fails and flags_ok and pad > 1.12e-4 and not info["excluded_nonzero_b"] and same else "FAIL"
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "../outputs/check_tables.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "cells_checked"}, indent=1))
