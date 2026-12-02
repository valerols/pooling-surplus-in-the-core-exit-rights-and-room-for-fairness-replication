"""Check 3: J3 by direct quadrature near the worst leaf of the cover (the smallest C ratio in
results/threeway_infimum_certified.json, box ((9,509),(9,1),(9,0),(8,196)) of x = (mu11, mu12, mu21, mu22), on the face
of partitions that share one part), compared with the node value Jbar(g1, g2) the cover used for that box, and with the
claimed inequality I3 J31 >= ln3 J3. Also a validation of the quadrature: J3 at a relabelling must equal J31
(3.722833423 certified), and psi3 = 0 at K = 0; one Monte Carlo check of p2 (default_rng([MASTER, 3, 0]), 4e6 draws).
Points: the centre and 6 random points of the box (default_rng([MASTER, 3, 1])), and points on the face itself with
s = (1, s2) for s2 in {0.70, 0.74, 0.78}."""
import json, math, sys
from pathlib import Path
import numpy as np
from common import *
from j3quad import J3, p2
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "checks"))
import certify_threeway_infimum as D

J31 = 3.7228334216; LN3 = math.log(3); S0 = 1 / math.sqrt(2 * math.pi)
res = dict(master_seed=MASTER)
Jr, _ = J3(K_of(np.eye(3) / 3)); res["J3_at_relabelling"] = Jr; res["J31_certified_mid"] = J31
res["p2_minus_p3sq_at_K0_kappa1"] = p2(1.0, np.zeros((2, 2))) - p3(1.0) ** 2
g = rng(3, 0); kap = 0.8
mu_t = np.array([[1/3, 0, 0], [0, 0.25, 1/3 - 0.25], [0, 1/3 - 0.25, 0.25]]); K = K_of(mu_t)
Sig = np.block([[np.eye(2), K], [K.T, np.eye(2)]]); L = np.linalg.cholesky(Sig + 1e-15 * np.eye(4))
c = 2 * kap / S3; hits = 0; N = 4_000_000
for part in range(4):
    z = g.standard_normal((N // 4, 4)) @ L.T
    hits += np.sum(np.all(z[:, :2] @ Q.T <= c, 1) & np.all(z[:, 2:] @ Q.T <= c, 1))
ph = hits / N; res["mc_check"] = dict(kappa=kap, p2_mc=float(ph), se=float(math.sqrt(ph * (1 - ph) / N)), p2_quad=p2(kap, K))
T = D.load_nodes()
box = ((9, 509), (9, 1), (9, 0), (8, 196))
xl = np.array([n / 2 ** d for d, n in box]) / 3; xh = np.array([(n + 1) / 2 ** d for d, n in box]) / 3
D.KF = D._kform()
jl, jh = D.J31_enclosure()
code, ratio = D.box_eval(box, T, jl, D.arb(D.LN3.upper()), D.arb(8) / 1000, D.arb(1) / 5)


def mu_of(x):
    m11, m12, m21, m22 = x
    return np.array([[m11, m12, 1/3 - m11 - m12], [m21, m22, 1/3 - m21 - m22],
                     [1/3 - m11 - m21, 1/3 - m12 - m22, m11 + m12 + m21 + m22 - 1/3]])


def node_of_box(box):
    """The node (i1, i2) the cover uses for a box, recomputed with the driver's own bounds of s1 and s2."""
    xl_ = [D.THIRD * n / 2 ** d for d, n in box]; xh_ = [D.THIRD * (n + 1) / 2 ** d for d, n in box]
    rng_ = [D.lin_range(cf, c0, xl_, xh_) for cf, c0 in D.KF]
    sqmax = lambda lh: max(lh[0] ** 2, lh[1] ** 2, key=lambda x: float(x.upper()))
    sqmin = lambda lh: D.arb(0) if float(lh[0].lower()) <= 0 <= float(lh[1].upper()) else min(lh[0] ** 2, lh[1] ** 2, key=lambda x: float(x.lower()))
    am = (sqmax(rng_[0]) + sqmax(rng_[1])).sqrt(); bm = (sqmax(rng_[2]) + sqmax(rng_[3])).sqrt()
    an = (sqmin(rng_[0]) + sqmin(rng_[1])).sqrt(); bn = (sqmin(rng_[2]) + sqmin(rng_[3])).sqrt()
    s1 = min(float((am + bm).upper()), 1.0); s2 = min(max(float((am - bn).upper()), float((bm - an).upper()), 0.0), s1)
    i1 = max(i for i in range(D.NG + 1) if 1 - i * i / D.NG ** 2 >= s1)
    i2 = max(i1, max(i for i in range(D.NG + 1) if 1 - i * i / D.NG ** 2 >= s2))
    return (s1, s2), (i1, i2)


svmax = np.zeros(2); pts = []
g2 = rng(3, 1)
for j in range(7):
    x = (xl + xh) / 2 if j == 0 else xl + (xh - xl) * g2.uniform(size=4)
    mu = mu_of(x)
    if mu.min() < 0:
        continue
    s = svals(mu); J, _ = J3(K_of(mu))
    pts.append(dict(x=x.tolist(), s=s.tolist(), I3=I3(mu), J3=J, ratio_I3_over_s0J3=I3(mu) / (S0 * J),
                    slack=I3(mu) * J31 - LN3 * J))
import itertools
s1u = max(p["s"][0] for p in pts); s2u = max(p["s"][1] for p in pts)
sb, nd = node_of_box(box)
res["worst_box"] = dict(box=box, cover_code=code, cover_ratio=ratio, s_upper_on_box=sb, node=nd, Jbar_node=T[nd],
                        J3_quad_max=max(p["J3"] for p in pts), bound_holds=bool(max(p["J3"] for p in pts) <= T[nd]), points=pts)
face = []
for s2t in (0.70, 0.74, 0.78):
    a = (1 + s2t) / 6
    mu = np.array([[1/3, 0, 0], [0, a, 1/3 - a], [0, 1/3 - a, a]])
    s = svals(mu); J, vals = J3(K_of(mu))
    i1 = 0; i2 = max(i for i in range(D.NG + 1) if 1 - i * i / D.NG ** 2 >= s[1] - 1e-15)
    face.append(dict(s=s.tolist(), I3=I3(mu), J3_quad=J, Jbar_node=T[(i1, i2)], node=(i1, i2),
                     ratio_I3_over_s0J3=I3(mu) / (S0 * J), ratio_I3_over_s0Jbar=I3(mu) / (S0 * T[(i1, i2)]),
                     bound_holds=bool(J <= T[(i1, i2)])))
res["face"] = face
res["verdict"] = ("pass" if abs(Jr - J31) < 1e-3 and all(f["bound_holds"] for f in face)
                  and all(p["slack"] > 0 for p in pts) and res["worst_box"]["bound_holds"] else "FAIL")
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "../outputs/check_worst_leaf.json", "w"), indent=1)
print(json.dumps(res, indent=1))
