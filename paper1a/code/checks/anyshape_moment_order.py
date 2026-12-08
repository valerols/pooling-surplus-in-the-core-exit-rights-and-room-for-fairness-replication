"""anyshape_moment_order.py -- checks of the steps of the lower end of the threshold with noise of any shape that
depend on the order of the moment of the noise (Proposition 44(b) (prop:universal(b)) and (c) with a moment of order 4 + delta).

Purpose (a check that looks for errors, not part of any proof). The proof with a finite moment of order p = 4 + delta,
0 < delta <= 1, changes three things against the proof with p > 5: the truncation of the noise is confined to the
markets near balance, the density expansion of Lemma 91 (lem:univ-edgeworth) has the remainder n^(-(p-2)/2) in place of
n^(-3/2), and the growth exponents of the moments of the truncated noise in Lemmas 100 (lem:univ-row) and Lemma 101 (lem:univ-graph) use
p in place of 5. A new lemma bounds the markets far from balance without truncation. This script checks:

 (A) the edge weights of the vertex count (exact rational arithmetic): for p' = 4 + delta and every pair (m', q) of the
     list, varpi = (m + o)/2 - gr with gr = (1/2 - beta_0)(m + o - p')_+, and the four properties the proof of the
     graph lemma uses: varpi >= 1; varpi = 1 exactly for (1, 0) and (2, 0); varpi >= 2 when q >= 1; and every
     varpi is 1, 3/2, 2 or at least 2 + delta/2. A wrong growth exponent or a weight below 2 for an edge that carries
     five or more entries would show as a failed property.
 (B) the exponent ledger (exact): the powers of n of the truncation count, of the far-market bound and of the sum of
     the expansion remainders over the near markets are negative for p > 4 and the admissible beta_0, and at p = 4
     they are not (the obstruction at order four).
 (C) the remainder of the density expansion at the centre for Student t noise with nu = 4.25, 4.5 and 5.5 degrees of
     freedom (moments of every order below nu), computed in floating point by Fourier inversion with mpmath (no
     rigorous error control): R_n = q_n(0) - phi(0)(1 + k4/(8n)), with q_n the density of the standardized sum of n
     noises. The lemma predicts n R_n -> 0 with R_n = O(n^(-(p-2)/2)) for every p < nu; the characteristic function of
     the t law predicts R_n ~ C_nu n^(1 - nu/2) with an explicit C_nu. If four moments and a bit did not give an error
     o(1/n), n R_n would tend to a nonzero constant and the local slopes would tend to one.
 (D) the inequalities of the far-market lemma (Monte Carlo, Student t noise with nu = 4.5): the pointwise
     decomposition |Y| 1{|Y| > y} <= |Y<| 1{|Y<| > y} + |Y<| 1_D + |Y>| on every draw, and each of the three
     estimated means against its proved bound. A wrong inequality would show as a violated draw or an estimate
     above its bound by more than the sampling error.

Run: python anyshape_moment_order.py [--out DIR]. Writes DIR/anyshape_moment_order.json (default
paper1a/results/anyshape-moment-order/). Master seed 20261202; the draws of part (D) for size n and level index k use
numpy.random.default_rng([20261202, n, k]). Runtime about 25 seconds (21.5 s in the recorded run).
"""
import argparse
import json
import math
import os
import platform
import time
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
import scipy

VERSION = "1.0"
MASTER = 20261202


def order_of(mp_, q):
    if (mp_, q) == (1, 0):
        return 1
    if (mp_, q) == (0, 1):
        return 2
    if (mp_, q) == (1, 1):
        return 1
    return 0


def weights(delta, beta0, rmax=14):
    pp = 4 + delta
    rows = []
    for q in range(0, rmax // 2 + 1):
        for mpr in range(0, rmax - 2 * q + 1):
            if (mpr, q) == (0, 0):
                continue
            m = mpr + 2 * q
            o = order_of(mpr, q)
            gr = (Fr(1, 2) - beta0) * max(Fr(0), m + o - pp)
            w = Fr(m + o, 2) - gr
            rows.append((mpr, q, m, o, gr, w))
    return rows


def check_weights():
    out = []
    ok_all = True
    for delta in [Fr(1, 20), Fr(1, 10), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1)]:
        pp = 4 + delta
        for beta0 in [Fr(1, 1000), (pp - 4) / (4 * pp)]:
            rows = weights(delta, beta0)
            w1 = all(r[5] >= 1 for r in rows)
            w2 = all((r[5] == 1) == ((r[0], r[1]) in [(1, 0), (2, 0)]) for r in rows)
            w3 = all(r[5] >= 2 for r in rows if r[1] >= 1)
            w4 = all(r[5] in (Fr(1), Fr(3, 2), Fr(2)) or r[5] >= 2 + delta / 2 for r in rows)
            gap = min(r[5] - 2 for r in rows if r[5] > 2)
            ok = w1 and w2 and w3 and w4 and gap >= delta / 2
            ok_all &= ok
            out.append(dict(delta=str(delta), beta0=str(beta0), pairs=len(rows), W1=w1, W2=w2, W3=w3, W4=w4,
                            smallest_weight_above_two_minus_two=str(gap), ok=ok))
    rows0 = weights(Fr(0), Fr(0))
    tie = [(r[0], r[1]) for r in rows0 if r[2] >= 5 and r[5] == 2]
    return dict(cells=out, all_ok=ok_all, order_four_edges_with_weight_two_and_m_at_least_5=tie[:8])


def ledger():
    out = []
    for p in [Fr(4), Fr(401, 100), Fr(41, 10), Fr(9, 2), Fr(5), Fr(11, 2)]:
        pp = min(p, Fr(5))
        bmax = (p - 4) / (2 * p) if p > 4 else Fr(0)
        beta0 = bmax / 2
        trunc = 2 - p * (Fr(1, 2) - beta0)
        far = 2 - p / 2
        rem = 1 - (pp - 2) / 2
        cyc = -(pp - 4) / 2
        out.append(dict(p=str(p), beta0=str(beta0), truncation_exponent=str(trunc), far_exponent=str(far),
                        remainder_exponent=str(rem), cycle_exponent=str(cyc),
                        all_negative=bool(trunc < 0 and far < 0 and rem < 0 and cyc < 0)))
    return out


def edgeworth_t(nu, ns, dps=40):
    mp.mp.dps = dps
    nu = mp.mpf(nu)
    s = mp.sqrt(nu / (nu - 2))
    a = nu / 2
    norm = mp.gamma(a) * mp.power(2, a - 1)

    def logcf(u):
        x = mp.sqrt(nu) * abs(u) / s
        if x == 0:
            return mp.mpf(0)
        return mp.log(mp.power(x, a) * mp.besselk(a, x) / norm)

    k4 = 6 / (nu - 4)
    c_nu = mp.gamma(-a) / (mp.gamma(a) * mp.power(2, nu)) * mp.power(nu, a) / mp.power(s, nu)
    pred_const = c_nu / mp.pi * mp.power(2, (nu - 1) / 2) * mp.gamma((nu + 1) / 2)
    rows = []
    for n in ns:
        rn = mp.sqrt(n)
        f = lambda eta: mp.exp(n * logcf(eta / rn))
        q0 = mp.quad(f, [0, 1, 2, 4, 8, 16, 32, 64]) / mp.pi
        edg = (1 + k4 / (8 * n)) / mp.sqrt(2 * mp.pi)
        r = q0 - edg
        rows.append(dict(n=n, q_n0=float(q0), edgeworth=float(edg), remainder=float(r), n_times_remainder=float(n * r),
                         scaled=float(r * mp.power(n, nu / 2 - 1))))
    for i in range(len(rows) - 1):
        rows[i + 1]["local_slope"] = math.log(abs(rows[i]["remainder"]) / abs(rows[i + 1]["remainder"])) / \
            math.log(rows[i + 1]["n"] / rows[i]["n"])
    return dict(nu=float(nu), k4=float(k4), predicted_slope=float((nu - 2) / 2),
                predicted_limit_of_scaled=float(pred_const), rows=rows)


def t_abs_moment(nu, p):
    return nu ** (p / 2) * math.gamma((p + 1) / 2) * math.gamma((nu - p) / 2) / (math.sqrt(math.pi) * math.gamma(nu / 2))


def far_market_mc(nu=4.5, p=4.25, ns=(200, 800), levels=(2.0, 3.0, 4.0), reps=(200000, 50000)):
    sig = math.sqrt(nu / (nu - 2))
    mom = t_abs_moment(nu, p)
    out = []
    for n, R in zip(ns, reps):
        c = np.where(np.arange(n) < n // 2, 1.0, -1.0) / math.sqrt(n)
        cb = 1.0
        tau = math.sqrt(n) / (cb * math.log(n))
        H = 2 * cb * tau / math.sqrt(n)
        for k, ylev in enumerate(levels):
            y = ylev * sig
            rng = np.random.default_rng([MASTER, n, k])
            lhs = np.empty(R); a1 = np.empty(R); a2 = np.empty(R); a3 = np.empty(R)
            viol = 0
            B = 5000
            for b0 in range(0, R, B):
                eps = rng.standard_t(nu, size=(min(B, R - b0), n))
                Y = eps @ c
                small = np.abs(eps) <= tau
                Ylt = (eps * small) @ c
                Ygt = (eps * ~small) @ c
                D = (~small).any(axis=1)
                l = np.abs(Y) * (np.abs(Y) > y)
                t1 = np.abs(Ylt) * (np.abs(Ylt) > y)
                t2 = np.abs(Ylt) * D
                t3 = np.abs(Ygt)
                viol += int(np.sum(l > t1 + t2 + t3 + 1e-12))
                sl = slice(b0, b0 + len(Y))
                lhs[sl], a1[sl], a2[sl], a3[sl] = l, t1, t2, t3
            G = sig ** 2
            if y <= G / H:
                pr_y = 2 * math.exp(-y * y / (4 * G))
            else:
                pr_y = 2 * math.exp(-y / (4 * H))
            int_g = 2 * math.sqrt(math.pi * G) * math.erfc(y / (2 * math.sqrt(G)))
            int_e = 2 * 4 * H * math.exp(-y / (4 * H))
            bound1 = y * max(2 * math.exp(-y * y / (4 * G)), 2 * math.exp(-y / (4 * H))) + int_g + int_e
            bound2 = n * math.sqrt(2) * sig * mom / tau ** p
            bound3 = math.sqrt(n) * mom / tau ** (p - 1)
            se = lambda v: float(v.std(ddof=1) / math.sqrt(len(v)))
            out.append(dict(n=n, nu=nu, p=p, y=y, tau=tau, reps=R, seed=[MASTER, n, k], pointwise_violations=viol,
                            mean_lhs=float(lhs.mean()), se_lhs=se(lhs),
                            mean_term1=float(a1.mean()), se_term1=se(a1), bound_term1=bound1,
                            mean_term2=float(a2.mean()), se_term2=se(a2), bound_term2=bound2,
                            mean_term3=float(a3.mean()), se_term3=se(a3), bound_term3=bound3,
                            within_bounds=bool(a1.mean() <= bound1 + 3 * se(a1) and a2.mean() <= bound2 + 3 * se(a2)
                                               and a3.mean() <= bound3 + 3 * se(a3))))
    return out


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "anyshape-moment-order"))
    args = ap.parse_args()
    t0 = time.time()
    res = {}
    res["A_edge_weights"] = check_weights()
    print("A all ok:", res["A_edge_weights"]["all_ok"], flush=True)
    res["B_exponent_ledger"] = ledger()
    print("B:", [(r["p"], r["all_negative"]) for r in res["B_exponent_ledger"]], flush=True)
    ns = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    res["C_expansion_remainder"] = [edgeworth_t(nu, ns) for nu in (4.25, 4.5, 5.5)]
    for e in res["C_expansion_remainder"]:
        print("C nu", e["nu"], "pred slope", e["predicted_slope"], "pred const", e["predicted_limit_of_scaled"],
              [(r["n"], round(r.get("local_slope", float("nan")), 3), round(r["scaled"], 4)) for r in e["rows"]],
              flush=True)
    res["D_far_market_mc"] = far_market_mc()
    for r in res["D_far_market_mc"]:
        print("D", r["n"], round(r["y"], 3), "viol", r["pointwise_violations"], "ok", r["within_bounds"], flush=True)
    res["run"] = dict(script="paper1a/code/checks/anyshape_moment_order.py", version=VERSION, master_seed=MASTER,
                      seeds="part (D): numpy.random.default_rng([master_seed, n, k]), k the index of the level y",
                      python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      mpmath=mp.__version__, seconds=round(time.time() - t0, 1))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "anyshape_moment_order.json")
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    print("wrote", os.path.normpath(path), "in", res["run"]["seconds"], "s")


if __name__ == "__main__":
    main()
