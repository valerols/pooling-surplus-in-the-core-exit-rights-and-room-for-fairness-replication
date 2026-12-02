"""Independent check, part 2: realised ventures of the model of Proposition 43 (prop:tight), all groups enumerated.

For each venture and needs profile the script computes, with its own code:
  - v(S) for every group, the market split x*, V, Pi, the realised delta (two-sided isolation, (E1)) and eta ((E2),(E3));
  - the budget F by a linear program over all groups, and, over the whole set of best anchors (alpha fixed at
    F - 1e-9), the minimum and maximum of every member's payoff, of r(N_hi) and of the mix's payment to N_lo;
  - the maximizer x_hat of the logarithmic welfare over the core (Clarabel);
(with a duality-gap certificate from a linear program: the true maximum of the welfare exceeds the reported one
    by at most xhat_gap); and evaluates every inequality of Results A, B and Corollary A that is deterministic given the realised delta, eta,
with the note's own side conditions. A violated inequality is a counterexample to a proof step.

Master seed 2026111638. Positions of venture (n, theta, tau, rep) use default_rng([MASTER, 10, n, theta, round(1e6 tau), rep]);
random weights use default_rng([MASTER, 11, n, rep]). Seeds are written into every record.
Run:  python recheck_ventures.py            (grid below, about one minute on 4 cores)
"""
import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np

from recheck_common import (h, consts, phi, masks, budget_lp, anchor_extremes, welfare_max, Phi_diff, theil, mad,
                          profile, SQ2PI)

MASTER = 2026111638
TOL = 2e-7
GRID = [(n, theta, tau, rep)
        for (n, taus_thetas) in ((3, ((1.0, (400, 3000)),)),
                                 (4, ((1.0, (400, 3000)), (0.25, (3000,)))),
                                 (6, ((1.0, (400, 3000)), (0.25, (3000, 20000)))),
                                 (8, ((1.0, (400, 3000)), (0.25, (3000, 20000)))),
                                 (10, ((1.0, (400, 3000)), (0.25, (3000, 20000)))),
                                 (12, ((1.0, (400, 3000)), (0.25, (3000,)))))
        for (tau, thetas) in taus_thetas for theta in thetas for rep in range(3)]
PROFILES = ("two-equal", "two-skew", "three", "random", "near-omega", "one-needy")


def venture(n, theta, tau, rep):
    seed = [MASTER, 10, n, theta, int(round(1e6 * tau)), rep]
    rng = np.random.default_rng(seed)
    T = int(round(theta * n ** 1.5))
    M, size = masks(n)
    v = np.zeros(M.shape[0])
    xs = np.zeros(n)
    V = 0.0
    done = 0
    while done < T:
        m = min(20000, T - done)
        z = rng.standard_normal(m)[:, None] + math.sqrt(tau) * rng.standard_normal((m, n))
        zp, zm = np.maximum(z, 0), np.maximum(-z, 0)
        v += np.minimum(zp @ M.T, zm @ M.T).sum(0)
        Zp, Zm = zp.sum(1), zm.sum(1)
        short = Zp < Zm
        xs += (zp * short[:, None]).sum(0) + (zm * (~short)[:, None]).sum(0)
        V += np.minimum(Zp, Zm).sum()
        done += m
    return seed, T, M, size, v / T, xs / T, V / T


def run(cell):
    n, theta, tau, rep = cell
    t0 = time.time()
    seed, T, M, size, v, xs, V = venture(n, theta, tau, rep)
    C = consts(n, tau)
    c0, vbar, a2, beta = C["c0"], C["vbar"], C["a2"], C["beta"]
    recs = []
    iota = M @ xs - v
    ph = phi(size, n, tau)
    delta = float(np.max(np.abs(iota / ph - 1.0)))
    base = dict(n=n, theta=theta, tau=tau, rep=rep, seed=seed, T=T, delta=delta,
                market_split_sum_err=float(abs(xs.sum() - V)), min_iota=float(iota.min()))
    Pi = float(sum(iota[np.where((size == n - 1))[0]]))
    for name in PROFILES:
        wseed = [MASTER, 11, n, rep]
        w = profile(name, n, np.random.default_rng(wseed))
        omega = float(w.max() / w.min())
        eta = float(max(2 * np.max(np.abs(xs - vbar)), 2 * omega * abs(V / n - vbar)))
        p = V * w / w.sum()
        wbar, wmin, wmax = float(w.mean()), float(w.min()), float(w.max())
        K, MADn = theil(w), mad(w)
        ck = {}
        r = dict(base, profile=name, wseed=wseed if name in ("random", "near-omega") else None, w=w.tolist(),
                 omega=omega, eta=eta, K=K, MAD=MADn, Pi=Pi)
        hypB = delta <= 0.5 and n >= tau / beta and eta <= a2
        r["hypB"] = bool(hypB)
        xhat, st, wgap, wslack = welfare_max(M, v, V, w)
        r["xhat_min_slack"] = wslack
        r["xhat_gap"] = wgap
        ck["xhat_certificate"] = wgap <= 1e-4 and wslack >= -1e-8
        gain = Phi_diff(w, xhat, xs)
        gap = Phi_diff(w, p, xs)
        r.update(gain=gain, gap=gap, n_share_market=n * gain / gap, xhat_status=st,
                 const_market=(tau / (2 * beta)) * (1 - wmin / wbar) / K)
        ws = np.sort(w)
        order = np.argsort(w, kind="stable")
        if hypB:
            ub = (1 + delta) * (c0 / vbar) * ((wbar - wmin) + 2 * eta * wmax / vbar)
            ck["B_a_upper"] = gain + wgap <= ub + 1e-9
            r["B_a_upper_bound"] = ub
            y = xhat - xs
            first = float(np.sum(w * y / xs))
            A = float(np.sum((ws[1:] - ws[:-1]) * phi(np.arange(1, n), n, tau)))
            ck["B_a_first_order"] = gain <= first + 1e-9
            ck["B_a_sum_by_parts"] = float(np.sum(w * y)) <= (1 + delta) * A + 1e-9
            ck["B_a_pivot_l1"] = float(np.abs(y).sum()) <= 2 * Pi + 1e-8 and Pi <= (1 + delta) * c0 + 1e-12
            best = -math.inf
            for b in range(1, n):
                if b < 4 * c0 / vbar:
                    continue
                Bset = order[:b]
                yb = np.full(n, (1 - delta) * float(phi(b, n, tau)) / (n - b))
                yb[Bset] = -(1 - delta) * float(phi(b, n, tau)) / b
                x = xs + yb
                slack = float((M @ x - v).min())
                kap = 2.0 / (math.sqrt(1 + tau / b) + math.sqrt(1 + tau / n))
                lb = (c0 / vbar) * ((1 - delta) * kap * (wbar - ws[:b].mean()) - 2 * eta * wmax / vbar
                                    - 4 * wmax * c0 / (vbar * b))
                ck["B_b_split_stable"] = ck.get("B_b_split_stable", True) and slack >= -1e-9 and x.min() > 0
                ck["B_b_lower"] = ck.get("B_b_lower", True) and gain >= lb - 1e-7 and Phi_diff(w, x, xs) >= lb - 1e-9
                best = max(best, lb)
            r["B_b_best_lower_bound"] = None if not np.isfinite(best) else best
            ck["B_c_gap"] = abs(gap - n * wbar * K) <= 2 * n * wbar * eta / vbar + 1e-9
            ck["B_c_theil"] = MADn ** 2 / (2 * omega) - 1e-12 <= K <= math.log(omega) + 1e-12
        F = budget_lp(M, v, V, p)
        r["F"] = F
        r["nF"] = n * F
        hi = w > wbar
        t = int(hi.sum())
        iS = int(np.where((M == hi.astype(float)).all(1))[0][0])
        iSc = int(np.where((M == (~hi).astype(float)).all(1))[0][0])
        ET = float(iota[iS] + iota[iSc])
        DT = max(float(p[hi].sum() - v[iS]), 0.0) + max(float(p[~hi].sum() - v[iSc]), 0.0)
        r.update(t=t, E_T=ET, D_T=DT, R_T=ET / DT if DT > 0 else None)
        ck["divide_bounds_F"] = DT > 0 and F <= ET / DT + 1e-8
        if F < 1 - 1e-6:
            obj = [np.eye(n)[i] for i in range(n)] + [hi.astype(float), (~hi).astype(float)]
            ext, a, pts = anchor_extremes(M, v, V, p, F, obj, points=True)
            rmin = np.array([e[0] for e in ext[:n]])
            rmax = np.array([e[1] for e in ext[:n]])
            xi = ET - a * DT
            signs = p[hi].sum() > v[iS] and p[~hi].sum() < v[iSc]
            r.update(rmin=rmin.tolist(), rmax=rmax.tolist(), xi=xi, signs=bool(signs), alpha_used=a,
                     least_over_vbar=float(rmin.min() / vbar),
                     max_dev_from_market=float(max(np.max(xs - rmin), np.max(rmax - xs))),
                     xi_over_ET=xi / ET)
            caps = xs + np.array([iota[np.where((M == (1 - np.eye(n)[i])).all(1))[0][0]] for i in range(n)])
            ck["A_caps"] = bool(np.all(rmax <= caps + TOL))
            if signs:
                maxS = ext[n][1] - v[iS]
                maxmSc = (1 - a) * ext[n + 1][1] + a * p[~hi].sum() - v[iSc]
                ck["A_step2_anchor_slack"] = maxS <= xi / (1 - a) + TOL
                ck["A_step2_mix_slack"] = maxmSc <= xi + TOL
                r.update(max_anchor_slack_at_hi=float(maxS), max_mix_slack_at_lo=float(maxmSc))
                ok4, okM = True, True
                lowb = np.zeros(n)
                for i in range(n):
                    e = np.eye(n)[i]
                    if not hi[i]:
                        j = int(np.where((M == np.minimum(hi + e, 1)).all(1))[0][0]) if t + 1 < n else None
                        vj = v[j] if j is not None else V
                        marg = vj - v[iS]
                        lowb[i] = marg - xi / (1 - a)
                        q = t
                    else:
                        j = int(np.where((M == np.minimum((~hi) + e, 1)).all(1))[0][0]) if n - t + 1 < n else None
                        vj = v[j] if j is not None else V
                        marg = vj - v[iSc]
                        lowb[i] = (marg - xi - a * p[i]) / (1 - a)
                        q = n - t
                    ok4 = ok4 and rmin[i] >= lowb[i] - TOL
                    okM = okM and marg >= xs[i] - c0 * (1.0 / q + 2 * delta) - 1e-12
                ck["A_step4_member_bounds"] = ok4
                ck["A_step3_marginal_M"] = okM
                r["A_step4_bound_sharpness"] = float(np.min(rmin - lowb))
                r["A_step4_least_bound_over_vbar"] = float(lowb.min() / vbar)
            shares, okF, okgap = [], True, True
            nconv = 0
            for i in range(n):
                for ra in pts[i]:
                    if ra.min() <= 1e-9:
                        nconv += 1
                        continue
                    num = Phi_diff(w, xhat, ra)
                    den = Phi_diff(w, p, ra)
                    sh = num / den
                    shares.append(sh)
                    okF = okF and den > 0 and sh >= a - 1e-7
                    okgap = okgap and num <= wmax * Pi / ra.min() + 1e-9 and \
                        Phi_diff(w, ra, xs) <= wmax * Pi / xs.min() + 1e-9
            ck["CorA_share_at_least_F"] = okF
            ck["CorA_welfare_gap_bounds"] = okgap
            r.update(anchors_at_convention=nconv, n_share_anchor_min=n * min(shares) if shares else None,
                     n_share_anchor_max=n * max(shares) if shares else None)
            if name in ("two-equal", "two-skew"):
                r["const_anchor_C"] = (tau / (2 * beta)) * (wmax - wmin) / (wbar * K)
            ck["share_from_xstar_ge_0"] = gain >= -1e-9
        r["checks"] = {k: bool(val) for k, val in ck.items()}
        r["runtime_s"] = time.time() - t0
        recs.append(r)
    return recs


if __name__ == "__main__":
    t0 = time.time()
    cells = GRID
    tot = {}
    with Pool(4) as pool, open("ventures_recheck.jsonl", "w") as out:
        for recs in pool.imap(run, cells):
            for r in recs:
                out.write(json.dumps(r) + "\n")
                for k, val in r["checks"].items():
                    c = tot.setdefault(k, [0, 0])
                    c[0] += 1
                    c[1] += (not val)
            out.flush()
    lines = ["cells %d, records %d, runtime %.0f s" % (len(cells), len(cells) * len(PROFILES), time.time() - t0),
             "check name: evaluated, failed"]
    for k, (a, b) in sorted(tot.items()):
        lines.append("  %-26s %5d %4d" % (k, a, b))
    open("ventures_recheck.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    json.dump(dict(checks={k: dict(evaluated=a, failed=b) for k, (a, b) in tot.items()}, cells=len(cells),
                   records=len(cells) * len(PROFILES), master_seed=MASTER, runtime_s=time.time() - t0),
              open("ventures_recheck_summary.json", "w"), indent=1)
    sys.exit(1 if any(b for a, b in tot.values()) else 0)
