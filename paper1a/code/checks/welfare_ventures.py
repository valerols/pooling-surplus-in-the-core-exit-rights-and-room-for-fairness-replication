"""Welfare: realised ventures of the benchmark, with every group enumerated.

Model: z_it = a_t + eps_it, a_t ~ N(0,1), eps_it ~ N(0,tau), price gap one, no storage, T = round(theta n^{3/2}).
For each venture the script computes the value of all 2^n groups exactly (v(S) = sum_t min{Z+_t(S), Z-_t(S)}), the
market split, and for each needs profile: the budget F (linear program over all groups), for every member the least
payoff over all best anchors (n linear programs), the maximizer of Phi over the core (convex program), the shares
of the welfare gap closed from the market split and from a best anchor, and the checks of the proof steps of the
note (Results A and B) with the realised delta and eta in place of the bounds of the events.

Modes:
  --pilot    two small cells with the pilot seed, to set nothing but to see the script work (not evidence);
  --small    exact small ventures, n = 3 to 8 (the "known values" of the note, Section 7);
  --prereg   the pre-registered comparison of PREREGISTRATION.md;
  --large    an optional extension to n = 16 and 18 for a desktop computer (not run in a Linux container, not pre-registered
             as deciding; n = 18 is untested; expect about 30 minutes with --procs 8 and about 1 GB per process).
Seeds: numpy default_rng([MASTER, mode, n, theta, 1000 tau, rep]), written into every record. MASTER = 20261116.
The run is deterministic given the seeds, up to solver tolerances.

Run from paper1a/code:  python checks/welfare_ventures.py --prereg     (about five minutes on 3 processes)
Writes ../results/welfare-two-sided/ventures_<mode>.jsonl and ventures_<mode>_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import welfare_common as C  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "welfare-two-sided"
MASTER = 20261116
MODES = {"pilot": 0, "small": 1, "prereg": 2, "large": 3}
TOL = 1e-6
CELLS = {
    "pilot": dict(ns=[6, 10], thetas=[50], taus=[1.0], reps=2, profiles=["two-equal", "three"]),
    "small": dict(ns=[3, 4, 5, 6, 7, 8], thetas=[100], taus=[1.0 / 16.0, 1.0], reps=4,
                  profiles=["two-equal", "two-skew", "three", "one-high"]),
    "prereg": dict(ns=[8, 12, 14], thetas=[25, 100, 400], taus=[1.0 / 16.0, 1.0], reps=6,
                   profiles=["two-equal", "two-skew", "three"]),
    "large": dict(ns=[16, 18], thetas=[100, 400], taus=[1.0 / 16.0, 1.0], reps=4,
                  profiles=["two-equal", "two-skew", "three"]),
}


def group_values(z):
    """v(S) for every bit mask S, and the market split. v(S) = (sum_S |z| - |sum_S z|)/2 summed over markets."""
    T, n = z.shape
    absum = np.zeros(2 ** n)
    col = np.abs(z).sum(axis=0)
    for i in range(n):
        absum[1 << i: 2 << i] = absum[: 1 << i] + col[i]
    net = np.zeros(2 ** n)
    step = max(1, (1 << 24) // 2 ** n)
    for a in range(0, T, step):
        zz = z[a:a + step]
        s = np.zeros((zz.shape[0], 2 ** n))
        for i in range(n):
            s[:, 1 << i: 2 << i] = s[:, : 1 << i] + zz[:, i:i + 1]
        net += np.abs(s).sum(axis=0)
    v = (absum - net) / 2.0
    tot = z.sum(axis=1)
    short = tot < 0
    xs = np.where(short[:, None], np.maximum(z, 0), np.maximum(-z, 0)).sum(axis=0)
    return v, xs


def one_venture(job):
    mode, n, theta, tau, rep, profiles = job
    t0 = time.time()
    seed = [MASTER, MODES[mode], n, int(theta), int(round(1000 * tau)), rep]
    rng = np.random.default_rng(seed)
    T = int(round(theta * n ** 1.5))
    z = rng.standard_normal((T, 1)) + np.sqrt(tau) * rng.standard_normal((T, n))
    vall, xs = group_values(z)
    V = vall[-1]
    assert abs(xs.sum() - V) < 1e-8 * V
    Mb, masks = C.mask_matrix(n)
    vS = vall[masks]
    size = Mb.sum(axis=1).astype(int)
    iota = Mb @ xs - vS
    assert iota.min() > -1e-8 * V, "the market split is not stable"
    hv = C.h(np.arange(n + 1), tau)
    vbar = hv[n] / n
    c0 = tau / (2 * C.SQ2PI)
    phin = np.arange(n + 1) * vbar - hv
    delta = float(np.max(np.abs(iota / (T * phin[size]) - 1.0)))
    Mi = V - vall[(2 ** n - 1) ^ (1 << np.arange(n))]
    Pi = float(np.sum(Mi - xs))
    eta_x = float(2 * np.max(np.abs(xs / T - vbar)))
    recs = []
    for name in profiles:
        levels, sizes = C.profile(name, n)
        w = C.weights_vector(levels, sizes)
        omega = w.max() / w.min()
        eta = max(eta_x, float(2 * omega * abs(V / (n * T) - vbar)))
        p = V * w / w.sum()
        F, r_lp = C.lp_budget(Mb, vS, V, p)
        L = float(np.abs(p - xs).sum())
        rec = dict(mode=mode, n=n, theta=theta, tau=tau, rep=rep, seed=seed, T=T, profile=name, V=float(V), Pi=Pi,
                   L=L, F=F, nF=n * F, pivot_ratio=F * L / (2 * Pi), delta_real=delta, eta_real=eta, checks={})
        ck = rec["checks"]
        ck["pivot_bound"] = bool(F * L <= 2 * Pi * (1 + TOL))
        hi = w > w.mean()
        t = int(hi.sum())
        mh = int(sum(1 << i for i in range(n) if hi[i]))
        ml = (2 ** n - 1) ^ mh
        ET = float(xs[hi].sum() - vall[mh] + xs[~hi].sum() - vall[ml])
        DT = float(max(p[hi].sum() - vall[mh], 0) + max(p[~hi].sum() - vall[ml], 0))
        rec["R_divide_over_F"] = (ET / DT) / F if DT > 0 else None
        if DT > 0:
            ck["divide_bounds_F"] = bool(F <= ET / DT * (1 + TOL) or F >= 1 - TOL)
        xh, st = C.phi_max_core(Mb, vS, V, w, xs)
        ck["xhat_stable"] = bool((Mb @ xh - vS).min() > -1e-5 * V / n)
        gain = C.phi(xh, w) - C.phi(xs, w)
        gap = C.phi(p, w) - C.phi(xs, w)
        lim = C.limit_summary(name, n, tau)
        rec.update(phi_status=st, gain_market=gain, gap_market=gap, share_market=gain / gap,
                   n_share_market=n * gain / gap, limit_n_share_market=lim["n_share_market"],
                   limit_const_market=lim["limit_const_market"], limit_nF=lim["nF"],
                   limit_anchor_min_over_vbar=lim.get("anchor_min_over_vbar"),
                   limit_n_share_anchor=lim.get("n_share_anchor"))
        if eta <= vbar:
            ub = (1 + delta) * (c0 / vbar) * ((w.mean() - w.min()) + 2 * eta * w.max() / vbar)
            ck["B_a_upper"] = bool(gain <= ub + 1e-5)
            rec["B_a_upper_value"] = ub
        b = n - t
        if delta <= 1 and eta <= vbar and b >= 4 * c0 / vbar:
            kb = phin[b] / (c0 * (1 - b / n))
            lb = (c0 / vbar) * ((1 - delta) * kb * (w.mean() - w[~hi].mean()) - 2 * eta * w.max() / vbar
                                - 4 * w.max() * c0 / (vbar * b))
            ck["B_b_lower"] = bool(gain >= lb - 1e-5)
            rec["B_b_lower_value"] = lb
            y = np.where(hi, (1 - delta) * T * phin[b] / (n - b), -(1 - delta) * T * phin[b] / b)
            ck["B_b_split_stable"] = bool((Mb @ (xs + y) - vS).min() > -1e-8 * V)
        ck["B_c_gap"] = bool(eta > vbar or abs(gap - n * w.mean() * C.theil(w)) <= 2 * n * w.mean() * eta / vbar + 1e-9)
        if F < 1 - 1e-7:
            mins, anchors = [], []
            for i in range(n):
                c = np.zeros(n)
                c[i] = 1.0
                r = C.lp_anchor(Mb, vS, V, p, F, c)
                assert r is not None
                mins.append(float(r[i]))
                anchors.append(r)
            mins = np.array(mins)
            rec["anchor_min_over_avg"] = float(mins.min() / (V / n))
            rec["anchor_min_member_weight"] = float(w[int(mins.argmin())])
            rec["anchor_max_dev_over_T"] = float(max(np.max(np.abs(r - xs)) for r in anchors) / T)
            r = r_lp
            if r.min() > 1e-6 * V / n:
                num = C.phi(xh, w) - C.phi(r, w)
                den = C.phi(p, w) - C.phi(r, w)
                rec.update(share_anchor=num / den, n_share_anchor=n * num / den, share_anchor_convention=False)
                ck["share_anchor_at_least_F"] = bool(num / den >= F - 1e-5)
            else:
                rec.update(share_anchor=1.0, n_share_anchor=float(n), share_anchor_convention=True)
            xi = ET - F * DT
            okA = True
            if p[hi].sum() > vall[mh] and p[~hi].sum() < vall[ml] and 1 <= t <= n - 1:
                for r in anchors:
                    m = (1 - F) * r + F * p
                    s1 = (1 - F) * (r[hi].sum() - vall[mh]) + (m[~hi].sum() - vall[ml])
                    okA &= abs(s1 - xi) <= 1e-5 * V / n + 1e-6 * abs(xi)
                    lo_b = xs[~hi] - T * c0 * (1.0 / t + 2 * delta) - xi / (1 - F)
                    hi_b = xs[hi] - T * c0 * (1.0 / (n - t) + 2 * delta) - xi - F * p[hi]
                    okA &= bool(np.all(r[~hi] >= lo_b - 1e-5 * V / n)) and bool(np.all(r[hi] >= hi_b - 1e-5 * V / n))
                ck["A_steps"] = bool(okA)
                rec["xi_over_T"] = float(xi / T)
        else:
            rec["anchor_min_over_avg"] = 0.0
            rec["F_is_one"] = True
        rec["seconds"] = round(time.time() - t0, 2)
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for m in MODES:
        g.add_argument("--" + m, action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    mode = next(m for m in MODES if getattr(a, m))
    cfg = CELLS[mode]
    jobs = [(mode, n, th, tau, rep, cfg["profiles"]) for n in cfg["ns"] for th in cfg["thetas"] for tau in cfg["taus"]
            for rep in range(cfg["reps"])]
    jobs.sort(key=lambda j: -(2 ** j[1]) * j[2] * j[1] ** 1.5)
    t0 = time.time()
    with Pool(a.procs) as pool:
        out = pool.map(one_venture, jobs, chunksize=1)
    recs = [r for rs in out for r in rs]
    recs.sort(key=lambda r: (r["tau"], r["profile"], r["n"], r["theta"], r["rep"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"ventures_{mode}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    cells, failed = [], []
    keys = sorted({(r["tau"], r["profile"], r["n"], r["theta"]) for r in recs})
    med = lambda v: None if not v else float(np.median(v))
    for k in keys:
        rs = [r for r in recs if (r["tau"], r["profile"], r["n"], r["theta"]) == k]
        for r in rs:
            for name, ok in r["checks"].items():
                if not ok:
                    failed.append(dict(cell=k, rep=r["rep"], check=name))
        ratio_m = [r["n_share_market"] / r["limit_n_share_market"] for r in rs]
        ratio_a = [r["n_share_anchor"] / r["limit_n_share_anchor"] for r in rs
                   if r.get("n_share_anchor") is not None and r.get("limit_n_share_anchor")
                   and not r.get("share_anchor_convention")]
        cells.append(dict(tau=k[0], profile=k[1], n=k[2], theta=k[3], reps=len(rs),
                          median_nF=med([r["nF"] for r in rs]), limit_nF=rs[0]["limit_nF"],
                          median_n_share_market=med([r["n_share_market"] for r in rs]),
                          limit_n_share_market=rs[0]["limit_n_share_market"],
                          median_ratio_market=med(ratio_m), min_ratio_market=min(ratio_m), max_ratio_market=max(ratio_m),
                          median_n_share_anchor=med([r["n_share_anchor"] for r in rs if "n_share_anchor" in r]),
                          limit_n_share_anchor=rs[0]["limit_n_share_anchor"],
                          median_ratio_anchor=med(ratio_a),
                          anchors_at_convention=sum(1 for r in rs if r.get("share_anchor_convention")),
                          F_is_one=sum(1 for r in rs if r.get("F_is_one")),
                          min_anchor_min_over_avg=min(r["anchor_min_over_avg"] for r in rs),
                          median_anchor_min_over_avg=med([r["anchor_min_over_avg"] for r in rs]),
                          limit_anchor_min_over_vbar=rs[0]["limit_anchor_min_over_vbar"],
                          median_delta_real=med([r["delta_real"] for r in rs]),
                          median_eta_real=med([r["eta_real"] for r in rs]),
                          checks_applicable={c: sum(1 for r in rs if c in r["checks"]) for c in
                                             sorted({c for r in rs for c in r["checks"]})}))
    summ = dict(mode=mode, master_seed=MASTER, ventures=len(jobs), records=len(recs), failed_checks=failed,
                seconds=round(time.time() - t0, 1), cells=cells)
    (OUT / f"ventures_{mode}_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    for c in cells:
        print(f"tau={c['tau']:<6.4f} {c['profile']:9s} n={c['n']:2d} theta={c['theta']:4d} nF={c['median_nF']:6.3f} "
              f"(lim {c['limit_nF']:6.3f}) n*share(x*)={c['median_n_share_market']:6.3f} ratio={c['median_ratio_market']:5.3f} "
              f"n*share(r*)={c['median_n_share_anchor'] if c['median_n_share_anchor'] is None else round(c['median_n_share_anchor'], 3)} "
              f"ratio={None if c['median_ratio_anchor'] is None else round(c['median_ratio_anchor'], 3)} "
              f"min r*/avg: min={c['min_anchor_min_over_avg']:6.3f} med={c['median_anchor_min_over_avg']:6.3f} "
              f"delta={c['median_delta_real']:5.2f} eta={c['median_eta_real']:5.3f} conv={c['anchors_at_convention']} F1={c['F_is_one']}")
    print(f"{len(recs)} records, {len(failed)} failed checks, {summ['seconds']} s")
    for f_ in failed[:20]:
        print("FAILED", f_)


if __name__ == "__main__":
    main()
