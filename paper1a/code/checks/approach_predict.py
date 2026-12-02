r"""approach_predict.py: the pre-registered comparisons C1, C2 and C3 of the study against the stored simulation evidence.

The plan, the statistics, the tolerances and the decision rules are fixed in
paper1a/results/fixed-n-approach/PREREGISTRATION.md, committed before this script was first run on the stored
records. Nothing here is a proof.

Setting of the stored simulations (code/sims/verify_tightness_light.py): members of one type, z_it = a_t + eps_it, shocks
N(0, 1), noises N(0, 0.25^2) so tau = 1/16, price gap one, no storage, needs weights independent and uniform on
{1, 2}, T = round(theta n^1.5) markets, exact F, Pi and L per venture.

C1. Predicted first-order coefficient b(n) of E[1 - r] = g(n) + b(n) T^(-1/2) + o(T^(-1/2)) (Corollary 2 of the
    note: b(n) = -2^(1-n) n s_n / (sqrt(2 pi) Pi_bar_n) when every profile with 1 <= k <= n-1 is regular), against the
    fitted b n^(3/4) of model A, 1 - r = g + b theta^(-1/2), read from results/verify_tightness_light_ext_summary.json
    (fitted on theta <= 200). s_n by quadrature, cross-checked by Monte Carlo (seed [20261116, 4, n, 0], 4 x 10^6
    markets).
C2. Predicted limit g(n) = sum_k C(n, k) 2^(-n) (1 - r_inf(n, k)), against the fitted g of model A and against the
    value stored in results/gn_closed_form.json.
C3. Paired comparison on the 755 stored ventures. For venture j with weights w_j and T_j markets:
    d_j = r_j - r_inf(w_j) and z_j = sqrt(T_j) d_j / sigma_r(w_j), with sigma_r from Theorem 1(c) (the standard
    deviation of the per-market value of the linear form, Monte Carlo over 4 x 10^5 markets, seed [20261116, 4, n, k]).
    Per cell (n, theta): the mean of d, m = mean of sqrt(T) (r_inf - r), the mean and sd of z. Per n: the weighted
    least-squares slope of m on log10(theta) over the cells with theta >= 100.

Truth sources: closed forms (r_inf, g), quadrature and Monte Carlo (s_n), Monte Carlo (sigma_r), the stored records
(read only; their SHA-256 are written to the output).
Output: paper1a/results/fixed-n-approach/predict.json and predict.txt.
Run from the repository root:  python paper1a/code/checks/approach_predict.py      (about 2 minutes)
"""
from __future__ import annotations

import json
import math
import sys

import approach_common as c
import numpy as np

SIGMA = 0.25
TAU = SIGMA * SIGMA
CELLS_N = (10, 15, 20, 25)
STORED = ("verify_tightness_light_pilot.jsonl", "verify_tightness_light_core.jsonl", "verify_tightness_light_ext.jsonl")
SIGMA_MARKETS = 400000
KINK_MARKETS = 4000000
C1_LOW, C1_HIGH = 0.5, 2.0
C2_TOL = 0.03
C3_SLOPE_Z = 2.0
C3_REGIME_Z, C3_SD_LOW, C3_SD_HIGH = 3.0, 0.75, 1.33


def g_of_n(n, tau):
    """g(n) under weights uniform on {1, 2}, and the list of non-regular profiles with 1 <= k <= n-1."""
    tot = 0.0
    odd = []
    for k in range(0, n + 1):
        cs = c.limit_case([2.0] * k + [1.0] * (n - k), tau)
        tot += math.comb(n, k) * 0.5 ** n * (1.0 - cs["r_inf"])
        if 1 <= k <= n - 1 and c.regime(cs) != "regular":
            odd.append((k, c.regime(cs)))
    return tot, odd


def c1_c2():
    fits = json.load(open(c.RESULTS / "verify_tightness_light_ext_summary.json", encoding="utf-8"))
    gn = json.load(open(c.RESULTS / "gn_closed_form.json", encoding="utf-8"))["sigma_0p25"]["values"]
    rows = []
    for n in CELLS_N:
        g_fit, b_fit = fits[str(n)]["fit_le_200"]["A"][:2]
        g_pred, odd = g_of_n(n, TAU)
        if odd:
            raise RuntimeError(f"n = {n}: non-regular interior profiles {odd}; Corollary 2 does not apply as coded")
        s_q = c.kink_sd(n, TAU)
        s_mc, mean_mc = c.kink_sd_mc(n, TAU, KINK_MARKETS, [c.MASTER, 4, n, 0])
        b_eq = c.b_equal_weights(n, TAU, s_q)
        b_pred = 2.0 ** (1 - n) * b_eq
        b_fit_T = b_fit * n ** 0.75
        ratio = b_pred / b_fit_T
        stored_g = gn[str(n)]
        stored_g = stored_g["g"] if isinstance(stored_g, dict) and "g" in stored_g else stored_g
        rows.append(dict(n=n, g_pred=g_pred, g_fit=g_fit, g_diff=g_pred - g_fit, c2_agree=bool(abs(g_pred - g_fit) <= C2_TOL),
                         g_stored_closed_form=stored_g,
                         b_pred=b_pred, b_equal_weights=b_eq, s_n_quadrature=s_q, s_n_monte_carlo=s_mc,
                         s_n_relative_difference=abs(s_q - s_mc) / s_q,
                         s_n_within_2_percent=bool(abs(s_q - s_mc) / s_q <= 0.02),
                         g_matches_stored_closed_form=bool(abs(g_pred - float(stored_g)) <= 1e-4),
                         b_fit_theta=b_fit, b_fit_T_units=b_fit_T,
                         ratio_pred_over_fit=ratio, c1_agree=bool(C1_LOW <= ratio <= C1_HIGH)))
    return rows


def load_records():
    seen = {}
    files = {}
    for name in STORED:
        path = c.RESULTS / name
        files[name] = c.sha256(path)
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "completed" or not r.get("ok"):
                continue
            key = tuple(r["seed"])
            if key in seen:
                continue
            r["source"] = name
            seen[key] = r
    return list(seen.values()), files


def c3():
    recs, files = load_records()
    sig = {}
    rows = []
    equal = []
    max_r_gap = 0.0
    for r in recs:
        n, T = int(r["n"]), int(r["T"])
        w = np.array(r["weights"], dtype=float)
        k = int((w > 1.5).sum())
        max_r_gap = max(max_r_gap, abs(r["r"] - r["F"] * r["L"] / (2.0 * r["Pi"])))
        cs = c.limit_case(w, r["sigma"] ** 2)
        if c.regime(cs) != "regular":
            equal.append(dict(n=n, theta=r["theta"], k=k, regime=c.regime(cs), r=r["r"], T=T, seed=r["seed"]))
            continue
        if (n, k) not in sig:
            sig[(n, k)] = c.predicted_law(cs, SIGMA_MARKETS, [c.MASTER, 4, n, k])["sd_r"]
        d = r["r"] - cs["r_inf"]
        rows.append(dict(n=n, theta=int(r["theta"]), T=T, k=k, r=r["r"], r_inf=cs["r_inf"], d=d,
                         sqrtT_d=math.sqrt(T) * d, z=math.sqrt(T) * d / sig[(n, k)], sigma_r=sig[(n, k)],
                         F=r["F"], F_inf=cs["F_inf"], source=r["source"]))
    cells = []
    keys = sorted({(x["n"], x["theta"]) for x in rows})
    for n, th in keys:
        xs = [x for x in rows if x["n"] == n and x["theta"] == th]
        kk = len(xs)
        d = np.array([x["d"] for x in xs])
        m = -np.array([x["sqrtT_d"] for x in xs])
        z = np.array([x["z"] for x in xs])
        dF = np.array([x["F"] - x["F_inf"] for x in xs])
        se = lambda a: float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else float("nan")
        cell = dict(n=n, theta=th, T=xs[0]["T"], instances=kk, mean_d=float(d.mean()), se_d=se(d),
                    m=float(m.mean()), se_m=se(m), mean_z=float(z.mean()), se_z=se(z),
                    sd_z=float(z.std(ddof=1)) if kk > 1 else float("nan"),
                    mean_F_minus_F_inf=float(dF.mean()), share_r_below_r_inf=float((d < 0).mean()))
        cell["in_first_order_regime"] = bool(kk >= 10 and abs(cell["mean_z"]) <= C3_REGIME_Z * cell["se_z"]
                                             and C3_SD_LOW <= cell["sd_z"] <= C3_SD_HIGH)
        cells.append(cell)
    slopes = []
    for n in sorted({cl["n"] for cl in cells}):
        cs_ = [cl for cl in cells if cl["n"] == n and cl["theta"] >= 100 and cl["instances"] >= 10]
        if len(cs_) < 3:
            slopes.append(dict(n=n, cells=len(cs_), verdict="fewer than three cells with theta >= 100: no slope"))
            continue
        x = np.log10([cl["theta"] for cl in cs_])
        y = np.array([cl["m"] for cl in cs_])
        wgt = 1.0 / np.array([cl["se_m"] for cl in cs_]) ** 2
        xb = (wgt * x).sum() / wgt.sum()
        sxx = (wgt * (x - xb) ** 2).sum()
        slope = float((wgt * (x - xb) * y).sum() / sxx)
        se_slope = float(1.0 / math.sqrt(sxx))
        zs = slope / se_slope
        verdict = ("declining: against a constant coefficient, in the direction of Theorem 1" if zs <= -C3_SLOPE_Z else
                   "rising: against the direction of Theorem 1 in the stored range" if zs >= C3_SLOPE_Z else
                   "the stored range cannot tell")
        slopes.append(dict(n=n, cells=len(cs_), thetas=[cl["theta"] for cl in cs_], m=[cl["m"] for cl in cs_],
                           se_m=[cl["se_m"] for cl in cs_], slope_per_decade=slope, se_slope=se_slope, z=zs,
                           verdict=verdict))
    return dict(records_used=len(rows), records_not_regular=equal, largest_gap_stored_r_vs_FL_over_2Pi=max_r_gap,
                input_sha256=files, sigma_r={f"{n},{k}": v for (n, k), v in sorted(sig.items())}, cells=cells,
                slopes=slopes, instances=rows)


def main():
    sw = c.Stopwatch()
    a = c1_c2()
    b = c3()
    c1 = all(r["c1_agree"] for r in a)
    c2 = all(r["c2_agree"] for r in a)
    out = dict(script="approach_predict.py", master_seed=c.MASTER, preregistration="PREREGISTRATION.md",
               c1_c2=a, c1_verdict=("the fitted theta^(-1/2) term is the first-order term of the fixed-n expansion"
                                    if c1 else "the fitted theta^(-1/2) term is not the first-order term of the "
                                    "fixed-n expansion"),
               c2_verdict=("fitted and exact limits agree within the tolerance" if c2 else
                           "fitted and exact limits differ by more than the tolerance in at least one cell"),
               c3=b, timing=sw.done(), versions=c.versions(), git_commit=c.git_commit())
    c.write_json(c.RECORD / "predict.json", out)
    L = ["approach_predict.py. Pre-registered comparisons C1, C2, C3 (PREREGISTRATION.md). Not a proof.", "",
         "C1 and C2. Weights uniform on {1, 2}, sigma = 0.25.",
         "  n | g predicted | g fitted | difference | within 0.03 | b predicted | b fitted (theta units) | b fitted x n^0.75 | "
         "ratio | in [0.5, 2] | s_n quadrature | s_n Monte Carlo"]
    for r in a:
        L.append(f"  {r['n']} | {r['g_pred']:.4f} | {r['g_fit']:.4f} | {r['g_diff']:+.4f} | {r['c2_agree']} | "
                 f"{r['b_pred']:+.3e} | {r['b_fit_theta']:.3f} | {r['b_fit_T_units']:.3f} | {r['ratio_pred_over_fit']:+.2e} | "
                 f"{r['c1_agree']} | {r['s_n_quadrature']:.6f} | {r['s_n_monte_carlo']:.6f}")
    L += [f"  s_n by Monte Carlo within 2% of the quadrature in every cell: {all(r['s_n_within_2_percent'] for r in a)}; "
          f"g predicted equals the stored closed form to 1e-4 in every cell: {all(r['g_matches_stored_closed_form'] for r in a)}.",
          f"  C1 verdict: {out['c1_verdict']}.", f"  C2 verdict: {out['c2_verdict']}.", "",
          f"C3. Stored ventures used: {b['records_used']}; not regular (reported, not used): {len(b['records_not_regular'])}; "
          f"largest gap between the stored r and F L/(2 Pi): {b['largest_gap_stored_r_vs_FL_over_2Pi']:.1e}.",
          "  n | theta | T | ventures | mean of r - r_inf (se) | m = mean sqrt(T)(r_inf - r) (se) | mean z (se) | sd z | "
          "mean F - F_inf | share with r < r_inf | first-order regime"]
    for cl in b["cells"]:
        L.append(f"  {cl['n']} | {cl['theta']} | {cl['T']} | {cl['instances']} | {cl['mean_d']:+.4f} ({cl['se_d']:.4f}) | "
                 f"{cl['m']:+.3f} ({cl['se_m']:.3f}) | {cl['mean_z']:+.2f} ({cl['se_z']:.2f}) | {cl['sd_z']:.2f} | "
                 f"{cl['mean_F_minus_F_inf']:+.4f} | {cl['share_r_below_r_inf']:.2f} | {cl['in_first_order_regime']}")
    L.append("  Slope of m on log10(theta), cells with theta >= 100:")
    for s in b["slopes"]:
        if "slope_per_decade" in s:
            L.append(f"  n = {s['n']}: thetas {s['thetas']}, slope {s['slope_per_decade']:+.3f} per decade "
                     f"(se {s['se_slope']:.3f}, z {s['z']:+.1f}): {s['verdict']}")
        else:
            L.append(f"  n = {s['n']}: {s['verdict']}")
    for e in b["records_not_regular"]:
        L.append(f"  not regular: n = {e['n']}, theta = {e['theta']}, k = {e['k']}, regime {e['regime']}, r = {e['r']:.4f}")
    L += ["", f"Runtime {out['timing']['seconds']} s."]
    (c.RECORD / "predict.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
