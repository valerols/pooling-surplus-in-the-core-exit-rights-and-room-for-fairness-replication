"""exitcost_analyze.py: cell table and decision rules for the model runs of exitcost_model.py.

  python checks/exitcost_analyze.py --mode prereg    # reads model_prereg.jsonl, writes prereg_summary.json and prereg_table.md
  python checks/exitcost_analyze.py --mode pilot     # the same table for the pilot (no decision is attached to it)
  python checks/exitcost_analyze.py --mode pc        # the same table for the cells run on a desktop computer

A cell is (profile, form, n, theta, x). Per replication the statistics are
  rho_A   = F_k / F_limit                 F_limit the exact limit budget with costs (Theorem 5 of the note),
  rho_cut = F_k / min{1, cut}             cut the realised ratio of the two-bloc collection fixed by the limit game,
  rho_X   = F_k / min{1, X}               X the closed form with realised Pi, L and x* (Corollary 8 of the note),
  rho_B   = F_k / min{1, planned}         the planned conjecture 2(Pi + n k')/(L + 2 k' n_+),
  rho_C   = F_k / min{1, author}     G: 2(Pi + 2k)/L, M: 2(Pi + nk)/L (the candidates of the prompt).
The table gives the mean and the standard error over replications, the class of the cell and the limit-game values
of rho_X and rho_B (what the note predicts for them at this n). Classes, fixed by the limit game before any run:
  'reference' x = 0;  'primary' x > 0 and F_limit <= 0.95;  'cap' x >= 1.25 x*, x* the limit threshold;
  'near-cap' the rest.
The decision rules A to D are those of results/exit-costs/PREREGISTRATION.md, with the cut-offs below.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

import exitcost_lib as L
import exitcost_model as M

OUT = Path(__file__).resolve().parents[2] / "results" / "exit-costs"
A_BAND, A_FAIL = (0.95, 1.05), (0.90, 1.10)
A2_SLACK = 0.02
B_CUT, B_SUPPORT = 0.80, (0.97, 1.03)
C_CUT, C_LABEL = 0.97, 0.80
D_TOL = 1e-7


def limit_predictions(profile, form, n, x):
    """Limit-game values of rho_X and rho_B for the cell."""
    tau = M.TAU
    c0 = tau / (2 * L.SQ2PI)
    w = M.weights(profile, n)
    hs = L.h_limit(np.arange(n + 1), tau)
    xbar = hs[n] / n
    d = hs[n] * w / w.sum() - xbar
    Lbar = float(np.abs(d).sum())
    Pibar = float(n * ((n - 1) * xbar - hs[n - 1]))
    nplus = int((d <= 0).sum())
    kappa = x * c0 if form == "G" else x * c0 / n
    F, _ = L.limit_budget_formula(n, w, tau, L.gamma_cost(n, form, kappa))
    if form == "G":
        X = (Pibar + 2 * kappa) / (Lbar / 2 + kappa)
        kN = kappa
    else:
        X = (Pibar + n * kappa) / float(np.maximum(d + kappa, 0).sum())
        kN = (n - 1) * kappa
    planned = 2 * (Pibar + n * kN) / (Lbar + 2 * kN * nplus)
    return F, F / min(1.0, X), F / min(1.0, planned)


def mean_se(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "prereg", "pc"], required=True)
    a = ap.parse_args()
    src = OUT / f"model_{a.mode}.jsonl"
    rows = [r for l in open(src) for r in M.expand(json.loads(l))]
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["profile"], r["form"], r["n"], r["theta"], r["x"])].append(r)
    planned_cells = {(p, f, n, th, x): reps for (n, th, reps) in M.CELLS[a.mode] for p in M.PROFILES
                     for f in ("G", "M") for x in M.XGRID[f]}
    table = []
    for key in sorted(planned_cells):
        profile, form, n, theta, x = key
        c = cells.get(key, [])
        Flim, pX, pB = limit_predictions(profile, form, n, x)
        if c:
            xstar = c[0]["kstar_limit"]
        else:
            kG, kM = M.limit_thresholds(n, M.weights(profile, n), M.TAU)
            c0 = M.TAU / (2 * L.SQ2PI)
            xstar = kG / c0 if form == "G" else n * kM / c0
        cls = "reference" if x == 0 else ("cap" if x >= 1.25 * xstar else ("primary" if Flim <= 0.95 else "near-cap"))
        row = dict(profile=profile, form=form, n=n, theta=theta, x=x, cls=cls, planned_reps=planned_cells[key],
                   reps=len(c), F_limit=Flim, xstar_limit=xstar, pred_rho_X=pX, pred_rho_B=pB)
        if c:
            coord = [(2 * (r["Pi"] + 2 * r["k"]) / r["L"]) if form == "G" else (2 * (r["Pi"] + n * r["k"]) / r["L"]) for r in c]
            row["F"], row["F_se"] = mean_se([r["F"] for r in c])
            row["rho_A"], row["rho_A_se"] = mean_se([r["F"] / r["F_limit"] for r in c])
            row["rho_X"], row["rho_X_se"] = mean_se([r["F"] / min(1.0, r["X"]) for r in c])
            row["rho_B"], row["rho_B_se"] = mean_se([r["F"] / min(1.0, r["planned"]) for r in c])
            row["rho_C"], row["rho_C_se"] = mean_se([r["F"] / min(1.0, q) for r, q in zip(c, coord)])
            cuts = [r["F"] / min(1.0, r["cut"]) for r in c if r["cut"] is not None]
            row["rho_cut"], row["rho_cut_se"] = mean_se(cuts) if cuts else (None, None)
            row["min_F"] = float(min(r["F"] for r in c))
            labs = collections.Counter(r["label"] for r in c)
            row["labels"] = dict(labs)
            row["two_bloc_share"] = (labs.get("two-bloc", 0) + labs.get("two-bloc-single", 0)) / len(c)
            row["max_primal_violation"] = float(max(r["primal_violation"] for r in c))
            row["max_dual_gap"] = float(max(abs(r["dual_ratio"] - r["F"]) for r in c))
        table.append(row)
    done = [t for t in table if t["reps"] > 0]
    by = {(t["profile"], t["form"], t["n"], t["theta"], t["x"]): t for t in done}

    verdict = {}
    selA = [t for t in done if t["cls"] == "primary" and t["x"] >= 0.25 and t["theta"] >= 100]
    outA = [t for t in selA if not (A_BAND[0] <= t["rho_A"] <= A_BAND[1])]
    failA = [t for t in selA if not (A_FAIL[0] <= t["rho_A"] <= A_FAIL[1])]
    verdict["A"] = dict(cells=len(selA), outside_band=len(outA), outside_fail_band=len(failA),
                        min_rho_A=min((t["rho_A"] for t in selA), default=None),
                        max_rho_A=max((t["rho_A"] for t in selA), default=None),
                        result=("no cells" if not selA else "contradicted" if failA else "supported" if not outA else "inconclusive"),
                        offending=[(t["profile"], t["form"], t["n"], t["theta"], t["x"], t["rho_A"]) for t in outA])
    pairs = []
    for t in done:
        if t["cls"] == "primary" and t["x"] >= 0.1 and t["theta"] == 400:
            lo = by.get((t["profile"], t["form"], t["n"], 25, t["x"]))
            if lo:
                pairs.append((t, lo))
    badA2 = [(t["profile"], t["form"], t["n"], t["x"], lo["rho_A"], t["rho_A"]) for t, lo in pairs
             if abs(t["rho_A"] - 1) > max(abs(lo["rho_A"] - 1), A2_SLACK)]
    verdict["A2"] = dict(pairs=len(pairs), not_closer=len(badA2),
                         result=("no cells" if not pairs else "supported" if not badA2 else "not supported"), offending=badA2)
    selB = [t for t in done if t["form"] == "G" and t["cls"] == "primary" and t["n"] >= 12 and t["x"] in (0.1, 0.25, 0.5)
            and t["theta"] >= 100]
    aboveB = [t for t in selB if t["rho_B"] > B_CUT]
    suppB = [t for t in selB if B_SUPPORT[0] <= t["rho_B"] <= B_SUPPORT[1]]
    trend = []
    for profile in M.PROFILES:
        for x in (0.1, 0.25, 0.5):
            lo, hi = by.get((profile, "G", 12, 100, x)), by.get((profile, "G", 20, 100, x))
            if lo and hi:
                trend.append((profile, x, lo["rho_B"], hi["rho_B"]))
    badtrend = [q for q in trend if not q[3] < q[2]]
    if not selB:
        resB = "no cells"
    elif not aboveB and trend and not badtrend:
        resB = "refuted at these sizes"
    elif len(suppB) == len(selB):
        resB = "supported"
    else:
        resB = "inconclusive"
    verdict["B"] = dict(cells=len(selB), above_cut=len(aboveB), max_rho_B=max((t["rho_B"] for t in selB), default=None),
                        min_rho_B=min((t["rho_B"] for t in selB), default=None), trend_n12_to_n20=trend,
                        trend_violations=len(badtrend), result=resB)
    selC = [t for t in done if t["cls"] == "primary" and t["x"] >= 0.25 and t["theta"] >= 100 and t["rho_cut"] is not None]
    badC = [t for t in selC if t["rho_cut"] < C_CUT]
    selC2 = [t for t in done if t["cls"] == "primary" and t["x"] >= 0.5 and t["theta"] == 400]
    badC2 = [t for t in selC2 if t["two_bloc_share"] < C_LABEL]
    verdict["C"] = dict(cells=len(selC), below_cut=len(badC), min_rho_cut=min((t["rho_cut"] for t in selC), default=None),
                        label_cells=len(selC2), label_below=len(badC2),
                        min_two_bloc_share=min((t["two_bloc_share"] for t in selC2), default=None),
                        result=("no cells" if not selC else "supported" if not badC and not badC2 else "not supported"))
    selD = [t for t in done if t["cls"] == "cap" and t["theta"] >= 100]
    badD = [t for t in selD if t["min_F"] < 1 - D_TOL]
    verdict["D"] = dict(cells=len(selD), below_one=len(badD), min_F=min((t["min_F"] for t in selD), default=None),
                        result=("no cells" if not selD else "supported" if not badD else "not supported"))
    missing = [t for t in table if t["reps"] < t["planned_reps"]]
    summary = dict(mode=a.mode, source=str(src.name), rows=len(rows), cells_planned=len(table), cells_with_rows=len(done),
                   cells_incomplete=[(t["profile"], t["form"], t["n"], t["theta"], t["x"], t["reps"], t["planned_reps"]) for t in missing],
                   max_primal_violation=max(r["primal_violation"] for r in rows),
                   max_dual_gap=max(abs(r["dual_ratio"] - r["F"]) for r in rows),
                   verdicts=(verdict if a.mode == "prereg" else {"note": "no decision is attached to this mode", **verdict}),
                   table=table)
    with open(OUT / f"{a.mode}_summary.json", "w", newline="\n") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    def fm(v, se=None):
        if v is None:
            return "n/a"
        return f"{v:.3f}" + (f" ({se:.3f})" if se is not None and se == se else "")
    lines = [f"# Cell table, mode {a.mode}", "",
             f"Source: `{src.name}`, {len(rows)} rows. Means over replications, standard errors in brackets. `pred` is the",
             "limit-game value of the ratio at this n. Every planned cell is listed, also those with no rows.", "",
             "| profile | form | n | theta | x | class | reps | F limit | F | rho_A | rho_cut | rho_X | pred | rho_B | pred | rho_C | two-bloc share |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        if t["reps"] == 0:
            lines.append(f"| {t['profile']} | {t['form']} | {t['n']} | {t['theta']} | {t['x']} | {t['cls']} | 0 of {t['planned_reps']} |"
                         f" {t['F_limit']:.3f} | not run | | | | {t['pred_rho_X']:.3f} | | {t['pred_rho_B']:.3f} | | |")
            continue
        lines.append(f"| {t['profile']} | {t['form']} | {t['n']} | {t['theta']} | {t['x']} | {t['cls']} | {t['reps']} of {t['planned_reps']} |"
                     f" {t['F_limit']:.3f} | {fm(t['F'], t['F_se'])} | {fm(t['rho_A'], t['rho_A_se'])} | {fm(t['rho_cut'], t['rho_cut_se'])} |"
                     f" {fm(t['rho_X'], t['rho_X_se'])} | {t['pred_rho_X']:.3f} | {fm(t['rho_B'], t['rho_B_se'])} | {t['pred_rho_B']:.3f} |"
                     f" {fm(t['rho_C'], t['rho_C_se'])} | {t['two_bloc_share']:.2f} |")
    lines += ["", "## Decision rules", ""]
    for k, v in verdict.items():
        lines.append(f"- Rule {k}: {json.dumps(v)}")
    with open(OUT / f"{a.mode}_table.md", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"mode {a.mode}: {len(rows)} rows, {len(done)} of {len(table)} cells with rows, {len(missing)} incomplete")
    for k, v in verdict.items():
        print(f"  rule {k}: {v['result']}  " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk not in ("result", "offending", "trend_n12_to_n20")))
    sys.exit(0)


if __name__ == "__main__":
    main()
