r"""outlier_check.py: the zero budgets of the threshold census at realized rho_min >= 1.2 (results/realized-energy/).
For each such venture: n, theta, rep, rho_min (equal parts), the witness of the census, the realized rho at the witness's
own part shares and minimized over shares (same k), the smallest zero-slack margin of the witness groups against the
census tolerance (1e-12), the residual of the cone program, and the exact budget of nbcore.needs_budget (needs weights
seeded [20261106, 7, n, rep], as in threshold_census.py --check). Classification:
  solver artefact                       a witness group's margin is within 1e-9 of zero, or needs_budget gives F > 1e-7;
  co-partition missed by equal-parts rho the witness is a cut or co-partition whose realized rho at its own (or the best)
                                         shares is below 1.2: equal parts hid it;
  co-partition, rare tail event          the witness is a cut or co-partition but rho >= 1.2 even at its own and the best
                                         shares: it exists although its expected count given the margins,
                                         exp(n H(x) (1 - rho)), is below one (a finite-n tail event);
  genuine non-partition witness          otherwise (then partition is in question).
Deterministic: p_x by Monte Carlo with seed numpy default_rng([20261106, 700]) (400,000 draws per profile), p_k equal
as in realized_energy.py.
  python outlier_check.py --census ..\..\results\threshold_census.jsonl --out ..\..\results\realized_energy_outliers.json
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from threshold_census import draw, zero_slack_mask, cone_lp
from realized_energy import table

G = np.random.default_rng([20261106, 700]).standard_normal((400_000, 8))


def lninv_px(x):
    """Function |y| -> ln(1/p_x(|y|)) for part shares x (all complements of the partition agree with the venture)."""
    x = np.asarray(x, float); k = len(x); g = G[:, :k]
    S = g @ np.sqrt(x)
    W = np.sort(((np.sqrt(x)[None, :] * g - x[None, :] * S[:, None]) / (1 - x)[None, :]).max(1))
    grid = np.linspace(1e-4, 14, 70001); p = np.searchsorted(W, grid, side="right") / len(W)
    y0 = grid[np.argmax(p > 2e-4)]; m = (grid >= y0) & (grid <= 3 * y0)
    C = np.exp(np.mean(np.log(p[m]) - (k - 1) * np.log(grid[m])))
    lv = np.where(grid >= y0, -np.log(np.clip(p, 1e-300, 1)), -(np.log(C) + (k - 1) * np.log(grid)))
    return lambda y: np.interp(np.abs(y), grid, lv, left=-(np.log(C) + (k - 1) * np.log(1e-4)), right=0.0)


def rho_at(x, y, n):
    x = np.asarray(x, float); H = -np.sum(x * np.log(x))
    return float(lninv_px(x)(y).sum() / (n * H))


def margin(Z, mask):
    n, T = Z.shape
    idx = [i for i in range(n) if mask >> i & 1]
    tot = Z.sum(0); s = np.sign(tot)
    return float((s * Z[idx].sum(0)).min())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--census"); ap.add_argument("--out"); a = ap.parse_args()
    eq = {k: table(k) for k in range(2, 9)}
    rows = [json.loads(l) for l in open(a.census) if l.strip()]
    out = []
    for r in rows:
        if not r["F_zero"]:
            continue
        n = r["n"]; Z, T = draw(n, r["theta"], r["rep"]); y = Z.sum(0) / np.sqrt(n)
        rho = {k: float(eq[k](y).sum() / (n * np.log(k))) for k in eq}
        rmin = min(rho.values())
        if rmin < 1.2:
            continue
        full = (1 << n) - 1
        ok = zero_slack_mask(Z); zs = np.flatnonzero(ok).astype(np.int64)
        rec = dict(n=n, theta=r["theta"], rep=r["rep"], rho_min_equal=rmin, rho_equal=rho, witness=r["witness"], k=r.get("k"))
        if r["witness"] == "cut":
            cuts = [int(m) for m in zs if ok[full ^ int(m)] and int(m) < (full ^ int(m))]
            best = min(cuts, key=lambda m: rho_at([bin(m).count("1") / n, 1 - bin(m).count("1") / n], y, n))
            blocks = [best, full ^ best]
        elif r["witness"].startswith("copart"):
            blocks = r["blocks"]
        else:
            blocks = None
        if blocks is not None:
            x = [bin(b).count("1") / n for b in blocks]
            rec["blocks"] = blocks; rec["shares"] = x
            rec["rho_at_witness_shares"] = rho_at(x, y, n)
            k = len(x)
            res = minimize(lambda u: rho_at(np.exp(u) / np.exp(u).sum(), y, n), np.log(x), method="Nelder-Mead",
                           options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 40 * k})
            rec["rho_min_over_shares"] = float(res.fun); rec["shares_min"] = (np.exp(res.x) / np.exp(res.x).sum()).tolist()
            groups = [full ^ b for b in blocks]
        else:
            groups = r["lp_support"]
        rec["witness_groups"] = groups
        rec["min_zero_slack_margin"] = min(margin(Z, g) for g in groups)
        rec["census_tolerance"] = 1e-12
        feas, sup, wts = cone_lp(zs, n)
        A = ((np.asarray(sup)[None, :] >> np.arange(n)[:, None]) & 1).astype(float) if feas else None
        rec["cone_lp_feasible"] = bool(feas)
        rec["cone_lp_residual"] = float(np.abs(A @ wts - 1).max()) if feas else None
        from nbcore import Game, needs_budget
        w = np.random.default_rng([20261106, 7, n, r["rep"]]).choice([1.0, 2.0], n)
        F = needs_budget(Game(Z, g=1.0), w).F
        rec["F_needs_budget"] = float(F); rec["needs_budget_tolerance"] = 1e-7
        if rec["min_zero_slack_margin"] < 1e-9 or F > 1e-7:
            rec["class"] = "solver artefact"
        elif blocks is not None:
            rec["expected_log_count_at_shares"] = float(n * (-np.sum(np.array(rec["shares"]) * np.log(rec["shares"]))) * (1 - rec["rho_at_witness_shares"]))
            rec["class"] = ("co-partition missed by equal-parts rho" if min(rec["rho_at_witness_shares"], rec["rho_min_over_shares"]) < 1.2
                            else "co-partition, rare tail event")
        else:
            rec["class"] = "genuine non-partition witness"
        out.append(rec)
        print(f"n {n} theta {r['theta']} rep {r['rep']}: rho_min(equal) {rmin:.3f}, witness {r['witness']}"
              + (f", shares {np.round(rec['shares'], 3).tolist()}, rho at shares {rec['rho_at_witness_shares']:.3f}, min over shares {rec['rho_min_over_shares']:.3f}" if blocks is not None else "")
              + (f", ln E[count] {rec['expected_log_count_at_shares']:.2f}" if blocks is not None else "") + f", margin {rec['min_zero_slack_margin']:.2e}, LP residual {rec['cone_lp_residual']}, F {F:.2e} -> {rec['class']}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(out)} ventures; classes: " + ", ".join(f"{c} {sum(1 for o in out if o['class'] == c)}" for c in sorted({o['class'] for o in out})))


if __name__ == "__main__":
    sys.exit(main())
