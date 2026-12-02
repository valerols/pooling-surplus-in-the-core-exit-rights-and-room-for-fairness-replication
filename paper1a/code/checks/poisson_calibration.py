r"""poisson_calibration.py: are the five zero budgets at realized rho_min >= 1.2 (results/realized_energy_outliers.json)
as many as the realized first moment predicts? (Paper 1A; results/realized-energy/.)

For every census venture (results/threshold_census.jsonl) with rho_min >= 1.2 (rho_min = min over k = 2..8 of the
equal-parts realized ratio, exactly as realized_energy.py), the expected number of mirroring cuts given its margins is
    E = sum over cut sizes m = 1..floor(n/2) of exp(ln E_m),
    ln E_m = n H(x) (1 - rho_x),  x = (m/n, 1 - m/n),  rho_x = sum_t ln(1/p_x(|y_t|)) / (n H(x)),
the same ln E[count] as expected_log_count_at_shares in results/realized_energy_outliers.json (lninv_px of
outlier_check.py, Monte Carlo seed [20261106, 700], 400,000 draws). With a Poisson number of cuts per venture, the
venture has at least one cut with probability 1 - exp(-E), and
    S = sum over the selected ventures of (1 - exp(-E))
is the expected number of ventures with a mirroring cut. A mirroring cut forces F = 0, so S is compared with the
observed count of zero budgets there (5, all mirroring cuts): Poisson p-values P(X >= obs) and P(X <= obs) with mean S,
and the exact Poisson-binomial tail as a check. Sensitivity: the same with the exact number of cuts,
ln binom(n, m) (halved for m = n/2) in place of n H(x).
Check: for the five outliers, ln E_m at the witness's own size must reproduce expected_log_count_at_shares.
Deterministic (seeds above and the census seeds); no solver.
  python checks/poisson_calibration.py --census ../results/threshold_census.jsonl --outliers ../results/realized_energy_outliers.json --out ../results/realized_energy_poisson.json
"""
import argparse, json, math, os, sys
import numpy as np
from scipy.stats import poisson
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threshold_census import draw
from realized_energy import table
from outlier_check import lninv_px


def pb_tail(ps, k):
    """P(sum of independent Bernoulli(ps) >= k) and <= k, by dynamic programming."""
    d = np.zeros(len(ps) + 1); d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p; d[0] *= (1 - p)
    return float(d[k:].sum()), float(d[:k + 1].sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--census"); ap.add_argument("--outliers"); ap.add_argument("--out")
    a = ap.parse_args()
    L = {k: table(k) for k in range(2, 9)}
    rows = [json.loads(l) for l in open(a.census) if l.strip()]
    cache = {}
    sel = []
    for r in rows:
        n = r["n"]; Z, T = draw(n, r["theta"], r["rep"]); y = Z.sum(0) / np.sqrt(n)
        rmin = min(float(L[k](y).sum() / (n * np.log(k))) for k in L)
        if rmin < 1.2:
            continue
        lnE, lnB = [], []
        for m in range(1, n // 2 + 1):
            x = m / n
            if (n, m) not in cache:
                cache[(n, m)] = lninv_px([x, 1 - x])
            s = float(cache[(n, m)](y).sum())
            H = -(x * math.log(x) + (1 - x) * math.log(1 - x))
            lnE.append(n * H - s)
            lb = math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1) - (math.log(2) if 2 * m == n else 0.0)
            lnB.append(lb - s)
        E = float(np.exp(lnE).sum()); EB = float(np.exp(lnB).sum())
        sel.append(dict(n=n, theta=r["theta"], rep=r["rep"], F_zero=r["F_zero"], witness=r["witness"], rho_min=rmin,
                        E=E, p=1 - math.exp(-E), E_binom=EB, p_binom=1 - math.exp(-EB), lnE_by_m=lnE))
    obs = sum(1 for s in sel if s["F_zero"])
    obs_cut = sum(1 for s in sel if s["F_zero"] and s["witness"] == "cut")
    S = sum(s["p"] for s in sel); SB = sum(s["p_binom"] for s in sel)
    chk = []
    for o in json.load(open(a.outliers)):
        m = min(int(round(o["shares"][0] * o["n"])), o["n"] - int(round(o["shares"][0] * o["n"])))
        s = next(s for s in sel if (s["n"], s["theta"], s["rep"]) == (o["n"], o["theta"], o["rep"]))
        chk.append(dict(n=o["n"], theta=o["theta"], rep=o["rep"], recorded=o["expected_log_count_at_shares"],
                        recomputed=s["lnE_by_m"][m - 1], E_venture=s["E"]))
    pb_ge, pb_le = pb_tail([s["p"] for s in sel], obs)
    out = dict(ventures=len(sel), observed_zero_budgets=obs, observed_mirroring_cuts=obs_cut,
               S=S, poisson_p_ge_obs=float(poisson.sf(obs - 1, S)), poisson_p_le_obs=float(poisson.cdf(obs, S)),
               poissonbinomial_p_ge_obs=pb_ge, poissonbinomial_p_le_obs=pb_le,
               S_binom=SB, poisson_p_ge_obs_binom=float(poisson.sf(obs - 1, SB)),
               poisson_p_le_obs_binom=float(poisson.cdf(obs, SB)),
               by_n={str(n): dict(ventures=sum(1 for s in sel if s["n"] == n), S=sum(s["p"] for s in sel if s["n"] == n),
                                  S_binom=sum(s["p_binom"] for s in sel if s["n"] == n),
                                  observed=sum(1 for s in sel if s["n"] == n and s["F_zero"]))
                     for n in sorted({s["n"] for s in sel})},
               largest_E=sorted(({k: s[k] for k in ("n", "theta", "rep", "rho_min", "E", "F_zero")} for s in sel),
                                key=lambda d: -d["E"])[:10],
               check_outliers=chk,
               note="Poisson calibration of the realized first moment of mirroring cuts at rho_min >= 1.2. "
                    "Numerical, first moment; p_x by Monte Carlo.")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(sel)} ventures with rho_min >= 1.2; observed zero budgets {obs} (mirroring cuts {obs_cut}); "
          f"S = {S:.3f}, Poisson P(X >= {obs}) = {out['poisson_p_ge_obs']:.3g}, P(X <= {obs}) = {out['poisson_p_le_obs']:.3g}; "
          f"Poisson-binomial P(X >= {obs}) = {pb_ge:.3g}; exact binomial counts: S = {SB:.3f}, P(X >= {obs}) = "
          f"{out['poisson_p_ge_obs_binom']:.3g}, P(X <= {obs}) = {out['poisson_p_le_obs_binom']:.3g}")
    print("check (recorded vs recomputed ln E at the witness size): " +
          "; ".join(f"{c['recorded']:.3f} / {c['recomputed']:.3f}" for c in chk))


if __name__ == "__main__":
    sys.exit(main())
