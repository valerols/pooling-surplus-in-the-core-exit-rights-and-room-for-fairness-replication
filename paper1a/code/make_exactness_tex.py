"""Write theory/exactness-data.tex, the numbers that Proposition 59 (prop:gn-laws), Proposition 77 (prop:approach-second) and
Corollary 19 (cor:approach-two-second) print.

  python code/make_exactness_tex.py        (from paper1a, or from anywhere)

What it computes. It reads the saved record of code/checks/exactness_refinements_checks.py and formats, rounding each
value once from its full value in the record:
  - for Proposition 59 (prop:gn-laws) (the limit constant n g(n) with several needs levels, noise variance 1/16): the
    limit d_Q of a law without an atom at its mean, the limits (d_A + d_B)/2 and the coefficients K_Q of n^(-1/2) of
    two laws with an atom at the mean, and the largest membership of the exact multinomial sums (computed);
  - for Corollary 19 (cor:approach-two-second) (weights one and two drawn uniformly, noise variance 1/16): the 1/T
    coefficient cbar_n at n = 4, 6 and 10 with its Monte Carlo standard error, the number of simulated markets per
    profile and the number of batches (estimated), and the number of markets T* = (cbar_n/|b_inf|)^2 at which the
    two terms of the expansion are equal, with b_inf from the record of the boundary computation that Remark
    Remark 24 (rem:approach-sim) prints (estimated, since cbar_n is);
  - for Proposition 77 (prop:approach-second): one profile of the direct simulation of games at n = 4 with noise variance
    1/16 and T = 8000 markets (the mean of T (r - r_inf) with its standard error, the number of games, and the
    coefficient c_r of the profile, and the number of games in which the budget equals its limit, one; estimated).
No simulation is run and no seed is drawn here.

Reads:  results/exactness-refinements/checks.json (master seed 20261202, written by
        code/checks/exactness_refinements_checks.py), results/fixed-n-approach-recheck/boundary_recheck.json and
        results/fixed-n-approach/predict.json (b_inf, as for theory/approach-data.tex), and the number of batches
        from the source of code/checks/exactness_refinements_checks.py
Writes: theory/exactness-data.tex
It runs in under a second.
"""
import json
import math
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "exactness-data.tex"
CHECKS = PAPER / "code" / "checks" / "exactness_refinements_checks.py"


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def fixed(x, d):
    return f"{x:.{d}f}"


def sig(x, k=2):
    """x rounded to k significant figures, as a plain decimal string."""
    e = int(math.floor(math.log10(abs(x))))
    d = k - 1 - e
    r = round(x, d)
    return f"{r:.{max(d, 0)}f}"


def sci(x, k=2):
    """x as 'a \\times 10^{e}' with k significant figures (math mode content)."""
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10 ** e, k - 1)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{k - 1}f} \\times 10^{{{e}}}"


def est(mean, se):
    """A Monte Carlo estimate and its standard error: the error with two significant figures, the mean to the same
    last decimal."""
    e = int(math.floor(math.log10(se)))
    d = max(1 - e, 0)
    return f"{mean:.{d}f}", f"{se:.{d}f}"


def main():
    rec = json.loads((RES / "exactness-refinements" / "checks.json").read_text(encoding="utf-8"))
    assert rec["master_seed"] == 20261202 and rec["quick"] is False
    m = {}

    laws = {(law["tau"], tuple(law["levels"]), tuple(law["shares"])): law for law in rec["K1_K2"]["laws"]}

    def law(levels, shares):
        hits = [v for (t, lv, sh), v in laws.items()
                if t == 0.0625 and sorted(zip(lv, sh)) == sorted(zip(levels, shares))]
        assert len(hits) == 1, (levels, shares)
        return hits[0]

    third = 1 / 3
    noatom = law([1, 2, 4], [third, third, third])
    sym = law([1, 2, 3], [third, third, third])
    skew = law([4, 2, 1], [0.25, 0.25, 0.5])
    assert noatom["prediction"]["K"] == 0.0 and "dA" not in noatom["prediction"]
    m["erDQnoatom"] = fixed(noatom["prediction"]["limit"], 3)
    m["erLimitSym"] = fixed(sym["prediction"]["limit"], 3)
    m["erKQSym"] = fixed(sym["prediction"]["K"], 3)
    m["erLimitSkew"] = fixed(skew["prediction"]["limit"], 3)
    m["erKQSkew"] = fixed(skew["prediction"]["K"], 3)
    for v in (sym, skew):
        p = v["prediction"]
        assert abs(p["limit"] - (p["dA"] + p["dB"]) / 2) < 1e-12
    nmax = max(r["n"] for v in (noatom, sym, skew) for r in v["rows"])
    m["erNmax"] = count(nmax)

    cbar = {e["n"]: e for e in rec["K3"] if e["tau"] == 0.0625}
    markets = {p["markets"] for e in rec["K3"] for p in e["profiles"]}
    assert len(markets) == 1
    m["erCbarMarkets"] = count(markets.pop())
    batches = int(re.search(r"def second_order\(n, k, tau, M, seed, batches=(\d+)\)",
                            CHECKS.read_text(encoding="utf-8")).group(1))
    m["erCbarBatches"] = str(batches)
    words = {4: "four", 6: "six", 10: "ten"}
    ba = json.loads((RES / "fixed-n-approach-recheck" / "boundary_recheck.json").read_text(encoding="utf-8"))
    bp = {r["n"]: r["b_pred"] for r in
          json.loads((RES / "fixed-n-approach" / "predict.json").read_text(encoding="utf-8"))["c1_c2"]}
    binf = {4: ba["b_4"], 6: ba["b_6"], 10: bp[10]}
    for n, w in words.items():
        mean, se = est(cbar[n]["cbar"], cbar[n]["cbar_se"])
        m[f"erCbar{w}"], m[f"erCbarSe{w}"] = mean, se
        assert binf[n] < 0
        tstar = (cbar[n]["cbar"] / abs(binf[n])) ** 2
        m[f"erTstar{w}"] = sig(tstar, 2) if tstar < 1e4 else sci(tstar, 2)

    cell = [c for c in rec["K4"]["cells"] if c["n"] == 4 and c["k"] == 2 and c["tau"] == 0.0625]
    assert len(cell) == 1 and len(cell[0]["rows"]) == 1
    row = cell[0]["rows"][0]
    m["erSimT"] = count(row["T"])
    m["erSimGames"] = count(row["reps"])
    m["erSimGamesOne"] = count(round(row["share_F_one"] * row["reps"]))
    m["erSimMean"], m["erSimSe"] = est(row["mean_T_r"], row["se_T_r"])
    so = cell[0]["second_order"]
    m["erSimCr"], m["erSimCrSe"] = est(so["c_r"], so["c_r_se"])

    lines = ["% generated by code/make_exactness_tex.py from results/exactness-refinements/checks.json "
             "(code/checks/exactness_refinements_checks.py, master seed 20261202); do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    for k, v in m.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
