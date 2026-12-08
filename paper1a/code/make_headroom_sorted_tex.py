"""Write theory/headroom-sorted-data.tex, the numbers printed with parts (e) and (f) of Proposition 66 (prop:headroom-lower)
(the headroom of order theta^(-1/2), from a partition of the disfavoured side chosen from the positions) and in its
entry of Part II of the README of the replication package (Appendix R2.6 (app:comp:theory)).

  python code/make_headroom_sorted_tex.py        (from paper1a, or from anywhere)

What it computes. It reads the saved records of code/checks/headroom_sorted_partition.py and of the independent check's
recheck, and formats, rounding each value once from its full value in the record:
  - the constants C_I, C_II, y* and the largest value of Psi of part (e) at rho = 1/2 and the design share 0.2, the
    largest C_I and the largest value of Psi over the design share (check P1, computed, not certified);
  - the explicit finite-n bound L_S of the proof (check P6, computed): the sizes, on a grid of even powers of ten, at
    which it is first positive, with r = 3 and r = 10, and the table of L_S/(c_0 T);
  - the simulated games of check P4 (estimated): the rows of the table, the range of the scaled gain at theta >= 4 and
    the cell of the partition fixed in advance with the most negative mean;
  - the exact maxima over all partitions in small games (check P5, computed): the rows of the table and their range;
  - check P3 (estimated): the exact conditional means against the simulated ones, the mean after the first 200
    resamples, and the factors by which the bounds of Steps 5 and 6 of the proof exceed the simulated sizes;
  - checks P1 and P2 (computed and estimated) and the recheck's recheck (G3, G5).
No simulation is run and no seed is drawn here.

Reads:  results/headroom-sorted-partition/checks.json (master seed 20261207, code/checks/headroom_sorted_partition.py)
        results/headroom-sorted-partition-recheck/constants.json, games.json, conditional_mean.json (master seed 20261208)
Writes: theory/headroom-sorted-data.tex
It runs in under a second.
"""
import json
import math
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "headroom-sorted-data.tex"


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def near(x, d):
    """Round once; a value that rounds to zero is printed without a sign."""
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


signed = near


def power(x):
    e = round(math.log10(x))
    assert abs(x - 10 ** e) < 1e-9 * x
    return f"10^{{{e}}}"


def sci(x, k=2):
    e = int(math.floor(math.log10(abs(x))))
    mant = round(x / 10 ** e, k - 1)
    if abs(mant) >= 10:
        mant, e = mant / 10, e + 1
    return f"{mant:.{k - 1}f} \\times 10^{{{e}}}"


def frac(x):
    f = Fraction(x).limit_denominator(16)
    assert abs(float(f) - x) < 1e-12
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def main():
    rec = json.loads((RES / "headroom-sorted-partition" / "checks.json").read_text(encoding="utf-8"))
    assert rec["master_seed"] == 20261207 and not rec["quick"]
    rdir = RES / "headroom-sorted-partition-recheck"
    rcon = json.loads((rdir / "constants.json").read_text(encoding="utf-8"))
    rgam = json.loads((rdir / "games.json").read_text(encoding="utf-8"))
    rcm = json.loads((rdir / "conditional_mean.json").read_text(encoding="utf-8"))
    assert rgam["master_seed"] == 20261208
    m = {}

    p1 = rec["P1"]
    row = [c for c in p1["constants"] if abs(c["rho"] - 0.5) < 1e-12 and abs(c["pi"] - 0.2) < 1e-12]
    assert len(row) == 1
    c = row[0]
    a = rcon["constants_rho_half_pi_0.2"]
    assert abs(a["C1"] - c["C1"]) < 1e-12 and abs(a["C2"] - c["C2"]) < 1e-12
    m["hsRho"] = frac(c["rho"])
    m["hsNu"] = near(c["pi"], 1)
    m["hsCone"] = near(c["C1"], 4)
    m["hsCtwo"] = near(c["C2"], 4)
    m["hsYstar"] = near(c["y_star"], 3)
    m["hsThetaStar"] = near(1 / c["y_star"] ** 2, 2)
    m["hsPsiMax"] = near(c["g_max"], 4)
    m["hsCtwoOverConeSq"] = near((c["C2"] / c["C1"]) ** 2, 2)
    b1 = p1["best_pi_for_C1_rho_half"]
    m["hsNuConeBest"] = near(b1["pi"], 3)
    m["hsConeBest"] = near(b1["C1"], 4)
    b2 = p1["best_pi_for_g_max_rho_half"]
    m["hsNuPsiBest"] = near(b2["pi"], 3)
    m["hsPsiBest"] = near(b2["g_max"], 4)
    m["hsConstRows"] = str(len(p1["constants"]))
    m["hsPoneRel"] = sci(p1["product_integral"]["largest_relative_difference"], 2)
    m["hsPoneVarMax"] = near(p1["variance_positive_part_max"], 3)

    p2 = rec["P2"]
    m["hsPtwoN"] = str(p2["n"])
    m["hsPtwoTau"] = near(p2["tau"], 1)
    m["hsPtwoMarkets"] = sci(p2["markets"], 1)
    m["hsPtwoCov"] = near(p2["covariance_largest_deviation"], 4)
    m["hsPtwoScale"] = near(p2["covariance_standard_error_scale"], 4)
    m["hsPtwoSlack"] = sci(p2["slack_formula_largest_error"], 2)

    names = ["A", "B", "C"]
    p3 = rec["P3"]
    assert len(p3) == 3
    sd5, sd6 = [], []
    for nm, e in zip(names, p3):
        m[f"hsPthreeN{nm}"] = str(e["n"])
        m[f"hsPthreeTheta{nm}"] = str(int(e["theta"]))
        m[f"hsPthreeTau{nm}"] = frac(e["tau"])
        m[f"hsPthreeR{nm}"] = count(e["resamples"])
        m[f"hsPthreeExact{nm}"] = near(e["exact_conditional_mean_coupled"], 2)
        m[f"hsPthreeSim{nm}"] = near(e["simulated_mean_coupled"], 2)
        m[f"hsPthreeSe{nm}"] = near(e["simulated_mean_coupled_se"], 2)
        m[f"hsPthreeLow{nm}"] = signed(e["lower_bound_first_minus_second"], 1)
        sd5.append(math.sqrt(e["variance_bound"] / e["simulated_variance_coupled"]))
        sd6.append(e["coupling_error_bound_scale"] / e["coupling_error_root_mean_square"])
    e = p3[1]
    m["hsPthreeFirstMean"] = near(e["simulated_mean_coupled_first_200"], 2)
    m["hsPthreeFirstSe"] = near(e["simulated_mean_coupled_first_200_se"], 2)
    m["hsPthreeFirstDev"] = near((e["simulated_mean_coupled_first_200"] - e["exact_conditional_mean_coupled"])
                                 / e["simulated_mean_coupled_first_200_se"], 1)
    m["hsPthreeStepFiveLo"], m["hsPthreeStepFiveHi"] = str(round(min(sd5))), str(round(max(sd5)))
    m["hsPthreeStepSixLo"] = str(int(10 * round(min(sd6) / 10)))
    m["hsPthreeStepSixHi"] = str(int(5 * round(max(sd6) / 5)))
    g3 = [g for g in rgam["G3"] if g["cell"]["n"] == 200 and g["cell"]["theta"] == 4.0]
    assert len(g3) == 1
    m["hsGthreeDev"] = signed(g3[0]["deviation_in_se"], 2)
    g3o = [g for g in rgam["G3"] if not (g["cell"]["n"] == 200 and g["cell"]["theta"] == 4.0)]
    assert [(g["cell"]["n"], g["cell"]["theta"]) for g in g3o] == [(100, 4.0), (100, 16.0)]
    m["hsGthreeDevA"] = signed(g3o[0]["deviation_in_se"], 2)
    m["hsGthreeDevC"] = signed(g3o[1]["deviation_in_se"], 2)
    g1 = rgam["G1"]
    m["hsGoneN"] = str(g1["n"])
    m["hsGoneMarkets"] = count(g1["markets"])
    m["hsGoneCov"] = near(g1["cov_largest_normalised_deviation"], 4)
    m["hsGoneScale"] = near(g1["sampling_scale"], 4)
    m["hsGoneSlack"] = sci(g1["slack_formula_largest_error"], 1)
    m["hsGoneCoalitions"] = str(g1["coalitions"])
    g2 = rgam["G2"]
    assert len(g2) == 2 and g2[0]["cell"]["games"] == g2[1]["cell"]["games"]
    m["hsGtwoGames"] = count(g2[0]["cell"]["games"])
    m["hsGtwoDevA"] = signed(g2[0]["residual_mean_in_se"], 2)
    m["hsGtwoDevB"] = signed(g2[1]["residual_mean_in_se"], 2)
    g4 = rgam["G4"]
    assert [(g["n"], g["theta"]) for g in g4] == [(200, 16.0), (400, 4.0)]
    for e, nm in zip(g4, "AB"):
        m[f"hsGfourN{nm}"] = str(e["n"])
        m[f"hsGfourTheta{nm}"] = frac(e["theta"])
        m[f"hsGfourGames{nm}"] = str(e["games"])
        m[f"hsGfourGain{nm}"] = near(e["scaled_gain_mean"], 3)
        m[f"hsGfourGainSe{nm}"] = near(e["scaled_gain_se"], 3)
    m["hsGfiveGames"] = count(rcm["games"])
    m["hsGfiveDev"] = signed(rcm["residual_mean_in_se"], 2)
    assert rcm["decision"] == "consistent"

    rows = []
    gains = []
    for e in rec["P4"]:
        rows.append(" & ".join([
            str(e["n"]), frac(e["theta"]), frac(e["tau"]), frac(e["beta"]), str(e["replicates"]),
            f"${signed(e['scaled_gain_mean'], 3)}$ ({near(e['scaled_gain_se'], 3)})",
            f"${signed(e['scaled_fixed_mean'], 3)}$ ({near(e['scaled_fixed_se'], 3)})",
            f"${signed(e['scaled_conditional_lower_mean'], 3)}$",
            f"${signed(e['asymptotic_scaled_bound'], 3)}$",
            near(e["share_gain_positive"], 2)]) + r" \\")
        if e["theta"] >= 4:
            gains.append(e["scaled_gain_mean"])
    m["hsPfourRows"] = "\n".join(rows)
    m["hsGainLo"], m["hsGainHi"] = near(min(gains), 3), near(max(gains), 3)
    ns = [e["n"] for e in rec["P4"]]
    m["hsPfourNmin"], m["hsPfourNmax"] = count(min(ns)), count(max(ns))
    m["hsPfourGames"] = count(sum(e["replicates"] for e in rec["P4"]))
    low = min(rec["P4"], key=lambda e: e["scaled_fixed_mean"])
    assert low["n"] == 200 and low["theta"] == 0.25 and low["beta"] == 0.25
    m["hsFixLowMean"] = signed(low["scaled_fixed_mean"], 3)
    m["hsFixLowSe"] = near(low["scaled_fixed_se"], 3)
    m["hsFixLowZ"] = near(-low["scaled_fixed_mean"] / low["scaled_fixed_se"], 1)
    m["hsFixLowN"] = str(low["n"])
    m["hsFixLowTheta"] = frac(low["theta"])
    m["hsFixLowAlpha"] = frac(low["beta"])
    m["hsFixLowGames"] = str(low["replicates"])
    m["hsFixLowMeanBound"] = near(low["tau"] * (1 - low["k"] / low["n"]) / (2 * low["k"]), 4)
    fb = [e for e in rec["P4"] if e["finite_bound_index"] is not None]
    assert len(fb) == 2
    m["hsPfourLsA"] = signed(fb[0]["finite_bound_index"]["L_over_c0T"], 1)
    m["hsPfourLsB"] = signed(fb[1]["finite_bound_index"]["L_over_c0T"], 1)
    m["hsPfourLsN"] = count(fb[0]["n"])

    p5 = rec["P5"]
    byn = {}
    for e in p5:
        byn.setdefault(e["n"], {})[e["theta"]] = e
        assert e["sorted_never_above_exact"]
    rows = []
    for n in sorted(byn):
        cells = []
        for th in (4.0, 16.0, 64.0):
            e = byn[n].get(th)
            cells.append("" if e is None else f"{near(e['scaled_exact_mean'], 2)} ({near(e['scaled_exact_se'], 2)})")
        reps = {e["replicates"] for e in byn[n].values()}
        assert len(reps) == 1
        rows.append(" & ".join([str(n)] + cells + [str(reps.pop())]) + r" \\")
    m["hsPfiveRows"] = "\n".join(rows)
    ex = [e["scaled_exact_mean"] for e in p5]
    so = [e["scaled_sorted_mean"] for e in p5]
    m["hsExactLo"], m["hsExactHi"] = near(min(ex), 2), near(max(ex), 2)
    m["hsSortedLo"], m["hsSortedHi"] = signed(min(so), 2), near(max(so), 2)
    m["hsPfiveNmin"], m["hsPfiveNmax"] = str(min(byn)), str(max(byn))

    p6 = rec["P6"]
    assert p6["rho"] == 0.5 and p6["pi"] == 0.2 and p6["tau"] == 1.0
    grid = {(e["n"], e["theta"], e["r"]): e for e in p6["rows"]}
    assert all(e["hypotheses"] for e in p6["rows"])
    nvals = sorted({k[0] for k in grid})
    thetas = sorted({k[1] for k in grid})

    def first_pos(r, th):
        return min(n for n in nvals if grid[(n, th, r)]["L_over_c0T"] > 0)

    fp3 = {th: first_pos(3.0, th) for th in thetas}
    fp10 = {th: first_pos(10.0, th) for th in thetas}
    others = [th for th in thetas if th != 4.0]
    assert len({fp3[th] for th in others}) == 1 and len({fp10[th] for th in others}) == 1
    m["hsFirstPos"] = power(fp3[16.0])
    m["hsLastNeg"] = power(max(n for n in nvals if n < fp3[16.0]))
    m["hsFirstPosFour"] = power(fp3[4.0])
    m["hsFirstPosTen"] = power(fp10[16.0])
    m["hsFirstPosTenFour"] = power(fp10[4.0])
    m["hsFirstPosVal"] = near(grid[(fp3[16.0], 16.0, 3.0)]["L_over_c0T"], 4)
    m["hsFirstPosTenVal"] = near(grid[(fp10[16.0], 16.0, 10.0)]["L_over_c0T"], 4)
    m["hsProbThree"] = str(Fraction(1) - Fraction(7, 9))
    m["hsProbTen"] = near(1 - 7 / 100, 2)
    assert rcon["L_S_first_positive_n_on_grid_10^even"]["r=3,theta=4"] == fp3[4.0]
    assert rcon["L_S_first_positive_n_on_grid_10^even"]["r=10,theta=4"] == fp10[4.0]
    rows = []
    for n in nvals:
        cells = [f"${power(n)}$"]
        for r in (3.0, 10.0):
            for th in thetas:
                cells.append(f"${signed(grid[(n, th, r)]['L_over_c0T'], 4)}$")
        rows.append(" & ".join(cells) + r" \\")
    m["hsPsixRows"] = "\n".join(rows)
    m["hsPsixThetas"] = ", ".join(str(int(th)) for th in thetas)
    big = max(nvals)
    asym = rcon["asymptotic_g_alpha1"]
    m["hsPsixBigVals"] = ", ".join(near(grid[(big, th, 10.0)]["L_over_c0T"], 4) for th in thetas)
    m["hsPsixAsymVals"] = ", ".join(near(asym[str(int(th))], 4) for th in thetas)
    m["hsPsixBig"] = power(big)

    lines = ["% generated by code/make_headroom_sorted_tex.py from results/headroom-sorted-partition/checks.json "
             "(code/checks/headroom_sorted_partition.py, master seed 20261207) and "
             "results/headroom-sorted-partition-recheck/ (master seed 20261208); do not edit"]
    for k, v in m.items():
        if "\n" in v:
            lines.append(f"\\newcommand{{\\{k}}}{{%\n{v}}}")
        else:
            lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    for k, v in m.items():
        print(f"{k} = {v}" if "\n" not in v else f"{k} = <{v.count(chr(10)) + 1} rows>")


if __name__ == "__main__":
    main()
