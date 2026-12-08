"""Write theory/exactness-ties-data.tex, the numbers that the rate of the law of approach (Lemma 165 (lem:approach-rate) and
Theorem 24 (thm:approach)), Remark 22 (rem:approach-three-cuts), Remark 23 (rem:approach-constants) and the remainder of the limit
constant (Lemmas 144 (lem:lattice-local) and Lemma 145 (lem:lattice-shares), Proposition 59(c) (prop:gn-laws(c))) print in Part I, and the
numbers of their entry in the computational record of Part II.

  python code/make_exactness_ties_tex.py        (from paper1a, or from anywhere)

What it computes. It reads the saved record of code/checks/exactness_ties_constants_checks.py and formats, rounding
each value once from its full value in the record:
  - A1 (computed): the largest number of markets of the exact sums, the largest |E f(S_T) - sqrt(T) E f(G)| and the
    constants C_P of Lemma 165 (lem:approach-rate) for the two lattice laws;
  - A2 (estimated): the numbers of markets, and the largest |sqrt(T)(E min l(G_T) - E min l(G))| with the largest
    standard error;
  - A3 (certified, computed, estimated): the precision of the balls, the number of random directions and the settled
    error of the local form, the mean of the smallest of three normal forms by simulation and in closed form, b_inf,
    and for each number of markets of the simulated games sqrt(T) E(r - r_inf) and T times the remainder after the
    first-order term, with standard errors, and the largest number of markets (the macro etGamesTmax of Part I);
  - A4 (computed): the smallest gap over n, the largest memberships and the profile counts, and in the wider set of
    four standard deviations the counts of profiles where a third cut binds and their probabilities;
  - B1, B2, B3 (computed): the largest memberships, the ranges of the scaled remainders and their largest change
    between the two largest memberships;
  - C1 (certified): the constants of the profile of four members with weights 2, 1, 1, 1 at noise variance 1;
  - C2 (computed, estimated): the number of points of the radius test (read from the source of the script), the
    failures at 100 and 1000 times the radius, the number of simulated markets and T_0 with the estimated moments.
No simulation is run and no seed is drawn here.

Reads:  results/exactness-ties-constants/checks.json (master seed 20261207, written by
        code/checks/exactness_ties_constants_checks.py), and the number of points of the radius test from the source
        of that script
Writes: theory/exactness-ties-data.tex
It runs in under a second.
"""
import json
import math
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REC = PAPER / "results" / "exactness-ties-constants" / "checks.json"
OUT = PAPER / "theory" / "exactness-ties-data.tex"
CHECKS = PAPER / "code" / "checks" / "exactness_ties_constants_checks.py"


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def fixed(x, d):
    return f"{x:.{d}f}"


def sci(x, k=2):
    """x as 'a \\times 10^{e}' with k significant figures (math mode content)."""
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10 ** e, k - 1)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{k - 1}f} \\times 10^{{{e}}}"


def sig(x, k=3):
    """x rounded to k significant figures, as a plain decimal string."""
    e = int(math.floor(math.log10(abs(x))))
    d = k - 1 - e
    return f"{round(x, d):.{max(d, 0)}f}"


def est(mean, se):
    """A Monte Carlo estimate and its standard error: the error with one or two significant figures, the mean to the
    same last decimal."""
    e = int(math.floor(math.log10(se)))
    d = max(1 - e, 0)
    return f"{mean:.{d}f}", f"{se:.{d}f}"


def ceil_to(x, d):
    """x rounded up at d decimals, for a printed upper bound."""
    return f"{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def listing(xs):
    xs = [count(x) for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def main():
    rec = json.loads(REC.read_text(encoding="utf-8"))
    assert rec["master_seed"] == 20261207 and rec["quick"] is False
    m = {}
    words = {0: "One", 1: "Two", 2: "Three"}

    a1 = {x["law"]: x for x in rec["A1"]}
    assert all(x["bound_holds"] for x in a1.values())
    m["etRateTmax"] = count(max(r["T"] for x in a1.values() for r in x["rows"]))
    m["etRateDiffMax"] = ceil_to(max(x["largest_abs_diff"] for x in a1.values()), 3)
    m["etRateCPsym"] = sig(a1["symmetric"]["C_P"], 3)
    m["etRateCPskew"] = sig(a1["skewed"]["C_P"], 3)

    a2 = rec["A2"]
    m["etStatTs"] = listing([r["T"] for r in a2["rows"]])
    m["etStatDiffMax"] = ceil_to(max(abs(r["sqrtT_diff"]) for r in a2["rows"]), 2)
    m["etStatSeMax"] = fixed(max(r["sqrtT_diff_se"] for r in a2["rows"]), 2)

    a3 = rec["A3"]
    c = a3["certified"]
    assert c["strict_order_and_positive"] and c["no_weight_equals_average"] and c["cuts_admissible"]
    assert c["three_ratios_equal_F_within_1e_40"]
    m["etTiedBits"] = str(c["precision_bits"])
    assert abs(a3["limit_budget_lp"] - 0.7) < 1e-9
    loc = a3["local_form"]["rows"]
    assert len({r["directions"] for r in loc}) == 1
    m["etTiedDirections"] = count(loc[0]["directions"])
    m["etTiedLocalErr"] = fixed(loc[-1]["worst_error_over_eps2"], 1)
    cf = a3["closed_form_three"]
    m["etTiedDraws"] = count(cf["draws"])
    m["etTiedSim"], m["etTiedSimSe"] = est(cf["simulated"], cf["se"])
    m["etTiedClosed"] = fixed(cf["closed_form"], 4)
    b = a3["b_inf"]
    m["etTiedBinf"], m["etTiedBinfSe"] = est(b["value"], b["se"])
    games = a3["games"]
    assert len(games) == 3 and all(g["failed"] == 0 for g in games)
    m["etTiedTs"] = listing([g["T"] for g in games])
    m["etTiedGamesLow"] = count(min(g["games"] for g in games))
    m["etTiedGamesHigh"] = count(max(g["games"] for g in games))
    for i, g in enumerate(games):
        w = words[i]
        m[f"etTiedFirst{w}"], m[f"etTiedFirstSe{w}"] = est(g["sqrtT_mean_r_minus_rinf"], g["se"])
        m[f"etTiedRem{w}"], m[f"etTiedRemSe{w}"] = est(g["T_mean_r_minus_first_order"], g["T_se"])
    m["etGamesTmax"] = count(max(g["T"] for g in games))

    narrow = [x for x in rec["A4"] if "window" not in x]
    wide = [x for x in rec["A4"] if "window" in x]
    assert all(x["profiles_where_a_third_cut_binds"] == 0 for x in narrow)
    m["etThirdGapMin"] = fixed(min(x["smallest_gap_over_n"] for x in narrow), 2)
    m["etThirdNmaxFour"] = count(max(x["n"] for x in narrow if len(x["levels"]) == 4))
    m["etThirdNmaxFive"] = count(max(x["n"] for x in narrow if len(x["levels"]) == 5))
    m["etThirdProfilesMax"] = count(max(x["profiles"] for x in narrow))
    for key, n in (("A", 100), ("B", 200)):
        cells = {x["tau"]: x for x in wide if x["n"] == n}
        assert set(cells) == {0.0625, 1.0} and cells[0.0625]["profiles"] == cells[1.0]["profiles"]
        m[f"etThirdWide{key}n"] = count(n)
        m[f"etThirdWide{key}"] = count(cells[0.0625]["profiles_where_a_third_cut_binds"])
        m[f"etThirdWide{key}one"] = count(cells[1.0]["profiles_where_a_third_cut_binds"])
        m[f"etThirdWide{key}all"] = count(cells[0.0625]["profiles"])
        p = max(x["probability_of_these_profiles"] for x in cells.values())
        m[f"etThirdWide{key}prob"] = sci(p, 2)

    b1 = rec["B1"]
    m["etLatNmax"] = count(max(r["n"] for x in b1 for r in x["rows"]))
    at0 = [r["scaled_local_remainder"]["0"] for x in b1 for r in x["rows"]]
    m["etLatLocalLow"] = fixed(min(at0), 3)
    m["etLatLocalHigh"] = fixed(max(at0), 3)
    m["etLatLocalAll"] = fixed(max(abs(v) for x in b1 for r in x["rows"] for v in r["scaled_local_remainder"].values()),
                               2)
    m["etLatSignMax"] = fixed(max(abs(r["scaled_sign_remainder"]) for x in b1 for r in x["rows"]), 3)

    b2 = rec["B2"]
    m["etSharesNmax"] = count(max(r["n"] for x in b2 for r in x["rows"]))
    big = change = 0.0
    for x in b2:
        for k in x["rows"][0]:
            if k == "n":
                continue
            vals = [r[k] for r in x["rows"]]
            big = max(big, max(abs(v) for v in vals))
            change = max(change, abs(vals[-1] - vals[-2]))
    m["etSharesMax"] = fixed(big, 2)
    m["etSharesChange"] = ceil_to(change, 3)

    b3 = rec["B3"]
    m["etLimitLaws"] = str(len({x["law"] for x in b3}))
    m["etLimitNmax"] = count(max(r["n"] for x in b3 for r in x["rows"]))
    rems = [r["n_times_remainder"] for x in b3 for r in x["rows"]]
    m["etLimitRemLow"] = fixed(min(rems), 2)
    m["etLimitRemHigh"] = fixed(max(rems), 2)
    m["etLimitRemChange"] = ceil_to(max(abs(x["rows"][-1]["n_times_remainder"] - x["rows"][-2]["n_times_remainder"])
                                    for x in b3), 2)

    c1 = rec["C1"]
    assert c1["n"] == 4 and c1["weights"] == [2, 1, 1, 1] and c1["tau"] == 1
    m["etConeBits"] = str(c1["precision_bits"])
    m["etConeCollections"] = str(c1["minimal_balanced_collections"])
    m["etConeFinf"] = fixed(c1["F_inf"], 4)
    m["etConeRinf"] = fixed(c1["r_inf"], 4)
    m["etConeGamma"] = sig(c1["gamma_star"], 3)
    m["etConeEpsC"] = sci(c1["eps_C"], 4)
    m["etConeAr"] = sci(c1["A_r_upper"], 2)
    m["etConeBr"] = sci(c1["B_r_upper_with_eps_C"], 2)
    m["etConeTzero"] = sci(c1["T0_upper_with_eps_C"], 2)
    m["etConeKzero"] = sig(c1["K_0"], 3)
    m["etConeTone"] = sci(c1["T_1"], 2)
    m["etConeBall"] = sci(c1["largest_relative_radius_of_a_printed_ball"], 2)

    c2 = rec["C2"]
    pts = int(re.search(r"for _ in range\(60 if QUICK else (\d+)\):", CHECKS.read_text(encoding="utf-8")).group(1))
    m["etRadiusPoints"] = count(pts)
    rows = {r["radius_over_eps_C"]: r for r in c2["radius_test"]["rows"]}
    assert rows[1.0]["points_where_the_form_fails"] == 0 and rows[10.0]["points_where_the_form_fails"] == 0
    m["etRadiusFailHundred"] = count(rows[100.0]["points_where_the_form_fails"])
    m["etRadiusFailThousand"] = count(rows[1000.0]["points_where_the_form_fails"])
    mo = c2["moments"]
    m["etMomMarkets"] = count(mo["markets"])
    m["etMomTzero"] = sci(mo["T0"], 2)
    m["etMomAr"] = sci(mo["A_r"], 2)

    lines = ["% generated by code/make_exactness_ties_tex.py from results/exactness-ties-constants/checks.json "
             "(code/checks/exactness_ties_constants_checks.py, master seed 20261207); do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    for k, v in m.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
