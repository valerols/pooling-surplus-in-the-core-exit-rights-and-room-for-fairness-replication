"""Write theory/exit-costs-data.tex, the numbers that Appendix E.8 (app:exit-costs) prints about its numerical checks.

  python code/checks/make_exit_costs_tex.py        (from paper1a, or from anywhere)

Every number is read from the saved records of the two working notes on exit costs and of their independent checks:
  results/exit-costs/        the cost game without a floor (master seed 20261116)
  results/exit-costs-recheck/  its independent check
  results/floored-exit-costs/      the floored game (master seed 20261117)
  results/floored-exit-costs-recheck/ its independent check
Nothing is recomputed: the script only reads, counts and formats, so that no number in the appendix is typed by hand.
It needs no solver and runs in about a second.
"""
import json
import math
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2]
RES = PAPER / "results"
OUT = PAPER / "theory" / "exit-costs-data.tex"


def load(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def jsonl(p):
    with open(RES / p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def count(x):
    """An integer with a thin thousands separator, as the paper prints counts."""
    s = f"{int(x):,}"
    return s.replace(",", "{,}")


def se2(x):
    """A standard error with two significant digits."""
    k = 1 - math.floor(math.log10(abs(x)))
    if abs(float(f"{x:.{max(0, k)}f}")) >= 10.0 ** (2 - k):
        k -= 1
    return f"{x:.{max(0, k)}f}"


def dec(x, d):
    return f"{x:.{d}f}"


def sci(x):
    """A small number as m times ten to the e, one significant decimal."""
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


def main():
    macros = {}

    small = load("exit-costs/small_exact_summary.json")
    macros["ecEsmallBudgets"] = count(small["rows"])
    macros["ecEsmallFailures"] = count(len(small["failures"]))
    macros["ecEsmallSeed"] = str(small["master_seed"])

    partA = jsonl("exit-costs/limit_game_partA.jsonl")
    games = [r for r in partA if r["form"] in ("G", "M", "S")]
    floored = [r for r in partA if r["form"] == "GF"]
    formP = [r for r in partA if r["form"] == "P"]
    macros["ecElimitGames"] = count(len(games))
    mx = max(abs(r["F_lp"] - r["F_formula"]) for r in games)
    macros["ecElimitMaxDiff"] = sci(mx) if mx > 0 else "0"
    macros["ecElimitNmin"] = str(min(r["n"] for r in games))
    macros["ecElimitNmax"] = str(max(r["n"] for r in games))
    macros["ecEformP"] = count(len(formP))
    macros["ecEfloored"] = count(len(floored))
    partB = jsonl("exit-costs/limit_game_partB.jsonl")
    macros["ecElimitCellsB"] = count(len(partB))
    macros["ecElimitBnmax"] = count(max(r["n"] for r in partB))

    gapsP = [r["U"] - r["F_lp"] for r in formP]
    macros["ecEformPbelow"] = count(sum(1 for g in gapsP if g > 1e-9))
    macros["ecEformPmaxGap"] = dec(max(gapsP), 3)
    macros["ecEflooredEqU"] = count(sum(1 for r in floored if abs(r["U"] - r["F_lp"]) <= 1e-9))
    pre = load("exit-costs/prereg_summary.json")
    v = pre["verdicts"]
    macros["ecEpreBudgets"] = count(pre["rows"])
    macros["ecEpreCells"] = count(pre["cells_planned"])
    macros["ecEpreAcells"] = count(v["A"]["cells"])
    macros["ecEpreAmin"] = dec(v["A"]["min_rho_A"], 3)
    macros["ecEpreAmax"] = dec(v["A"]["max_rho_A"], 3)
    macros["ecEpreBcells"] = count(v["B"]["cells"])
    macros["ecEpreBmin"] = dec(v["B"]["min_rho_B"], 2)
    macros["ecEpreBmax"] = dec(v["B"]["max_rho_B"], 2)
    macros["ecEpreCmin"] = dec(v["C"]["min_rho_cut"], 3)
    macros["ecEpreDcells"] = count(v["D"]["cells"])

    cellsA = [r for r in pre["table"] if r["cls"] == "primary" and r["x"] >= 0.25 - 1e-12 and r["theta"] >= 100]
    assert len(cellsA) == v["A"]["cells"], (len(cellsA), v["A"]["cells"])
    macros["ecEpreAmaxSE"] = dec(max(r["rho_A_se"] for r in cellsA), 3)
    lo_ = min(cellsA, key=lambda r: r["rho_A"]); hi_ = max(cellsA, key=lambda r: r["rho_A"])
    assert dec(lo_["rho_A"], 3) == macros["ecEpreAmin"] and dec(hi_["rho_A"], 3) == macros["ecEpreAmax"]
    macros["ecEpreAminSE"], macros["ecEpreAmaxValSE"] = se2(lo_["rho_A_se"]), se2(hi_["rho_A_se"])
    tb = [r for r in pre["table"] if r.get("rho_B") is not None and r.get("rho_B_se") is not None]
    bl = min((r for r in tb if abs(r["rho_B"] - v["B"]["min_rho_B"]) < 1e-12), key=lambda r: r["rho_B"], default=None)
    bh = max((r for r in tb if abs(r["rho_B"] - v["B"]["max_rho_B"]) < 1e-12), key=lambda r: r["rho_B"], default=None)
    if bl and bh:
        macros["ecEpreBminSE"], macros["ecEpreBmaxSE"] = se2(bl["rho_B_se"]), se2(bh["rho_B_se"])
    tc = [r for r in pre["table"] if r.get("rho_cut") is not None and abs(r["rho_cut"] - v["C"]["min_rho_cut"]) < 1e-12]
    if tc and tc[0].get("rho_cut_se"):
        macros["ecEpreCminSE"] = se2(tc[0]["rho_cut_se"])
    macros["ecEpreRepsMin"] = count(min(r["reps"] for r in cellsA))
    macros["ecEpreRepsMax"] = count(max(r["reps"] for r in cellsA))
    macros["ecEpreNmin"] = count(min(r["n"] for r in pre["table"]))
    macros["ecEpreNmax"] = count(max(r["n"] for r in pre["table"]))
    tr = load("exit-costs/transfer_check.json")
    macros["ecEtransferBudgets"] = count(tr["budgets"])
    macros["ecEtransferFailures"] = count(len(tr["failures"]))

    aud = load("exit-costs-recheck/recheck_general_summary.json")
    macros["ecErecheckInstances"] = count(aud["instances"])
    macros["ecErecheckFailures"] = count(aud["failed_checks"])
    macros["ecErecheckSeed"] = str(aud["master_seed"])

    fs = load("floored-exit-costs/small_exact_summary.json")
    macros["ecFsmallPairs"] = count(fs["budget_pairs"])
    macros["ecFsmallVentures"] = count(fs["ventures"])
    macros["ecFsmallFailures"] = count(sum(fs["failed_checks"].values()))
    macros["ecFsmallSeed"] = str(fs["master_seed"])
    fam = fs["by_family_form"]
    macros["ecFsmallMaxGap"] = dec(max(d["max_gap"] for d in fam.values()), 4)
    macros["ecFsmallBinds"] = count(sum(d["floor_binds"] for d in fam.values()))
    macros["ecFsmallHalfEq"] = count(fs["half_bound_attained_within_1e-6"])
    macros["ecFsmallMinformFails"] = count(sum(d["minform_fails"] for d in fam.values()))
    macros["ecFsmallMinformErr"] = dec(max(d["max_minform_error"] for d in fam.values()), 3)

    fl = load("floored-exit-costs/limit_summary.json")
    macros["ecFlimitCellsA"] = count(fl["partA"]["cells"])
    macros["ecFlimitCellsB"] = count(fl["partB"]["cells"])
    failsA = sum(int(s.split(" of ")[0]) for s in fl["partA"]["checks_failed_of_run"].values())
    failsB = sum(int(s.split(" of ")[0]) for s in fl["partB"]["checks_failed_of_run"].values())
    macros["ecFlimitFailures"] = count(failsA + failsB)
    macros["ecFlimitMaxDiff"] = sci(fl["partA_max_lp_error"])
    macros["ecFlimitBindsA"] = count(fl["partA"]["form_G"]["floor_binds"] + fl["partA"]["form_M"]["floor_binds"])
    macros["ecFlimitBindsB"] = count(fl["partB"]["form_G"]["floor_binds"] + fl["partB"]["form_M"]["floor_binds"])
    macros["ecFlimitMaxGapGB"] = dec(fl["partB"]["form_G"]["max_gap"], 3)
    macros["ecFlimitMaxGapMB"] = dec(fl["partB"]["form_M"]["max_gap"], 3)
    pc = fl["partC"]
    last = max(pc, key=lambda r: r["n"])
    macros["ecFsharpN"] = count(last["n"])
    macros["ecFsharpGap"] = dec(last["gap"], 5)
    macros["ecFsharpUnfl"] = dec(last["F_unfl"], 4)
    macros["ecFsharpFl"] = dec(last["F_fl"], 4)
    macros["ecFsharpLimit"] = dec(last["limit"], 5)
    pd = fl["partD"]
    macros["ecFfeeCases"] = count(len(pd))
    macros["ecFfeeMaxErr"] = sci(max(max(abs(r["F_unfl"] - r["predicted_unfl_cut"]), abs(r["F_fl"] - r["predicted_fl"]))
                                     for r in pd))

    fp = load("floored-exit-costs/prereg_summary.json")
    macros["ecFprePairs"] = count(fp["budget_pairs"])
    macros["ecFpreReps"] = count(fp["replications"])
    macros["ecFpreCells"] = count(fp["cells"])
    macros["ecFpreDisc"] = count(fp["R1"]["discriminating_cells_at_theta_400"])
    macros["ecFpreAwins"] = count(fp["R1"]["A_wins"])
    med = fp["R2"]["median_errA_n14_by_theta"]
    macros["ecFpreMedA"] = dec(med["25"], 3)
    macros["ecFpreMedB"] = dec(med["100"], 3)
    macros["ecFpreMedC"] = dec(med["400"], 3)
    macros["ecFpreViolations"] = count(sum(fp["R4"]["violations"].values()))

    disc = [r for r in fp["cells_table"] if r["class"] == "discriminating" and r["theta"] == 400]
    assert len(disc) == fp["R1"]["discriminating_cells_at_theta_400"], len(disc)
    macros["ecFpreMaxSE"] = se2(max(r["se_rhoA"] for r in disc))
    lo_ = min(disc, key=lambda r: r["mean_rhoA"]); hi_ = max(disc, key=lambda r: r["mean_rhoA"])
    macros["ecFpreRhoMinSE"], macros["ecFpreRhoMaxSE"] = se2(lo_["se_rhoA"]), se2(hi_["se_rhoA"])
    macros["ecFpreRhoMinP"] = f"{lo_['mean_rhoA']:.{len(macros['ecFpreRhoMinSE'].split('.')[1])}f}"
    macros["ecFpreRhoMaxP"] = f"{hi_['mean_rhoA']:.{len(macros['ecFpreRhoMaxSE'].split('.')[1])}f}"
    macros["ecFpreRepsMin"] = count(min(r["reps"] for r in disc))
    macros["ecFpreRepsMax"] = count(max(r["reps"] for r in disc))
    macros["ecFpreRhoMin"] = dec(min(r["mean_rhoA"] for r in disc), 3)
    macros["ecFpreRhoMax"] = dec(max(r["mean_rhoA"] for r in disc), 3)
    macros["ecFpreNmin"] = count(min(r["n"] for r in fp["cells_table"]))
    macros["ecFpreNmax"] = count(max(r["n"] for r in fp["cells_table"]))
    pB = jsonl("floored-exit-costs/limit_partB.jsonl")
    macros["ecFlimitBnmax"] = count(max(r["n"] for r in pB))
    one8 = [r for r in pB if r["profile"] == "one8" and r["form"] == "M"]
    sizes = sorted({r["n"] for r in one8})
    bind = sorted({r["n"] for r in one8 if r["gap"] > 1e-12})
    macros["ecFoneEightAllSizes"] = "yes" if bind == sizes else "no"
    macros["ecFoneEightNmax"] = count(max(sizes))
    fa = load("floored-exit-costs-recheck/recheck_small_out.json")["stats"]
    macros["ecFrecheckPairs"] = count(fa["instances"])
    macros["ecFrecheckMaxGap"] = dec(fa["max_gap_G"], 9)
    macros["ecFrecheckDist"] = sci(abs(fa["max_gap_G"] - (3 - 2 * 2 ** 0.5)))
    macros["ecFrecheckIdentityFails"] = count(fa["identity_fail"])
    macros["ecFrecheckFeeFails"] = count(fa["M_thm4a_fail"])
    macros["ecFrecheckUniform"] = count(fa["n_G"])

    lines = ["% generated by code/checks/make_exit_costs_tex.py from the records of the notes on exit costs; do not edit"]
    for k, val in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for k, val in macros.items():
        print(f"{k:24s} {val}")


if __name__ == "__main__":
    main()
