r"""make_general_tex.py: the data macros of the numerical checks of Appendix F.1 (app:general) ("Beyond two-sided markets",
a-general-markets.tex), entered.
Writes ../theory/general-data.tex, which both masters read through theory/shared-data.tex. No computation of its own
beyond means, ranges and standard errors; it reads the records of checks/check_general.py (version 1.0, master
seed 20261123, every record with its seed):

  ../results/general/general_identities.json   exact integer arithmetic, the identities of Lemmas 153 (lem:gen-form) to
                                               Lemma 155 (lem:gen-sandwich) on random small games
  ../results/general/general_pilimit.json      estimated E Pi_t / c* (Proposition 69 (prop:gen-pi-limit)), 2,000,000
                                               markets per cell, with standard errors
  ../results/general/general_slack.json        estimated E iota_t(S) / (c_0 q) (Lemma 157 (lem:gen-slack)), 1,000,000
                                               markets per cell, with standard errors
  ../results/general/general_budget.json       budgets by linear program (HiGHS through SciPy), computed, 12 games
                                               per cell

Rounding. Every value is rounded once from the full value in the record. Estimated ratios print three decimals and
cell means of budgets two decimals, both no more than their standard errors support. Standard errors print with two
significant digits. A range "lo to hi" is the smallest and the largest value over the cells named in the macro's
comment, and the standard error beside it is the largest over the same cells.

Added: rsixteenPiSmallLo and rsixteenPiSmallHi (the same ratio at n from 5 to 20) and
rsixteenSlackAllLo (the smallest slack ratio over all cells, including coalitions below half the members).

Deterministic, no random draw. Run from paper1a/code:  python make_general_tex.py   (under a second)
"""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "results" / "general"
OUT = ROOT / "theory" / "general-data.tex"


def se2(x: float) -> str:
    """A standard error with two significant digits."""
    k = 1 - math.floor(math.log10(abs(x)))
    if abs(float(f"{x:.{max(0, k)}f}")) >= 10.0 ** (2 - k):
        k -= 1
    return f"{x:.{max(0, k)}f}"


def count(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def load(name: str):
    return json.loads((REC / name).read_text())["records"]


def main() -> None:
    m: dict[str, tuple[str, str]] = {}

    ident = load("general_identities.json")
    fails = sum(ident[k] for k in ("pair_bound_fail", "lower_fail", "upper_fail", "excess_condition_fail",
                                   "pi_sum_fail", "vertex_formula_fail", "core_fail"))
    m["rsixteenIdPlanned"] = (count(ident["planned_games"]), "games planned")
    m["rsixteenIdGames"] = (count(ident["games"]), "games checked (no tie in the grand coalition)")
    m["rsixteenIdSkipped"] = (count(ident["skipped_ties"]), "games skipped for a tie in the grand coalition")
    m["rsixteenIdCoalitions"] = (count(ident["coalitions"]), "proper coalitions checked")
    m["rsixteenIdExcess"] = (count(ident["excess_cases"]), "coalitions whose slack exceeds the pair term")
    m["rsixteenIdFailures"] = (count(fails), "failures of any identity or inequality")

    pil = load("general_pilimit.json")
    big = [r for r in pil if 40 <= r["n"] <= 160]
    m["rsixteenPiCells"] = (str(len(pil)), "cells (five settings, six sizes)")
    m["rsixteenPiSettings"] = (str(len({(r["law"], r["K"], r["types"]) for r in pil})), "settings")
    m["rsixteenPiMarkets"] = (count(pil[0]["markets"]), "markets per cell")
    assert len({r["markets"] for r in pil}) == 1
    m["rsixteenPiLo"] = (f"{min(r['ratio'] for r in big):.3f}", "smallest E Pi_t / c*, n from 40 to 160")
    m["rsixteenPiHi"] = (f"{max(r['ratio'] for r in big):.3f}", "largest E Pi_t / c*, n from 40 to 160")
    m["rsixteenPiSe"] = (se2(max(r["ratio_se"] for r in big)), "largest standard error of the ratio, n from 40 to 160")
    small = [r for r in pil if 5 <= r["n"] <= 20]
    m["rsixteenPiSmallLo"] = (f"{min(r['ratio'] for r in small):.3f}", "smallest E Pi_t / c*, n from 5 to 20")
    m["rsixteenPiSmallHi"] = (f"{max(r['ratio'] for r in small):.3f}", "largest E Pi_t / c*, n from 5 to 20")
    uni = [r for r in big if (r["law"], r["K"], r["types"]) == ("uniform", 3, False)]
    allp = [r["mean_Pi"] / r["c0_without_top_two"] for r in uni]
    allp_se = [r["se"] / r["c0_without_top_two"] for r in uni]
    m["rsixteenAllLo"] = (f"{min(allp):.3f}", "smallest E Pi_t over the count of all pairs, K = 3 uniform, n from 40 to 160")
    m["rsixteenAllHi"] = (f"{max(allp):.3f}", "largest of the same")
    m["rsixteenAllSe"] = (se2(max(allp_se)), "largest standard error of the same")
    m["rsixteenVarLo"] = (f"{min(r['var_Pi_over_n'] for r in pil):.4f}", "smallest Var Pi_t / n, all cells")
    m["rsixteenVarHi"] = (f"{max(r['var_Pi_over_n'] for r in pil):.4f}", "largest Var Pi_t / n, all cells")

    sl = load("general_slack.json")
    m["rsixteenSlackCells"] = (str(len(sl)), "cells")
    m["rsixteenSlackMarkets"] = (count(sl[0]["markets"]), "markets per cell")
    assert len({r["markets"] for r in sl}) == 1
    half = [r for r in sl if r["s"] >= r["n"] / 2]
    m["rsixteenSlackLo"] = (f"{min(r['ratio'] for r in half):.3f}", "smallest E iota_t(S)/(c_0 q), s >= n/2")
    m["rsixteenSlackHi"] = (f"{max(r['ratio'] for r in half):.3f}", "largest of the same")
    m["rsixteenSlackSe"] = (se2(max(r["ratio_se"] for r in half)), "largest standard error of the same")
    m["rsixteenSlackAllLo"] = (f"{min(r['ratio'] for r in sl):.3f}", "smallest E iota_t(S)/(c_0 q), all cells")
    assert f"{max(r['ratio'] for r in sl):.3f}" == m["rsixteenSlackHi"][0]

    bud = load("general_budget.json")
    m["rsixteenBudGames"] = (count(len(bud)), "games")
    m["rsixteenBudSolved"] = (count(sum(r["lp_status"] == 0 for r in bud)), "games solved (status 0)")
    m["rsixteenBudViol"] = (count(sum(bool(r["pivot_bound_violated"]) or bool(r["band_violated"]) for r in bud)),
                            "games violating F L <= 2 Pi or F >= alpha-bar(x*)")
    cells = collections.defaultdict(list)
    for r in bud:
        cells[(r["law"], r["K"], r["n"], r["theta"])].append(r)
    reps = {len(v) for v in cells.values()}
    assert len(reps) == 1
    m["rsixteenBudReps"] = (str(reps.pop()), "games per cell")
    m["rsixteenBudCells"] = (str(len(cells)), "cells")
    names = {25: "TwentyFive", 400: "FourHundred"}
    for th, tag in names.items():
        rat, rse, cst, cse = [], [], [], []
        for k, v in cells.items():
            if k[3] != th:
                continue
            x = [r["FL_over_2Pi"] for r in v]
            y = [r["nF_mad"] / r["limit_2c0_over_vbar"] for r in v]
            rat.append(statistics.mean(x)); rse.append(statistics.stdev(x) / math.sqrt(len(x)))
            cst.append(statistics.mean(y)); cse.append(statistics.stdev(y) / math.sqrt(len(y)))
        m[f"rsixteenRatio{tag}Lo"] = (f"{min(rat):.2f}", f"smallest cell mean of F L/(2 Pi), theta = {th}")
        m[f"rsixteenRatio{tag}Hi"] = (f"{max(rat):.2f}", f"largest cell mean of F L/(2 Pi), theta = {th}")
        m[f"rsixteenRatio{tag}Se"] = (se2(max(rse)), f"largest standard error of those cell means, theta = {th}")
        m[f"rsixteenConst{tag}Lo"] = (f"{min(cst):.2f}", f"smallest cell mean of n F MAD/(2 c_0/vbar), theta = {th}")
        m[f"rsixteenConst{tag}Hi"] = (f"{max(cst):.2f}", f"largest of the same, theta = {th}")
        m[f"rsixteenConst{tag}Se"] = (se2(max(cse)), f"largest standard error of the same, theta = {th}")

    for part, tag in (("identities", "Identities"), ("pilimit", "Pilimit"), ("slack", "Slack"), ("budget", "Budget")):
        sec = json.loads((REC / f"general_{part}.json").read_text())["run"]["seconds"]
        m[f"rsixteenSec{tag}"] = (f"{sec:.1f}" if sec < 10 else f"{sec:.0f}", f"seconds of the part {part}")

    lines = ["% generated by code/make_general_tex.py from results/general/ (records of checks/check_general.py, "
             "master seed 20261123); do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}} % {c}" for k, (v, c) in m.items()]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
