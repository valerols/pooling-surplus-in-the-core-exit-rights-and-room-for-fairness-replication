"""Write theory/welfare-levels-data.tex, the numbers that the paragraphs on the welfare limit for many needs levels print.

  python code/make_welfare_levels_tex.py        (from paper1a, or from anywhere)

What it computes: nothing new. It reads, counts and formats the saved records of the computations behind the two
numerical paragraphs of Appendix E.7 (app:welfare-cost) ("A numerical check of the proof" and "How fast the limit is
approached") and the value 1/(18 Th) quoted after Proposition 5 (prop:welfare-cost), so that no number of these
paragraphs is typed by hand. Integration an earlier revision.

Records read (all committed):
  results/welfare-two-sided/          pre-registered check of the proofs (master seed 20261116; seeds of each
                                          venture default_rng([20261116, mode, n, theta, round(1000 tau), rep]))
  results/welfare-two-sided-recheck/    the independent check of the independent check (master seed 2026111638)
  results/welfare-insertion-review/       the review's check of the constants (output.txt; master seed 20261116)
  results/many-levels/                the study's exploration and pre-registered comparison (deterministic)
  results/many-levels-recheck/          the independent check's computation of the rate of approach (deterministic)
The design of the pre-registered check (sizes, theta, tau, profiles) is read from its records; the number of needs
levels of each profile from code/checks/welfare_common.py, the script that drew them. No seed is used here.
It needs no solver and runs in about a second.
"""
from fractions import Fraction
import json
import math
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "welfare-levels-data.tex"

WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "ten", 11: "eleven", 12: "twelve"}


def load(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def jsonl(p):
    with open(RES / p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def count(x):
    """An integer with a thin thousands separator, as the paper prints counts."""
    return f"{int(x):,}".replace(",", "{,}")


def frac(x):
    """A noise variance as the paper prints it: 1/16, 1/4, 1, 4, 64."""
    f = Fraction(x).limit_denominator(1000)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def series(xs, f=str):
    """'a, b and c' (the paper's list style)."""
    xs = [f(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def main():
    m = {}

    pre = jsonl("welfare-two-sided/ventures_prereg.jsonl")
    summ = load("welfare-two-sided/ventures_prereg_summary.json")
    verdict = load("welfare-two-sided/verdict.json")
    assert summ["failed_checks"] == [] and verdict["D1"]["ok"] and not verdict["D1"]["failed"]
    ventures = {(r["n"], r["theta"], r["tau"], r["rep"]) for r in pre}
    assert len(ventures) == summ["ventures"]
    m["wlPreVentures"] = count(len(ventures))
    m["wlPreRecords"] = count(len(pre))
    ev = verdict["D1"]["evaluations_by_check"]
    m["wlPreRecordsUpper"] = count(ev["B_a_upper"])
    m["wlPreRecordsLower"] = count(ev["B_b_lower"])
    assert ev["B_b_lower"] == ev["B_b_split_stable"]
    m["wlPreSizes"] = series(sorted({r["n"] for r in pre}))
    m["wlPreThetas"] = series(sorted({r["theta"] for r in pre}))
    m["wlPreTaus"] = series(sorted({r["tau"] for r in pre}), lambda t: f"${frac(t)}$")
    cells = {}
    for r in pre:
        cells.setdefault((r["n"], r["theta"], r["tau"]), set()).add(r["rep"])
    reps = {len(v) for v in cells.values()}
    assert len(reps) == 1
    m["wlPreReps"] = WORDS[reps.pop()]
    profs = sorted({r["profile"] for r in pre})
    per_venture = {len({r["profile"] for r in pre if (r["n"], r["theta"], r["tau"], r["rep"]) == v}) for v in ventures}
    assert per_venture == {len(profs)}
    m["wlPreProfiles"] = WORDS[len(profs)]
    src = (PAPER / "code" / "checks" / "welfare_common.py").read_text(encoding="utf-8")
    nlev = sorted({len(re.search(r'name == "%s":.*?\n\s*lv, sz = \[([^\]]*)\]' % p, src, re.S).group(1).split(","))
                   for p in profs})
    m["wlPreLevels"] = " or ".join(WORDS[k] for k in nlev)

    aud = jsonl("welfare-two-sided-recheck/ventures_recheck.jsonl")
    asum = load("welfare-two-sided-recheck/ventures_recheck_summary.json")
    assert all(c["failed"] == 0 for c in asum["checks"].values())
    lsum = load("welfare-two-sided-recheck/limit_game_recheck_summary.json")
    assert all(c["failed"] == 0 for c in lsum["checks"].values())
    aven = {(r["n"], r["theta"], r["tau"], r["rep"]) for r in aud}
    assert len(aven) == asum["cells"] and len(aud) == asum["records"]
    m["wlAudVentures"] = count(len(aven))
    m["wlAudRecords"] = count(len(aud))
    m["wlAudNmin"] = str(min(r["n"] for r in aud))
    m["wlAudNmax"] = str(max(r["n"] for r in aud))
    per = {sum(1 for r in aud if (r["n"], r["theta"], r["tau"], r["rep"]) == v) for v in aven}
    assert len(per) == 1
    m["wlAudProfiles"] = WORDS[per.pop()]
    m["wlAudLower"] = count(asum["checks"]["B_b_lower"]["evaluated"])

    txt = (RES / "welfare-insertion-review" / "output.txt").read_text(encoding="utf-8")
    vec, fails = map(int, re.search(r"limit-game checks: (\d+) weight vectors, failures (\d+)", txt).groups())
    assert fails == 0
    m["wlReviewVectors"] = count(vec)
    th18 = float(re.search(r"1/\(18 Th\) = ([0-9.]+)", txt).group(1))
    m["wlTheilRatio"] = f"{th18:.2f}"

    C = jsonl("many-levels-recheck/cells.jsonl")
    m["wlRateCells"] = count(len(C))
    m["wlRateVectors"] = WORDS[len({c["profile"] for c in C})]
    nl = sorted({len(c["counts"]) for c in C})
    m["wlRateLevelsMin"], m["wlRateLevelsMax"] = WORDS[nl[0]], WORDS[nl[-1]]
    taus = sorted({c["tau"] for c in C})
    m["wlRateTauMin"], m["wlRateTauMax"] = frac(taus[0]), frac(taus[-1])
    m["wlRateNmin"], m["wlRateNmax"] = count(min(c["n"] for c in C)), count(max(c["n"] for c in C))
    for c in C:
        assert c["t_min"] == c["t_hi"]
        c["amin"] = c["a_min"][0]
        c["ratio"] = c["amin"] / c["formula"]
    fam = {}
    for c in C:
        fam.setdefault((c["profile"], c["tau"]), []).append(c)
    last = [max(v, key=lambda c: c["n"]) for (p, t), v in fam.items() if t <= 4]
    cs = [c["n"] * (1 - c["ratio"]) for c in last]
    m["wlRateCLo"], m["wlRateCHi"] = f"{min(cs):.1f}", f"{max(cs):.1f}"
    d5 = {c["n"]: c for c in fam[("D5", 4.0)]}
    assert len(set(d5[60]["counts"])) == 1
    for key, n, d in (("A", 60, 2), ("B", 240, 2), ("C", 3840, 4)):
        m[f"wlRateFiveN{key}"] = count(n)
        m[f"wlRateFiveRatio{key}"] = f"{d5[n]['ratio']:.{d}f}"
    small = [c for c in C if c["tau"] == 4.0 and 30 <= c["n"] <= 60]
    assert {c["profile"] for c in small} == {c["profile"] for c in C}
    pct = [100 * (1 - c["ratio"]) for c in small]
    m["wlRatePctLo"], m["wlRatePctHi"] = f"{min(pct):.0f}", f"{max(pct):.0f}"
    big = [c for c in C if c["tau"] in (16.0, 64.0) and 30 <= c["n"] <= 60]
    pct = [100 * (1 - c["ratio"]) for c in big]
    m["wlRateBigPctLo"], m["wlRateBigPctHi"] = f"{min(pct):.0f}", f"{max(pct):.0f}"
    widths = []
    for c in C:
        if c["tau"] <= 4 and c.get("a_max_upper") is not None:
            widths.append((c["a_max_upper"] - c["amin"]) / c["amin"])
    m["wlRateWidthPct"] = WORDS[math.ceil(100 * max(widths))]

    E = jsonl("many-levels/explore.jsonl")
    el = sorted({len(e["levels"]) for e in E})
    m["wlExpLevelsMin"], m["wlExpLevelsMax"] = WORDS[el[0]], WORDS[el[-1]]
    m["wlExpNmax"] = count(max(e["n"] for e in E))
    P = jsonl("many-levels/prereg_tau0.jsonl") + jsonl("many-levels/prereg_tau1.jsonl")
    m["wlRegNmin"], m["wlRegNmax"] = count(min(p["n"] for p in P)), count(max(p["n"] for p in P))
    m["wlRegTaus"] = series(sorted({p["tau"] for p in P}), lambda t: f"${frac(t)}$")
    v = load("many-levels/verdict.json")
    pairs = v["pairs"]
    assert all(p["P1"] for p in pairs)
    m["wlRegPairs"] = WORDS[len(pairs)]
    missed = [p for p in pairs if not p["P2"]]
    assert len(missed) == 1
    m["wlRegPtwoMissPct"] = f"{100 * (1 - missed[0]['extrapolated_over_formula']):.1f}"
    m["wlRegWidthCells"] = WORDS[sum(1 for f in v["failures"] if f.startswith("P3 width"))]
    pr = (RES / "many-levels" / "PREREGISTRATION.md").read_text(encoding="utf-8")
    tol2 = float(re.search(r"\|R/formula - 1\| <= ([0-9.]+)", pr).group(1))
    tol3 = float(re.search(r"\(a_max_upper - a_min\)/a_min <= ([0-9.]+)", pr).group(1))
    m["wlRegTolPct"] = f"{100 * tol2:.0f}"
    m["wlRegTolWidth"] = f"{tol3:g}"

    lines = ["% generated by code/make_welfare_levels_tex.py from the records of the welfare limit for many needs levels;",
             "% do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for k, v in m.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
