r"""make_census_tex.py: the numbers of the census table and the census sentences of the threshold appendix (Paper 1A),
as macros in ../theory/census-data.tex. Nothing is computed anew: every value is read from a saved record.

Sources (the comment above each macro names the file and field):
  ../results/threshold_census.jsonl             one row per solved venture (threshold_census.py; record results/threshold-census/)
  ../results/realized_energy_total.json.gz      theta scale of the census, unlabelled count (record results/realized-energy-total/)
  ../results/realized_gap.json                  realized-versus-annealed gap (record results/realized-gap/)
  ../results/kway_independent.json              co-partition constants (record results/kway-independent/)
Cause of a zero budget: the field "witness" of the census row, the smallest witness found: "cut" (a mirroring cut),
"copart-k" (the complements of a partition into k parts) or "other" (another balanced collection).
The totals are checked against the values the record states (13,200 ventures, 4,837 zero budgets; 3,335, 1,156, 272, 57
and 17 by cause; 99.65 percent co-partitions, cuts included), and the script stops before writing if any differs.
Macro names carry the prefix "cen" and spell the membership in letters (ten, twelve, ..., twenty; all for the totals).
Figure. For each membership, the share of ventures with no group held at each theta of the
census grid, with a 95 percent Wilson interval per cell. The census row's F_zero is true exactly when a balanced
collection of groups with zero slack at the market split exists (a mirroring cut, or the cone program of
threshold_census.py), and since the market split lies in the core this is the event that some proper group is held;
the share with no group held is 1 - mean(F_zero). The figure's note numbers and the agreement with the older run
(../results/threshold_locate.jsonl, threshold_locate's cut-generation method, 30 ventures per cell, field "flat") on
the cells the two grids share are written as macros too.
Deterministic, no random numbers.
  python make_census_tex.py        (from paper1a/code; about a second)
"""
import gzip, json, os
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import math
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "theory", "census-data.tex")
NS = {10: "ten", 12: "twelve", 14: "fourteen", 16: "sixteen", 18: "eighteen", 20: "twenty"}
CAUSES = [("cut", "cut", "a mirroring cut (witness = cut)"), ("three", "three", "three parts (witness = copart-3)"),
          ("four", "four", "four parts (witness = copart-4)"), ("five", "fiveplus", "five or more parts (witness = copart-k, k >= 5)"),
          ("other", "other", "another balanced collection (witness = other)")]
EXPECT = dict(vent=13200, zero=4837, cut=3335, three=1156, four=272, five=57, other=17, share="99.65")


def cause(r):
    w = r["witness"]
    if w in ("cut", "other"):
        return w
    k = int(w.split("-")[1])
    return {3: "three", 4: "four"}.get(k, "five")


def num(v):
    return f"{v:,}".replace(",", "{,}")


def rnd(x, d):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def wilson(k, m, z=1.959963984540054):
    p = k / m; d = 1 + z * z / m; c = (p + z * z / (2 * m)) / d
    h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return max(0.0, c - h), min(1.0, c + h)


def figure_macros(cell):
    """cell[(n, theta)] = (ventures, zero budgets). Returns the lines for the figure, its note and the agreement."""
    thetas = sorted({t for _, t in cell}); L = []
    src = "results/threshold_census.jsonl (fields n, theta, F_zero)"
    L += ["% Figure: share of ventures with no group held, 1 - mean(F_zero), by membership and theta. Source: " + src + ".",
          "% Per membership: the points; the same points with the 95 percent Wilson interval as pgfplots error bars",
          "% (x,y) += (0,up) -= (0,down); and the lower and upper ends of the interval as coordinates, for a band."]
    for n, w in NS.items():
        pts, err, lo, hi = [], [], [], []
        for t in thetas:
            m, z = cell[(n, t)]; k = m - z; p = k / m; a, b = wilson(k, m)
            pts.append(f"({t:g},{p:.3f})"); err.append(f"({t:g},{p:.3f}) += (0,{b - p:.3f}) -= (0,{p - a:.3f})")
            lo.append(f"({t:g},{a:.3f})"); hi.append(f"({t:g},{b:.3f})")
        L += [f"% n = {n}", f"\\newcommand{{\\cenloc{w}}}{{{' '.join(pts)}}}", f"\\newcommand{{\\cenlocerr{w}}}{{{' '.join(err)}}}",
              f"\\newcommand{{\\cenloclow{w}}}{{{' '.join(lo)}}}", f"\\newcommand{{\\cenlochigh{w}}}{{{' '.join(hi)}}}"]
    ns = sorted(NS); reps = {n: {cell[(n, t)][0] for t in thetas} for n in ns}
    assert all(len(v) == 1 for v in reps.values()), "the ventures per cell vary within a membership"
    L += ["% the memberships, the number of theta values of the grid, and the ventures per cell (rows per (n, theta)):",
          "% all memberships but the largest, and the largest",
          f"\\newcommand{{\\cenlocns}}{{{', '.join(map(str, ns[:-1]))} and {ns[-1]}}}",
          f"\\newcommand{{\\cenlocthetas}}{{{len(thetas)}}}",
          f"\\newcommand{{\\cenlocreps}}{{{reps[ns[0]].pop()}}}", f"\\newcommand{{\\cenlocrepstwenty}}{{{reps[20].pop()}}}"]
    held = lambda t: [100 * cell[(n, t)][1] / cell[(n, t)][0] for n in ns]
    L += ["% Figure note. Percent of ventures with a held group (100 mean(F_zero)), lowest and highest across memberships,",
          "% at theta = 0.5, at theta = 1.2, and the highest at theta = 2; whole percent. Source: " + src + ".",
          f"\\newcommand{{\\cenheldhalflo}}{{{rnd(min(held(0.5)), 0)}}}", f"\\newcommand{{\\cenheldhalfhi}}{{{rnd(max(held(0.5)), 0)}}}",
          f"\\newcommand{{\\cenheldonetwolo}}{{{rnd(min(held(1.2)), 0)}}}", f"\\newcommand{{\\cenheldonetwohi}}{{{rnd(max(held(1.2)), 0)}}}",
          f"\\newcommand{{\\cenheldtwohi}}{{{rnd(max(held(2.0)), 0)}}}",
          "% the same five values to one decimal (a cell has 200 ventures, so a share can end in .5)",
          f"\\newcommand{{\\cenheldhalflofine}}{{{rnd(min(held(0.5)), 1)}}}", f"\\newcommand{{\\cenheldhalfhifine}}{{{rnd(max(held(0.5)), 1)}}}",
          f"\\newcommand{{\\cenheldonetwolofine}}{{{rnd(min(held(1.2)), 1)}}}", f"\\newcommand{{\\cenheldonetwohifine}}{{{rnd(max(held(1.2)), 1)}}}",
          f"\\newcommand{{\\cenheldtwohifine}}{{{rnd(max(held(2.0)), 1)}}}"]
    old = Counter(); oldn = Counter()
    for line in open(os.path.join(RES, "threshold_locate.jsonl")):
        r = json.loads(line)
        if "error" not in r:
            oldn[(r["n"], r["theta"])] += 1; old[(r["n"], r["theta"])] += 0 if r["flat"] else 1
    shared = sorted(k for k in oldn if k in cell); rows = []
    for (n, t) in shared:
        m1, p1 = oldn[(n, t)], old[(n, t)] / oldn[(n, t)]; m2 = cell[(n, t)][0]; p2 = 1 - cell[(n, t)][1] / m2
        pb = (p1 * m1 + p2 * m2) / (m1 + m2); se = math.sqrt(pb * (1 - pb) * (1 / m1 + 1 / m2))
        rows.append(dict(n=n, theta=t, old=p1, census=p2, diff=p1 - p2, z=(p1 - p2) / se if se > 0 else 0.0))
    big = max(rows, key=lambda r: abs(r["diff"])); bz = max(rows, key=lambda r: abs(r["z"]))
    L += ["% Agreement with the older run, results/threshold_locate.jsonl (field flat; no group held = not flat; 30 ventures per",
          "% cell), on the cells the two grids share. Difference = older share minus census share; its standard error is the",
          "% pooled binomial one, sqrt(p (1 - p) (1/m_old + 1/m_census)).",
          "% number of shared cells; the largest absolute difference with its membership and theta; the largest absolute",
          "% difference in standard errors; the number of cells within two standard errors; the mean difference",
          f"\\newcommand{{\\cenagrcells}}{{{len(rows)}}}",
          f"\\newcommand{{\\cenagrmaxdiff}}{{{rnd(abs(big['diff']), 2)}}}", f"\\newcommand{{\\cenagrmaxn}}{{{big['n']}}}",
          f"\\newcommand{{\\cenagrmaxtheta}}{{{big['theta']:g}}}",
          f"\\newcommand{{\\cenagrmaxz}}{{{rnd(abs(bz['z']), 1)}}}",
          f"\\newcommand{{\\cenagrwithintwo}}{{{sum(abs(r['z']) <= 2 for r in rows)}}}",
          f"\\newcommand{{\\cenagrmeandiff}}{{{rnd(sum(r['diff'] for r in rows) / len(rows), 3)}}}"]
    return L, rows


def main():
    vent, zero, by, cell, cut = Counter(), Counter(), Counter(), {}, Counter()
    kfound = 0
    for line in open(os.path.join(RES, "threshold_census.jsonl")):
        if line.strip():
            r = json.loads(line); vent[r["n"]] += 1
            m, z = cell.get((r["n"], r["theta"]), (0, 0)); cell[(r["n"], r["theta"])] = (m + 1, z + bool(r["F_zero"]))
            if r["F_zero"]:
                zero[r["n"]] += 1; by[(r["n"], cause(r))] += 1
                if r["witness"].startswith("copart-"):
                    kfound = max(kfound, int(r["witness"].split("-")[1]))
                if r.get("copart_search_truncated"):
                    cut[(r["n"], cause(r))] += 1
    tot = dict(vent=sum(vent.values()), zero=sum(zero.values()), **{c: sum(by[(n, c)] for n in NS) for c, _, _ in CAUSES})
    share = rnd(100 * (tot["zero"] - tot["other"]) / tot["zero"], 2)
    got = dict(tot, share=share)
    diff = {k: (got[k], EXPECT[k]) for k in EXPECT if got[k] != EXPECT[k]}
    assert sorted(vent) == sorted(NS), f"memberships in the census: {sorted(vent)}"
    assert not diff, f"census totals differ from the record (found, expected): {diff}; nothing written"
    L = ["% generated by make_census_tex.py; do not edit",
         "% Table: zero budgets by membership and by cause. Source of every count: results/threshold_census.jsonl",
         "% (fields n, F_zero, witness), record results/threshold-census/."]
    for n, w in NS.items():
        L += [f"% n = {n}: ventures solved (rows with n = {n}); zero budgets (F_zero true); then by cause (witness)",
              f"\\newcommand{{\\cenvent{w}}}{{{num(vent[n])}}}", f"\\newcommand{{\\cenzero{w}}}{{{num(zero[n])}}}"]
        L += [f"\\newcommand{{\\cen{name}{w}}}{{{num(by[(n, c)])}}}" for c, name, _ in CAUSES]
    L += ["% totals over n = 10 to 20, same file and fields",
          f"\\newcommand{{\\cenventall}}{{{num(tot['vent'])}}}", f"\\newcommand{{\\cenzeroall}}{{{num(tot['zero'])}}}"]
    for c, name, what in CAUSES:
        L += [f"% zero budgets caused by {what}, all n", f"\\newcommand{{\\cen{name}all}}{{{num(tot[c])}}}"]
    L += ["% share of zero budgets whose witness is a cut or a co-partition, in percent: (zero - other) / zero, two decimals",
          f"\\newcommand{{\\cencopartshare}}{{{share}}}"]
    T = json.load(gzip.open(os.path.join(RES, "realized_energy_total.json.gz")))["theta_scale"]["unlabelled"]
    G = json.load(open(os.path.join(RES, "realized_gap.json")))
    K = json.load(open(os.path.join(RES, "kway_independent.json")))["peak"]
    rows = {(r["n"], r["set"]): r for r in G["rows"]}; nmax = max(n for n, s in rows if s == "S1")
    src_t = "results/realized_energy_total.json.gz, theta_scale.unlabelled"
    L += ["% Sentences.",
          f"% half point of P(F = 0) in theta at n = 10: {src_t}[\"10\"].theta_half, two decimals",
          f"\\newcommand{{\\cenhalften}}{{{rnd(T['10']['theta_half'], 2)}}}",
          f"% the same at n = 20: {src_t}[\"20\"].theta_half",
          f"\\newcommand{{\\cenhalftwenty}}{{{rnd(T['20']['theta_half'], 2)}}}",
          f"% its 95 percent bootstrap interval at n = 20: {src_t}[\"20\"].ci95.theta_half, lower and upper end",
          f"\\newcommand{{\\cenhalftwentylo}}{{{rnd(T['20']['ci95']['theta_half'][0], 2)}}}",
          f"\\newcommand{{\\cenhalftwentyhi}}{{{rnd(T['20']['ci95']['theta_half'][1], 2)}}}",
          f"% width in theta of the 10 to 90 percent transition at n = 10 and n = 20: {src_t}[n].theta_width, two decimals",
          f"\\newcommand{{\\cenwidthten}}{{{rnd(T['10']['theta_width'], 2)}}}",
          f"\\newcommand{{\\cenwidthtwenty}}{{{rnd(T['20']['theta_width'], 2)}}}",
          "% median gap, realized minus annealed threshold, equal-part shapes, n = 20: results/realized_gap.json, rows (n = 20,",
          "% set S1).gap_median, three decimals",
          f"\\newcommand{{\\cengaptwenty}}{{{rnd(rows[(20, 'S1')]['gap_median'], 3)}}}",
          f"% the largest simulated membership: the largest n among the rows of results/realized_gap.json",
          f"\\newcommand{{\\cengapnmax}}{{{nmax}}}",
          f"% median gap at that membership: rows (n = {nmax}, set S1).gap_median, three decimals, and to four decimals with its",
          "% bootstrap standard error (gap_median_se)",
          f"\\newcommand{{\\cengaplargest}}{{{rnd(rows[(nmax, 'S1')]['gap_median'], 3)}}}",
          f"\\newcommand{{\\cengaplargestfine}}{{{rnd(rows[(nmax, 'S1')]['gap_median'], 4)}}}",
          f"\\newcommand{{\\cengaplargestse}}{{{rnd(rows[(nmax, 'S1')]['gap_median_se'], 4)}}}",
          f"% threshold at typical margins (annealed) at that membership, equal-part shapes: rows (n = {nmax}, set S1).annealed,",
          "% three decimals",
          f"\\newcommand{{\\centypicallargest}}{{{rnd(rows[(nmax, 'S1')]['annealed'], 3)}}}",
          "% largest first-moment constant of a co-partition (standard normal shocks and noise and zero types):",
          "% results/kway_independent.json, peak.theta, three decimals, and its number of parts, peak.k",
          f"\\newcommand{{\\cenpeak}}{{{rnd(K['theta'], 3)}}}", f"\\newcommand{{\\cenpeakparts}}{{{K['k']}}}"]
    hp = [T[str(n)]["theta_half"] for n in NS]
    L += [f"% lowest and highest half point across the memberships: {src_t}[n].theta_half, two decimals",
          f"\\newcommand{{\\cenhalflo}}{{{rnd(min(hp), 2)}}}", f"\\newcommand{{\\cenhalfhi}}{{{rnd(max(hp), 2)}}}"]
    src_e = open(os.path.join(HERE, "checks", "realized_energy_total.py")).read()
    boot = int(re.search(r"^def theta_scale\(V, key, rng, B=(\d+)\):$", src_e, re.M).group(1))
    nlo, nhi = min(NS, key=lambda n: T[str(n)]["theta_half"]), max(NS, key=lambda n: T[str(n)]["theta_half"])
    ci = lambda n, k, j: rnd(T[str(n)]["ci95"][k][j], 2)
    L += [f"% 95 percent bootstrap interval of the half point at n = 10: {src_t}[\"10\"].ci95.theta_half",
          f"\\newcommand{{\\cenhalftenlo}}{{{ci(10, 'theta_half', 0)}}}", f"\\newcommand{{\\cenhalftenhi}}{{{ci(10, 'theta_half', 1)}}}",
          f"% 95 percent bootstrap intervals of the widths at n = 10 and n = 20: {src_t}[n].ci95.theta_width",
          f"\\newcommand{{\\cenwidthtenlo}}{{{ci(10, 'theta_width', 0)}}}", f"\\newcommand{{\\cenwidthtenhi}}{{{ci(10, 'theta_width', 1)}}}",
          f"\\newcommand{{\\cenwidthtwentylo}}{{{ci(20, 'theta_width', 0)}}}", f"\\newcommand{{\\cenwidthtwentyhi}}{{{ci(20, 'theta_width', 1)}}}",
          "% the memberships of the lowest and of the highest half point (cenhalflo, cenhalfhi), with the 95 percent",
          f"% bootstrap intervals of these two half points: {src_t}[n].ci95.theta_half",
          f"\\newcommand{{\\cenhalflon}}{{{nlo}}}", f"\\newcommand{{\\cenhalfhin}}{{{nhi}}}",
          f"\\newcommand{{\\cenhalflolo}}{{{ci(nlo, 'theta_half', 0)}}}", f"\\newcommand{{\\cenhalflohi}}{{{ci(nlo, 'theta_half', 1)}}}",
          f"\\newcommand{{\\cenhalfhilo}}{{{ci(nhi, 'theta_half', 0)}}}", f"\\newcommand{{\\cenhalfhihi}}{{{ci(nhi, 'theta_half', 1)}}}",
          "% resamples of the ventures behind each interval: the default B of theta_scale in checks/realized_energy_total.py",
          f"\\newcommand{{\\cenhalfboot}}{{{boot}}}"]
    FL, agr = figure_macros(cell); L += FL
    src_py = open(os.path.join(HERE, "checks", "threshold_census.py")).read()
    kmax = int(re.search(r"^KMAX = (\d+)$", src_py, re.M).group(1))
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
             10: "ten", 11: "eleven", 12: "twelve"}
    L += ["% the peak constant to two decimals, for the main-text clause: results/kway_independent.json, peak.theta",
          f"\\newcommand{{\\cenpeakshort}}{{{rnd(K['theta'], 3)}}}",
          "% the largest number of parts the census searched for: KMAX in code/checks/threshold_census.py",
          f"\\newcommand{{\\censearchparts}}{{{kmax}}}",
          "% the largest number of parts of a co-partition found: the largest k among the rows of",
          "% results/threshold_census.jsonl whose witness is copart-k",
          f"\\newcommand{{\\cenmaxpartsfound}}{{{kfound}}}",
          "% the number of parts of the peak (cenpeakparts) as a word: results/kway_independent.json, peak.k",
          f"\\newcommand{{\\cenpeakpartsword}}{{{words[K['k']]}}}",
          "% zero budgets with another cause at n = 10 (cenotherten), as the word none if zero and as the number otherwise",
          f"\\newcommand{{\\cenothertenword}}{{{'none' if by[(10, 'other')] == 0 else num(by[(10, 'other')])}}}"]
    cap = int(re.search(r"^NODE_CAP = ([\d_]+)$", src_py, re.M).group(1).replace("_", ""))
    assert all(c == "other" for (_, c), v in cut.items() if v), f"a search was cut off in a venture not classified other: {dict(cut)}"
    cutn = {n: cut[(n, "other")] for n in NS}
    src_c = "rows of results/threshold_census.jsonl with witness other and copart_search_truncated true"
    L += [f"% ventures classified other whose co-partition search was cut off at the node limit: {src_c}",
          f"\\newcommand{{\\censearchcut}}{{{num(sum(cutn.values()))}}}",
          f"% the same at n = 18: {src_c}, n = 18",
          f"\\newcommand{{\\censearchcuteighteen}}{{{num(cutn[18])}}}",
          f"% the same at n = 20: {src_c}, n = 20",
          f"\\newcommand{{\\censearchcuttwenty}}{{{num(cutn[20])}}}",
          "% ventures classified other at n = 20 whose search finished: cenothertwenty minus censearchcuttwenty",
          f"\\newcommand{{\\cenothertwentydone}}{{{num(by[(20, 'other')] - cutn[20])}}}",
          "% the node limit of the co-partition search, in words: NODE_CAP in code/checks/threshold_census.py",
          f"\\newcommand{{\\censearchcap}}{{{'two million' if cap == 2_000_000 else num(cap)}}}"]
    with open(OUT, "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"{tot['vent']} ventures, {tot['zero']} zero budgets; by cause: " + ", ".join(f"{c} {tot[c]}" for c, _, _ in CAUSES)
          + f"; co-partition share {share}%; {sum(1 for l in L if l.startswith(chr(92)))} macros written to theory/census-data.tex")
    print("agreement with the older run (n, theta, older, census, difference, in standard errors):")
    for r in agr:
        print(f"  {r['n']:2d} {r['theta']:.1f}  {r['old']:.3f}  {r['census']:.3f}  {r['diff']:+.3f}  {r['z']:+.2f}")


if __name__ == "__main__":
    main()
