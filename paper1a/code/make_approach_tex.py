"""Write theory/approach-data.tex, the numbers that Appendix H.1 (app:approach) (a-approach.tex) prints.

  python code/make_approach_tex.py        (from paper1a, or from anywhere)

What it computes: it reads, counts and formats the saved records of the computations behind the law of approach,
and evaluates three closed forms of the section (the constant C(tau) of Proposition 80 (prop:approach-plateau) with its bound at
n = 10, and 4^(3/4)). No simulation is run and no seed is drawn here. Integration an earlier revision.

Records read (all committed):
  results/fixed-n-approach/        direct test C4 (arms main and tau1) and long run C5 (arm long) of
                                       checks/approach_direct_test.py, master seed 20261116; gaps.json (approach_gaps.py);
                                       predict.json (approach_predict.py, Monte Carlo of s_n, master seed 20261116)
  results/fixed-n-approach-recheck/  boundary_recheck.json and .txt (recheck_boundary.py, deterministic, double
                                       precision and mpmath)
  results/joint-regime/            stored.json, stored_ventures.jsonl (jointregime_stored.py), scaling.json
                                       (jointregime_scaling.py, master seed 20261117)
  results/joint-regime-recheck/      recheck_checks_F.json (recheck_checks.py, Part F, master seed 20261171)
  results/approach-review/             review_checks.txt (condition (S), Pr(k not in S), the ratio 40 to 10 members)
The grids of two scripts that their outputs do not restate (Part F of recheck_checks.py, the Monte Carlo of s_n in
approach_predict.py, the precision of recheck_boundary.py) are read from the scripts' source.

Rounding: each value is rounded once to the nearest, to the digits the paper prints, from the full value in its
record (the author's decision: a number is reported as it is). The upper bound apStoredExactMax is
rounded up, since the text says the error is within it.
"""
import json
import math
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "approach-data.tex"

WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten", 50: "fifty"}


def load(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def jsonl(p):
    with open(RES / p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def series(xs):
    xs = [str(x) for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def sci(x, sig=2):
    """x as 'a \\times 10^{e}' with sig significant figures (math mode content)."""
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10 ** e, sig - 1)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{sig - 1}f} \\times 10^{{{e}}}"


def sig1_up(x):
    """Round up to one significant figure, as 'a \\times 10^{e}'."""
    e = int(math.floor(math.log10(x)))
    return f"{math.ceil(x / 10 ** e - 1e-12)} \\times 10^{{{e}}}"


def sig1(x):
    e = int(math.floor(math.log10(x)))
    return f"{round(x / 10 ** e)} \\times 10^{{{e}}}"


def est2(x, se):
    """An estimate and its standard error as printed: the error to two
    significant digits, the estimate to the same decimal."""
    d = 1 - math.floor(math.log10(abs(se)))
    if abs(float(f"{se:.{max(0, d)}f}")) >= 10.0 ** (2 - d):
        d -= 1
    d = max(0, d)
    return f"{x:.{d}f}", f"{se:.{d}f}"


def pow10(T):
    e = round(math.log10(T))
    assert 10 ** e == T
    return f"10^{{{e}}}"


def main():
    m = {}

    ba = load("fixed-n-approach-recheck/boundary_recheck.json")
    btxt = (RES / "fixed-n-approach-recheck" / "boundary_recheck.txt").read_text(encoding="utf-8")
    n0, n1, mval, mn, mk = re.search(r"tau=1/16, n=(\d+)\.\.(\d+): overall smallest \|d\|/h\(n\) = ([0-9.e+-]+) at "
                                     r"\(n,k\) = \((\d+), (\d+)\)", btxt).groups()
    assert abs(float(mval) - ba["min_margin_tau_1_16"]) < 1e-8
    m["apSimNmin"], m["apSimNmax"] = n0, n1
    m["apSimMargin"] = sci(ba["min_margin_tau_1_16"])
    m["apSimMarginN"], m["apSimMarginK"] = mn, mk
    m["apSimMarginExp"] = str(int(math.floor(math.log10(ba["min_margin_tau_1_16"] / 2.0 ** -52))))
    dps = int(re.search(r"mp\.mp\.dps = (\d+)", (RES / "fixed-n-approach-recheck" / "recheck_boundary.py")
                        .read_text(encoding="utf-8")).group(1))
    m["apSimDigits"] = WORDS[dps]
    for n in (4, 5, 6):
        m[f"apSimB{WORDS[n]}"] = f"{ba[f'b_{n}']:.3f}"
    bp = {r["n"]: r["b_pred"] for r in load("fixed-n-approach/predict.json")["c1_c2"]}
    for n, nm in ((10, "ten"), (15, "fifteen"), (20, "twenty"), (25, "twentyfive")):
        m[f"apSimB{nm}"] = sci(bp[n], 3)
    kink = int(re.search(r"KINK_MARKETS = (\d+)", (PAPER / "code" / "checks" / "approach_predict.py")
                         .read_text(encoding="utf-8")).group(1))
    m["apSimMCMarkets"] = sig1(kink)
    sc = ba["sign_changes"]
    first = min(sc, key=lambda s: s[0])
    assert first[0] - first[1] == 3
    m["apSimSignN"] = str(first[0])
    m["apSimSignTau"] = f"{(first[2] + first[3]) / 2:.0f}"

    arms = {a: load(f"fixed-n-approach/direct_test_{a}.json") for a in ("main", "tau1", "long")}
    main, tau1, long = arms["main"], arms["tau1"], arms["long"]
    assert main["tau"] == 0.0625 and tau1["tau"] == 1.0 and long["tau"] == 0.0625
    m["apDirSizes"] = series(sorted({c["n"] for c in main["cells"]})).replace(", ", "$, $").replace(" and ", "$ and $")
    Ts = sorted(int(t) for t in main["reps"])
    m["apDirTa"], m["apDirTb"], m["apDirTc"] = (pow10(t) for t in Ts)
    m["apDirRepsa"], m["apDirRepsb"], m["apDirRepsc"] = (count(main["reps"][str(t)]) for t in Ts)
    ktxt = (RES / "fixed-n-approach" / "direct_test_main.txt").read_text(encoding="utf-8")
    m["apDirKappa"] = WORDS[int(float(re.search(r"kappa >= ([0-9.]+)", ktxt).group(1)))]

    def verdicts(d):
        am = [v["amended"] for v in d["verdicts"]]
        sep = sum(1 for a in am if a == "separated: pass")
        one = sum(1 for a in am if a == "not separated: one-sided check passed")
        assert sep + one == len(am)
        return len(am), sep, one

    nt, st, ot = verdicts(tau1)
    m["apDirTauOneCells"], m["apDirTauOneSep"] = str(nt), str(st)
    assert [v["original"] for v in tau1["verdicts"]].count("pass") == nt
    nm_, sm, om = verdicts(main)
    m["apDirMainSep"], m["apDirMainOther"] = WORDS[sm], WORDS[om]
    orig = [v["original"] for v in main["verdicts"]]
    m["apDirMainInconsistent"] = WORDS[orig.count("inconsistent")].capitalize()
    assert orig.count("regime not reached, direction consistent") == 1
    Tmax = {a: max(c["T"] for c in d["cells"]) for a, d in arms.items()}
    sepcells = [c for a in ("main", "tau1") for c in arms[a]["cells"] if c["T"] == Tmax[a] and c["separated"]]
    m["apDirSepAll"] = str(len(sepcells))
    below = [c for c in sepcells if c["F_inf"] < 1]
    m["apDirSepFbelow"] = WORDS[len(below)]
    assert all(c in tau1["cells"] for c in below)
    LT = sorted(int(t) for t in long["reps"])
    m["apLongTa"], m["apLongTb"] = pow10(LT[0]), pow10(LT[1])
    lr = {long["reps"][str(t)] for t in LT}
    assert len(lr) == 1
    m["apLongReps"] = count(lr.pop())
    nl, sl, ol = verdicts(long)
    m["apLongCells"], m["apLongSep"], m["apLongOther"] = str(nl), str(sl), WORDS[ol]
    agg = long["aggregate_over_uniform_law"]
    rows = []
    zs = []
    for a in agg:
        rows.append(f"{a['n']} & ${pow10(a['T'])}$ & {a['mean_one_minus_r']:.5f} ({a['se']:.5f}) & {a['first_order']:.5f} & "
                    f"${a['sqrtT_times_excess']:.3f}$ ({a['se_sqrtT_times_excess']:.3f}) & ${a['b']:.3f}$ \\\\")
        zs.append(abs(a["mean_one_minus_r"] - a["first_order"]) / a["se"])
    m["apLongRows"] = "\n".join(rows)
    within2 = sum(1 for z in zs if z <= 2)
    m["apLongWithinTwo"], m["apLongRowsN"] = WORDS[within2], WORDS[len(zs)]
    m["apLongWorstSE"] = WORDS[math.ceil(max(zs))]
    bt = [abs(a["b"]) / math.sqrt(a["T"]) for a in agg]
    m["apLongBtLo"], m["apLongBtHi"] = sig1(min(bt)), sig1(max(bt))

    st_ = load("joint-regime/stored.json")
    SV = jsonl("joint-regime/stored_ventures.jsonl")
    m["apStoredVentures"] = str(len(SV))
    done = [r for r in SV if "m" in r]
    m["apStoredComputed"] = str(len(done))
    assert len(done) == st_["computed"]
    cells = {}
    for r in done:
        cells.setdefault((r["n"], r["theta"]), []).append(r["m"] > 0)
    share = [100 * sum(v) / len(v) for v in cells.values()]
    m["apStoredBelowLo"], m["apStoredBelowHi"] = f"{min(share):.0f}", f"{max(share):.0f}"
    sizes = sorted({r["n"] for r in SV})
    m["apRangeSizesWords"] = series(sizes)
    m["apRangeSizesMath"] = series(sizes).replace(", ", "$, $").replace(" and ", "$ and $")
    pooled = {r["n"]: r for r in load("joint-regime/scaling.json")["part0"]}
    for n, nm in zip(sizes, ("a", "b", "c", "d", "e", "f")):
        m[f"apStoredLevel{nm}"], m[f"apStoredLevelSe{nm}"] = est2(pooled[n]["m"], pooled[n]["m_se"])
    vc = [c["ventures"] for c in st_["cells"]]
    m["apStoredCellMin"], m["apStoredCellMax"] = str(min(vc)), str(max(vc))
    skipped = [r for r in SV if "m" not in r]
    m["apStoredSkipped"] = WORDS[len(skipped)].capitalize()
    assert {r["n"] for r in skipped} == {40}
    ks = sorted(r["k"] for r in skipped)
    m["apStoredSkipClassA"], m["apStoredSkipClassB"] = str(ks[0]), str(ks[1])
    m["apStoredMinE"] = sci(min(r["e"] for r in done))
    P2 = st_["P2"]
    ex = {n: round(P2[n]["share"] * P2[n]["ventures"]) for n in P2}
    tot, totv = sum(ex.values()), sum(P2[n]["ventures"] for n in P2)
    m["apStoredExact"], m["apStoredCentral"] = str(tot), str(totv)
    m["apStoredExactTen"], m["apStoredCentralTen"] = str(ex["10"]), str(P2["10"]["ventures"])
    m["apStoredExactFifteen"], m["apStoredCentralFifteen"] = str(ex["15"]), str(P2["15"]["ventures"])
    rest = [n for n in P2 if int(n) >= 20]
    assert all(ex[n] == P2[n]["ventures"] for n in rest)
    m["apStoredCentralRest"] = str(sum(P2[n]["ventures"] for n in rest))
    exact_e = [abs(r["e"]) for r in done if r["central"] and r["theta"] >= 100 and abs(r["e"]) <= 1e-5]
    assert len(exact_e) == tot
    m["apStoredExactMax"] = sig1_up(max(exact_e))
    lowc = [c for c in st_["cells"] if c["theta"] in (10, 20)]
    t10 = [c for c in lowc if c["theta"] == 10]
    t20 = [c for c in lowc if c["theta"] == 20]
    m["apStoredTenExact"] = WORDS[sum(c["exact"] for c in t10)]
    m["apStoredTwentyExact"] = WORDS[sum(c["exact"] for c in t20)]
    m["apStoredTwentyAll"] = {15: "fifteen"}.get(sum(c["ventures"] for c in t20), str(sum(c["ventures"] for c in t20)))
    m["apStoredTmin"], m["apStoredTmax"] = count(min(c["T"] for c in lowc)), count(max(c["T"] for c in lowc))
    for n, nm in zip(sizes, ("a", "b", "c", "d", "e", "f")):
        P_ = pooled[n]
        R_ = P_["lin"] / P_["m"]
        cov = (P_["m_se"] ** 2 + P_["lin_se"] ** 2 - P_["D_se"] ** 2) / 2
        var = (P_["lin_se"] ** 2 + R_ ** 2 * P_["m_se"] ** 2 - 2 * R_ * cov) / P_["m"] ** 2
        m[f"apPooledRatio{nm}"], m[f"apPooledRatioSe{nm}"] = est2(R_, math.sqrt(max(var, 0.0)))
    p3 = [c for c in st_["cells"] if c["P3"] == "pass"]
    assert st_["P3_fails"] == 0 and len(p3) == sum(1 for c in st_["cells"] if c["theta"] >= 100)
    m["apStoredPthreeCells"] = str(len(p3))
    corr = [v["corr"] for v in st_["P4"].values()]
    for c in (max(corr), min(corr)):
        assert abs(abs(c) * 100 - math.floor(abs(c) * 100) - 0.5) > 1e-6, c
    m["apCorrHi"] = f"{max(corr):.2f}"
    m["apCorrLo"] = f"{min(corr):.2f}"
    kk = [v["ventures"] for v in st_["P4"].values()]
    half = []
    for v in st_["P4"].values():
        z, h = math.atanh(v["corr"]), 1.6448536269514722 / math.sqrt(v["ventures"] - 3)
        half.append(max(math.tanh(z + h) - v["corr"], v["corr"] - math.tanh(z - h)))
    m["apCorrVentMin"], m["apCorrVentMax"] = str(min(kk)), str(max(kk))
    m["apCorrHalf"] = f"{math.ceil(100 * max(half)) / 100:.2f}"

    sc_ = load("joint-regime/scaling.json")
    p1 = {(r["n"], r["theta"]): r for r in sc_["part1"]}
    for n, nm in zip(sizes, ("a", "b", "c", "d", "e", "f")):
        m[f"apFreshMain{nm}"], m[f"apFreshMainSe{nm}"] = est2(p1[(n, 100)]["lin"], p1[(n, 100)]["lin_se"])
        m[f"apFreshVent{nm}"] = str(p1[(n, 100)]["ventures"])
    se100 = [p1[(n, 100)]["lin_se"] for n in sizes]
    m["apFreshSeLo"], m["apFreshSeHi"] = f"{min(se100):.2f}", f"{max(se100):.2f}"
    four = sorted(n for (n, t) in p1 if t == 400)
    m["apFreshFourNmin"], m["apFreshFourNmax"] = str(four[0]), str(four[-1])
    for n in four:
        a, b = p1[(n, 100)], p1[(n, 400)]
        assert abs(a["lin"] - b["lin"]) < math.hypot(a["lin_se"], b["lin_se"])
    dr = [r["drift"] for r in sc_["part1"]]
    m["apFreshDriftLo"], m["apFreshDriftHi"] = f"{min(dr):.2f}", f"{max(dr):.2f}"
    p2 = sc_["part2"]
    byT = {r["T"]: r for r in p2}
    m["apTenA"], m["apTenB"], m["apTenC"], m["apTenD"] = (f"{byT[t]['lin']:.1f}" for t in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7))
    m["apTenSeA"], m["apTenSeB"], m["apTenSeC"], m["apTenSeD"] = (f"{byT[t]['lin_se']:.2f}"
                                                                  for t in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7))
    m["apTenVent"] = series([r["ventures"] for r in sorted(p2, key=lambda r: r["T"])])
    assert all(r["sandwich_ok"] == r["ventures"] for r in p2)
    rr = (RES / "approach-review" / "review_checks.txt").read_text(encoding="utf-8")
    ratio, rse = map(float, re.search(r"ratio [0-9.]+/[0-9.]+ = ([0-9.]+), delta-method standard error ([0-9.]+)",
                                      rr).groups())
    a40, a10 = p1[(40, 100)], p1[(10, 100)]
    q = a40["lin"] / a10["lin"]
    qse = q * math.hypot(a40["lin_se"] / a40["lin"], a10["lin_se"] / a10["lin"])
    assert f"{q:.1f}" == f"{ratio:.1f}" and f"{qse:.1f}" == f"{rse:.1f}"
    m["apRatioFortyTen"], m["apRatioSE"] = est2(q, qse)
    m["apFourPow"] = f"{4 ** 0.75:.2f}"
    m["apFitExponent"] = f"{sc_['fit_fresh_lin']['exponent']:.1f}"
    import numpy as np
    xs = np.log(np.array(sizes, float))
    mu = np.array([p1[(n, 100)]["lin"] for n in sizes]); sd = np.array([p1[(n, 100)]["lin_se"] for n in sizes])
    wgt = mu / sd
    b0 = np.polyfit(xs, np.log(mu), 1, w=wgt)[0]
    assert abs(b0 - sc_["fit_fresh_lin"]["exponent"]) < 1e-6, (b0, sc_["fit_fresh_lin"])
    rng = np.random.default_rng([20261118, 8])
    bs = [np.polyfit(xs, np.log(np.maximum(mu + sd * rng.standard_normal(len(mu)), 1e-9)), 1, w=wgt)[0]
          for _ in range(2000)]
    lo, hi = np.percentile(bs, [5, 95])
    m["apFitExponent"], m["apFitExponentLo"], m["apFitExponentHi"] = f"{b0:.2f}", f"{lo:.2f}", f"{hi:.2f}"

    S = re.findall(r"n=(\d+): \(S\) holds for k = 1\.\.(\d+) .*?smallest d_hi/f\(1\) = ([0-9.]+), "
                   r"Pr\(k not in S\) = ([0-9.e-]+)", rr)
    assert all(int(k) == int(n) - 3 for n, k, _, _ in S)
    m["apSdhiMin"] = f"{min(float(s[2]) for s in S):.3f}"
    pr = {int(n): float(p) for n, _, _, p in S}
    m["apPrSten"] = f"{pr[10]:.2g}"
    m["apPrSfifteen"] = f"{pr[15]:.2g}"
    m["apPrStwenty"] = f"{pr[20]:.1g}"

    tau = 1 / 16
    C = 2 * math.sqrt(2 * math.log(2)) * math.sqrt(2 * math.pi) * math.sqrt(2 / (3 * math.pi)) / (0.5 - tau / 4)
    m["apPlateauC"] = f"{C:.2f}"
    m["apPlateauBound"] = f"{C * tau ** -0.25 * 10:.0f}"
    m["apPlateauEst"], m["apPlateauEstSe"] = est2(p1[(10, 100)]["lin"], p1[(10, 100)]["lin_se"])

    g = load("fixed-n-approach/gaps.json")
    p = next(x for x in g["profiles"] if x.get("n") == 10 and x.get("k") == 5)
    m["apGapFamily"] = sci(min(p["pattern_A"]["gap"], p["pattern_B"]["gap"]))
    m["apGapCut"] = sci(p["cut"]["gap"])

    f = load("joint-regime-recheck/recheck_checks_F.json")["F"]
    m["apCautionNeg"], m["apCautionAll"] = count(f["negative_denominator"]), count(f["ventures"])
    src = (RES / "joint-regime-recheck" / "recheck_checks.py").read_text(encoding="utf-8")
    part = src[src.index("# ------------------------------------------------------------------ Part F"):]
    ns = eval(re.search(r"for n in (\([0-9, ]+\))", part).group(1))
    Tg = eval(re.search(r"for T in (\([0-9, ]+\))", part).group(1))
    m["apCautionNmax"], m["apCautionTmax"] = str(max(ns)), str(max(Tg))

    lines = ["% generated by code/make_approach_tex.py from the records of the law of approach; do not edit"]
    for k, v in m.items():
        assert re.fullmatch(r"ap[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for k, v in m.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
