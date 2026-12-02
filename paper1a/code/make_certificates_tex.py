"""Write theory/certificates-data.tex, the numbers of the two certificates that the paper prints.

  python code/make_certificates_tex.py        (from paper1a, or from anywhere)

The two certificates (the author's decision):
  (A) the floor with a moved anchor, Proposition 3 (prop:moved-anchor) beside Theorem 5 (thm:band) (t3-room.tex), proved in
      Appendix B.7 (app:band) (a-band-proofs.tex). Source: Theorem 2 of a working note and its independent check.
  (B) the pivot floor, Theorem 25 (thm:pivot-floor) in Appendix E.10 (app:pivot-floor) (a-pivot-floor.tex), cited in Section 7.1.
      Source in an earlier version: Theorem 8 of a working note with the repairs of its independent check.
      Since version 2: Theorem S of
      a working note (the label Theorem 25 (thm:pivot-floor) is kept) with its table (Table 4 (tab:pivot-floor)), and
      Theorem R with its table (Table 5 (tab:pivot-random)), every printed floor and failure bound certified by ball
      arithmetic (Task 1, a working note, and the note's Section 6).

What it computes: it reads and formats the saved records below, and evaluates closed forms of the limit game
(Lemma 77 (lem:gn): h, the limit r_infinity, and the bound of (A) in the limit game). No simulation is run, no solver is
called and no seed is drawn here. The run is documented with runmeta.py in
results/tightness-pivot-certificate/certificates_tex.run.json.

Records read (all committed, provenance in each folder's README):
  results/tightness-pivot-certificate/       table_tau0.0625.jsonl, table_tau1.jsonl (pivotfloor_table.py, computed),
                                       simulated_n10.txt (pivotfloor_sim.py, seed 20261117, estimated),
                                       loss_product_step.txt (pivotfloor_loss.py, seed 8, estimated),
                                       rerun-2026-11-22/compare.json (pivotfloor_rerun_compare.py)
  results/tightness-pivot-certificate-recheck/ my_quad_summary.txt (independent quadrature, computed), k_scan.jsonl,
                                       k_scan_n20.jsonl (computed), prop1_test.txt (exact tests)
  results/tightness-usable-constants/        truth.jsonl (usable_truth.py, seeds [20261117, 10, n, T, tau index, draw],
                                       exact budgets of simulated ventures), cut.jsonl and cut_summary.txt
                                       (usable_cut.py, Theorem 2 on the same ventures)
  results/tightness-usable-constants-recheck/  a_thm2_prop4.txt (the recheck's attempts to break Theorem 2)
  results/tightness-pivot-certified/         enclosures.jsonl and its run sidecar (pivotfloor_certify.py version 2, certified)
  results/tightness-pivot-sharpened/         fixed.jsonl, random.jsonl and their run sidecars (pivotfloor_sharpen.py, certified),
                                       sim_fixed.txt, sim_random.txt (pivotfloor_sharpen_sim.py, master seed 20261122,
                                       estimated), rerun-2026-11-23.txt (the reruns of the certified records)

Rounding: each value is rounded once to the nearest, to the digits the paper prints, from the full value in its
record (the author's decision). A floor of the table is rounded down to the printed digits, since the
paper says the ratio is at least that value; the failure bounds are rounded up, since the paper says the failure
probability is at most that value. Standard errors print with two significant digits, means with the digits the
standard error supports.
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "certificates-data.tex"
VERSION = 2

NS = (10, 15, 20, 25, 30, 40)
TS = (2000, 4000, 8760)
TAUS = (0.0625, 1.0)
NAME = {10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive", 30: "Thirty", 40: "Forty"}
TAUNAME = {0.0625: "A", 1.0: "B"}
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def jsonl(p):
    with open(RES / p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def text(p):
    return (RES / p).read_text(encoding="utf-8")


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def down(x, d):
    f = 10 ** d
    return f"{math.floor(x * f + 1e-12) / f:.{d}f}"


def up(x, d):
    f = 10 ** d
    return f"{math.ceil(x * f - 1e-12) / f:.{d}f}"


def near(x, d):
    return f"{x:.{d}f}"


def sci(x, sig=2):
    """x as 'a \\times 10^{e}' (math mode content), sig significant figures."""
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    m = round(m, sig - 1)
    if abs(m) >= 10:
        m /= 10
        e += 1
    ms = f"{m:.{sig - 1}f}" if sig > 1 else f"{m:.0f}"
    return f"{ms} \\times 10^{{{e}}}"


def failure(x):
    """a failure bound, rounded up: two significant figures in plain decimals down to 0.001, else scientific."""
    if x >= 0.001:
        e = int(math.floor(math.log10(x)))
        d = max(1 - e, 3)
        return up(x, d)
    e = int(math.floor(math.log10(x)))
    m = math.ceil(x / 10 ** e * 10 - 1e-9) / 10
    if m >= 10:
        m /= 10
        e += 1
    return f"${m:.1f} \\times 10^{{{e}}}$"


def se2(se):
    """Standard error with two significant digits, and the number of decimals it supports."""
    d = max(0, 1 - int(math.floor(math.log10(se))))
    return f"{se:.{d}f}", d


def h(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def limit_game(n, tau, k=None):
    """r_infinity of Lemma 77 (lem:gn) with k = floor(n/2) members of weight two, and the bound of (A) in the limit game,
    with and without the hypothesis that every member with a positive gap has a gap of at least b."""
    k = n // 2 if k is None else k
    W = n + k
    psi = (h(n, tau) - h(n - k, tau)) / k
    pH = 2 * h(n, tau) / W
    F_inf = min(1.0, (psi - h(k, tau) / k) / (pH - h(k, tau) / k))
    L_bar = h(n, tau) * (k * abs(2 / W - 1 / n) + (n - k) * abs(1 / W - 1 / n))
    Pi_bar = (n - 1) * h(n, tau) - n * h(n - 1, tau)
    r_inf = F_inf * L_bar / (2 * Pi_bar)
    phi = lambda s: s * h(n, tau) / n - h(s, tau)
    b = min(phi(s) / (n - s) for s in range(1, n))
    c0 = tau / (2 * math.sqrt(2 * math.pi))
    kappa = lambda s: 2 / (math.sqrt(1 + tau / s) + math.sqrt(1 + tau / n))
    assert abs(b - c0 * kappa(1) / n) < 1e-12 and abs(Pi_bar - c0 * kappa(n - 1)) < 1e-12
    g_high = h(n, tau) * (2 / W - 1 / n)
    assert g_high >= b
    with_k = (n * b / Pi_bar) / (1 + 2 * (n - k) * b / L_bar)
    without = (n * b / Pi_bar) / (1 + 2 * n * b / L_bar)
    return dict(r_inf=r_inf, with_k=with_k, without=without, ratio=kappa(1) / kappa(n - 1))


THETA_TEX = {"1": "1", "3/4": "$3/4$", "1/2": "$1/2$", "1/4": "$1/4$", "0": "0"}


def tauf(t):
    return 0.0625 if t == "1/16" else 1.0


def frac(x):
    from fractions import Fraction
    return float(Fraction(x))


def sharpened(mac):
    """Theorems S and R, certified. Floors are truncated (rounded down) to two
    decimals, failure bounds are the certified upper ends rounded up, so every printed value is certified."""
    fixed = {(tauf(d["tau"]), d["n"], d["T"]): d for d in jsonl("tightness-pivot-sharpened/fixed.jsonl")}
    rand = {(tauf(d["tau"]), d["n"]): d for d in jsonl("tightness-pivot-sharpened/random.jsonl")}
    old = {(tauf(d["tau"]), d["n"], d["T"]): d for d in jsonl("tightness-pivot-certified/enclosures.jsonl")}
    assert len(fixed) == 36 and len(rand) == 12 and len(old) == 30
    assert all(d["certified"] for d in old.values()) and all(d["certified"] for d in rand.values())

    def best(key):
        """The printed cell: the rule's certified floor, or the earlier certified floor where it is higher."""
        d, o = fixed[key], old.get(key)
        new = frac(d["floor"]) if d.get("certified") else None
        oldf = o["floor_float"] if o else None
        if oldf is not None and (new is None or oldf > new):
            assert o["certified"] and frac(o["total_upper"]) <= 0.05
            return dict(src="old", gamma=o["gamma_float"], theta="1", rho=o["rho_float"], floor=oldf,
                        total=frac(o["total_upper"]))
        if new is None:
            return None
        assert frac(d["total_upper"]) <= 0.05
        return dict(src="new", gamma=frac(d["gamma"]), theta=d["theta"], rho=frac(d["rho"]), floor=new,
                    total=frac(d["total_upper"]))

    rows, n_floor, higher, lower, newcells, nonecells, kept = [], 0, 0, 0, [], 0, []
    for n in NS:
        for i, T in enumerate(TS):
            cells = [f"{n}" if i == 0 else "", count(T)]
            for tau in TAUS:
                key = (tau, n, T)
                b = best(key)
                d, o = fixed[key], old.get(key)
                if d.get("certified") and o:
                    if frac(d["floor"]) > o["floor_float"]:
                        higher += 1
                    else:
                        lower += 1
                if d.get("certified") and not o:
                    newcells.append((tau, n, T, frac(d["floor"])))
                if b is None:
                    nonecells += 1
                    cells += ["none", "", "", "none", "--"]
                    continue
                n_floor += 1
                mark = "$^\\dagger$" if b["src"] == "old" else ""
                if b["src"] == "old":
                    kept.append((key, b, d))
                cells += [near(b["gamma"], 3), THETA_TEX[b["theta"]], near(b["rho"], 2), down(b["floor"], 2) + mark,
                          failure(b["total"])]
            rows.append(" & ".join(cells) + " \\\\" + ("[2pt]" if i == 2 and n != NS[-1] else ""))
    mac("pvSTableRows", "\n".join(rows))
    mac("pvSCellsTotal", count(len(fixed)))
    mac("pvSCellsWithFloor", count(n_floor))
    mac("pvSCellsHigher", count(higher))
    mac("pvSCellsLower", count(lower))
    mac("pvSCellsNew", count(len(newcells)))
    mac("pvSCellsNone", count(nonecells))
    mac("pvSOldCells", count(len(old)))
    assert len(kept) == 1 and lower == 1
    (ktau, kn, kT), kb, kd = kept[0]
    mac("pvSKeptN", str(kn))
    mac("pvSKeptT", count(kT))
    mac("pvSKeptFloor", down(kb["floor"], 2))
    mac("pvSKeptGamma", near(kb["gamma"], 3))
    mac("pvSKeptTotal", failure(kb["total"]))
    mac("pvSKeptRuleFloor", down(frac(kd["floor"]), 2))
    mac("pvSKeptRuleGamma", near(frac(kd["gamma"]), 3))
    mac("pvSKeptRuleTheta", kd["theta"])
    for j, (tau, n, T, f) in enumerate(sorted(newcells, key=lambda x: x[1])):
        mac(f"pvSNewCell{'AB'[j]}N", str(n))
        mac(f"pvSNewCell{'AB'[j]}Floor", down(f, 2))
    rule_tot = [frac(d["total_upper"]) for d in fixed.values() if d.get("certified")]
    mac("pvSTotalLo", down(min(rule_tot), 3))
    mac("pvSTotalHi", up(max(rule_tot), 3))
    for tau in TAUS:
        a = TAUNAME[tau]
        for n in NS:
            b = best((tau, 8760, n)[::1] if False else (tau, n, 8760))
            mac(f"pvSFloor{a}{NAME[n]}", down(b["floor"], 2))
            mac(f"pvSOldFloor{a}{NAME[n]}", down(old[(tau, n, 8760)]["floor_float"], 2))
        f8 = [best((tau, n, 8760))["floor"] for n in NS]
        mac(f"pvSFloorLo{a}", down(min(f8), 2))
        mac(f"pvSFloorHi{a}", down(max(f8), 2))
        mac(f"pvFigSFloor{a}", " ".join(f"({n},{best((tau, n, 8760))['floor']:.4f})" for n in NS))

    rrows, uni_tot, gaps = [], [], []
    for tau in TAUS:
        a = TAUNAME[tau]
        for j, n in enumerate(NS):
            d = rand[(tau, n)]
            per = {p["k"]: p for p in d["per_k"]}
            k0, k1 = d["KK"]
            assert sorted(per) == list(range(k0, k1 + 1))
            fl = {k: frac(p["floor"]) for k, p in per.items()}
            uni = min(fl.values())
            assert abs(uni - d["uniform_floor_float"]) < 1e-12
            tot = frac(d["total_upper"])
            assert tot <= 0.05
            uni_tot.append(tot)
            gaps.append((down(fl[n // 2], 4), down(uni, 4), n, tau))
            pout = frac(d["p_out"])
            cells = [("$1/16$" if tau < 1 else "1") if j == 0 else "", str(n), f"{k0} to {k1}", up(pout, 4),
                     near(frac(d["gamma"]), 3), failure(tot), down(fl[k0], 2), down(fl[n // 2], 2), down(fl[k1], 2),
                     down(uni, 2)]
            rrows.append(" & ".join(cells) + " \\\\" + ("[2pt]" if j == len(NS) - 1 and tau < 1 else ""))
            mac(f"pvRUni{a}{NAME[n]}", down(uni, 2))
            mac(f"pvRMid{a}{NAME[n]}", down(fl[n // 2], 2))
            if n == 10:
                for k in range(k0, k1 + 1):
                    mac(f"pvRTen{a}K{WORDS.get(k, str(k)).capitalize()}", down(fl[k], 2))
                    mac(f"pvRTen{a}Theta{WORDS.get(k, str(k)).capitalize()}", per[k]["theta"])
        un = [min(frac(p["floor"]) for p in rand[(tau, n)]["per_k"]) for n in NS]
        mac(f"pvRUniLo{a}", down(min(un), 2))
        mac(f"pvRUniHi{a}", down(max(un), 2))
        mac(f"pvFigRFloor{a}", " ".join(f"({n},{u:.4f})" for n, u in zip(NS, un)))
    mac("pvRTableRows", "\n".join(rrows))
    mac("pvRCells", count(len(rand)))
    mac("pvRTotalLo", down(min(uni_tot), 3))
    mac("pvRTotalHi", up(max(uni_tot), 3))
    g = max(gaps, key=lambda x: float(x[0]) - float(x[1]))
    mac("pvRGapMax", down(float(g[0]) - float(g[1]), 2))
    mac("pvRPoutTen", up(frac(rand[(0.0625, 10)]["p_out"]), 4))

    run = json.loads((RES / "tightness-pivot-certified" / "enclosures.jsonl.run.json").read_text(encoding="utf-8"))
    run = run.get("run", run)
    mac("pvCertPrec", str(run["settings"]["precision_bits"]))
    mac("pvCertFlint", run["libraries"]["python-flint"])
    mac("pvCertVersion", str(run["version"]))
    assert run["settings"]["tail_tolerance"] == 1e-30 and run["settings"]["level"] == "1/20"
    mac("pvCertTailExp", "-30")
    old_tot = [frac(d["total_upper"]) for d in old.values()]
    mac("pvCertOldLo", down(min(old_tot), 4))
    mac("pvCertOldHi", up(max(old_tot), 3))

    def simlines(f):
        out = []
        for l in text(f).splitlines():
            m = re.search(r"reps=(\d+): exact r ([0-9.]+) \(([0-9.]+)\).*?cap certificate ([0-9.]+) \(([0-9.]+)\).*?"
                          r"T1 violations (\d+); T2 max difference ([0-9.e+-]+); T3 violations (\d+)", l)
            ev = re.search(r"event in (\d+) of (\d+); exact r at least the floor in (\d+) of (\d+)", l)
            kk = re.search(r"k in KK in (\d+)", l)
            out.append(dict(reps=int(m.group(1)), r=float(m.group(2)), cap=float(m.group(4)), t1=int(m.group(6)),
                            t2=float(m.group(7)), t3=int(m.group(8)), ev=int(ev.group(1)), above=int(ev.group(3)),
                            onev=int(ev.group(4)), inkk=int(kk.group(1)) if kk else None))
        return out
    sf, sr = simlines("tightness-pivot-sharpened/sim_fixed.txt"), simlines("tightness-pivot-sharpened/sim_random.txt")
    assert len(sf) == 6 and len(sr) == 2
    allg = sf + sr
    assert all(x["t1"] == 0 and x["t3"] == 0 for x in allg)
    mac("pvSimGames", count(sum(x["reps"] for x in allg)))
    mac("pvSimFixedGames", count(sum(x["reps"] for x in sf)))
    mac("pvSimFixedEvent", count(sum(x["ev"] for x in sf)))
    mac("pvSimFixedAbove", count(sum(x["above"] for x in sf)))
    mac("pvSimRandGames", count(sum(x["reps"] for x in sr)))
    mac("pvSimRandIn", count(sum(x["inkk"] for x in sr)))
    mac("pvSimRandEvent", count(sum(x["ev"] for x in sr)))
    mac("pvSimRandAbove", count(sum(x["above"] for x in sr)))
    assert sum(x["above"] for x in sr) == sum(x["inkk"] for x in sr) == sum(x["onev"] for x in sr)
    mac("pvSimTtwo", f"${sci(max(x['t2'] for x in allg), 1)}$")
    gl = [x["r"] - x["cap"] for x in allg]
    mac("pvSimCapGapLo", down(min(gl), 2))
    sim = text("tightness-pivot-certificate/simulated_n10.txt")
    for tau, a in ((0.0625, "A"), (1.0, "B")):
        line = next(l for l in sim.splitlines() if l.startswith(f"n=10 T=8760 tau={tau:.4f}"))
        mean = float(re.search(r"exact r \(linear program\) ([0-9.]+)", line).group(1))
        mac(f"pvSTenPct{a}", f"{100 * best((tau, 10, 8760))['floor'] / mean:.0f}")
    ses = json.loads((RES / "tightness-pivot-sharpened" / "fixed.jsonl.run.json").read_text(encoding="utf-8"))["sessions"]
    st = ses[-1]["settings"]
    b = st["fixed_budget"]
    mac("pvSBudGroups", f"{b['groups']:g}")
    mac("pvSBudRho", f"{b['rho']:g}")
    mac("pvSBudMembers", f"{b['members']:g}")
    mac("pvSBudRhoZero", f"{b['rho'] + b['members']:g}")
    mac("pvSSafety", f"{st['safety']:g}")
    mac("pvSExclude", f"{st['exclude']:g}")
    mac("pvSCondCap", f"{st['cond_cap']:g}")
    rr = text("tightness-pivot-sharpened/rerun-2026-11-23.txt")
    m = [int(x) for x in re.findall(r"(\d+) of \1 cells identical", rr)]
    assert m == [30, 36, 12] and "Differences: none." in rr
    mac("pvSRerunOld", count(m[0]))
    mac("pvSRerunFixed", count(m[1]))
    mac("pvSRerunRandom", count(m[2]))
    mac("pvSimCapGapHi", up(max(gl), 2))


def main():
    sys.path.insert(0, str(PAPER / "code"))
    import runmeta
    meta = runmeta.start(__file__, VERSION, settings={"reads": "records listed in the docstring", "draws": "none"})

    L = ["% certificates-data.tex -- generated by code/make_certificates_tex.py. Do not edit by hand.",
         "% The numbers of the floor with a moved anchor (prop:moved-anchor) and of the pivot floor (thm:pivot-floor).",
         "% Version 2: the pivot floor is Theorem S (thm:pivot-floor) and Theorem R (thm:pivot-random); the macros pvS*, pvR*",
         "% and pvC* print certified floors and failure bounds. The older macros pv* of the first table (computed, not",
         "% certified) are kept for the computational record."]

    def mac(name, value):
        L.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    table = {}
    for tau in TAUS:
        for d in jsonl(f"tightness-pivot-certificate/table_tau{'0.0625' if tau < 1 else '1'}.jsonl"):
            table[(tau, d["n"], d["T"])] = d
    assert len(table) == 36
    rows = []
    with_floor = []
    for n in NS:
        for i, T in enumerate(TS):
            cells = [f"{n}" if i == 0 else "", count(T)]
            for tau in TAUS:
                d = table[(tau, n, T)]
                full = d["full"]
                g = full.get("gamma") or 0.0
                if full.get("ok") and full.get("r", 0) > 0:
                    with_floor.append((tau, n, T, full["r"], full["fail_total"]))
                    cells += [near(g, 3), near(d["rho"], 2), down(full["r"], 2), failure(full["fail_total"])]
                elif g > 0:
                    cells += [near(g, 3), near(d["rho"], 2), "none", failure(full["fail_total"])]
                else:
                    cells += ["none", near(d["rho"], 2), "none", "--"]
            rows.append(" & ".join(cells) + " \\\\" + ("[2pt]" if i == 2 and n != NS[-1] else ""))
    mac("pvTableRows", "\n".join(rows))
    mac("pvCellsWithFloor", count(len(with_floor)))
    mac("pvCellsTotal", count(len(table)))
    tot = [w[4] for w in with_floor]
    mac("pvTotalLo", f"{min(tot):.2g}")
    mac("pvTotalHi", failure(max(tot)))
    for tau in TAUS:
        a = TAUNAME[tau]
        for n in NS:
            d = table[(tau, n, 8760)]
            mac(f"pvFloor{a}{NAME[n]}", down(d["r"], 2))
            mac(f"pvGamma{a}{NAME[n]}", near(d["full"]["gamma"], 2))
            mac(f"pvRho{a}{NAME[n]}", near(d["rho"], 2))
            mac(f"pvRhoMeans{a}{NAME[n]}", near(d["rho_means"], 2))
        f8 = [table[(tau, n, 8760)]["r"] for n in NS]
        mac(f"pvFloorLo{a}", down(min(f8), 2))
        mac(f"pvFloorHi{a}", down(max(f8), 2))
        f4 = [table[(tau, n, 4000)]["full"]["r"] for n in NS if table[(tau, n, 4000)]["full"].get("ok")]
        mac(f"pvFloorFourLo{a}", down(min(f4), 2))
        mac(f"pvFloorFourHi{a}", down(max(f4), 2))
    for n in NS:
        mac(f"pvTheta{NAME[n]}", f"{8760 / n ** 1.5:.0f}")
    gs = [table[(tau, n, 8760)]["part_i"]["gamma"] - table[(tau, n, 8760)]["full"]["gamma"] for tau in TAUS for n in NS]
    mac("pvSideLossLo", near(min(gs), 2))
    mac("pvSideLossHi", near(max(gs), 2))

    for tau in TAUS:
        a = TAUNAME[tau]
        mac(f"pvFigFloor{a}", " ".join(f"({n},{table[(tau, n, 8760)]['r']:.4f})" for n in NS))
        lim = [limit_game(n, tau) for n in range(10, 41)]
        mac(f"pvFigInf{a}", " ".join(f"({n},{x['r_inf']:.4f})" for n, x in zip(range(10, 41), lim)))

    truth = jsonl("tightness-usable-constants/truth.jsonl")
    cut = {(d["n"], d["T"], d["tau"], d["rep"]): d for d in jsonl("tightness-usable-constants/cut.jsonl")}
    assert len(truth) == 378 and len(cut) == 378
    mac("maVentures", count(len(truth)))
    for tau in TAUS:
        a = TAUNAME[tau]
        pts, means, cuts, ns_here = [], [], [], []
        for n in (10, 15, 20):
            rs = [d for d in truth if d["n"] == n and d["T"] == 8760 and d["tau"] == tau]
            if not rs:
                continue
            ns_here.append(n)
            r = [d["r"] for d in rs]
            rc = [cut[(d["n"], d["T"], d["tau"], d["rep"])]["r_cut"] for d in rs]
            se = statistics.stdev(r) / math.sqrt(len(r))
            pts += [f"({n - 0.9:.1f},{x:.4f})" for x in r]
            means.append(f"({n},{statistics.mean(r):.4f}) +- (0,{2 * se:.4f})")
            cuts.append(f"({n},{statistics.mean(rc):.4f})")
            sestr, dd = se2(se)
            mac(f"pvSimR{a}{NAME[n]}", near(statistics.mean(r), dd))
            mac(f"pvSimRse{a}{NAME[n]}", sestr)
            mac(f"pvSimReps{a}{NAME[n]}", count(len(r)))
            sec = statistics.stdev(rc) / math.sqrt(len(rc))
            sestr, dd = se2(sec)
            mac(f"maSimCut{a}{NAME[n]}", near(statistics.mean(rc), dd))
            mac(f"maSimCutse{a}{NAME[n]}", sestr)
        mac(f"pvFigSimPts{a}", " ".join(pts))
        mac(f"pvFigSimMean{a}", " ".join(means))
        mac(f"pvFigCut{a}", " ".join(cuts))

    cs = text("tightness-usable-constants/cut_summary.txt")
    m = re.search(r"relative to max iota: ([-0-9.e+]+)", cs)
    mac("maWorstSlack", f"${sci(float(m.group(1)), 1)}$")
    m = re.search(r"largest F_cut - F over the ventures: ([-0-9.e+]+)", cs)
    assert float(m.group(1)) < 0
    mac("maLargestGap", down(-float(m.group(1)), 3))
    at = text("tightness-usable-constants-recheck/a_thm2_prop4.txt")
    m = re.search(r"instances (\d+) \(general (\d+), market (\d+)\); Theorem 2 cases (\d+), of which with the "
                  r"k-hypothesis (\d+)", at)
    mac("maRecheckGames", count(m.group(1)))
    mac("maRecheckGeneral", count(m.group(2)))
    mac("maRecheckMarket", count(m.group(3)))
    mac("maRecheckCases", count(m.group(4)))
    mac("maRecheckKCases", count(m.group(5)))
    m = re.search(r"least F - F_b ([-0-9.e+]+)", at)
    least = float(m.group(1))
    e = int(math.floor(math.log10(abs(least))))
    mac("maRecheckLeast", f"${math.ceil(abs(least) / 10 ** e * 10 - 1e-9) / 10:.1f} \\times 10^{{{e}}}$")
    assert "stability failures of the constructed anchor or mix: Theorem 2 0" in at
    assert "LP violations (F below the certificate by more than 1e-7): Theorem 2 0" in at

    for tau in TAUS:
        a = TAUNAME[tau]
        x = limit_game(10, tau)
        mac(f"maLim{a}", near(x["with_k"], 3))
        mac(f"maLimInf{a}", near(x["r_inf"], 3))
        mac(f"maLimNoK{a}", near(x["without"], 3))
        mac(f"maLimRatio{a}", near(x["ratio"], 3))
        mac(f"maLimit{a}", near(2 / (1 + math.sqrt(1 + tau)), 3))
        x40 = limit_game(40, tau)
        mac(f"maLimForty{a}", near(x40["with_k"], 3))
        mac(f"maLimInfForty{a}", near(x40["r_inf"], 3))
        rec = next(d for d in truth if d["n"] == 10 and d["tau"] == tau)
        assert abs(rec["r_inf"] - x["r_inf"]) < 1e-9

    sim = text("tightness-pivot-certificate/simulated_n10.txt")
    for tau, a in ((0.0625, "A"), (1.0, "B")):
        line = next(l for l in sim.splitlines() if l.startswith(f"n=10 T=8760 tau={tau:.4f}"))
        reps = int(re.search(r"reps=(\d+)", line).group(1))
        mean, se, mn = map(float, re.search(r"exact r \(linear program\) ([0-9.]+) \(([0-9.]+)\) min ([0-9.]+)", line).groups())
        ev = re.search(r"event of the theorem in (\d+) of (\d+)", line).groups()
        assert ev[0] == ev[1]
        fl = table[(tau, 10, 8760)]["r"]
        mac(f"pvTenMean{a}", near(mean, 3))
        mac(f"pvTenSe{a}", near(se, 3))
        mac(f"pvTenMin{a}", near(mn, 3))
        mac(f"pvTenPct{a}", f"{100 * fl / mean:.0f}")
    mac("pvTenReps", count(reps))
    nev = sum(int(x) for x in re.findall(r"event of the theorem in (\d+) of", sim))
    mac("pvTenEvents", count(nev))
    mac("pvTenVentures", count(sum(int(x) for x in re.findall(r"reps=(\d+)", sim))))

    loss = text("tightness-pivot-certificate/loss_product_step.txt")
    pct = []
    for bnd, simv in re.findall(r"T log M of the bound ([-0-9.]+); simulated T log E exp\(-lam U\) ([-0-9.]+)", loss):
        pct.append(100 * (1 - float(bnd) / float(simv)))
    mkts = {int(x.replace(",", "")) for x in re.findall(r"([0-9,]+) markets, seed", loss)}
    assert len(mkts) == 1
    mac("pvLossMarkets", f"{mkts.pop() / 1e6:.0f} million")
    mac("pvLossLo", f"{min(pct):.0f}")
    mac("pvLossHi", f"{max(pct):.0f}")

    mq = text("tightness-pivot-certificate-recheck/my_quad_summary.txt")
    m = re.search(r"cells: (\d+)\s+largest \|T dlogM\| over all sizes and cells: ([0-9.e+-]+)", mq)
    mac("pvQuadCells", count(m.group(1)))
    mac("pvQuadMaxDiff", f"${sci(float(m.group(2)), 2)}$")
    margins = [float(x) for x in re.findall(r"\| ([0-9.]+)\s*$", mq, re.M)]
    mac("pvQuadMarginLo", near(min(margins), 2))
    mac("pvQuadMarginHi", near(max(margins), 1))

    for fname, n in (("k_scan.jsonl", 10), ("k_scan_n20.jsonl", 20)):
        ks = [d for d in jsonl(f"tightness-pivot-certificate-recheck/{fname}") if d["n"] == n]
        none = [d["k"] for d in ks if d["floor"] is None]
        have = [d for d in ks if d["floor"] is not None]
        mac(f"pvKscanFloorLo{NAME[n]}", down(min(d["floor"] for d in have), 2))
        mac(f"pvKscanFloorHi{NAME[n]}", down(max(d["floor"] for d in have), 2))
        runs, start = [], None
        for k in sorted(none):
            if start is None or k != prev + 1:
                if start is not None:
                    runs.append((start, prev))
                start = k
            prev = k
        if start is not None:
            runs.append((start, prev))
        kmax = max(d["k"] for d in ks)
        words = []
        for s, e in runs:
            if s == e:
                words.append(f"$k = {s}$")
            elif e == kmax:
                words.append(f"$k \\ge {s}$")
            else:
                words.append(f"$k = {s}$ to ${e}$" if e > s + 1 else f"$k = {s}$ and ${e}$")
        mac(f"pvKscanNone{NAME[n]}", " and ".join(words))

    fine = [l for l in text("tightness-pivot-certificate/check_finer_grid.txt").splitlines() if l.strip()]
    assert all("at most 0.05: True" in l for l in fine)
    mac("pvFinerCells", count(len(fine)))
    m = re.search(r"(\d+) pairs \(n, j\), (\d+) <= n <= (\d+)", text("tightness-pivot-certificate-recheck/lemma3_cov.txt"))
    mac("pvCovNlo", m.group(2))
    mac("pvCovNhi", m.group(3))
    pt = text("tightness-pivot-certificate-recheck/prop1_test.txt")
    ok_g = int(re.search(r"\('general', 'ok'\) (\d+)", pt).group(1))
    ok_t = int(re.search(r"\('twosided', 'ok'\) (\d+)", pt).group(1))
    mac("pvPropTests", count(ok_g + ok_t))
    mac("pvPropTestsGeneral", count(ok_g))
    mac("pvPropTestsMarket", count(ok_t))

    cmp_path = RES / "tightness-pivot-certificate" / "rerun-2026-11-22" / "compare.json"
    cmpd = json.loads(cmp_path.read_text(encoding="utf-8"))
    mac("pvRerunCells", count(cmpd["cells_compared"]))
    mac("pvRerunFloorsEqual", count(cmpd["floors_equal_printed"]))
    mac("pvRerunMaxFloorDiff", f"${sci(cmpd['max_abs_floor_diff'], 1)}$" if cmpd["max_abs_floor_diff"] > 0 else "0")

    sharpened(mac)

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    record = runmeta.finish(meta, outputs=[str(OUT.relative_to(PAPER))])
    runmeta.write_json(RES / "tightness-pivot-certificate" / "certificates_tex.run.json", {"run": runmeta.public(record)})
    print(f"wrote {OUT} ({len(L) - 3} macros)")


if __name__ == "__main__":
    main()
