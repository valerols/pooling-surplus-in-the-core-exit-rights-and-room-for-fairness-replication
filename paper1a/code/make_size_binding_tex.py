"""Write theory/size-binding-data.tex, the numbers printed with part (e) of Proposition 62 (prop:size-bound-large) (which
coalition attains the bound U_s over blocs of at most s members), in its example of Appendix E.5.4 (app:size-bound) and in its
entry of Part II of the README of the replication package (Appendix R2.6 (app:comp:theory)).

  python code/make_size_binding_tex.py        (from paper1a, or from anywhere)

What it computes. It reads the saved record of code/checks/size_restricted_binding.py and the independent check's recheck,
and formats, rounding each value once from its full value in the record:
  - Part A (certified, exact rational arithmetic): the first game of the example, with its surplus, needs-based
    target, caps, bound U_1 and the bound over need-sorted coalitions, and the counts of the random and symmetric
    small games;
  - Part B (estimated): the shares of simulated games whose attaining coalition is need-sorted, the rows of the table,
    and the counts of the checks of the parametric form and of the exchange bounds;
  - Part C (estimated): the share of games in which the neediest member attains U_1, and the explicit bound of the
    single-member theorem along T = n^(3/2) (computed from its closed form);
  - Part D (computed and estimated): kappa_2, the variance bound sigma_min^2 and the simulated moments of one market;
  - the recheck's recheck (estimated): the largest two-sample z-score against the record.
No simulation is run and no seed is drawn here.

Reads:  results/size-restricted-binding/size_restricted_binding.json (master seed 20261207,
        code/checks/size_restricted_binding.py), results/size-restricted-binding-recheck/recheck.json
Writes: theory/size-binding-data.tex
It runs in under a second.
"""
import json
import math
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "size-binding-data.tex"


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def near(x, d):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def sci(x, k=2):
    e = int(math.floor(math.log10(abs(x))))
    mant = round(x / 10 ** e, k - 1)
    if abs(mant) >= 10:
        mant, e = mant / 10, e + 1
    return f"{mant:.{k - 1}f} \\times 10^{{{e}}}"


def tfrac(s):
    """An exact rational from the record, as LaTeX."""
    f = Fraction(s)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def decade(s):
    e = round(math.log10(float(s)))
    return f"10^{{{e}}}"


def main():
    rec = json.loads((RES / "size-restricted-binding" / "size_restricted_binding.json").read_text(encoding="utf-8"))
    assert rec["master_seed"] == 20261207
    rc = json.loads((RES / "size-restricted-binding-recheck" / "recheck.json").read_text(encoding="utf-8"))
    m = {}

    ex = rec["A_exact"]["A1_examples"][0]
    assert ex["s"] == 1 and ex["weights"] == [4, 3, 2, 1]
    V = Fraction(ex["V"])
    p = [Fraction(x) for x in ex["target"]]
    M = [Fraction(x) for x in ex["member_caps"]]
    w = ex["weights"]
    assert sum(p) == V and all(p[i] == V * w[i] / sum(w) for i in range(4))
    over = [i for i in range(4) if p[i] > M[i]]
    assert over == [0, 1]
    U = min(M[i] / p[i] for i in over)
    assert U == Fraction(ex["U_s"]) and ex["attaining"] == [[1]] and ex["attaining_sorted"] == [False]
    Usort = Fraction(ex["U_s_over_sorted"])
    assert Usort == M[0] / p[0] and Usort / U == Fraction(ex["ratio_sorted_over_U"])
    r1 = rc["R1_examples"][0]
    assert Fraction(r1["U_s"]) == U and Fraction(r1["U_s_sort"]) == Usort
    m["sbExV"] = tfrac(V)
    for i, nm in enumerate("ABCD"):
        m[f"sbExP{nm}"] = tfrac(p[i])
        m[f"sbExM{nm}"] = tfrac(M[i])
        m[f"sbExVminus{nm}"] = tfrac(V - M[i])
    z = ex["positions"]
    assert all(len(zi) == 2 for zi in z)
    m["sbExPositions"] = ", ".join(f"$z_{i + 1} = ({zi[0]}, {zi[1]})$" for i, zi in enumerate(z))
    m["sbExWeights"] = "(" + ", ".join(str(x) for x in w) + ")"
    for t, nm in enumerate(["One", "Two"]):
        sup = sum(max(zi[t], 0) for zi in z)
        dem = sum(max(-zi[t], 0) for zi in z)
        m[f"sbExSupply{nm}"] = count(sup)
        m[f"sbExDemand{nm}"] = count(dem)
    assert V == sum(min(sum(max(zi[t], 0) for zi in z), sum(max(-zi[t], 0) for zi in z)) for t in range(2))
    m["sbExU"] = tfrac(U)
    m["sbExUsort"] = tfrac(Usort)
    m["sbExRatio"] = tfrac(Usort / U)
    a2 = rec["A_exact"]["A2_random_games"]
    m["sbAcases"] = count(a2["cases"])
    m["sbAbelow"] = count(a2["with_U_below_one"])
    m["sbAneeds"] = count(a2["needs_cases_below_one"])
    m["sbAunsorted"] = count(a2["needs_cases_all_attaining_unsorted"])
    assert a2["parametric_violations"] == a2["attaining_set_violations"] == a2["exchange_violations"] == 0
    assert a2["above_U_not_detected"] == 0
    a3 = rec["A_exact"]["A3_symmetric_games"]
    m["sbSymCases"] = count(a3["cases"])
    m["sbSymAttaining"] = count(a3["attaining_coalitions"])
    assert a3["unsorted_attaining"] == 0

    cells = rec["B_enumerated_benchmark"]["cells"]
    m["sbBcells"] = count(len(cells))
    pairs = sum(c["games"] for c in cells)
    m["sbBpairs"] = count(pairs)
    m["sbBmaxPhi"] = sci(max(c["max_phi_over_V"] for c in cells), 2)
    m["sbBmaxExchange"] = near(max(c["max_exchange_change_over_x_s"] for c in cells), 2)
    assert all(c["games_inside_exchange_event"] == c["games"] for c in cells)
    assert all(c["gap_bound_violations"] == 0 and c["ratio_bound_violations"] == 0 for c in cells)
    m["sbBapplicable"] = count(sum(c["ratio_bound_applicable"] for c in cells))
    shown = [(10, "two levels, half of weight 2", 3.0), (10, "two levels, half of weight 2", 30.0),
             (10, "two levels, three quarters of weight 2", 3.0), (10, "two levels, three quarters of weight 2", 30.0),
             (10, "three levels 3, 2, 1", 3.0), (10, "three levels 3, 2, 1", 30.0),
             (10, "equally spaced between 1 and 2", 3.0), (10, "equally spaced between 1 and 2", 30.0),
             (10, "equally spaced between 1 and 2", 300.0), (12, "two levels, half of weight 2", 30.0),
             (12, "two levels, three quarters of weight 2", 30.0), (12, "equally spaced between 1 and 2", 30.0)]
    label = {"two levels, half of weight 2": "two levels, half of weight 2",
             "two levels, three quarters of weight 2": "two levels, three quarters of weight 2",
             "three levels 3, 2, 1": "three levels 3, 2, 1",
             "equally spaced between 1 and 2": "equally spaced in $[1, 2]$"}
    rows = []
    for n, prof, th in shown:
        cs = {c["s"]: c for c in cells if c["n"] == n and c["profile"] == prof and c["theta"] == th}
        half = n // 2
        assert set(cs) >= {1, 2, 3, half}
        assert all(cs[s]["games_with_U_below_one"] == cs[s]["games"] for s in (1, 2, 3, half))
        sh = [f"{cs[s]['binder_need_sorted']}/{cs[s]['games']}" for s in (1, 2, 3, half)]
        c = cs[half]
        if c["mean_Usorted_over_U"] == 1:
            ratio = "1"
        else:
            se = c["se_Usorted_over_U"]
            d = max(3, -int(math.floor(math.log10(se))) + 1)
            ratio = f"{near(c['mean_Usorted_over_U'], d)} ({near(se, d)})"
        rows.append(" & ".join([str(n), label[prof], str(int(th))] + sh + [ratio]) + r" \\")
    m["sbPartBRows"] = "\n".join(rows)
    lv = [c for c in cells if c["n"] == 10 and c["theta"] == 30.0 and c["profile"] != "equally spaced between 1 and 2"]
    by_s = {}
    for c in lv:
        by_s.setdefault(c["s"], [0, 0])
        by_s[c["s"]][0] += c["binder_need_sorted"]
        by_s[c["s"]][1] += c["games"]
    m["sbLevelsMin"] = count(min(v[0] for v in by_s.values()))
    m["sbLevelsGames"] = count(next(iter(by_s.values()))[1])

    cc = rec["C_single_member"]["cells"]
    laws = ["T = 0.05 n^2", "T = 0.5 n^2", "T = 5 n^2", "T = 3 n^1.5"]
    lawtex = {"T = 0.05 n^2": "$T = 0.05\\,n^2$", "T = 0.5 n^2": "$T = 0.5\\,n^2$", "T = 5 n^2": "$T = 5\\,n^2$",
              "T = 3 n^1.5": "$T = 3\\,n^{3/2}$"}
    ns = sorted({c["n"] for c in cc})
    rows = []
    for law in laws:
        cs = {c["n"]: c for c in cc if c["markets"] == law}
        rows.append(" & ".join([lawtex[law]] + [f"{cs[n]['neediest_member_attains']}/{cs[n]['games']}" for n in ns])
                    + r" \\")
    m["sbPartCRows"] = "\n".join(rows)
    m["sbPartCHead"] = " & ".join(f"$n = {n}$" for n in ns)
    grid = rec["C_single_member"]["bound_along_T_equal_n_to_1p5"]
    one = [g for g in grid if g["bound"] >= 1.0]
    below = [g for g in grid if g["bound"] < 0.5]
    m["sbBoundOneMax"] = decade(max(float(g["n"]) for g in one))
    first_half = min(below, key=lambda g: float(g["n"]))
    assert first_half["n"] == rec["C_single_member"]["first_decade_with_bound_below_half"]
    m["sbBoundHalfN"] = decade(first_half["n"])
    m["sbBoundHalfVal"] = near(first_half["bound"], 3)
    m["sbBoundMax"] = decade(max(float(g["n"]) for g in grid))
    m["sbBoundMaxVal"] = near(min(g["bound"] for g in grid), 2)
    t3 = {c["n"]: c for c in cc if c["markets"] == "T = 3 n^1.5"}
    m["sbRatioFirst"] = near(t3[ns[0]]["mean_Usorted_over_U"], 3)
    m["sbRatioFirstSe"] = near(t3[ns[0]]["se_Usorted_over_U"], 3)
    m["sbRatioLast"] = near(t3[ns[-1]]["mean_Usorted_over_U"], 3)
    m["sbRatioLastSe"] = near(t3[ns[-1]]["se_Usorted_over_U"], 3)
    m["sbCnFirst"], m["sbCnLast"] = str(ns[0]), str(ns[-1])

    D = rec["D_constants_and_moments"]
    k2 = [c for c in D["constants"]][0]
    m["sbKappaTwo"] = near(k2["kappa2"], 7)
    one_tau = [c for c in D["constants"] if c["tau"] == 1.0][0]
    m["sbSigmaMinSq"] = near(one_tau["sigma_min_sq"], 5)
    d1 = D["D1_cap_differences"]
    assert all(e["lower_bound_holds"] and e["upper_bound_holds"] for e in d1)
    ratios = [e["variance_estimate"] / e["proved_lower_bound"] for e in d1]
    m["sbDvarRatioLo"] = count(100 * math.floor(min(ratios) / 100))
    m["sbDvarRatioHi"] = count(100 * math.ceil(max(ratios) / 100))
    v1 = [e["variance_estimate"] for e in d1 if e["tau"] == 1.0]
    m["sbDvarLo"], m["sbDvarHi"] = near(min(v1), 2), near(max(v1), 2)
    m["sbDmarkets"] = count(d1[0]["markets"])
    d3 = D["D3_limit_game"]
    assert d3["enumeration"]["unsorted_attaining"] == 0 and d3["lower_bound_u_s"]["violations"] == 0
    m["sbDlimitAttaining"] = count(d3["enumeration"]["attaining_coalitions"])
    m["sbDlowerCases"] = count(d3["lower_bound_u_s"]["cases"])
    m["sbDlowerSmallest"] = near(d3["lower_bound_u_s"]["smallest_Ubar_over_u"], 2)

    def z_pooled(x1, n1, x2, n2):
        pp = (x1 + x2) / (n1 + n2)
        return abs(x1 / n1 - x2 / n2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))

    zs = []
    prof = {"equally spaced 1..2": "equally spaced between 1 and 2"}
    for e in rc["R8_partB_cells"]:
        for s_, frac_ in e["need_sorted_share"].items():
            x, n_ = (int(v) for v in frac_.split("/"))
            c = [c for c in cells if c["n"] == 10 and c["theta"] == e["theta"] and c["s"] == int(s_)
                 and c["profile"] == prof.get(e["weights"], e["weights"])]
            assert len(c) == 1
            zs.append(z_pooled(x, n_, c[0]["binder_need_sorted"], c[0]["games"]))
    for e in rc["R7_partC_cells"]:
        c = [c for c in cc if c["n"] == e["n"] and c["T"] == e["T"]]
        assert len(c) == 1
        zs.append(z_pooled(e["neediest_attains"], e["games"], c[0]["neediest_member_attains"], c[0]["games"]))
    m["sbRecheckZ"] = near(max(zs), 1)
    m["sbRecheckCells"] = str(len(zs))

    lines = ["% generated by code/make_size_binding_tex.py from results/size-restricted-binding/size_restricted_binding.json "
             "(code/checks/size_restricted_binding.py, master seed 20261207) and "
             "results/size-restricted-binding-recheck/recheck.json; do not edit"]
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
