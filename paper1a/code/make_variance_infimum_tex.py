"""Write theory/variance-infimum-data.tex, the numbers of part (d) of Proposition 33 (prop:variances-sharp) (where the infimum
that defines theta_var sits, a computer-assisted proof) and of its entry in the computational record of Part II
(Appendix R2.6 (app:comp:theory)).

  python code/make_variance_infimum_tex.py        (from paper1a, or from anywhere)

What it computes. It reads the saved records and formats, rounding each value once from the record, these numbers:
  - certified, from results/variance-infimum/certificate.json (code/checks/certify_variance_infimum.py, ball
    arithmetic): the enclosures of m_crit = J_1/(2 J_2 ln 2) and K_crit, rounded outward; the ratio K0 of the staircase,
    its number of intervals and the grid of its end points; the symmetric interval with the largest half-width and the
    variance ratio of the equal-mass law at its ends; the list of the twelve intervals CORNERS; the three upper bounds
    on theta_var/theta_low for equal masses (rounded up), with their half-widths a, variance ratios and overlaps r; the
    precision, the cut points, the tolerance of the integrals, the counts of certified integrals and cells, the
    largest number of cells of one interval, the controls and the run time;
  - computed, from results/types-extensions/checks.json (code/checks/types_extensions_checks.py, check E1, floating
    point): the boundary of the intervals [lo, hi] for which the two-point law keeps the infimum at r = 1, as rows of a
    table, and the grid of overlaps;
  - certified and exact, from results/types-extensions-recheck/recheck.json (the independent recheck of the cold
    recheck): its cut points and the upper bound at a = 0.81.
No computation is run and no seed is drawn here.

Reads:  results/variance-infimum/certificate.json, results/types-extensions/checks.json,
        results/types-extensions-recheck/recheck.json
Writes: theory/variance-infimum-data.tex
It runs in under a second.
"""
import json
import math
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
CERT = PAPER / "results" / "variance-infimum" / "certificate.json"
CHECKS = PAPER / "results" / "types-extensions" / "checks.json"
RECHECK = PAPER / "results" / "types-extensions-recheck" / "recheck.json"
OUT = PAPER / "theory" / "variance-infimum-data.tex"


def ball(s):
    """The end points of an Arb ball printed as '[mid +/- rad]', as exact decimals."""
    body = s.strip()[1:-1]
    mid, rad = body.split("+/-")
    mid, rad = Decimal(mid.strip()), Decimal(rad.strip())
    return mid - rad, mid + rad


def down(x, d):
    return str(x.quantize(Decimal(1).scaleb(-d), rounding=ROUND_FLOOR))


def up(x, d):
    return str(x.quantize(Decimal(1).scaleb(-d), rounding=ROUND_CEILING))


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def frac(s):
    """A fraction of the record as LaTeX text, 9/10 -> 9/10, 10 -> 10."""
    q = Fraction(s)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def decimal_of(s):
    q = Fraction(s)
    return format(float(q), "g")


def main():
    cert = json.loads(CERT.read_text(encoding="utf-8"))
    checks = json.loads(CHECKS.read_text(encoding="utf-8"))
    recheck = json.loads(RECHECK.read_text(encoding="utf-8"))

    assert cert["seed"] is None and cert["precision_bits"] == 64
    m_lo, m_hi = ball(cert["m_crit"][0])[0], ball(cert["m_crit"][1])[1]
    k_lo, k_hi = ball(cert["K_crit"][0])[0], ball(cert["K_crit"][1])[1]
    j1_lo, j1_hi = ball(cert["J1"][0])[0], ball(cert["J1"][1])[1]
    j2_lo, j2_hi = ball(cert["J2"][0])[0], ball(cert["J2"][1])[1]
    ratio = cert["ratio"]
    assert ratio["all_certified"] and ratio["certified"] == ratio["intervals"] == ratio["steps"] and not ratio["failures"]
    sym = [c for c in cert["symmetric"] if c["certified"]]
    assert len(sym) == len(cert["symmetric"])
    widest = max(sym, key=lambda c: Fraction(c["a"]))
    a_w = Fraction(widest["a"])
    assert Fraction(widest["lo"]) == 1 - a_w and Fraction(widest["hi"]) == 1 + a_w
    corners = cert["corners"]
    assert len(corners) == 12 and all(c["certified"] for c in corners)
    off = cert["off"]
    assert len(off) == 3 and all(o["below_one"] for o in off)
    assert cert["controls_all_refused"] and all(not c["certified"] for c in cert["controls"])
    cells = [c["cells"] for c in sym + corners]
    largest_m = Decimal(repr(ratio["largest_m"]))

    m = {}
    m["vinfKzero"] = format(ratio["K0"], "g")
    m["vinfSteps"] = str(ratio["intervals"])
    m["vinfGrid"] = count(65536)
    m["vinfLargestM"] = str(largest_m.quantize(Decimal("0.00001")))
    m["vinfMcritLo"] = down(m_lo, 6)
    m["vinfMcritHi"] = up(m_hi, 6)
    m["vinfKcritLo"] = down(k_lo, 5)
    m["vinfKcritHi"] = up(k_hi, 5)
    m["vinfJoneLo"] = down(j1_lo, 8)
    m["vinfJoneHi"] = up(j1_hi, 8)
    m["vinfJtwoLo"] = down(j2_lo, 8)
    m["vinfJtwoHi"] = up(j2_hi, 8)
    m["vinfSymA"] = frac(widest["a"])
    m["vinfSymLo"] = frac(widest["lo"])
    m["vinfSymHi"] = frac(widest["hi"])
    m["vinfSymRatio"] = frac(str((1 + a_w) / (1 - a_w)))
    m["vinfSymCount"] = str(len(sym))
    m["vinfSymList"] = ", ".join(frac(c["a"]) for c in sym)
    m["vinfCornerCount"] = str(len(corners))
    m["vinfCornerList"] = ", \\allowbreak ".join(f"[{frac(c['lo'])}, {frac(c['hi'])}]" for c in corners)
    words = ["One", "Two", "Three"]
    for w, o in zip(words, off):
        m["vinfOffA" + w] = decimal_of(o["a"])
        m["vinfOffRatio" + w] = format(round(o["variance_ratio"], 2), "g") if o["variance_ratio"] < 10 else (
            format(round(o["variance_ratio"], 1), "g"))
        m["vinfOffR" + w] = frac(str(Fraction(o["r"])))
        m["vinfOffBound" + w] = up(ball(o["ratio_upper"])[1], 5)
    m["vinfBits"] = str(cert["precision_bits"])
    m["vinfEps"] = cert["EPS"]
    m["vinfY"] = str(cert["Y"])
    m["vinfTolExp"] = str(int(round(math.log10(cert["integral_tolerance"]))))
    m["vinfIntegrals"] = count(cert["certified_integrals"])
    m["vinfCells"] = count(cert["cells_total"])
    m["vinfCellsMin"] = str(min(cells))
    m["vinfCellsMax"] = str(max(cells))
    m["vinfControls"] = str(len(cert["controls"]))
    m["vinfComparisons"] = str(len(cert["formula_comparison"]))
    assert all(c["overlap"] for c in cert["formula_comparison"])
    m["vinfSeconds"] = str(int(round(cert["seconds"])))

    e1 = checks["E1"]
    m["vinfEoneOverlaps"] = str(e1["overlaps"])
    rows = []
    for b in e1["boundary"]:
        r = b["binding_r"]
        where = "$r \\to 0$" if r == 0 else f"{r:.2f}"
        rows.append(f"{b['lo']:g} & {b['hi_boundary']:.3f} & {b['variance_ratio']:.2f} & {b['m_at_boundary']:.4f} & {where}")
    m["vinfBoundaryRows"] = " \\\\ ".join(rows) + " \\\\"

    r1, r2, r3 = recheck["R1"], recheck["R2"], recheck["R3"]
    assert r1["m_crit_in_2_001638_2_001640"] and r1["K_crit_in_5_83518_5_83519"]
    assert r2["below_0_99038"] and r3["shape_ok"] and r3["covers_5_29_to_1"] and r3["intervals"] == ratio["intervals"]
    m["vinfRecheckEps"] = r1["EPS"]
    m["vinfRecheckY"] = str(r1["Y"])
    m["vinfRecheckBound"] = up(ball(r2["ratio_upper"])[1], 5)

    lines = ["% generated by code/make_variance_infimum_tex.py from results/variance-infimum/certificate.json "
             "(code/checks/certify_variance_infimum.py, certified, no seed), results/types-extensions/checks.json "
             "(check E1, computed) and results/types-extensions-recheck/recheck.json; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    for k, v in m.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
