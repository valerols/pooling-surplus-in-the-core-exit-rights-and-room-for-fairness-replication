"""Write theory/headroom-data.tex, the numbers that Appendix E.2 (app:exact:more) prints after Proposition
Proposition 66 (prop:headroom-lower), the lower bound on the headroom of the pivotal room.

  python code/make_headroom_tex.py        (from paper1a, or from anywhere)

What it computes. It reads the saved record of code/checks/headroom_lower_bound.py and formats, rounding each value
once from its full value in the record:
  - the constant K_2 = int_0^inf Lambda(y)^2 dy of the normal loss function Lambda(y) = phi(y) - y Phi(-y), the
    coefficient (2 pi)^(1/4) (K_2/2)^(1/2) of the asymptotic bound (rounded down, so that the printed bound stays a
    lower bound) and the coefficient 8 sqrt(2 pi) K_2 of the window (computed, two quadratures that agree);
  - the explicit probability bound of the proposition at noise variance one, two needs levels in equal shares and
    x = 1: its largest value over the grid of the record with the guaranteed ratio H^-/Pi there, the smallest
    membership at which it is positive, and the sizes at which it is vacuous (computed, not certified);
  - the exact small games (check K1): the number of instances, the number in which the binding collection is a
    co-partition that refines the divide, and the number in which the least headroom equals the bound of the blocks
    (computed);
  - the local search over partitions (check K5): the smallest and largest mean of Gamma^-/Pi times sqrt(theta) and the
    range of memberships (computed lower bounds, few replicates);
  - the simulated games of check K4 at n = 100, theta = 4: the share of games in the event of the proposition, with
    its Wilson interval, and Phi(-1) (estimated).
No simulation is run and no seed is drawn here.

Reads:  results/headroom-lower-bound/checks.json (master seed 20261202, written by code/checks/headroom_lower_bound.py)
Writes: theory/headroom-data.tex
It runs in under a second.
"""
import json
import math
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
RES = PAPER / "results"
OUT = PAPER / "theory" / "headroom-data.tex"


def count(x):
    return f"{int(x):,}".replace(",", "{,}")


def down(x, d):
    return f"{math.floor(x * 10 ** d + 1e-12) / 10 ** d:.{d}f}"


def near(x, d):
    return f"{x:.{d}f}"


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


def main():
    rec = json.loads((RES / "headroom-lower-bound" / "checks.json").read_text(encoding="utf-8"))
    assert rec["master_seed"] == 20261202
    m = {}

    k2 = rec["K2"]["constants"]["J2_mpmath"]
    assert abs(k2 - rec["K2"]["constants"]["J2"]) < 1e-12
    m["hrKtwo"] = near(k2, 6)
    m["hrConst"] = down((2 * math.pi) ** 0.25 * math.sqrt(k2 / 2), 4)
    m["hrWindow"] = near(8 * math.sqrt(2 * math.pi) * k2, 3)

    ex = [e for e in rec["K2"]["examples"] if e["tau"] == 1.0 and e["x"] == 1.0]
    assert all(e["t"] * 2 == e["n"] for e in ex)
    best = max(ex, key=lambda e: e["prob_lower"])
    m["hrProbBest"] = near(best["prob_lower"], 3)
    m["hrProbBestN"] = power(best["n"])
    m["hrProbBestTheta"] = power(best["theta"])
    m["hrRatioBest"] = sci(best["Hminus_over_Pi_lower"], 2)
    pos = [e for e in ex if e["prob_lower"] > 0]
    m["hrProbFirstN"] = count(min(e["n"] for e in pos))
    nmin = min(e["n"] for e in ex)
    assert all(e["prob_lower"] <= 0 for e in ex if e["n"] == nmin)
    m["hrVacN"] = count(nmin)
    thmin = min(e["theta"] for e in ex)
    assert all(e["prob_lower"] <= 0 for e in ex if e["theta"] == thmin)
    m["hrVacTheta"] = count(thmin)
    m["hrNmax"] = power(max(e["n"] for e in ex))
    m["hrThetaMax"] = power(max(e["theta"] for e in ex))

    s = rec["K1"]["summary"]
    inst = s["instances"]
    m["hrKoneInst"] = count(inst)
    m["hrKoneCopart"] = count(round(s["share_binding_copartition_refining_divide"] * inst))
    m["hrKoneEqual"] = count(round(s["share_min_Hminus_equals_Gamma"] * inst))
    assert s["share_equality_given_copartition"] == 1.0
    ns = sorted({i["n"] for i in rec["K1"]["instances"]})
    m["hrKoneNmin"], m["hrKoneNmax"] = str(ns[0]), str(ns[-1])

    k5 = rec["K5"]
    vals = [e["times_sqrt_theta"] for e in k5]
    m["hrKfiveLo"] = near(min(vals), 2)
    m["hrKfiveHi"] = near(max(vals), 2)
    m["hrKfiveNmin"] = str(min(e["n"] for e in k5))
    m["hrKfiveNmax"] = str(max(e["n"] for e in k5))

    k4 = [e for e in rec["K4"] if e["n"] == 100 and e["theta"] == 4.0]
    assert len(k4) == 1
    e = k4[0]
    m["hrKfourN"] = str(e["n"])
    m["hrKfourTheta"] = str(int(e["theta"]))
    m["hrKfourGames"] = count(e["reps"])
    m["hrKfourShare"] = near(e["share_event"], 2)
    m["hrKfourLo"], m["hrKfourHi"] = near(e["wilson95"][0], 2), near(e["wilson95"][1], 2)
    m["hrPhiMinusOne"] = near(e["Phi_minus_1"], 3)

    lines = ["% generated by code/make_headroom_tex.py from results/headroom-lower-bound/checks.json "
             "(code/checks/headroom_lower_bound.py, master seed 20261202); do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    with open(OUT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    for k, v in m.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
