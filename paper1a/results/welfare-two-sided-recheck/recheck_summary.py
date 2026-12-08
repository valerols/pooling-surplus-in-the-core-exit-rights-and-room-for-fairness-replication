"""Independent check, part 3: tables from ventures_recheck.jsonl (no new computation, no random draws).

Run after recheck_ventures.py:  python recheck_summary.py
"""
import json
import math
from collections import defaultdict

import numpy as np

from recheck_common import consts

R = [json.loads(l) for l in open("ventures_recheck.jsonl")]
INCLASS = ("two-equal", "two-skew", "three", "random", "near-omega")
lines = []


def say(s=""):
    lines.append(s)
    print(s)


say("Realised ventures, all groups enumerated. Profiles inside the class: %s. 'one-needy' is reported apart." % ", ".join(INCLASS))
say("least = least payoff of any best anchor over T*vbar (minimum over members and over the set of best anchors);")
say("dev = largest |r_i - x*_i|/(T*vbar) over members and over the set of best anchors; conv = records in which some")
say("best anchor pays a member less than 1e-6 of T*vbar; F1 = records with F = 1 (no anchor set computed).")
say("")
say("%3s %6s %6s | %5s %5s | %4s %4s %7s %7s %7s | %9s %9s" % ("n", "theta", "tau", "delta", "eta", "F1", "conv", "least", "least", "dev", "nshare/c", "nshare/c"))
say("%3s %6s %6s | %5s %5s | %4s %4s %7s %7s %7s | %9s %9s" % ("", "", "", "max", "max", "", "", "min", "median", "max", "min", "max"))
cells = defaultdict(list)
for r in R:
    cells[(r["n"], r["tau"], r["theta"])].append(r)
summary = []
for key in sorted(cells):
    n, tau, theta = key
    rs = [r for r in cells[key] if r["profile"] in INCLASS]
    C = consts(n, tau)
    F1 = sum(1 for r in rs if "rmin" not in r)
    an = [r for r in rs if "rmin" in r]
    least = [r["least_over_vbar"] for r in an]
    dev = [r["max_dev_from_market"] / C["vbar"] for r in an]
    conv = sum(1 for x in least if x < 1e-6)
    ratio = [r["n_share_market"] / r["const_market"] for r in rs]
    row = dict(n=n, theta=theta, tau=tau, delta_max=max(r["delta"] for r in rs), eta_max=max(r["eta"] for r in rs),
               F_is_one=F1, at_convention=conv, least_min=min(least) if least else None,
               least_median=float(np.median(least)) if least else None, dev_max=max(dev) if dev else None,
               ratio_market_min=min(ratio), ratio_market_max=max(ratio), records=len(rs))
    summary.append(row)
    f = lambda x: "   -   " if x is None else "%7.3f" % x
    say("%3d %6d %6.3g | %5.3f %5.3f | %4d %4d %s %s %s | %9.3f %9.3f" % (n, theta, tau, row["delta_max"], row["eta_max"], F1, conv,
        f(row["least_min"]), f(row["least_median"]), f(row["dev_max"]), row["ratio_market_min"], row["ratio_market_max"]))
say("")
say("Starved members (some best anchor pays less than 1e-6 of T*vbar), by profile and n:")
st = defaultdict(lambda: [0, 0, 0])
for r in R:
    if "rmin" in r:
        k = (r["profile"], r["n"])
        st[k][0] += 1
        if r["least_over_vbar"] < 1e-6:
            st[k][1] += 1
            i = int(np.argmin(r["rmin"]))
            st[k][2] += int(r["w"][i] >= max(r["w"]) - 1e-12)
for k in sorted(st):
    if st[k][1]:
        say("  %-10s n=%2d: %d of %d records, the starved member has the largest weight in %d" % (k[0], k[1], st[k][1], st[k][0], st[k][2]))
say("")
say("Two needs levels: n x share from the extreme best anchors over the constant of Result C (records with no anchor at the convention)")
for key in sorted(cells):
    n, tau, theta = key
    for prof in ("two-equal", "two-skew"):
        rs = [r for r in cells[key] if r["profile"] == prof and r.get("n_share_anchor_min") and r.get("anchors_at_convention") == 0]
        if rs:
            lo = min(r["n_share_anchor_min"] / r["const_anchor_C"] for r in rs)
            hi = max(r["n_share_anchor_max"] / r["const_anchor_C"] for r in rs)
            say("  n=%2d theta=%5d tau=%-5.3g %-9s: %.3f to %.3f over %d ventures" % (n, theta, tau, prof, lo, hi, len(rs)))
say("")
say("Constants. With omega and MAD_* set to each record's own values, c_B = (tau/(2 beta)) MAD/(8 ln omega) and")
say("C_B = (tau/beta) 8 omega (1 - 1/omega)/MAD^2; n x share from the market split against them (the thresholds n_B, theta_B")
say("of Result B(d) are not met at these sizes, so this is a report, not a test):")
below = above = 0
worst_lo, worst_hi = math.inf, 0.0
a2viol = 0
for r in R:
    C = consts(r["n"], r["tau"])
    cB = (r["tau"] / (2 * C["beta"])) * r["MAD"] / (8 * math.log(r["omega"]))
    CB = (r["tau"] / C["beta"]) * 8 * r["omega"] * (1 - 1 / r["omega"]) / r["MAD"] ** 2
    below += r["n_share_market"] < cB
    above += r["n_share_market"] > CB
    worst_lo = min(worst_lo, r["n_share_market"] / cB)
    worst_hi = max(worst_hi, r["n_share_market"] / CB)
say("  records below c_B: %d, above C_B: %d of %d; least n x share / c_B = %.2f, largest n x share / C_B = %.4f"
    % (below, above, len(R), worst_lo, worst_hi))
open("ventures_recheck_tables.txt", "w").write("\n".join(lines) + "\n")
json.dump(summary, open("ventures_recheck_tables.json", "w"), indent=1)

say("")
say("Constants of the upper bound: C of prop:welfare-cost against C_B of Result B(d), and the largest eta each allows")
say("(eta_old = min{1, 2 a_2, 2 a_2 MAD_*}; eta_new = a_2 min{1, (1 - 1/omega)/(3 omega), MAD_*^2/(4 omega)}, which is what")
say("Step 4 of the note uses with vbar >= 2 a_2; theta thresholds scale like eta^-2):")
rows = []
for tau in (1.0 / 16, 0.25, 1.0, 4.0):
    for omega, madstar in ((2.0, 1.0 / 3), (3.0, 0.5), (5.0, 0.2), (1.2, 0.05)):
        B = math.sqrt(1 + tau); beta = B - 1
        a1 = math.sqrt((1 + tau) / (2 * math.pi)); a2 = beta / (4 * math.sqrt(2 * math.pi))
        C_old = 2 * tau * omega ** 5 * (a1 + 0.5) ** 4 / (math.sqrt(2 * math.pi) * a2 ** 5 * madstar ** 2)
        C_B = (tau / beta) * 8 * omega * (1 - 1 / omega) / madstar ** 2
        c_B = (tau / (2 * beta)) * madstar / (8 * math.log(omega))
        C_gamma = 16 * (tau / (2 * math.sqrt(2 * math.pi))) * omega ** 2 / (a2 * madstar ** 2)
        e_old = min(1.0, 2 * a2, 2 * a2 * madstar)
        e_new = a2 * min(1.0, (1 - 1 / omega) / (3 * omega), madstar ** 2 / (4 * omega))
        rows.append(dict(tau=tau, omega=omega, MAD_star=madstar, C_old=C_old, C_B=C_B, c_B=c_B, C_gamma=C_gamma,
                         eta_old=e_old, eta_new=e_new, theta_ratio=(e_old / e_new) ** 2))
        say("  tau=%-6.4g omega=%-3g MAD_*=%-5.3g: C=%.3g  C_B=%.4g  c_B=%.4g  C_gamma=%.4g  eta_old=%.3g eta_new=%.3g  theta ratio=%.3g"
            % (tau, omega, madstar, C_old, C_B, c_B, C_gamma, e_old, e_new, (e_old / e_new) ** 2))
open("ventures_recheck_tables.txt", "w").write("\n".join(lines) + "\n")
json.dump(rows, open("constants_recheck.json", "w"), indent=1)
