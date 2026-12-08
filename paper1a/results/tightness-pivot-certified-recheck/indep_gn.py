"""Independent check of a working note, Section 6: an independent evaluation of g(n).

g(n) = 1 - sum_{k=1}^{n-1} binom(n, k) 2^-n F_inf(n, k) Lbar(n, k)/(2 Pibar(n)) from Lemmas 133 (lem:fixedn) and Lemma 134 (lem:gn) of
the paper (theory/a-exact-ext.tex), written from the lemma, not from certify_gn.py: h(s) keeps its factor
1/sqrt(2 pi), F_inf = min(1, ratio) is taken as written, and Lbar is computed as h(n) sum_i |w_i/W - 1/n| by summing
over the n members (not from the simplified 2k(n - k)/(n(n + k))). Arithmetic: mpmath at 80 significant digits
(computed, not certified; the agreement with the enclosures is a test of both). Also the constants of Lemma 134(d) (lem:gn(d)), (e)
and the rounding of the eight macros of theory/gn-data.tex, and the 8-decimal table of the note. No random numbers.
Output: indep_gn.txt."""
import json
import re
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_FLOOR
from pathlib import Path

import mpmath as mp

mp.mp.dps = 80
P = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "indep_gn.txt"


def g(n, tau):
    tau = mp.mpf(tau)
    h = lambda s: (s * mp.sqrt(1 + tau) - mp.sqrt(s * s + s * tau)) / mp.sqrt(2 * mp.pi) if s > 0 else mp.mpf(0)
    Pibar = (n - 1) * h(n) - n * h(n - 1)
    Er = mp.mpf(0)
    for k in range(1, n):
        psi = (h(n) - h(n - k)) / k
        pH = 2 * h(n) / (n + k)
        F = min(mp.mpf(1), (psi - h(k) / k) / (pH - h(k) / k))
        W = 2 * k + (n - k)
        Lbar = h(n) * (k * abs(mp.mpf(2) / W - mp.mpf(1) / n) + (n - k) * abs(mp.mpf(1) / W - mp.mpf(1) / n))
        Er += mp.binomial(n, k) / mp.mpf(2) ** n * F * Lbar / (2 * Pibar)
    return 1 - Er


rec = json.loads((P / "results/gn_certified.json").read_text())
lines = ["Independent mpmath (80 digits) evaluation of g(n) from Lemma lem:gn, against the enclosures of gn_certified.json.",
         "Columns: tau, n, g(n) here (25 digits), inside the stored ends widened by 1e-38 relative (the stored ends are",
         "40-digit decimals rounded to nearest, not outward; see the independent check, finding on decimal strings), |here - stored|.", ""]
bad = 0
for tau, key in ((mp.mpf(1) / 16, "1/16"), (mp.mpf(1) / 4, "1/4"), (mp.mpf(1), "1")):
    for n in (2, 3, 4, 5, 6, 10, 15, 20, 25, 30, 40, 60, 100, 1000):
        v = g(n, tau)
        lo, hi = (mp.mpf(e) for e in rec["values"][key][str(n)]["g"])
        ins = lo - abs(v) * mp.mpf(10) ** -38 <= v <= hi + abs(v) * mp.mpf(10) ** -38
        bad += not ins
        lines.append(f"tau={key:>4} n={n:>4} g={mp.nstr(v, 25)} inside {ins}  |diff| {mp.nstr(abs(v - (lo + hi) / 2), 3)}")
tau = mp.mpf(1) / 16
beta = mp.sqrt(1 + tau) - 1
note_tab = {4: "0.64177917", 5: "0.53213695", 6: "0.44836385", 10: "0.27208396", 15: "0.18655695", 20: "0.14291353",
            25: "0.11588335", 30: "0.09745153", 40: "0.07392935"}
lines.append("")
for n, s in note_tab.items():
    v = Decimal(mp.nstr(g(n, tau), 40))
    tr = str(v.quantize(Decimal("1e-8"), ROUND_FLOOR))
    rn = str(v.quantize(Decimal("1e-8"), ROUND_HALF_EVEN))
    lines.append(f"note's table n={n}: printed {s}; truncated {tr}; rounded {rn}; "
                 f"{'agrees' if s in (tr, rn) else 'DIFFERS'}{'' if tr == rn else ' (truncation and rounding differ here)'}")
macros = dict(re.findall(r"\\newcommand\{\\(gn\w+)\}\{([0-9.]+)\}", (P / "theory/gn-data.tex").read_text()))
vals = {"gnClosedTen": g(10, tau), "gnClosedFifteen": g(15, tau), "gnClosedTwenty": g(20, tau),
        "gnClosedTwentyFive": g(25, tau), "gnClosedThirty": g(30, tau), "gnConst": 3 * tau / (2 * beta) + tau / 4,
        "gnCstar": 3 * tau / beta, "gnNgThousand": 1000 * g(1000, tau)}
lines.append("")
for name, v in vals.items():
    pr = macros[name]
    q = Decimal(1).scaleb(-len(pr.split(".")[1]))
    d = Decimal(mp.nstr(v, 40))
    ok = str(d.quantize(q, ROUND_HALF_EVEN)) == pr
    margin = abs(d - Decimal(pr)) - q / 2
    bad += not ok
    lines.append(f"\\{name} = {pr}: value {mp.nstr(v, 15)}; correct rounding {ok}; distance to a rounding boundary {-margin:.2e}")
lines += ["", f"failures: {bad}"]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines))
