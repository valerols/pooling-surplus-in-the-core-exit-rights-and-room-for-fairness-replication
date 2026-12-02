"""Independent check of a working note: recompute the failure bound q of every cell from the stored moment
enclosures, by my own arithmetic (mpmath interval arithmetic, 60 digits), not by pivotfloor_certify.py.

For each cell: q_up = sum_j binom(n, j) (1 + U_j)^T + (1 + U_two)^T + k (1 + U_K)^T + (n - k)(1 + U_K')^T, with U the
stored upper end of M - 1 (a 30-digit decimal), each U widened upward by 1e-29 because the stored strings are
rounded to nearest, not upward. Compares with the stored total_upper and with 1/20, and checks that the summary's
six-decimal 'rounded up' value is at least the widened total. No random numbers. Output: recompute_totals.txt."""
import json
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path

import mpmath as mp

mp.mp.dps = 60
iv = mp.iv
iv.dps = 60
P = Path(__file__).resolve().parents[2]
enc = [json.loads(l) for l in (P / "results/tightness-pivot-certified/enclosures.jsonl").read_text().splitlines() if l.strip()]
lines = ["Recomputed failure bounds from the stored enclosures (interval arithmetic, 60 digits; upper ends widened by",
         "1e-29). Columns: cell, recomputed upper bound, stored total_upper, (recomputed - stored)/stored, <= 0.05,",
         "six-decimal value printed in the note's table >= recomputed bound.", ""]
note = (P / "a working note").read_text()
bad = 0
worst = 0
for e in enc:
    n, T, k = e["n"], e["T"], e["k"]
    W = Fraction(1, 10 ** 29)

    def up(d):
        u = iv.mpf(d["M_minus_1"][1]) + iv.mpf("1e-29")
        return (1 + u) ** T

    tot = iv.mpf(0)
    for js, d in e["groups"].items():
        tot += comb(n, int(js)) * up(d)
    tot += up(e["two"]) + k * up(e["member_K"]) + (n - k) * up(e["member_Kc"])
    hi = mp.mpf(tot.b.a)
    stored = mp.mpf(e["total_upper"])
    rel = (hi - stored) / stored
    printed = Decimal(e["total_upper"]).quantize(Decimal("1e-6"), rounding="ROUND_CEILING")
    okp = mp.mpf(str(printed)) >= hi
    ok = hi <= mp.mpf(1) / 20
    bad += (not ok) + (not okp) + (rel > 1e-25)
    worst = max(worst, abs(rel))
    lines.append(f"tau={e['tau']:>4} n={n:>2} T={T:>4}: {mp.nstr(hi, 20)}  stored {e['total_upper'][:22]}  "
                 f"rel {mp.nstr(rel, 2)}  <=0.05 {ok}  printed {printed} >= bound {okp}")
lines += ["", f"largest |relative difference| {mp.nstr(worst, 2)}; failures (recomputed above stored, above 0.05, or above the printed value): {bad}"]
(Path(__file__).resolve().parent / "recompute_totals.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines[-8:]))
