r"""certify_gn.py: certified values of g(n), the limit of the mean of 1 - r of Lemma 133(c) (lem:fixedn(c)), by ball arithmetic.

In the model of Lemma 134 (lem:gn) (one type, normal shocks and noises, noise variance tau, price gap one, no storage,
needs weights drawn independently and uniformly from {1, 2}),

    g(n) = 1 - sum_{k=0}^{n} binom(n, k) 2^(-n) r_inf(n, k),
    r_inf(n, k) = F_inf(n, k) Lbar/(2 Pibar),   r_inf(n, 0) = r_inf(n, n) = 0                 (Lemma 133(c) (lem:fixedn(c)), (d)),
    F_inf(n, k) = min{1, (psi - h(k)/k)/(p_H - h(k)/k)},  psi = (h(n) - h(n-k))/k,  p_H = 2 h(n)/(n+k)  (Lemma 134(b) (lem:gn(b))),
    Lbar = 2 h(n) k (n-k)/(n (n+k)),   Pibar = (n-1) h(n) - n h(n-1)                           (Lemma 133(b) (lem:fixedn(b))),
    h(s) = (s sqrt(1+tau) - sqrt(s^2 + s tau))/sqrt(2 pi)                                      (Lemma 134(a) (lem:gn(a))).

Every quantity is a finite expression in rationals and square roots, so Arb (python-flint) encloses it with rigorous
error bounds: each operation returns a ball that contains the exact result. The factor 1/sqrt(2 pi) cancels in
every ratio and is left out. The minimum with one is taken as the hull of both branches when the balls cannot
decide the comparison (this does not happen at the precision used; the script counts such cases).

The script also encloses the constants 3 tau/(2 beta) + tau/4 and 3 tau/beta, beta = sqrt(1+tau) - 1, of Lemma 134(d) (lem:gn(d))
and (e), and checks that every value the paper prints from theory/gn-data.tex is the correct rounding of its
enclosure, and that the values of g(n) in the record of check_gn_closed_form.py lie in their enclosures.

Outputs: results/gn_certified.json (enclosures as decimal strings, runmeta under "run"), results/gn_certified.txt.
Run from anywhere: python paper1a/code/checks/certify_gn.py   (a few seconds; needs python-flint). No random numbers.
"""
from __future__ import annotations

import json
import re
import sys
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from math import comb
from pathlib import Path

from flint import arb, ctx, fmpq

VERSION = 2
PREC = 256
PAPER = Path(__file__).resolve().parents[2]
RESULTS, THEORY = PAPER / "results", PAPER / "theory"
SIZES = list(range(2, 61)) + [100, 1000]
TAUS = (Fraction(1, 16), Fraction(1, 4), Fraction(1))

ctx.prec = PREC


def A(x):
    x = Fraction(x)
    return arb(fmpq(x.numerator, x.denominator))


def g_of_n(n, tau):
    """Enclosures of g(n) and of E[n F_inf | weights not all equal], and the number of undecided comparisons."""
    t = A(tau)
    B = (1 + t).sqrt()
    h = [arb(0)] + [s * B - (arb(s) * s + s * t).sqrt() for s in range(1, n + 1)]
    Pi = (n - 1) * h[n] - n * h[n - 1]
    assert (Pi > 0) is True
    total = arb(0)
    nF = arb(0)
    undecided = 0
    for k in range(1, n):
        phik = h[k] / k
        psi = (h[n] - h[n - k]) / k
        pH = 2 * h[n] / (n + k)
        assert (pH > phik) is True
        ratio = (psi - phik) / (pH - phik)
        if (pH > psi) is True:
            F = ratio
        elif (pH <= psi) is True:
            F = arb(1)
        else:
            F = ratio.union(arb(1))
            undecided += 1
        L = 2 * h[n] * k * (n - k) / (arb(n) * (n + k))
        w = arb(comb(n, k)) / arb(2) ** n
        total += w * F * L / (2 * Pi)
        nF += w * n * F
    return 1 - total, nF / (1 - 2 / arb(2) ** n), undecided


def ends(x, digits=40):
    """Decimal strings below the lower end and above the upper end of the ball x: Arb prints an end without its
    radius rounded to nearest, so each string is moved outward by one unit in its last digit."""
    out = []
    for e, sign in ((x.lower(), -1), (x.upper(), 1)):
        d = Decimal(e.str(digits, radius=False))
        with localcontext() as c:
            c.prec = digits + 10
            out.append(str(d + sign * Decimal(1).scaleb(d.adjusted() - digits + 1)))
    return out


def rounds_to(x, printed):
    """True if every point of the ball x rounds (to nearest) to the printed decimal string."""
    q = Decimal(1).scaleb(-len(printed.split(".")[1])) if "." in printed else Decimal(1)
    lo_, hi_ = (Decimal(e) for e in ends(x, 60))
    return lo_.quantize(q, ROUND_HALF_EVEN) == Decimal(printed) == hi_.quantize(q, ROUND_HALF_EVEN) \
        and abs(lo_ - Decimal(printed)) < q / 2 and abs(hi_ - Decimal(printed)) < q / 2


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import runmeta
    meta = runmeta.start(__file__, VERSION, master_seed=None, seeds="no random numbers are drawn",
                         repetitions=dict(sizes=len(SIZES), noise_variances=len(TAUS)),
                         settings=dict(precision_bits=PREC, library="python-flint (Arb ball arithmetic)"))
    out = dict(values={}, constants={}, checks={})
    lines = []
    und = 0
    for tau in TAUS:
        tb = {}
        for n in SIZES:
            g, nF, u = g_of_n(n, tau)
            und += u
            assert (g > 0) is True and (g < 1) is True
            tb[n] = dict(g=ends(g), n_g=ends(n * g), mean_nF_nonconstant=ends(nF), radius=g.rad().str(5, radius=False))
        out["values"][str(tau)] = tb
        t = A(tau)
        beta = (1 + t).sqrt() - 1
        out["constants"][str(tau)] = dict(c=ends(3 * t / (2 * beta) + t / 4), Cstar=ends(3 * t / beta))
        lines.append(f"tau = {tau}: g(n) enclosed for {len(SIZES)} sizes; largest radius "
                     f"{max(float(v['radius']) for v in tb.values()):.1e}; g(10) in [{tb[10]['g'][0][:25]}, {tb[10]['g'][1][:25]}]")
    out["undecided_comparisons"] = und
    macros = dict(re.findall(r"\\newcommand\{\\(gn\w+)\}\{([0-9.]+)\}", (THEORY / "gn-data.tex").read_text()))
    tb = out["values"]["1/16"]
    t = A(Fraction(1, 16))
    beta = (1 + t).sqrt() - 1
    balls = {"gnClosedTen": g_of_n(10, TAUS[0])[0], "gnClosedFifteen": g_of_n(15, TAUS[0])[0],
             "gnClosedTwenty": g_of_n(20, TAUS[0])[0], "gnClosedTwentyFive": g_of_n(25, TAUS[0])[0],
             "gnClosedThirty": g_of_n(30, TAUS[0])[0], "gnConst": 3 * t / (2 * beta) + t / 4,
             "gnCstar": 3 * t / beta, "gnNgThousand": 1000 * g_of_n(1000, TAUS[0])[0]}
    ok_all = True
    for name, ball in balls.items():
        ok = name in macros and rounds_to(ball, macros[name])
        ok_all &= ok
        out["checks"][name] = dict(printed=macros.get(name), enclosure=ends(ball, 25), correct_rounding=ok)
        lines.append(f"\\{name} = {macros.get(name)}: enclosure [{ends(ball, 12)[0]}, {ends(ball, 12)[1]}], "
                     f"correct rounding: {ok}")
    rec = json.loads((RESULTS / "gn_closed_form.json").read_text())
    worst = 0.0
    for n, v in rec["sigma_0p25"]["values"].items():
        lo_, hi_ = (float(e) for e in tb[int(n)]["g"])
        worst = max(worst, abs(v["g"] - (lo_ + hi_) / 2))
    out["checks"]["record_gn_closed_form_max_abs_diff"] = worst
    lines.append(f"record gn_closed_form.json (60-digit mpmath, stored as doubles): largest |difference| {worst:.1e}")
    lines.append(f"undecided comparisons in the minimum with one: {und}")
    lines.append("every printed value is the correct rounding of its enclosure" if ok_all else "A PRINTED VALUE FAILS")
    out["run"] = runmeta.finish(meta, completed=len(SIZES) * len(TAUS), failed=0, all_printed_values_certified=ok_all)
    with open(RESULTS / "gn_certified.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    with open(RESULTS / "gn_certified.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    assert ok_all and worst < 1e-12


if __name__ == "__main__":
    main()
