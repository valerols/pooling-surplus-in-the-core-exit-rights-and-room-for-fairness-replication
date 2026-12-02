r"""certify_constants.py: the constants of parts (a) to (d) of Proposition 57 (prop:approach-plateau-order), certified in
ball arithmetic (Arb through python-flint, 256 bits).

Every constant is a closed-form expression in square roots, e, pi, the normal distribution function at 1 and powers
of integers. Each is enclosed in a ball. Each claim "X < c" or "X > c" is decided on the ball, so a printed True is a
certified inequality. The claims are the ones the proof uses, with the numbers the paper prints: an upper bound is
printed rounded up, a lower bound rounded down, and a value printed as an equality ("= 3.2534") is certified to round
to the printed digits. make_plateau_tex.py refuses to write the paper's macros unless every claim here is True and
each macro equals the number certified here.

A second engine, mpmath at 60 digits, recomputes every constant, and the script checks that each mpmath value lies in
the Arb ball (widened by 1e-40). This guards against a mistyped formula in one engine, not against a mistake that both
share: the formulas are those of the proof, Steps 4 to 11.

No randomness. Run from the repository root:  python paper1a/results/plateau-order/certify_constants.py
Writes certify.txt and certify.json beside this file. Seconds.
"""
import json
import platform
from pathlib import Path

import flint
import mpmath as mp
from flint import arb, ctx

ctx.prec = 256
mp.mp.dps = 60
HERE = Path(__file__).resolve().parent
LAM_A, LAM_D = "2.95", "4.9"


class E:
    """One formula, written once, evaluated in either engine."""

    def __init__(self, kind):
        self.arb = kind == "arb"

    def num(self, s):
        return arb(s) if self.arb else mp.mpf(s)

    def rat(self, p, q=1):
        return arb(p) / arb(q) if self.arb else mp.mpf(p) / mp.mpf(q)

    def sqrt(self, x):
        return x.sqrt() if self.arb else mp.sqrt(x)

    def exp(self, x):
        return x.exp() if self.arb else mp.exp(x)

    def log(self, x):
        return x.log() if self.arb else mp.log(x)

    def erf(self, x):
        return x.erf() if self.arb else mp.erf(x)

    def pi(self):
        return arb.pi() if self.arb else mp.pi

    def pw(self, x, p, q=1):
        return x ** self.rat(p, q)


def constants(e):
    """Every constant of parts (a) to (d), by the formulas of the proof. Returns a dict name -> value."""
    c = {}
    pi, one, two = e.pi(), e.rat(1), e.rat(2)
    sq2pi = e.sqrt(2 * pi)
    g0 = two / e.sqrt(e.exp(one))
    s2 = e.sqrt(two / (3 * pi))

    def bracket(cc, lam0, q):
        mu = lam0 * lam0 / (2 * cc) - g0
        x = mu * e.sqrt(e.rat(q))
        return lam0 + (cc / (lam0 * e.sqrt(e.rat(q)))) * e.exp(-x) * (1 + 2 / x), mu

    lamA = e.num(LAM_A)
    KA, muA = bracket(two, lamA, 2)
    c.update(gamma0=g0, s2=s2, mu_A=muA, K_A=KA, two_sqrt_gamma0=2 * e.sqrt(g0), A_limit=2 * e.sqrt(g0) * s2)
    g = lambda lam: 1 - e.pw(lam, 3, 2) - e.pw(1 - lam, 3, 2)
    c0 = e.rat(8) / (3 * pi * e.sqrt(two))
    g13 = g(e.rat(1, 3))
    pair = e.sqrt(c0 * g13) * e.pw(e.rat(1, 2), 3, 4) / sq2pi
    band = e.sqrt(e.rat(1, 8))
    gband = g(e.rat(1, 2) - band)

    def code_bound(q):
        delta2 = c0 * gband * e.pw(e.rat(q, 2), 3, 2)
        mN = (1 - 1 / e.exp(one)) * e.sqrt(e.rat(q, 8) - e.log(two)) - 1 / sq2pi
        return e.sqrt(delta2 / 2) * mN

    def explicit(q):
        if q % 2 == 1:
            return explicit(q - 1)
        p = pair * e.pw(e.rat(q), 3, 4)
        if q >= 36:
            cb = code_bound(q)
            if e.arb:
                return p.max(cb)
            return max(p, cb)
        return p

    c.update(c0=c0, g_third=g13, pair=pair, pair_over_sqrt34=pair / e.sqrt(e.rat(34)), g_band=gband)
    c["ratio_36"] = code_bound(36) / e.pw(e.rat(36), 5, 4)
    c["code_words_36"] = e.exp(e.rat(36, 8)) / 2
    L40 = e.log(e.rat(40))
    c["lemma_N40"] = 40 * L40 / (1 + L40) ** 2 - 2 * pi
    c["ratio_36_odd"] = c["ratio_36"] * e.pw(e.rat(36, 37), 5, 4)
    c["ratios"] = {q: explicit(q) / e.pw(e.rat(q), 5, 4) for q in range(4, 2001)}
    sig = e.num("0.360")
    c["B_asym_at_0.360"] = sig * e.sqrt(c0 * e.pw(two, -3, 2) * g(e.rat(1, 2) - sig))
    Phi1 = (1 + e.erf(one / e.sqrt(two))) / 2
    R1 = 6 * (e.rat(1, 2) + e.exp(e.rat(1, 2)) * Phi1 - 1 - 1 / sq2pi - e.rat(1, 4)) / e.sqrt(two / pi)
    cR = (1 + e.sqrt) ** 2
    lamD = e.num(LAM_D)
    KD, muD = bracket(cR, lamD, 2)
    c.update(R_1=R1, c_R=cR, mu_D=muD, K_D=KD, threshold_D=lamD * lamD * (3 * pi / 2) / (R1 * cR),
             sqrt_4_3=e.sqrt(e.rat(4, 3)), sqrt_2pi=sq2pi)
    return c


def main():
    L, out = [], dict(claims={}, printed={})
    a, m = constants(E("arb")), constants(E("mp"))
    ra, rm = a.pop("ratios"), m.pop("ratios")

    def val(name, x, digits=14):
        out[name] = dict(mid=float(x.mid()), rad=float(x.rad()), ball=x.str(digits))
        L.append(f"{name} = {x.str(digits)}")

    def claim(name, ok):
        out["claims"][name] = bool(ok)
        L.append(f"  claim {name}: {bool(ok)}")

    def below(macro, x, printed, what):
        out["printed"][macro] = printed
        claim(f"{what} < {printed}  (\\{macro})", x < arb(printed))

    def above(macro, x, printed, what):
        out["printed"][macro] = printed
        claim(f"{what} > {printed}  (\\{macro})", x > arb(printed))

    def shown(macro, x, printed, what):
        out["printed"][macro] = printed
        half = arb(10) ** (-len(printed.split(".")[1])) / 2
        claim(f"|{what} - {printed}| < half a unit of the last digit  (\\{macro})", abs(x - arb(printed)) < half)

    L.append(f"certify_constants.py (parts (a) to (d)); python-flint {flint.__version__}, mpmath {mp.__version__}, "
             f"Python {platform.python_version()}, precision {ctx.prec} bits.")
    for k in a:
        val(k, a[k])
    slack = arb("1e-40")
    inside = all((a[k] - arb(mp.nstr(m[k], 55))).abs_upper() < slack for k in a) and \
        all((ra[q] - arb(mp.nstr(rm[q], 55))).abs_upper() < slack for q in ra)
    claim("every mpmath value (60 digits) lies within 1e-40 of the midpoint of its Arb ball", inside)

    L.append("Part (a).")
    shown("plGammaZero", a["gamma0"], "1.2131", "c_e = 2/sqrt(e)")
    above("plMuA", a["mu_A"], "0.9625", "mu = 2.95^2/4 - c_e")
    shown("plKAval", a["K_A"], "3.2534", "B(2, 2.95, 2)")
    below("plKA", a["K_A"], "3.26", "B(2, 2.95, 2)")
    below("plA", arb("3.26") * a["s2"], "1.51", "3.26 sqrt(2/(3 pi))")
    below("plTwoSqrtGamma", a["two_sqrt_gamma0"], "2.203", "2 sqrt(c_e)")
    below("plAlim", a["A_limit"], "1.015", "2 sqrt(c_e) sqrt(2/(3 pi))")
    claim("mu > 0 at lambda_0 = 2.95, c = 2", a["mu_A"] > 0)

    L.append("Part (b).")
    shown("plCzero", a["c0"], "0.60021", "c_0 = 8/(3 pi sqrt 2)")
    shown("plGthird", a["g_third"], "0.26322", "varpi(1/3)")
    above("plPair", a["pair"], "0.09428", "sqrt(c_0 varpi(1/3)) 2^(-3/4)/sqrt(2 pi)")
    above("plBeven", a["pair_over_sqrt34"], "0.01616", "the pair constant / sqrt(34)")
    above("plGband", a["g_band"], "0.15537", "varpi(1/2 - 8^(-1/2))")
    claim("N L/(1 + L)^2 >= 2 pi at N = 40, L = ln 40 (Step 6(ii))", a["lemma_N40"] > 0)
    claim("e^(36/8)/2 > 45, so the code has at least 46 words at q = 36", a["code_words_36"] > 45)
    above("plBlarge", a["ratio_36"], "0.01785", "the code bound / q^(5/4) at q = 36")
    claim("at q = 36 the code bound exceeds the pair bound", a["ratio_36"] > a["pair"] * arb(36) ** (arb(3) / 4) / arb(36) ** (arb(5) / 4))
    above("plBoddlarge", a["ratio_36_odd"], "0.01725", "the same times (36/37)^(5/4)")
    lo = min(ra, key=lambda q: float(ra[q].mid()))
    val("smallest explicit bound / q^(5/4) over 4 <= q <= 2000 (at q = %d)" % lo, ra[lo])
    above("plBoddsmall", ra[lo], "0.01559", "the smallest explicit bound / q^(5/4), 4 <= q <= 2000")
    claim("explicit bound / q^(5/4) > 0.01559 for every 4 <= q <= 2000 (each ball)", all(ra[q] > arb("0.01559") for q in ra))
    claim("explicit bound / q^(5/4) > 0.015 for every 4 <= q <= 2000 (each ball)  (\\plB)", all(ra[q] > arb("0.015") for q in ra))
    out["printed"]["plB"] = "0.015"
    ev = [q for q in range(36, 2001, 2)]
    claim("check: the code bound / q^(5/4) increases along even q, 36 <= q <= 2000",
          all(ra[q2] > ra[q1] for q1, q2 in zip(ev, ev[1:])))
    out["printed"]["plBasymS"] = "0.360"
    above("plBasym", a["B_asym_at_0.360"], "0.064", "varsigma sqrt(c_0 2^(-3/2) varpi(1/2 - varsigma)) at varsigma = 0.360")

    L.append("Part (c).")
    below("plCup", arb("3.26") * a["sqrt_4_3"], "3.77", "3.26 sqrt(4/3)")
    above("plClo", arb("0.015") * a["sqrt_2pi"], "0.0375", "0.015 sqrt(2 pi)")
    t = arb(1) / 16
    below("plCupSixteen", arb("3.77") / (arb(1) / 2 - t / 4) * t ** (-arb(1) / 4), "15.6", "C_up(1/16) 16^(1/4)")
    above("plCloSixteen", arb("0.015") * a["sqrt_2pi"] / (arb(1) / 2 + t / 8) * t ** (-arb(1) / 4) * (arb(1) / 2) ** (arb(9) / 4),
          "0.031", "C_lo(1/16) 16^(1/4) 2^(-9/4), with 0.015 sqrt(2 pi) in the numerator")

    L.append("Part (d).")
    shown("plRone", a["R_1"], "1.7912", "R(1)")
    shown("plcR", a["c_R"], "5.468", "c_R = (1 + sqrt R(1))^2")
    above("plMuD", a["mu_D"], "0.982", "mu = 4.9^2/(2 c_R) - c_e")
    shown("plDthrVal", a["threshold_D"], "11.552", "4.9^2 (3 pi/2)/(R(1) c_R)")
    below("plDthr", a["threshold_D"], "11.6", "4.9^2 (3 pi/2)/(R(1) c_R)")
    shown("plKDval", a["K_D"], "5.3797", "B(c_R, 4.9, 2)")
    below("plKD", a["K_D"], "5.39", "B(c_R, 4.9, 2)")
    below("plD", arb("5.39") * a["s2"], "2.49", "5.39 sqrt(2/(3 pi))")
    below("plCD", arb("5.39") * a["sqrt_4_3"], "6.23", "5.39 sqrt(4/3)")
    below("plCDSixteen", arb("6.23") / (arb(1) / 2 - t / 4) * t ** (-arb(1) / 4), "25.8", "C_D(1/16) 16^(1/4)")
    th0 = arb("11.6") * 4 * (1 + t / 3).sqrt()
    val("theta_0 at tau = 1/16, n = 3: 11.6 * 4 * sqrt(1 + 1/48)", th0)
    below("plThetaZero", th0, "47", "11.6 * 4 * sqrt(1 + 1/48)")
    shown("plThetaZeroVal", arb("11.6") * 4, "46.4", "11.6 * 4")

    out["all_claims"] = all(out["claims"].values())
    L.append(f"All {len(out['claims'])} claims hold: {out['all_claims']}.")
    out["versions"] = dict(python=platform.python_version(), python_flint=flint.__version__, mpmath=mp.__version__,
                           precision_bits=ctx.prec, mpmath_digits=mp.mp.dps)
    (HERE / "certify.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (HERE / "certify.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L[-1:]))
    raise SystemExit(0 if out["all_claims"] else 1)


if __name__ == "__main__":
    main()
