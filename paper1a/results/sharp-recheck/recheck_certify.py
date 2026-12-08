"""Independent re-enclosure of the certified constants of the note sharp (independent check).

Written by the independent checker without reading the author's script sharp_certify_constants.py.
Ball arithmetic of Arb (python-flint). Deterministic, no random draws.

Quantities (s0 = 1/sqrt(2 pi) where it enters):
  J_2  = int_R a(|y|) dy,  a(k) = 2 k^2 phi(k)^2 / P(k)^2,  P(k) = erf(k/sqrt 2)
  J_1  = int_R ln(1/P(|y|)) dy
  theta_low = ln 2/(s0 J_1)   (the paper's certified equality, Proposition 25 (prop:bracket); here only its value)
  x(theta) = 2 theta s0 J_2, v = -(1/2) ln(1 - x), ratio limit (1 - x)^(-1/2), shares x^k/(2k)/v
  J_a  = int_R alpha(|y|)^2/(2 p_3(|y|)^2) dy for the triangle of Proposition 40 (prop:threeway), with the closed form
         alpha(k) = -(3/sqrt 2) k phi(sqrt2 k) erf(sqrt3 k) (divergence theorem) and
         p_3(k) = int_0^{sqrt2 k} 3 phi(s) erf(sqrt(3/2) s) ds (derivative in the inradius).
Removable singularities at 0 are removed with E(z) = erf(z)/z = (2/sqrt pi) 1F1(1/2; 3/2; -z^2), entire.
Tails beyond Y are enclosed by explicit monotone bounds written next to each integral.
"""
import json
import sys
import time

from flint import acb, arb, ctx

ctx.prec = 128
PI = arb.pi()
SQ2 = arb(2).sqrt()
SQ3 = arb(3).sqrt()
TWO_OVER_SQRTPI = 2 / PI.sqrt()


def E(z):
    """erf(z)/z, entire."""
    return TWO_OVER_SQRTPI * (-z * z).hypgeom_1f1(acb(0.5), acb(1.5))


def phi(z):
    return (-z * z / 2).exp() / (2 * PI).sqrt()


def a_fun(y, analytic):
    q = E(y / SQ2) / SQ2
    return 2 * phi(y) ** 2 / q ** 2


def J2():
    Y = arb(10)
    core = acb.integral(a_fun, 0, Y, rel_tol=arb(2) ** -110).real
    PY = (Y / SQ2).erf()
    tail_hi = (Y * (-Y * Y).exp() / 2 + PI.sqrt() / 4 * Y.erfc()) / (PI * PY ** 2)
    tail = arb(0).union(tail_hi)
    return 2 * (core + tail), core, tail_hi


def logq_fun(y, analytic):
    q = E(y / SQ2) / SQ2
    return -(q.log(analytic=analytic))


def J1():
    Y = arb(12)
    part_log = Y - Y * Y.log()
    core = acb.integral(logq_fun, 0, Y, rel_tol=arb(2) ** -110).real
    PY = (Y / SQ2).erf()
    tail_hi = (2 / PI).sqrt() * (-Y * Y / 2).exp() / (Y * Y) / PY
    tail = arb(0).union(tail_hi)
    return 2 * (part_log + core + tail), core, tail_hi


def inner(kap):
    return acb.integral(lambda t, an: t * phi(SQ2 * kap * t) * E(SQ3 * kap * t), 0, 1, rel_tol=arb(2) ** -100)


def ratio(kap):
    return -phi(SQ2 * kap) * E(SQ3 * kap) / (2 * inner(kap))


def Ja():
    Y = arb(8)
    core = acb.integral(lambda k, an: ratio(k) ** 2, 0, Y, rel_tol=arb(2) ** -80).real
    p3Y = (3 * arb(6).sqrt() * Y * Y * inner(acb(Y))).real
    tail_hi = 9 / (4 * PI) * (-2 * Y * Y).exp() * (2 * Y * Y + 1) / (8 * Y) / p3Y ** 2
    return core + arb(0).union(tail_hi), core, tail_hi, p3Y


def p3_at(k):
    return (3 * arb(6).sqrt() * k * k * inner(acb(k))).real


def lo_hi(b):
    return [float(b.lower()), float(b.upper())]


def main():
    t0 = time.time()
    out = {"precision_bits": ctx.prec, "deterministic": True, "seed": None}
    s0 = 1 / (2 * PI).sqrt()
    j2, j2core, j2tail = J2()
    j1, j1core, j1tail = J1()
    out["J_2"] = {"ball": j2.str(20), "interval": lo_hi(j2), "tail_upper": float(j2tail.upper())}
    out["J_1"] = {"ball": j1.str(20), "interval": lo_hi(j1), "tail_upper": float(j1tail.upper())}
    ln2 = arb(2).log()
    th_low = ln2 / (s0 * j1)
    out["theta_low_value"] = lo_hi(th_low)
    rows = {}
    for name, th in [("0.2", arb("0.2")), ("0.4", arb("0.4")), ("theta_low", th_low)]:
        x = 2 * th * s0 * j2
        v = -(1 - x).log() / 2
        r = 1 / (1 - x).sqrt()
        shares = [x ** k / (2 * k) / v for k in range(1, 5)]
        rem6 = v - sum((x ** k / (2 * k) for k in range(1, 7)), arb(0))
        rows[name] = {"x": lo_hi(x), "ratio_limit": lo_hi(r), "v": lo_hi(v), "sqrt_v": lo_hi(v.sqrt()),
                      "shares_k1_to_4": [lo_hi(s) for s in shares], "remainder_after_6": lo_hi(rem6)}
    out["cuts"] = rows
    out["x_theta_low_s0_free"] = lo_hi(2 * ln2 * j2 / j1)
    ja, jacore, jatail, p3Y = Ja()
    out["J_a"] = {"ball": ja.str(20), "interval": lo_hi(ja), "tail_upper": float(jatail.upper()),
                  "p3_at_8": lo_hi(p3Y)}
    out["p3_at_1"] = lo_hi(p3_at(arb(1)))
    ja_paper = arb(0.647987424610371).union(arb(0.6479874272773167))
    th3 = arb(0.7397087951039816).union(arb(0.7397087956338352))
    three = {}
    for name, th, jav in [("0.6_own_Ja", arb("0.6"), ja), ("0.6_paper_Ja", arb("0.6"), ja_paper),
                          ("theta_three_own_Ja", th3, ja), ("theta_three_paper_Ja", th3, ja_paper)]:
        x = 2 * th * s0 * jav
        r = 1 / (1 - x) ** 2
        three[name] = {"x": lo_hi(x), "ratio_limit": lo_hi(r), "log_ratio_4v3": lo_hi(r.log())}
    out["three_parts"] = three
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
