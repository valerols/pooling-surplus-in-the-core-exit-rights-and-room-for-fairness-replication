"""Certified first-moment constant of three-way partitions (Proposition 36 (prop:threeway)), in interval (ball) arithmetic
with Arb (python-flint), the method and library of checks/certify_bracket.py.

Claim. J_{3,1} = int ln(1/p3(|y|)) dy lies in the enclosure printed below, so the first-moment constant
theta_first = ln 3 / (s0 J_{3,1}) lies in [lo, hi]. By Step 6 of the proof of Proposition 36 (prop:threeway), theta_three <= theta_first
(at a relabelling p2 = p3, J3 = J_{3,1}, I3 = ln 3). So hi is a certified upper bound on theta_three. This script does
NOT certify the infimum away from the relabellings (the lower bound on theta_three); see the record README.

p3(kappa) is the standard normal measure of the equilateral triangle centred at the origin with inradius r = sqrt2 kappa:
  p3(kappa) = int_{-r}^{2r} phi(y) erf(h(y)/sqrt2) dy,  h(y) = sqrt2 (2 kappa/sqrt3 - y/sqrt6),
which is analytic in y, so acb.integral returns a rigorous enclosure. J_{3,1} = 2 int_0^inf ln(1/p3(kappa)) dkappa:
  [0, eps]:  A e^{-4 kappa^2} kappa^2 <= p3 <= A kappa^2, A = 6 sqrt3/(2 pi) (area of the triangle times the largest and
             smallest density on it; the triangle lies in the disc of radius 2 sqrt2 kappa), integrated in closed form;
  [eps, Y]:  certified integral of ln(1/p3), with p3 itself a certified inner integral;
  [Y, inf):  ln(1/p3) <= (1 - p3)/p3 and 1 - p3 <= e^{-kappa^2} (the disc of radius sqrt2 kappa lies in the triangle),
             so the tail is at most e^{-Y^2} / (2 Y (1 - e^{-Y^2})).
Run: python checks/certify_threeway_constant.py   (about a minute)
Out: ../results/threeway_constant_certified.json
"""
import json
import math
import time
from pathlib import Path

from flint import acb, arb, ctx

ROOT = Path(__file__).resolve().parents[2]
ctx.prec = 80
SQ2, SQ3, SQ6 = acb(2).sqrt(), acb(3).sqrt(), acb(6).sqrt()
SQ2PI = (2 * acb.pi()).sqrt()
EPS, Y = arb("0.001"), arb(8)


def phi(x):
    return (-(x * x) / 2).exp() / SQ2PI


def p3(kap):
    kap = acb(kap)
    r = SQ2 * kap
    f = lambda y, an: phi(y) * (SQ2 * (2 * kap / SQ3 - y / SQ6) / SQ2).erf()
    return acb.integral(f, -r, 2 * r)


def J31_bounds():
    core = acb.integral(lambda k, an: (1 / p3(k)).log(analytic=an), EPS, Y).real
    A = 6 * arb(3).sqrt() / (2 * arb.pi())
    near_lo = EPS * (2 - 2 * EPS.log() - A.log())
    near_hi = near_lo + 4 * EPS ** 3 / 3
    tail = (-(Y * Y)).exp() / (2 * Y * (1 - (-(Y * Y)).exp()))
    return 2 * (core + near_lo), 2 * (core + near_hi + tail)


def main():
    t0 = time.time()
    chk = p3(arb(1)).real
    lo, hi = J31_bounds()
    s0 = 1 / (2 * arb.pi()).sqrt()
    th_lo = arb(3).log() / (s0 * hi)
    th_hi = arb(3).log() / (s0 * lo)
    print(f"p3(1) = {chk.str(10)}")
    print(f"J31 in [{lo.str(10)}, {hi.str(10)}]")
    lo6 = math.floor(float(th_lo.lower()) * 1e6) / 1e6
    hi6 = math.ceil(float(th_hi.upper()) * 1e6) / 1e6
    print(f"theta_first = ln3/(s0 J31) in [{lo6:.6f}, {hi6:.6f}]  "
          f"({time.time() - t0:.0f} s)")
    out = dict(J31=[lo.str(15), hi.str(15)], theta_first_lower=float(th_lo.lower()),
               theta_first_upper=float(th_hi.upper()), p3_at_1=chk.str(15), eps=str(EPS), Y=str(Y),
               precision_bits=ctx.prec,
               reading="theta_three <= theta_first_upper (prop:threeway, Step 6). The infimum away from the "
                       "relabellings is not certified by this script.")
    (ROOT / "results" / "threeway_constant_certified.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
