r"""certify_threeway_ja.py: an enclosure in ball arithmetic (Arb, through python-flint) of the local constant of
Proposition 40 (prop:threeway), J_a = int alpha(|y|)^2 / (2 p3(|y|)^2) dy, and of the second bound 1/(2 s0 J_a) of its
statement with s0 = 1/sqrt(2 pi) (for example standard normal shocks and noise). Record:
results/threeway-ja-certificate/; summary: results/threeway_ja_certified.json.

Definitions, as in the statement of Proposition 40 (prop:threeway) and the appendix subsection Section D.4.1 (app:thresh:threeway). T(kappa) is the
equilateral triangle centred at the origin with inradius sqrt2 kappa, p3(kappa) = P(d in T), alpha(kappa) =
E[(|d|^2/2 - 1) 1_T(d)] = E[(d_1^2 - 1) 1_T(d)] for a standard normal vector d in the plane. J_a = int_R alpha^2/(2 p3^2)
= int_0^inf (alpha/p3)^2 dkappa, since the integrand is even in y.

The three pieces of int_0^inf (alpha/p3)^2 dkappa, with eps = 1e-3 and Y = 8:
  [0, eps]   alpha/p3 = s_T^2 - 1, where s_T^2 = E[d_1^2 | d in T] lies in [0, 4 kappa^2] (T lies in the disc of radius
             2 sqrt2 kappa, so E[|d|^2/2 | T] <= 4 kappa^2). For kappa <= 1/2 this gives 1 - 4 kappa^2 <= |alpha/p3| <= 1,
             so the integrand lies in [1 - 8 kappa^2, 1] and the piece in [eps - 8 eps^3/3, eps].
  [eps, Y]   a certified integral (acb.integral) of (alpha(kappa)/p3(kappa))^2, where alpha and p3 are themselves
             certified integrals over the fixed interval u in [-1, 2] (d_2 = sqrt2 kappa u) of the closed-form inner
             integrals over d_1 (threeway_cert_lib._moment_integrand), with kappa inside the integrand, so the inner
             endpoints are exact. The integrand is analytic near the real segment, where p3 > 0.
  [Y, inf)   alpha = -E[(d_1^2 - 1) 1_{T^c}], so alpha^2 <= E(d_1^2 - 1)^2 P(T^c) = 2 (1 - p3), and 1 - p3 <= e^{-kappa^2}
             because the disc of radius sqrt2 kappa lies in T. So 0 <= (alpha/p3)^2 <= 2 e^{-kappa^2}/(1 - e^{-Y^2})^2 and
             the piece lies in [0, e^{-Y^2} / (Y (1 - e^{-Y^2})^2)].
First a check against the floating-point value of check_three_way.py (results/three_way.json: J_a = 0.64802,
1/(2 s0 J_a) = 1.93407 by a trapezoid rule): the enclosure must agree with it to 1e-3, the accuracy that script prints.
Deterministic, no seed. About half a minute.
Run (from paper1a/code):  python checks/certify_threeway_ja.py
"""
import json, os, sys, time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import threeway_cert_lib as C
from flint import arb, acb, ctx

ROOT = HERE.parents[1]
OUT = ROOT / "results" / "threeway_ja_certified.json"
FLOAT = ROOT / "results" / "three_way.json"
EPS, Y = arb("0.001"), arb(8)
TOL = 1e-13


def ratio_sq(k, an):
    """(alpha(k)/p3(k))^2 for a complex ball k, each moment a certified integral over u in [-1, 2]."""
    a = acb.integral(C._moment_integrand(k, "alpha"), -1, 2, rel_tol=TOL, abs_tol=TOL * 1e-2)
    p = acb.integral(C._moment_integrand(k, "p3"), -1, 2, rel_tol=TOL, abs_tol=TOL * 1e-2)
    q = a / p
    return q * q


def updec(x, d):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_CEILING))


def main():
    ctx.prec = 80
    t0 = time.time()
    core = acb.integral(ratio_sq, acb(EPS), acb(Y), rel_tol=TOL, abs_tol=TOL * 1e-2).real
    head_lo, head_hi = EPS - 8 * EPS ** 3 / 3, EPS
    tail_hi = (-(Y * Y)).exp() / (Y * (1 - (-(Y * Y)).exp()) ** 2)
    ja_lo = arb((core + head_lo).lower())
    ja_hi = arb((core + head_hi + tail_hi).upper())
    s0 = 1 / (2 * arb.pi()).sqrt()
    loc_lo = arb((1 / (2 * s0 * ja_hi)).lower())
    loc_hi = arb((1 / (2 * s0 * ja_lo)).upper())
    fl = json.load(open(FLOAT))["proof"]
    ok_ja = float(ja_lo) - 1e-3 <= fl["Ja"] <= float(ja_hi) + 1e-3
    ok_loc = float(loc_lo) - 1e-3 <= fl["local"] <= float(loc_hi) + 1e-3
    res = dict(
        J_a=[ja_lo.str(20), ja_hi.str(20)], J_a_lower=float(ja_lo.lower()), J_a_upper=float(ja_hi.upper()),
        local=[loc_lo.str(20), loc_hi.str(20)], local_lower=float(loc_lo.lower()), local_upper=float(loc_hi.upper()),
        local_rounded_up_3=updec(loc_hi.upper(), 3),
        pieces=dict(head=[head_lo.str(15), head_hi.str(15)], core=core.str(20), tail_upper=tail_hi.str(10),
                    eps=str(EPS.mid()), Y=8),
        s0="1/sqrt(2 pi)", precision_bits=ctx.prec, tolerance=TOL,
        check_float=dict(source="results/three_way.json, field proof (check_three_way.py, trapezoid rule)", J_a=fl["Ja"],
                         local=fl["local"], agree_to_1e_3=bool(ok_ja and ok_loc)),
        deterministic=True, seed=None, seconds=round(time.time() - t0, 1))
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1); fh.write("\n")
    os.replace(tmp, OUT)
    print(f"J_a in [{float(ja_lo.lower()):.12f}, {float(ja_hi.upper()):.12f}]; 1/(2 s0 J_a) in "
          f"[{float(loc_lo.lower()):.12f}, {float(loc_hi.upper()):.12f}], rounded up {res['local_rounded_up_3']}; "
          f"floating point {fl['local']:.6f}, agree to 1e-3: {res['check_float']['agree_to_1e_3']}; {res['seconds']} s")
    if not res["check_float"]["agree_to_1e_3"]:
        raise SystemExit("known-value check failed")


if __name__ == "__main__":
    main()
