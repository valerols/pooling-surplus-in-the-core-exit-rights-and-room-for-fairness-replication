r"""sharp_certify_constants.py: enclosures in ball arithmetic (Arb, through python-flint) of the constants that the note
a working note prints (Paper 1A, the sharp form; ). Nothing here is a step of a proof: the theorems of
the note hold for every theta below theta_low (two parts) and below theta_three (three parts), and these numbers only
say how large the variance carried by the cycle statistics is. Record: results/sharp/constants_certified.json.

Model of the numbers: standard normal shocks and noise, zero types, s0 = 1/sqrt(2 pi).

 A. J_2 = int_R a(|y|) dy with a(kappa) = 2 kappa^2 phi(kappa)^2 / P(kappa)^2, P(kappa) = erf(kappa/sqrt 2)
    (Step 3 of the proof of Proposition 30(b) (prop:mirror(b)), Step 4 for J_2). J_2 = 2 int_0^inf a. Three pieces, eps = 1e-3, Y = 8:
      [0, eps]   P(kappa) = 2 int_0^kappa phi lies between 2 kappa phi(kappa) and 2 kappa phi(0), so
                 e^{-kappa^2}/2 <= a(kappa) <= 1/2, and (1 - kappa^2)/2 <= a. The piece lies in [eps/2 - eps^3/6, eps/2].
      [eps, Y]   a certified integral (acb.integral) of the analytic integrand.
      [Y, inf)   a <= 2 kappa^2 phi^2 / P(Y)^2 and int_Y^inf 2 kappa^2 phi(kappa)^2 dkappa
                 = (1/pi) int_Y^inf kappa^2 e^{-kappa^2} dkappa <= (1/pi) e^{-Y^2} (Y/2 + 1/(4 Y)),
                 because int_Y^inf k^2 e^{-k^2} dk = (Y/2) e^{-Y^2} + (sqrt(pi)/4) erfc(Y) and erfc(Y) <= e^{-Y^2}/(Y sqrt pi).
    Check against the floating-point value of check_bracket.py (results/bracket_check.json, J2): agreement to 1e-6.
 B. Two parts. With x(theta) = 2 theta s0 J_2: the limit of E[N^2 | R]/E[N | R]^2 is (1 - x)^(-1/2) (Proposition 25(a) (prop:bracket(a))),
    its logarithm is v(theta) = -(1/2) ln(1 - x) = sum_k x^k/(2k), and the cycle statistic of length k carries
    s_k^2 = x^k/(2k). Enclosures at theta = 0.2, 0.4 and at the two ends of the certified enclosure of
    theta_low = ln 2/(s0 J_1) (J_1 from results/bracket_certified.json), with the shares s_k^2/v for k = 1..6 and the
    remainder after six terms.
 C. Three parts. With x3(theta) = 2 theta s0 J_a (J_a from results/threeway_ja_certified.json): the limit of the ratio
    is (1 - x3)^(-2), its logarithm 4 v3 with v3 = -(1/2) ln(1 - x3), at the two ends of the certified enclosure of
    theta_three (results/threeway_constant_certified.json).
Deterministic, no seed. A few seconds.
Run (from paper1a/code):  python checks/sharp_certify_constants.py
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import runmeta
from flint import arb, acb, ctx

VERSION = "1.0"
ROOT = HERE.parents[1]
OUTDIR = ROOT / "results" / "sharp"
OUT = OUTDIR / "constants_certified.json"
EPS, Y = arb("0.001"), arb(8)
TOL = 1e-18


def a_fun(k, analytic):
    """a(kappa) = 2 kappa^2 phi(kappa)^2 / erf(kappa/sqrt2)^2 = kappa^2 e^{-kappa^2} / (pi erf(kappa/sqrt2)^2)."""
    e = (k / acb(2).sqrt()).erf()
    return k * k * (-(k * k)).exp() / (acb.pi() * e * e)


def enc(lo, hi):
    """An arb ball that contains [lo.lower, hi.upper]."""
    return arb(lo.lower()).union(arb(hi.upper()))


def interval(x):
    return [float(x.lower()), float(x.upper())]


def main():
    ctx.prec = 100
    run = runmeta.start(__file__, VERSION, master_seed=None, seeds="none (deterministic)",
                        settings=dict(precision_bits=ctx.prec, eps=str(EPS.mid()), Y=8, tolerance=TOL))
    t0 = time.time()
    core = acb.integral(a_fun, acb(EPS), acb(Y), rel_tol=TOL, abs_tol=TOL * 1e-2).real
    head_lo, head_hi = EPS / 2 - EPS ** 3 / 6, EPS / 2
    PY = (Y / arb(2).sqrt()).erf()
    tail_hi = (-(Y * Y)).exp() * (Y / 2 + 1 / (4 * Y)) / (arb.pi() * PY * PY)
    half_lo, half_hi = core + head_lo, core + head_hi + tail_hi
    J2 = enc(2 * half_lo, 2 * half_hi)
    fl = json.load(open(ROOT / "results" / "bracket_check.json"))
    ok_float = abs(float(J2.mid()) - fl["J2"]) <= 1e-6
    s0 = 1 / (2 * arb.pi()).sqrt()
    bc = json.load(open(ROOT / "results" / "bracket_certified.json"))
    J1 = arb(bc["J1"][0]).union(arb(bc["J1"][1]))
    th_low = arb(2).log() / (s0 * J1)

    def two(theta):
        x = 2 * theta * s0 * J2
        assert x.upper() < 1
        v = -(1 - x).log() / 2
        sk = [x ** k / (2 * k) for k in range(1, 7)]
        rest = v - sum(sk)
        return dict(theta=interval(arb(theta)), x=interval(x), ratio_limit=interval(1 / (1 - x).sqrt()),
                    paley_zygmund_bound=interval((1 - x).sqrt()), v=interval(v),
                    s2_k=[interval(s) for s in sk], share_k=[interval(s / v) for s in sk],
                    remainder_after_6=interval(rest), sd_of_ln=interval(v.sqrt()))

    part_b = {"0.2": two(arb("0.2")), "0.4": two(arb("0.4")), "theta_low": two(th_low)}
    ja = json.load(open(ROOT / "results" / "threeway_ja_certified.json"))
    Ja = arb(ja["J_a"][0]).union(arb(ja["J_a"][1]))
    tc = json.load(open(ROOT / "results" / "threeway_constant_certified.json"))
    th3 = arb(str(tc["theta_first_lower"])).union(arb(str(tc["theta_first_upper"])))

    def three(theta):
        x = 2 * theta * s0 * Ja
        assert x.upper() < 1
        v = -(1 - x).log() / 2
        return dict(theta=interval(arb(theta)), x3=interval(x), ratio_limit=interval(1 / (1 - x) ** 2),
                    paley_zygmund_bound=interval((1 - x) ** 2), ln_ratio_limit=interval(4 * v),
                    sd_of_ln=interval((4 * v).sqrt()))

    part_c = {"0.6": three(arb("0.6")), "theta_three": three(th3)}
    res = dict(
        J_2=interval(J2), J_2_ball=J2.str(25), pieces=dict(head=[head_lo.str(15), head_hi.str(15)], core=core.str(25),
                                                           tail_upper=tail_hi.str(8)),
        check_float=dict(source="results/bracket_check.json, field J2 (check_bracket.py)", J2=fl["J2"],
                         agree_to_1e_6=bool(ok_float)),
        theta_low=interval(th_low), two_parts=part_b,
        J_a=interval(Ja), theta_three=interval(th3), three_parts=part_c,
        s0="1/sqrt(2 pi)", grade="certified (Arb, ball arithmetic); the inputs J_1, J_a and theta_three are the "
                                  "certified enclosures of the records named in the docstring",
        seconds=round(time.time() - t0, 1))
    res["run"] = runmeta.finish(run)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("J_2 in", res["J_2"], " float check", ok_float)
    print("theta_low in", res["theta_low"])
    for k, r in part_b.items():
        print(f" two parts, theta = {k}: x in {r['x']}, ratio limit in {r['ratio_limit']}, v in {r['v']}")
        print("   shares k = 1..6:", [round(s[0], 4) for s in r["share_k"]], " remainder", r["remainder_after_6"])
    for k, r in part_c.items():
        print(f" three parts, theta = {k}: x3 in {r['x3']}, ratio limit in {r['ratio_limit']}, ln in {r['ln_ratio_limit']}")
    print("wrote", OUT)
    return 0 if ok_float else 1


if __name__ == "__main__":
    sys.exit(main())
