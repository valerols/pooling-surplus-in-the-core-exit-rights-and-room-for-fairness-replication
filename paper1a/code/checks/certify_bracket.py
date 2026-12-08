"""Certified computer-assisted part of Proposition 25 (prop:bracket), in interval (ball) arithmetic with Arb (python-flint).

Claim 1. inf_{0<r<1} I(r) / J_psi(r) > ln 2 / J1, so theta_low = ln 2 / (s0 J1), reached at r = 1.
Claim 2. sup_{0<x<1/2} H(x) / Lambda(x) <= (ln 2 / J1)(1 + 1e-3), so theta_mir lies within 0.1% of ln 2 / (s0 J1).

Every number below is an Arb ball that is guaranteed to contain the exact value. Integrals are computed with
acb.integral, which returns rigorous enclosures for integrands that are analytic on a neighbourhood of the path.
Pieces near zero and in the tails are bounded by hand, with the bounds stated next to the code.

Claim 1, three ranges of r (the analytic facts used are proved in the appendix):
  A. 0 < r <= 0.1: J_psi(r) <= J2 r^2 + J3(r), I(r) >= r^2/2, J3(r) <= 2 gamma (2 + ln(1/gamma)) + 2 r^4 B1 with
     gamma = r^4/(2 phi(1)), and J3bound(r)/r^2 increases on (0, 0.1]. So I/J_psi >= 1/(2(J2 + J3bound(0.1)/0.01)).
  B. 0.1 <= r <= 0.995: I increases and J_psi does not decrease in r, so on a cell [r_l, r_l+1] the ratio is at least
     I(r_l) / J_psi(r_l+1). J_psi(r) = 2 int_0^inf psi(y, r) dy is bounded above by
       [0, eps]:  psi <= -ln(1 - r^2)/2 + eps^2, from P2(y, r) <= 4 y^2 / (2 pi sqrt(1 - r^2)) and P(y) >= 2 y phi(eps);
       [eps, Y]:  certified integral, with P2(y, r) = 2 y int_0^1 phi(y t)[Phi((y - r y t)/s) - Phi((-y - r y t)/s)] dt;
       [Y, inf):  psi <= ln(1/P) <= (1 - P)/P(Y), and int_Y^inf (1 - P) = 2 (phi(Y) - Y (1 - Phi(Y))).
     Cells are refined by bisection until every cell passes.
  C. 0.995 <= r < 1, eps = 1 - r: ln 2 M(r) > J1 (eps/2)(1 + ln(2/eps)) with M(r) >= (2/sqrt(pi)) sqrt(eps)(1 - sqrt(eps/2)),
     and the two sides divided by sqrt(eps) are monotone, so it suffices at eps = 1 - arb(0.995), with an upper bound
     on J1.
  J1 is enclosed from below and above, with 2 y phi(eps) <= P(y) <= 2 y phi(0) on [0, eps] and the tail bound.

Claim 2: on cells [x_l, x_l+1] of [0.02, 1/2], H(x) <= H(x_l+1) and Lambda(x) >= int ln(1/qbar_l), qbar_l(k) =
Phi(c(x_l+1) k) + Phi(k / c(x_l)) - 1, bounded below by its certified integral over [eps, Y] plus the bound near zero
from qbar_l(y) <= (c(x_l+1) + 1/c(x_l)) phi(0) y. Cells are bisected until each is within 0.1% of ln 2 / J1. For
x <= 0.02, H/Lambda <= H(0.02) c(0.02) / J_Phi, with J_Phi bounded below by its integral over [0, Y].
The ranges and cells meet at the same binary numbers (arb of a Python float is exact), so they cover (0, 1) and
(0, 1/2] with no gaps.

Run: python checks/certify_bracket.py   (about half a minute)
Out: ../results/bracket_certified.json and ../theory/bracket-cert-data.tex (macros, do not edit by hand)
"""
import json
import time
from pathlib import Path

from flint import acb, arb, ctx

ROOT = Path(__file__).resolve().parents[2]
ctx.prec = 80
SQ2 = acb(2).sqrt()
SQ2PI = (2 * acb.pi()).sqrt()
EPS, Y = arb("0.05"), arb(8)
LN2 = arb(2).log()


def Phi(w):
    return (1 + (w / SQ2).erf()) / 2


def phi(x):
    return (-(x * x) / 2).exp() / SQ2PI


def P(z):
    return (z / SQ2).erf()


def P2(z, r):
    """P(|X1| <= z, |X2| <= z) for correlation r, as an integral over [0, 1] with fixed endpoints."""
    s = (1 - acb(r) ** 2).sqrt()
    f = lambda t, an: phi(z * t) * (Phi((z - r * z * t) / s) - Phi((-z - r * z * t) / s))
    return 2 * z * acb.integral(f, 0, 1)


def real(v):
    return acb(v).real


def tail_bound():
    """Upper bound of int_Y^inf ln(1/P(y)) dy <= (1/P(Y)) * 2 (phi(Y) - Y (1 - Phi(Y)))."""
    return real(2 * (phi(Y) - Y * (1 - Phi(Y))) / P(Y))


def J1_bounds():
    core = real(acb.integral(lambda y, an: (1 / P(y)).log(analytic=an), EPS, Y))
    near_lo = EPS * real((1 / (2 * phi(acb(0)))).log()) + EPS * (1 - EPS.log())
    near_hi = EPS * real((1 / (2 * phi(acb(EPS)))).log()) + EPS * (1 - EPS.log())
    lo = 2 * (core + near_lo)
    hi = 2 * (core + near_hi + tail_bound())
    return lo, hi


def J2_upper():
    a = lambda y, an: 2 * y * y * phi(y) ** 2 / P(y) ** 2
    core = real(acb.integral(a, EPS, Y))
    tail = real(2 * ((Y * Y + 1) * (-(Y * Y)).exp() / (2 * Y)) / (2 * acb.pi()) / P(Y) ** 2)
    return 2 * (EPS / 2 + core + tail)


def B1_upper():
    b = lambda y, an: (1 - P(y)) / P(y)
    return real(acb.integral(b, 1, Y)) + tail_bound()


def J_psi_upper(r):
    r = arb(r)
    near = EPS * (-(1 - r * r).log() / 2 + EPS * EPS)
    core = real(acb.integral(lambda y, an: P2(y, r).log(analytic=an) - 2 * P(y).log(analytic=an), EPS, Y))
    return 2 * (near + core + tail_bound())


def I_ovl(r):
    r = arb(r)
    return (1 + r) / 2 * (1 + r).log() + (1 - r) / 2 * (1 - r).log()


def H_ent(x):
    x = arb(x)
    return -x * x.log() - (1 - x) * (1 - x).log()


def claim1():
    J1lo, J1hi = J1_bounds()
    target = LN2 / J1lo
    grid = [round(0.1 + 0.05 * k, 6) for k in range(17)] + [0.92, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.9925, 0.995]
    J2hi, B1hi = J2_upper(), B1_upper()
    rA = arb(grid[0])
    gam = rA ** 4 / (2 * real(phi(acb(1))))
    j3 = 2 * gam * (2 + (1 / gam).log()) + 2 * rA ** 4 * B1hi
    regA = 1 / (2 * (J2hi + j3 / rA ** 2))
    assert regA > target, (regA, target)
    cache = {}

    def Jup(r):
        if r not in cache:
            cache[r] = J_psi_upper(r)
        return cache[r]

    cells, done, worst = list(zip(grid[:-1], grid[1:])), [], None
    while cells:
        lo, hi = cells.pop()
        ratio = I_ovl(arb(lo)) / Jup(hi)
        if ratio > target:
            done.append((lo, hi))
            m = float((ratio / target).mid())
            worst = m if worst is None else min(worst, m)
        else:
            mid = round((lo + hi) / 2, 8)
            assert hi - lo > 1e-5, ("cell does not pass", lo, hi)
            cells += [(lo, mid), (mid, hi)]
    e1 = 1 - arb(grid[-1])
    lhs = 2 * LN2 / arb.pi().sqrt() * (1 - (e1 / 2).sqrt())
    rhs = J1hi / 2 * e1.sqrt() * (1 + (2 / e1).log())
    assert lhs > rhs, (lhs, rhs)
    return dict(J1=(J1lo, J1hi), J2_upper=J2hi, B1_upper=B1hi, target_upper=target, regionA=regA,
                cellsB=len(done), evaluations=len(cache), worstB=worst, regionC=(lhs, rhs))


def claim2(J1lo):
    target = LN2 / J1lo
    c_of = lambda x: (arb(x) / (1 - arb(x))).sqrt()
    JPhi_lo = 2 * real(acb.integral(lambda y, an: (1 / Phi(y)).log(analytic=an), 0, Y))
    xs = [round(0.02 + 0.02 * k, 6) for k in range(25)]
    x0 = arb(xs[0])
    small = H_ent(x0) * c_of(x0) / JPhi_lo

    def lam_lower(chi, clo):
        f = lambda y, an: (1 / (Phi(chi * y) + Phi(y / clo) - 1)).log(analytic=an)
        near = EPS * real((1 / ((chi + 1 / clo) * phi(acb(0)))).log()) + EPS * (1 - EPS.log())
        return 2 * (near + real(acb.integral(f, EPS, Y)))

    tol = target * arb("1.001")
    cells, best, ncells = list(zip(xs[:-1], xs[1:])), small, 0
    while cells:
        lo, hi = cells.pop()
        v = H_ent(arb(hi)) / lam_lower(c_of(hi), c_of(lo))
        if v < tol:
            ncells += 1
            best = v if v.upper() > best.upper() else best
        else:
            assert hi - lo > 1e-6, ("cell does not pass", lo, hi)
            mid = round((lo + hi) / 2, 9)
            cells += [(lo, mid), (mid, hi)]
    assert small < tol
    return dict(target=target, small=small, upper=best, cells=ncells)


def main():
    t0 = time.time()
    c1 = claim1()
    print(f"Claim 1 certified. J1 in [{c1['J1'][0].str(8)}, {c1['J1'][1].str(8)}]; target ln2/J1 <= "
          f"{c1['target_upper'].str(8)}; range A {c1['regionA'].str(6)}; range B {c1['cellsB']} cells, "
          f"{c1['evaluations']} certified integrals, smallest ratio/target {c1['worstB']:.4f}; range C "
          f"{c1['regionC'][0].str(6)} > {c1['regionC'][1].str(6)}  ({time.time() - t0:.0f} s)", flush=True)
    c2 = claim2(c1["J1"][0])
    ratio2 = float((c2["upper"] / (LN2 / c1["J1"][1])).upper())
    phi0 = 1 / (2 * arb.pi()).sqrt()
    mir_hi = float((c2["upper"] / phi0).upper())
    low = float((LN2 / (phi0 * c1["J1"][1])).lower())
    print(f"Claim 2 certified: s0 theta_mir <= {c2['upper'].str(8)} over {c2['cells']} cells; theta_mir in "
          f"[{low:.5f}, {mir_hi:.5f}], at most {100 * (ratio2 - 1):.3f}% above ln 2/(s0 J1)  "
          f"({time.time() - t0:.0f} s)")
    out = dict(J1=[c1["J1"][0].str(12), c1["J1"][1].str(12)], regionA=c1["regionA"].str(10),
               target=c1["target_upper"].str(10), cellsB=c1["cellsB"], evaluations=c1["evaluations"],
               worstB=c1["worstB"], regionC=[c1["regionC"][0].str(10), c1["regionC"][1].str(10)],
               mir_upper=mir_hi, mir_lower=low, precision_bits=ctx.prec)
    (ROOT / "results" / "bracket_certified.json").write_text(json.dumps(out, indent=1))
    floor_to = lambda v, d: "%.*f" % (d, int(float(v.lower()) * 10 ** d) / 10 ** d)
    ceil_to = lambda v, d: "%.*f" % (d, -(-float(v.upper()) * 10 ** d // 1) / 10 ** d)
    mac = {"certcellsB": str(c1["cellsB"]), "certevals": str(c1["evaluations"]),
           "certmarginA": "%.0f" % (100 * (float((c1["regionA"] / c1["target_upper"]).lower()) - 1) // 1),
           "certmarginB": "%.0f" % (100 * (c1["worstB"] - 1) // 1),
           "certmarginC": "%.1f" % ((1000 * (float((c1["regionC"][0] / c1["regionC"][1]).lower()) - 1)) // 1 / 10),
           "certJonelo": floor_to(c1["J1"][0], 5), "certJonehi": ceil_to(c1["J1"][1], 5),
           "certmircells": str(c2["cells"]),
           "certmirlo": "%.4f" % (int(low * 1e4) / 1e4), "certmirhi": "%.4f" % (-(-mir_hi * 1e4 // 1) / 1e4),
           "certprec": str(ctx.prec)}
    with open(ROOT / "theory" / "bracket-cert-data.tex", "w") as fh:
        fh.write("% generated by code/checks/certify_bracket.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print("macros:", mac)


if __name__ == "__main__":
    main()
