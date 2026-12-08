"""Where the infimum that defines theta_var sits: a certificate in interval (ball) arithmetic with Arb (python-flint).

Setting. For a law Lambda of a positive variable l with mean one (the relative variances of the members' noise),
I_Lambda(r) = sup_y (y r - E ln cosh(y l)), and theta_var = (1/s0) inf_{0<r<=1} I_Lambda(r) / J_psi(r), with J_psi, J_1
and J_2 as in Proposition 25 (prop:bracket). At r = 1 the ratio is ln 2 / J_1. The script certifies three kinds of statements.

  S1 (the infimum sits at r = 1). For an interval [lo, hi] with lo <= 1 <= hi, let Lambda* be the two-point law on
     {lo, hi} with mean one. I_Lambda >= I_Lambda* for every law Lambda on [lo, hi] with mean one (convex order). The
     script certifies I_Lambda*(r) / J_psi(r) > ln 2 / J_1 for every r in (0, 1), in three ranges:
       A. 0 < r <= r_A: I_Lambda*(r) >= r^2 / (2 m), m = lo + hi - lo hi, and J_psi(r) <= Jbar(r) <= r^2 Jbar(r_A)/r_A^2,
          where Jbar(r) = int (P_2/P^2 - 1) and Jbar(r)/r^2 does not decrease in r.
       B. cells [r_a, r_b] of [r_A, 1 - eps_C]; a cell passes if one of
            (c1) I_Lambda*(r_a) > t * Jtop(r_b), Jtop an upper bound of J_psi (both functions do not decrease), where
                 Jtop(r) is J_1 - M(r), M(r) = (2/sqrt pi)(sqrt(1+r) + sqrt(1-r) - sqrt 2), or a certified integral;
            (c2) I_Lambda*(r_a)/r_a^2 > t * Jbar(r_b)/r_b^2 (both quotients do not decrease);
          t is an upper bound of ln 2 / J_1. Cells are bisected until each passes.
       C. 1 - eps_C <= r < 1, eps = 1 - r: ln 2 - I_Lambda*(r) <= (eps/(2 lo))(1 + ln(2 lo/eps)) and
          M(r) >= (2/sqrt pi) sqrt(eps)(1 - sqrt(eps/2)); the inequality
          ln 2 (2/sqrt pi)(1 - sqrt(eps/2)) > J_1 sqrt(eps)(1 + ln(2 lo/eps))/(2 lo) is checked at eps_C <= 2 lo/e, and
          its left side decreases and its right side increases on (0, eps_C].
     Lower bounds of I_Lambda* take one value of y (any y gives a lower bound), found in floating point and then
     evaluated in ball arithmetic.
     Intervals certified: a staircase that covers every law whose largest and smallest relative variance have a ratio of
     at most K0 (option --ratio, default 5.8); the intervals [1 - a, 1 + a] of the list SYMMETRIC; the list CORNERS.
  S2 (the second moment). m_crit = J_1 / (2 J_2 ln 2) is enclosed. If E l^2 > m_crit the infimum is not at r = 1.
  S3 (laws for which the infimum is not at r = 1 although E l^2 < m_crit). For the two-point laws of the list OFF, an
     upper bound of I_Lambda(r) (from the dual form, any feasible pair of correlations) over a lower bound of J_psi(r)
     is certified to be below ln 2 / J_1 at the listed r. The lower bound of J_psi is the integral over [EPS/16, Y].

  S4 (controls). For the intervals of the list CONTROLS, for which the two-point law does not keep the infimum at
     r = 1 (two by S2, the second moment lo + hi - lo hi being above m_crit; [9/50, 91/50] by S3; [1/5, 2] by a
     value computed in floating point), the procedure of S1 must fail. A failure of S1 proves nothing; the controls
     only show that S1 can fail.

Integrals. P_2(k, r) - P(k)^2 = (1/pi) int_0^{asin r} (exp(-k^2/(1 + sin t)) - exp(-k^2/(1 - sin t))) dt (Plackett's
identity). J_psi(r) = 2 int_0^inf ln(1 + x(k, r)) dk with x = (P_2 - P^2)/P^2. On (0, EPS], 0 <= x <= exp(EPS^2)
(1/sqrt(1 - r^2) - 1) and ln(1 + x) <= ln(1/P(k)) <= ln(1/(2 k phi(EPS))); on [EPS, Y] the integrals are enclosed by
acb.integral, which is rigorous for integrands that are
analytic near the path (every path has exact binary end points: the inner integral is taken over u in [0, 1] with
t = u arcsin r); beyond Y, 0 <= ln(1 + x) <= x <= (1 - P)/P(Y) and int_Y^inf (1 - P) = 2 (phi(Y) - Y (1 - Phi(Y))).
EPS = 1/128 and Y = 8 are binary numbers. The script also compares the identity above with the formula of
certify_bracket.py, P_2 = 2 k int_0^1 phi(k t)(Phi((k - r k t)/s) - Phi((-k - r k t)/s)) dt, at a few points.

Run:    python checks/certify_variance_infimum.py [--ratio 5.8] [--steps 600]     (about six minutes)
Reads:  nothing.
Writes: ../results/variance-infimum/certificate.json and console.txt (next to it).
Seed:   none (no random draw).
"""
import json
import math
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

import flint
from flint import acb, arb, ctx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "variance-infimum"
ctx.prec = 64
PI = arb.pi()
SQ2 = acb(2).sqrt()
SQ2PI = (2 * acb.pi()).sqrt()
LN2 = arb(2).log()
EPS = arb(1) / 128
Y = arb(8)
TOL = 1e-10

SYMMETRIC = [Fraction(1, 2), Fraction(7, 10), Fraction(4, 5)]
CORNERS = [(Fraction(9, 10), Fraction(10)), (Fraction(4, 5), Fraction(23, 4)), (Fraction(7, 10), Fraction(17, 4)),
           (Fraction(3, 5), Fraction(17, 5)), (Fraction(1, 2), Fraction(29, 10)), (Fraction(2, 5), Fraction(5, 2)),
           (Fraction(3, 10), Fraction(43, 20)), (Fraction(1, 4), Fraction(39, 20)), (Fraction(1, 5), Fraction(9, 5)),
           (Fraction(3, 20), Fraction(8, 5)), (Fraction(1, 10), Fraction(7, 5)), (Fraction(1, 20), Fraction(6, 5))]
CONTROLS = [(Fraction(1, 5), Fraction(2)), (Fraction(9, 50), Fraction(91, 50)), (Fraction(3, 5), Fraction(18, 5)),
            (Fraction(1, 2), Fraction(31, 10))]
OFF = [(Fraction(81, 100), 0.9375), (Fraction(41, 50), 0.9375), (Fraction(9, 10), 0.9609375)]


def real(v):
    return acb(v).real


def to_arb(q):
    q = Fraction(q)
    return arb(q.numerator) / arb(q.denominator)


def Phi(w):
    return (1 + (w / SQ2).erf()) / 2


def phi(x):
    return (-(x * x) / 2).exp() / SQ2PI


def P(z):
    return (z / SQ2).erf()


def excess(k, r):
    """P_2(k, r) - P(k)^2 by Plackett's identity; r an exact ball in [0, 1)."""
    k2 = k * k
    th = acb(arb(r).asin())
    f = lambda u, an: (-(k2 / (1 + (th * u).sin()))).exp() - (-(k2 / (1 - (th * u).sin()))).exp()
    return th * acb.integral(f, 0, 1, abs_tol=TOL * 1e-3, rel_tol=TOL * 1e-3) / acb.pi()


def P2_direct(z, r):
    """The formula of certify_bracket.py, for the comparison of the two formulas."""
    s = (1 - acb(r) ** 2).sqrt()
    f = lambda t, an: phi(z * t) * (Phi((z - r * z * t) / s) - Phi((-z - r * z * t) / s))
    return 2 * z * acb.integral(f, 0, 1)


def tail_bound():
    return real(2 * (phi(Y) - Y * (1 - Phi(Y))) / P(Y))


def near_x(r):
    return (EPS * EPS).exp() * (1 / (1 - r * r).sqrt() - 1)


def near_log(r):
    """Upper bound of int_0^EPS psi(k, r) dk. On (0, EPS], psi <= A := ln(1 + near_x(r)) and psi <= ln(1/P(k)) <=
    ln(1/(c k)), c = 2 phi(EPS). The first gives EPS A. With k0 = exp(-A)/c, where the two bounds cross, and k0 < EPS,
    the smaller of the two integrates to k0 A + int_k0^EPS ln(1/(c k)) dk = EPS (1 - ln(c EPS)) - k0."""
    A = (1 + near_x(r)).log()
    first = EPS * A
    c = 2 * real(phi(acb(EPS)))
    k0 = (-A).exp() / c
    if k0 < EPS:
        second = EPS * (1 - (c * EPS).log()) - k0
        if second < first:
            return second
    return first


_cache = {}


def J_upper(r):
    """Upper bound of J_psi(r), r a float in (0, 1)."""
    key = ("up", r)
    if key not in _cache:
        rr = arb(r)
        core = real(acb.integral(lambda k, an: (1 + excess(k, rr) / P(k) ** 2).log(analytic=an), EPS, Y,
                                 abs_tol=TOL, rel_tol=TOL))
        _cache[key] = 2 * (near_log(rr) + core + tail_bound())
    return _cache[key]


def J_lower(r):
    """Lower bound of J_psi(r): the integral over [EPS/16, Y] only (psi >= 0)."""
    rr = arb(r)
    return 2 * real(acb.integral(lambda k, an: (1 + excess(k, rr) / P(k) ** 2).log(analytic=an), EPS / 16, Y,
                                 abs_tol=TOL, rel_tol=TOL))


def Jbar_upper(r):
    """Upper bound of Jbar(r) = int (P_2/P^2 - 1), r a float in (0, 1)."""
    key = ("bar", r)
    if key not in _cache:
        rr = arb(r)
        core = real(acb.integral(lambda k, an: excess(k, rr) / P(k) ** 2, EPS, Y, abs_tol=TOL, rel_tol=TOL))
        _cache[key] = 2 * (EPS * near_x(rr) + core + tail_bound())
    return _cache[key]


def J1_bounds():
    core = real(acb.integral(lambda y, an: (1 / P(y)).log(analytic=an), EPS, Y))
    near_lo = EPS * (real((1 / (2 * phi(acb(0)))).log()) + 1 - EPS.log())
    near_hi = EPS * (real((1 / (2 * phi(acb(EPS)))).log()) + 1 - EPS.log())
    return 2 * (core + near_lo), 2 * (core + near_hi + tail_bound())


def J2_bounds():
    a = lambda y, an: 2 * y * y * phi(y) ** 2 / P(y) ** 2
    core = real(acb.integral(a, EPS, Y))
    tail = real(2 * ((Y * Y + 1) * (-(Y * Y)).exp() / (2 * Y)) / (2 * acb.pi()) / P(Y) ** 2)
    return 2 * (EPS * (-(EPS * EPS)).exp() / 2 + core), 2 * (EPS / 2 + core + tail)


def M_exact(r):
    r = arb(r)
    return 2 / PI.sqrt() * ((1 + r).sqrt() + (1 - r).sqrt() - arb(2).sqrt())


def lncosh(x):
    """Ln cosh x for a ball x >= 0."""
    return x + (1 + (-2 * x).exp()).log() - LN2


def two_point(lo, hi):
    """The mass at lo of the two-point law on {lo, hi} with mean one, and its second moment."""
    lo, hi = Fraction(lo), Fraction(hi)
    p = (hi - 1) / (hi - lo)
    return p, lo + hi - lo * hi


def I_lower(r, lo, hi):
    """A lower bound of I_Lambda*(r) for the two-point law on {lo, hi}: the value at one y, found in floating point."""
    p, _ = two_point(lo, hi)
    pf, lof, hif = float(p), float(lo), float(hi)
    g = lambda y: pf * lof * math.tanh(y * lof) + (1 - pf) * hif * math.tanh(y * hif) - r
    a, b = 0.0, 1.0
    while g(b) < 0 and b < 1e8:
        b *= 2
    for _ in range(80):
        mid = (a + b) / 2
        if g(mid) < 0:
            a = mid
        else:
            b = mid
    y = arb(a)
    pa, la, ha = to_arb(p), to_arb(lo), to_arb(hi)
    return y * arb(r) - pa * lncosh(y * la) - (1 - pa) * lncosh(y * ha)


def I_upper(r, lo, hi):
    """An upper bound of I_Lambda(r) for the two-point law on {lo, hi}: E h(rho(l)) for a feasible pair of
    correlations (rho_lo, rho_hi) with p lo rho_lo + (1 - p) hi rho_hi = r, h(x) = ((1+x)/2) ln(1+x) + ((1-x)/2) ln(1-x)."""
    p, _ = two_point(lo, hi)
    pf, lof, hif = float(p), float(lo), float(hi)
    g = lambda y: pf * lof * math.tanh(y * lof) + (1 - pf) * hif * math.tanh(y * hif) - r
    a, b = 0.0, 1.0
    while g(b) < 0:
        b *= 2
    for _ in range(80):
        mid = (a + b) / 2
        if g(mid) < 0:
            a = mid
        else:
            b = mid
    pa, la, ha = to_arb(p), to_arb(lo), to_arb(hi)
    rho_lo = arb(math.tanh(a * lof))
    rho_hi = (arb(r) - pa * la * rho_lo) / ((1 - pa) * ha)
    assert rho_hi < 1 and rho_hi > -1
    h = lambda x: (1 + x) / 2 * (1 + x).log() + (1 - x) / 2 * (1 - x).log()
    return pa * h(rho_lo) + (1 - pa) * h(rho_hi)


def certify_interval(lo, hi, consts, stats):
    """S1 for the interval [lo, hi]. Returns a dictionary; "certified" is True only if every range passes."""
    J1lo, J1hi, target = consts["J1lo"], consts["J1hi"], consts["target"]
    lo, hi = Fraction(lo), Fraction(hi)
    assert 0 < lo <= 1 <= hi and lo < hi
    _, m = two_point(lo, hi)
    m_arb, lo_arb = to_arb(m), to_arb(lo)
    rA = None
    for cand in (0.25, 0.125, 0.0625, 0.03125):
        if 1 / (2 * m_arb) > target * Jbar_upper(cand) / arb(cand) ** 2:
            rA = cand
            break
    if rA is None:
        return dict(lo=str(lo), hi=str(hi), certified=False, failed="range A")
    epsC = None
    for k in range(8, 60):
        e = arb(2) ** (-k)
        lhs = 2 * LN2 / PI.sqrt() * (1 - (e / 2).sqrt())
        rhs = J1hi * e.sqrt() * (1 + (2 * lo_arb / e).log()) / (2 * lo_arb)
        if e * arb(1).exp() < 2 * lo_arb and lhs > rhs:
            epsC = k
            break
    if epsC is None:
        return dict(lo=str(lo), hi=str(hi), certified=False, failed="range C")
    grid = [rA] + [x for x in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.875) if x > rA]
    grid += [1 - 2.0 ** (-k) for k in range(3, epsC + 1)]
    grid = sorted(set(grid))
    cells, ncells, worst, how = list(zip(grid[:-1], grid[1:])), 0, None, {"M": 0, "bar": 0, "up": 0}
    Icache = {}

    def Ilo(r):
        if r not in Icache:
            Icache[r] = I_lower(r, lo, hi)
        return Icache[r]

    while cells:
        a, b = cells.pop()
        Ia = Ilo(a)
        ok, tag, ratio = False, None, None
        if Ia > target * (J1hi - M_exact(b)):
            ok, tag, ratio = True, "M", Ia / (target * (J1hi - M_exact(b)))
        elif b <= 0.5 and Ia / arb(a) ** 2 > target * Jbar_upper(b) / arb(b) ** 2:
            ok, tag, ratio = True, "bar", Ia / arb(a) ** 2 / (target * Jbar_upper(b) / arb(b) ** 2)
        elif b <= 1 - 2.0 ** (-23) and Ia > target * J_upper(b):
            ok, tag, ratio = True, "up", Ia / (target * J_upper(b))
        if ok:
            ncells += 1
            how[tag] += 1
            v = float(ratio.lower())
            worst = v if worst is None else min(worst, v)
        else:
            mid = (a + b) / 2
            if not (a < mid < b) or b - a < 2e-4 * (1 - a):
                return dict(lo=str(lo), hi=str(hi), certified=False, failed="range B at [%r, %r]" % (a, b))
            cells += [(a, mid), (mid, b)]
    stats["cells"] += ncells
    return dict(lo=str(lo), hi=str(hi), m=float(m), certified=True, r_A=rA, eps_C="2^-%d" % epsC, cells=ncells,
                passed_by=how, smallest_margin=worst)


def staircase(K0, steps):
    """Intervals that cover every law with l_max/l_min <= K0: with x_j = K0^(-j/steps), a law with smallest relative
    variance in [x_{j+1}, x_j] lives on [lo_j, hi_j], lo_j <= x_{j+1} and hi_j >= K0 x_j rounded outward to
    multiples of 1/65536."""
    out = []
    for j in range(steps):
        xj, xj1 = K0 ** (-j / steps), K0 ** (-(j + 1) / steps)
        lo = Fraction(math.floor(xj1 * 65536 - 1e-6), 65536)
        hi = Fraction(math.ceil(K0 * xj * 65536 + 1e-6), 65536)
        assert float(lo) <= xj1 and float(hi) >= K0 * xj
        out.append((lo, max(hi, Fraction(1))))
    return out


def main():
    t0 = time.time()
    K0 = float(sys.argv[sys.argv.index("--ratio") + 1]) if "--ratio" in sys.argv else 5.8
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 600
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    J1lo, J1hi = J1_bounds()
    J2lo, J2hi = J2_bounds()
    target = LN2 / J1lo
    consts = dict(J1lo=J1lo, J1hi=J1hi, target=target)
    mcrit_lo, mcrit_hi = J1lo / (2 * J2hi * LN2), J1hi / (2 * J2lo * LN2)
    kc = lambda m: (2 * m - 1) + ((2 * m - 1) ** 2 - 1).sqrt()
    say("J_1 in [%s, %s]; J_2 in [%s, %s]" % (J1lo.str(10), J1hi.str(10), J2lo.str(10), J2hi.str(10)))
    say("S2: m_crit = J_1/(2 J_2 ln 2) in [%s, %s]; K_crit in [%s, %s]" %
        (mcrit_lo.str(10), mcrit_hi.str(10), kc(mcrit_lo).str(10), kc(mcrit_hi).str(10)))

    formula = []
    for k, r in [(0.3, 0.2), (0.7, 0.6), (1.5, 0.9), (2.5, 0.5), (0.05, 0.95)]:
        ka, ra = acb(arb(k)), arb(r)
        u = real(P(ka) ** 2 + excess(ka, ra))
        v = real(P2_direct(ka, ra))
        assert u.overlaps(v), (k, r, u, v)
        formula.append(dict(kappa=k, r=r, plackett=u.str(12), direct=v.str(12), overlap=True))
    say("Plackett's identity against the direct formula: %d points, the enclosures overlap" % len(formula))

    stats = dict(cells=0)
    out = dict(script="certify_variance_infimum.py", precision_bits=ctx.prec, python=platform.python_version(),
               python_flint=flint.__version__, EPS="1/128", Y=8, integral_tolerance=TOL, seed=None,
               J1=[J1lo.str(14), J1hi.str(14)], J2=[J2lo.str(14), J2hi.str(14)],
               target_upper=target.str(14), m_crit=[mcrit_lo.str(12), mcrit_hi.str(12)],
               K_crit=[kc(mcrit_lo).str(12), kc(mcrit_hi).str(12)], formula_comparison=formula)

    out["symmetric"], out["corners"] = [], []
    for a in SYMMETRIC:
        res = certify_interval(1 - a, 1 + a, consts, stats)
        res["a"] = str(a)
        out["symmetric"].append(res)
        say("S1 symmetric [1 - %s, 1 + %s]: %s" % (a, a, res))
    for lo, hi in CORNERS:
        res = certify_interval(lo, hi, consts, stats)
        out["corners"].append(res)
        say("S1 corner [%s, %s] (ratio %.3f): %s" % (lo, hi, float(hi / lo), res))

    st = staircase(K0, steps)
    results = [certify_interval(lo, hi, consts, stats) for lo, hi in st]
    passed = sum(r["certified"] for r in results)
    margins = [r["smallest_margin"] for r in results if r["certified"]]
    out["ratio"] = dict(K0=K0, steps=steps, intervals=len(st), certified=passed, all_certified=passed == len(st),
                        smallest_margin=min(margins) if margins else None,
                        largest_m=max(r.get("m", 0) for r in results),
                        failures=[r for r in results if not r["certified"]],
                        intervals_list=[[str(lo), str(hi)] for lo, hi in st])
    say("S1 ratio K0 = %s: %d of %d staircase intervals certified; smallest margin of a cell %s; largest m %.5f" %
        (K0, passed, len(st), out["ratio"]["smallest_margin"], out["ratio"]["largest_m"]))

    out["off"] = []
    for a, r in OFF:
        Iu, Jl = I_upper(r, 1 - a, 1 + a), J_lower(r)
        bound = Iu / Jl / (LN2 / J1hi)
        ok = bool(bound < 1)
        out["off"].append(dict(a=str(a), variance_ratio=float((1 + a) / (1 - a)), r=r, m=float(1 + a * a),
                               I_upper=Iu.str(10), J_psi_lower=Jl.str(10), ratio_upper=bound.str(8), below_one=ok))
        say("S3 two-point law at 1 -+ %s (m = %.4f), r = %s: theta_var/theta_low(s0) <= %s, certified below one: %s" %
            (a, float(1 + a * a), r, bound.str(8), ok))

    out["controls"] = []
    for lo, hi in CONTROLS:
        res = certify_interval(lo, hi, consts, dict(cells=0))
        out["controls"].append(res)
        say("S4 control [%s, %s]: certified %s (%s)" % (lo, hi, res["certified"], res.get("failed", "")))
    out["controls_all_refused"] = not any(r["certified"] for r in out["controls"])

    out["certified_integrals"] = len(_cache)
    out["cells_total"] = stats["cells"]
    out["seconds"] = round(time.time() - t0, 1)
    say("certified integrals %d; cells %d; %.0f s" % (len(_cache), stats["cells"], time.time() - t0))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "certificate.json", "w", newline="\n") as fh:
        fh.write(json.dumps(out, indent=1) + "\n")
    with open(OUT / "console.txt", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
