r"""certify_covers.py: certified comparison of the first-moment constant of the (7, 2) regular cover with the
co-partition constants theta_k (note a working note, Section 2). Paper 1A, threshold, second rerun.
Every number marked CERTIFIED below is an enclosure in ball arithmetic (Arb through python-flint).

Objects (rerun note threshold.md, Proposition D). p_m(c) = Pr(max_j (G_j - Gbar) <= c) for m independent
standard normals, L_m = ln(1/p_m), A_m = 2 int_0^inf L_m(c) dc, s0 = 1/sqrt(2 pi),
    theta_m = ln m (m - 1) / (sqrt(m) s0 A_m),      theta_{m,r} = [ln C(m,r)/ln m] sqrt((m - r)/(r (m - 1))) theta_m.

Part A. The ratio theta_{7,2}/theta_7 = (ln 21/ln 7) sqrt(5/12), enclosed in Arb. It does not involve A_7.

Part B. Enclosure of A_7, hence of theta_7 and theta_{7,2}.
  (i) p_m(c) = sqrt(2 pi m) f_c^{*m}(0), f_c = phi 1{y <= c}, because G - Gbar is independent of Gbar. By Fourier
      inversion and a shift of the line of integration (the integrand is entire and is O(|x|^-m) uniformly on strips),
          p_m(c) = sqrt(m/(2 pi)) int_R fhat(x - i tau)^m dx,
          fhat(x - i tau) = int_{-inf}^c phi(y) e^{tau y} e^{i x y} dy = (1/2) exp(c tau - c^2/2) e^{i c x} erfcx(z),
          z = (tau - c + i x)/sqrt 2,
      for every real tau. erfcx(z) = exp(z^2) erfc(z) is evaluated as U(1/2, 1/2, z^2)/sqrt(pi) for Re z > 2
      (DLMF 13.6.6, as in thresholdproof_certify_upper.py), as 2 exp(z^2) - erfcx(-z) for Re z < -2, and as exp(z^2) erfc(z) on
      balls with |Re z| < 4; on a ball that fits none of the three the integrand returns a non-finite value, so the
      integration routine bisects. tau is the saddle point tau = h(tau - c) in floating point (any real tau is
      valid), moved to c + 0.3 when it is within 0.3 of c.
  (ii) Tail. With g(y) = phi(y) e^{tau y} = exp(tau^2/2) phi(y - tau): if c <= tau, g increases on (-inf, c] and one
      integration by parts gives |fhat(x - i tau)| <= 2 g(c)/|x|. If c > tau, fhat is the transform of g over the
      whole line, exp(tau^2/2) exp(-(x - i tau)^2/2 ...) of modulus exp(tau^2/2) exp(-x^2/2), minus the transform over
      [c, inf), where g decreases, of modulus at most 2 g(c)/|x|. So with B = 2 exp(tau^2/2) phi(c - tau),
          |fhat(x - i tau)| <= 1{c > tau} exp(tau^2/2) exp(-x^2/2) + B/|x|,
      and by (u + v)^m <= 2^(m-1)(u^m + v^m) the part of the integral over |x| > X is at most
          2 * 2^(m-1) [B^m X^(1-m)/(m - 1) + 1{c > tau} exp(m tau^2/2) exp(-m X^2/2)/(m X)].
  (iii) L_m is decreasing, and convex because p_m is log-concave (p_m(c) is the standard normal measure of c K for a
      convex set K, and the Gaussian measure is log-concave: Prekopa's theorem). So on a cell [a, b] with midpoint x,
          (b - a) L_m(x) <= int_a^b L_m <= (b - a)(L_m(a) + L_m(b))/2        (Hermite-Hadamard).
      Near zero, delta L_m(delta) <= int_0^delta L_m <= m delta (ln(1/delta) + 1 + ln sqrt(2 pi)) + m delta^3/24,
      the upper bound from p_m(c) >= (2 Phi(c/2) - 1)^m >= (c phi(c/2))^m. Beyond C: 0 <= L_m(c) <= 2 m (1 - Phi(c))
      once m (1 - Phi(C)) <= 1/2, so 0 <= int_C^inf L_m <= 2 m phi(C)/C^2.
      Grid points are integers times 2^-40, with even numerators at cell ends, so that midpoints are exact.
      The run also reports the enclosure that uses monotonicity only (right and left end values), which is wider.

Part C. theta_k < theta_{7,2} for every k >= 2.
  k = 2, 3: theta_2 = ln 2/(s0 J_1) and theta_3 = ln 3/(s0 J_{3,1}), bounded above with the certified lower ends of
      J_1 and J_{3,1} in results/bracket_certified.json and results/threeway_constant_certified.json.
  k = 4..39: A_k >= delta0 L_k(delta0) + sum over cells of (b - a) L_k(midpoint), evaluated as in Part B.
  k = 40..499: for every eta > 0 and s >= 0,  L_k(c) >= k Gamma(c + eta, s) - s k eta + ln(2 Phi(eta sqrt k) - 1),
      Gamma(u, s) = -s^2/2 - ln Phi(u - s) (Lemma L of the note, with a general eta; proof in the note). The
      right side decreases in c, so A_k >= 2 sum over cells [a, b] of (b - a) max(0, value at b), with (eta, s)
      chosen per cell in floating point and the value enclosed in Arb.
  k >= 500: with eta = k^(-1/2) and s = 0, A_k >= 2 k G3 - 2 ln 2 sqrt(k) - 6 ln(1/q1), G3 = int_0^3 ln(1/Phi),
      q1 = 2 Phi(1) - 1, so theta_k <= b(k) = ln k / (s0 (2 G3 sqrt k - 2 ln 2 - 6 ln(1/q1)/sqrt k)), which decreases
      for k >= 8 (note). b(500) is enclosed.

Checks written to the output: the sign of the second difference L_7(a) + L_7(b) - 2 L_7(midpoint) on every cell of
Part B (certainly negative on none, if L_7 is convex; undecided where it is smaller than the enclosures' radii), the
enclosures of ln p_7 against kway_independent.ln_p (floating point) at every 25th
evaluated point of Part B, and J_7 against results/kway_independent.json.

  python checks/certify_covers.py            # about 9 minutes on 4 cores
Output: results/thresholdproof-second-moment/covers_certified.json. Deterministic, no random numbers.
"""
import json, math, sys, time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

from flint import arb, acb, ctx
from scipy import optimize, special

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kway_independent as kw

RES = Path(__file__).resolve().parents[2] / "results"
OUT = RES / "thresholdproof-second-moment"
PREC = 96
PREC_BIG = 128
DEN = 2 ** 40


def hz(x):
    return math.sqrt(2 / math.pi) / special.erfcx(x / math.sqrt(2))


def saddle(c):
    """Floating-point solution of tau = h(tau - c); any real tau gives a valid enclosure, so a fallback is harmless."""
    f = lambda t: t - hz(t - c)
    try:
        return optimize.brentq(f, 0.0, 1.0 / c + c + 5, xtol=1e-13)
    except ValueError:
        return 1.0 / c if c < 1 else 0.0


def erfcx(z):
    """exp(z^2) erfc(z) on a complex ball. Three forms, each valid where it is used: U(1/2, 1/2, z^2)/sqrt(pi) when
    Re z is certainly above 1/20, the reflection 2 exp(z^2) - erfcx(-z) when it is certainly below -1/20, and the
    product exp(z^2) erfc(z), valid everywhere, otherwise."""
    half = acb(0.5)
    re = z.real
    if re > 0.05:
        return (z * z).hypgeom_u(half, half) / acb.pi().sqrt()
    if re < -0.05:
        mz = -z
        return 2 * (z * z).exp() - (mz * mz).hypgeom_u(half, half) / acb.pi().sqrt()
    return (z * z).exp() * z.erfc()


def p_enclosure(m, num, rel_bits=24):
    """Ball containing p_m(c) for c = num/DEN."""
    ctx.prec = PREC if m <= 8 else PREC_BIG
    c = num / DEN
    tau = saddle(c)
    if abs(tau - c) < 0.4:
        tau = c + 0.4 if tau >= c else c - 0.4
    ca = arb(num) / DEN
    ta = arb(tau)
    sq2 = arb(2).sqrt()
    I1 = acb(0, 1)

    def F(x, an):
        z = (ta - ca + I1 * x) / sq2
        return ((I1 * ca * x).exp() * erfcx(z)) ** m

    e_tau = (ta * ta / 2).exp()
    B = 2 * e_tau * (-((ca - ta) ** 2) / 2).exp() / (2 * arb.pi()).sqrt()
    pref = (ca * ta - ca * ca / 2).exp() / 2
    front = (arb(m) / (2 * arb.pi())).sqrt()
    gauss = c > tau
    acc = acb(0); lo = 0.0; X = 8.0
    for _ in range(40):
        acc += acb.integral(F, acb(lo), acb(X), rel_tol=arb(2) ** (-rel_bits - 6), abs_tol=arb(2) ** (-2000),
                            eval_limit=10 ** 7, depth_limit=10 ** 5)
        Xa = arb(X)
        tail = front * 2 * arb(2) ** (m - 1) * B ** m * Xa ** (1 - m) / (m - 1)
        if gauss:
            tail += front * 2 * arb(2) ** (m - 1) * e_tau ** m * (-(m * Xa * Xa) / 2).exp() / (m * Xa)
        main = front * pref ** m * 2 * acc.real
        if main.is_finite() and main > 0 and tail < main * arb(2) ** (-rel_bits):
            break
        lo = X; X *= 2
    return main + tail.upper() * arb("0 +/- 1")


def L_task(args):
    m, num, rel_bits, check = args
    p = p_enclosure(m, num, rel_bits)
    lnp = kw.ln_p(m, num / DEN) if check else None
    if not p.is_finite() or not (p > 0):
        return (m, num, None, lnp)
    return (m, num, (-p.log()).str(30, more=True), lnp)


def parse(s):
    return arb(s)


def grid_B():
    """Cells for Part B: geometric with ratio about 1 + 1/128 from 2^-22 to 1, then steps 1/128, 1/64, 1/32 to 6.5.
    Returns the list of cell ends as even integers (numerators over DEN)."""
    ends = [DEN >> 22]
    x = ends[0]
    while x < DEN:
        y = int(x * (1 + 1 / 128))
        y += y & 1
        if y <= x:
            y = x + 2
        if y > DEN:
            y = DEN
        ends.append(y)
        x = y
    for lo, hi, h in [(1, 2, 128), (2, 3.5, 64), (3.5, 6.5, 32)]:
        n = round((hi - lo) * h)
        for i in range(1, n + 1):
            ends.append(int(lo * DEN) + i * (DEN // h))
    return ends


def grid_C():
    """Cells for Part C, k = 4..39: [0, 2^-10], geometric with ratio about 1.25 to 1, then steps 1/4 to 6."""
    ends = [DEN >> 10]
    x = ends[0]
    while x < DEN:
        y = int(x * 1.25)
        y += y & 1
        if y > DEN:
            y = DEN
        ends.append(y)
        x = y
    for i in range(1, 21):
        ends.append(DEN + i * (DEN // 4))
    return ends


def q_of(x):
    """2 Phi(x) - 1 = erf(x/sqrt 2) for an arb x."""
    return (x / arb(2).sqrt()).erf()


def chernoff_value(k, b, eta, s):
    """Arb enclosure of k Gamma(b + eta, s) - s k eta + ln(2 Phi(eta sqrt k) - 1)."""
    ba, ea, sa = arb(b), arb(eta), arb(s)
    Phi = (-(ba + ea - sa) / arb(2).sqrt()).erfc() / 2
    return k * (-(sa * sa) / 2 - Phi.log()) - sa * k * ea + q_of(ea * arb(k).sqrt()).log()


def chernoff_lower(k):
    """Certified lower bound of A_k from the Chernoff bound, cells [a, b] with parameters optimized in floating point
    (three starts per cell; any eta > 0 and s >= 0 give a valid bound)."""
    ctx.prec = PREC
    cs = [0.0] + [2.0 ** (-10 + 0.25 * i) for i in range(0, 33)] + [0.25 + i / 16 for i in range(1, 93)]
    total = arb(0)
    prev = None

    def par(w):
        return math.exp(min(max(w[0], -30.0), 3.0)), math.exp(min(max(w[1], -30.0), 6.0))

    def neg(w, b):
        eta, s = par(w)
        return -(k * (-s * s / 2 - special.log_ndtr(b + eta - s)) - s * k * eta
                 + math.log(max(2 * special.ndtr(eta * math.sqrt(k)) - 1, 1e-300)))
    for a, b in zip(cs[:-1], cs[1:]):
        starts = [[-0.5 * math.log(k), 0.0], [-0.5 * math.log(k) - 1, 1.0], [-0.5 * math.log(k), -2.0]]
        if prev is not None:
            starts.append(prev)
        best = None
        for v0 in starts:
            r = optimize.minimize(neg, v0, args=(b,), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
            if best is None or r.fun < best.fun:
                best = r
        prev = list(best.x)
        eta, s = par(best.x)
        val = chernoff_value(k, b, eta, s)
        if val.is_finite() and val > 0:
            total += (arb(b) - arb(a)) * val.lower()
    return k, (2 * total).lower().str(20, more=True)


def main():
    ctx.prec = PREC
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    out = {"status": "CERTIFIED where marked: Arb ball arithmetic (python-flint), %d bits" % PREC,
           "script": "paper1a/code/checks/certify_covers.py"}
    S0 = 1 / (2 * arb.pi()).sqrt()

    ratio = (arb(21).log() / arb(7).log()) * (arb(5) / 12).sqrt()
    out["A_ratio_theta72_over_theta7"] = {"enclosure": ratio.str(30, more=True), "lower": ratio.lower().str(20),
                                          "greater_than_one_certified": bool(ratio > 1)}
    print("Part A: ratio", ratio.str(25), "> 1:", ratio > 1, flush=True)

    m = 7
    ends = grid_B()
    pts = sorted(set(ends) | {(a + b) // 2 for a, b in zip(ends[:-1], ends[1:])})
    with Pool(4) as pool:
        res = pool.map(L_task, [(m, n, 24, i % 25 == 0) for i, n in enumerate(pts)], chunksize=16)
    Lv = {}; maxdiff = 0.0; bad = 0; nchk = 0
    for (_, n, s, lnp) in res:
        if s is None:
            bad += 1; continue
        Lv[n] = parse(s)
        if lnp is not None:
            nchk += 1
            maxdiff = max(maxdiff, abs(float(Lv[n].mid()) + lnp) / max(1.0, abs(lnp)))
    print("Part B: %d points, %d failed, largest relative difference from kway_independent.ln_p %.2e at %d points, %.0f s"
          % (len(pts), bad, maxdiff, nchk, time.time() - t0), flush=True)
    assert bad == 0
    lo = arb(0); hi = arb(0); lo_mono = arb(0); hi_mono = arb(0); sd_pos = 0; sd_neg = 0; sd_und = 0
    for a, b in zip(ends[:-1], ends[1:]):
        x = (a + b) // 2
        h = arb(b - a) / DEN
        lo += h * Lv[x]; hi += h * (Lv[a] + Lv[b]) / 2
        lo_mono += h * Lv[b]; hi_mono += h * Lv[a]
        sd = Lv[a] + Lv[b] - 2 * Lv[x]
        if sd > 0:
            sd_pos += 1
        elif sd < 0:
            sd_neg += 1
        else:
            sd_und += 1
    delta = arb(ends[0]) / DEN
    z_lo = delta * Lv[ends[0]]
    z_hi = m * delta * ((1 / delta).log() + 1 + (2 * arb.pi()).sqrt().log()) + m * delta ** 3 / 24
    C = arb(ends[-1]) / DEN
    Q = (C / arb(2).sqrt()).erfc() / 2
    assert m * Q < 0.5
    t_hi = 2 * m * (-(C * C) / 2).exp() / (2 * arb.pi()).sqrt() / (C * C)
    A_lo = 2 * (lo + z_lo); A_hi = 2 * (hi + z_hi + t_hi)
    A_lo_mono = 2 * (lo_mono + z_lo); A_hi_mono = 2 * (hi_mono + z_hi + t_hi)
    A7_lo = A_lo.lower(); A7_hi = A_hi.upper()
    a71 = arb(6) / arb(7).sqrt()
    th7_lo = (arb(7).log() * a71 / (S0 * A7_hi)).lower(); th7_hi = (arb(7).log() * a71 / (S0 * A7_lo)).upper()
    th72_lo = (ratio * th7_lo).lower(); th72_hi = (ratio * th7_hi).upper()
    J7rec = json.load(open(RES / "kway_independent.json"))["theta"]["7"]["J_k"]
    A7rec = J7rec * 6 / math.sqrt(7)
    out["B"] = {"m": 7, "cells": len(ends) - 1, "points": len(pts),
                "A7_lower": A7_lo.str(20), "A7_upper": A7_hi.str(20),
                "A7_monotone_only_lower": A_lo_mono.lower().str(20), "A7_monotone_only_upper": A_hi_mono.upper().str(20),
                "theta7_lower": th7_lo.str(20), "theta7_upper": th7_hi.str(20),
                "theta72_lower": th72_lo.str(20), "theta72_upper": th72_hi.str(20),
                "second_differences": {"cells_certainly_positive": sd_pos, "cells_certainly_negative": sd_neg,
                                       "cells_undecided_within_the_enclosures": sd_und},
                "A7_from_kway_independent_json": A7rec,
                "record_inside_enclosure": bool(A7_lo <= A7rec and A7rec <= A7_hi),
                "max_rel_diff_lnp_vs_kway_independent": maxdiff, "points_compared": nchk}
    print("Part B: A_7 in [%s, %s]; theta_7 in [%s, %s]; theta_{7,2} in [%s, %s]; record %.9f inside: %s"
          % (A7_lo.str(12), A7_hi.str(12), th7_lo.str(10), th7_hi.str(10), th72_lo.str(10), th72_hi.str(10), A7rec,
             out["B"]["record_inside_enclosure"]), flush=True)
    json.dump(out, open(OUT / "covers_certified.json", "w"), indent=1)
    json.dump({"note": "enclosures of L_7(c) = ln(1/p_7(c)) at c = numerator/2^40 (Part B of certify_covers.py)",
               "L7": {str(n): Lv[n].str(25, more=True) for n in pts}}, open(OUT / "covers_L7_points.json", "w"))

    target = th72_lo
    Cres = {}
    low = json.load(open(RES / "bracket_certified.json")); three = json.load(open(RES / "threeway_constant_certified.json"))
    J1_lo = parse(low["J1"][0]).lower(); J31_lo = parse(three["J31"][0]).lower()
    th2_up = (arb(2).log() / (S0 * J1_lo)).upper(); th3_up = (arb(3).log() / (S0 * J31_lo)).upper()
    endsC = grid_C()
    tasks = []
    for k in range(4, 40):
        tasks.append((k, endsC[0], 14, False))
        for a, b in zip(endsC[:-1], endsC[1:]):
            tasks.append((k, (a + b) // 2, 14, False))
    with Pool(4) as pool:
        res = pool.map(L_task, tasks, chunksize=8)
    Lk = {}
    for (k, n, s, lnp) in res:
        assert s is not None, (k, n)
        Lk[(k, n)] = parse(s)
    worst = None
    for k in range(4, 40):
        tot = arb(endsC[0]) / DEN * Lk[(k, endsC[0])]
        for a, b in zip(endsC[:-1], endsC[1:]):
            tot += arb(b - a) / DEN * Lk[(k, (a + b) // 2)]
        Alo = (2 * tot).lower()
        th_up = (arb(k).log() * (k - 1) / (arb(k).sqrt() * S0 * Alo)).upper()
        Cres[k] = {"A_lower": Alo.str(15), "theta_upper": th_up.str(12), "method": "midpoint cells",
                   "below_theta72_lower": bool(th_up < target)}
        if k != 7 and (worst is None or float(th_up.upper()) > worst[1]):
            worst = (k, float(th_up.upper()))
    print("Part C direct: k = 4..39 done, %.0f s; largest upper bound for k != 7: theta_%d <= %.6f" %
          (time.time() - t0, worst[0], worst[1]), flush=True)
    with Pool(4) as pool:
        res = pool.map(chernoff_lower, list(range(40, 500)), chunksize=10)
    for k, s in res:
        Alo = parse(s).lower()
        th_up = (arb(k).log() * (k - 1) / (arb(k).sqrt() * S0 * Alo)).upper()
        Cres[k] = {"A_lower": Alo.str(15), "theta_upper": th_up.str(12), "method": "Chernoff cells",
                   "below_theta72_lower": bool(th_up < target)}
    G3 = acb.integral(lambda y, an: -((-(y) / acb(2).sqrt()).erfc() / 2).log(analytic=an), acb(0), acb(3)).real
    q1 = q_of(arb(1))
    k0 = arb(500)
    b500 = k0.log() / (S0 * (2 * G3 * k0.sqrt() - 2 * arb(2).log() - 6 * (-(q1.log())) / k0.sqrt()))
    allk = all(v["below_theta72_lower"] for kk, v in Cres.items())
    out["C"] = {"target_theta72_lower": target.str(20), "k": {str(k): v for k, v in sorted(Cres.items())},
                "G3": G3.str(20, more=True), "b500": b500.str(20, more=True), "b500_below_target": bool(b500 < target),
                "theta_2_upper_from_bracket_certified_json": th2_up.str(12),
                "theta_3_upper_from_threeway_constant_certified_json": th3_up.str(12),
                "k2_k3_below_target": bool(th2_up < target and th3_up < target),
                "all_k_4_to_499_below_target": allk,
                "largest_upper_bound_k_not_7_in_4_39": {"k": worst[0], "theta_upper": worst[1]},
                "largest_chernoff_upper_40_499": max(float(parse(Cres[k]["theta_upper"]).upper()) for k in range(40, 500))}
    out["certified_theta72_exceeds_every_theta_k"] = bool(allk and (b500 < target) and (th2_up < target)
                                                          and (th3_up < target))
    out["seconds"] = round(time.time() - t0, 1)
    import flint, scipy, platform
    out["versions"] = {"python": platform.python_version(), "python-flint": flint.__version__, "scipy": scipy.__version__}
    json.dump(out, open(OUT / "covers_certified.json", "w"), indent=1)
    print("Part C: all k: %s; b(500) = %s; total %.0f s" % (out["certified_theta72_exceeds_every_theta_k"],
                                                           b500.str(10), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
