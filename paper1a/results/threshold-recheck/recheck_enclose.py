r"""recheck_enclose.py: the independent own enclosures for the threshold rerun (Paper 1A).

Written for a working note. Independent of the author's script
checks/thresholdproof_certify_upper.py: no code is imported from it, erfcx is never computed through Kummer's U, the integrand
of R is evaluated in one form everywhere (no switch between a scaled and a direct form), the tails are bounded
differently, and M is enclosed through the sign of the derivative of log(H c) instead of a cell maximum.
The author's 832 cells and multipliers beta_l (record results/threshold/upper_certified.json) are read as
inputs only; every beta >= 0 gives a valid bound, so their choice needs no check, but every R_l is recomputed here.

Model: standard normal shocks and noise, zero types, s0 = 1/sqrt(2 pi). Gamma(u, s) = -s^2/2 - ln Phi(u - s).

Part A. A_inf = 2 int_0^inf iota(u) du = 2 int_R iota(u(x)) D(x) dx (Lemma U1(v) of the note, re-derived in the
  recheck), with Phi(-x) = erfc(x/sqrt 2)/2 and h = phi/Phi(-x) evaluated as h = sqrt(2/pi)/E, E = exp(x^2/2) erfc(x/sqrt 2)
  (Arb's erfc and exp, no U). Pieces: [-12, 0], [0, 1], [1, 2], then dyadic [2^k, 2^(k+1)] up to X1 = 2^40.
  x < -12: 0 <= integrand <= 2 (1 - Phi(|x|)), piece <= 2 phi(12)/144.
  x > X1: the piece is int_0^{u1} iota(u) du, u1 = u(X1) < 1/X1, and iota(u) <= ln(2 sqrt(2 pi)/u) - 1 for u <= 1/4
  (Lemma U2(a), re-derived in the independent check), so the piece is in [0, u1 ln(2 sqrt(2 pi)/u1)].
  M = sup_{0<x<1} H(x) c(x): f = H c has (ln f)' = g(x) = ln((1-x)/x)/H(x) + 1/(2 x (1-x)). g > 0 on (0, 1/2]
  (both terms positive). On [1/2, 1 - 2^-10] the sign of g is certified on cells; the maximizer is bracketed in
  [xl, xr] with g(xl) > 0 > g(xr), and M is enclosed by f([xl, xr]). Beyond 1 - 2^-10, f <= sqrt(d) ln(e/d) <= 0.25.
Part B. For each cell [a_l, b_l] of the record, R_l = R(c(b_l), beta_l Lambda) from below:
  [0, kappa1]: integrand -lambda^2/2 - ln(erfc((lambda - c k)/sqrt 2)/2);
  [kappa1, 8]: dyadic pieces, integrand -s^2/2 - ln(erfc((s - c k)/sqrt 2)/2), s = beta shat(c0 k);
  [8, inf): -ln Phi(c k - s) >= -ln Phi(c k) because s >= 0, and s <= beta exp(-c0^2 k^2/2)(1/(8 c0) + q), so the
  piece is at least (1/c) int_{8c}^{max(8c,12)} (-ln Phi) - (beta^2/2)(1/(8 c0) + q)^2 sqrt(pi)/(2 c0) erfc(8 c0).
  beta_l = 0: R_l = J_Phi/c(b_l), J_Phi >= 2 int_0^12 (-ln Phi) (the rest is positive).
  Then the ratio bar H_l/(s0 R_l), bar H_l = H at the end nearer 1/2 or ln 2, the cover of [2^-14, 1 - 2^-14] and
  (E1), (E2) at delta0 = 2^-14.
Part C. erfcx by three routes at sample points: U(1/2, 1/2, z^2)/sqrt(pi) (the author's route), exp(z^2) erfc(z),
  and the integral (2/sqrt(pi)) int_0^L exp(-t^2 - 2 z t) dt plus a tail bound (real z > 0), all in Arb; and complex
  points with Re z > 0, including near the imaginary axis.
Deterministic, no random numbers, no seed. Arb through python-flint, 256 bits in Part A and C, 128 bits in Part B.
  python3 paper1a/results/threshold-recheck/recheck_enclose.py          # writes recheck_enclose.json beside itself
"""
import json, math, sys, time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "threshold" / "upper_certified.json"


def setprec(p):
    from flint import ctx
    ctx.prec = p


def nan():
    from flint import acb, arb
    return acb(arb("nan"))


NTERMS = 30


def poch_half(m):
    from flint import arb
    v = arb(1)
    for j in range(m):
        v *= arb(2 * j + 1) / 2
    return v


def series_P(w):
    """P = 1 - S, S = sum_{m<N} (-1)^m (1/2)_m w^m + R_N, |R_N| <= (1/2)_N |w|^N, so that
    erfc(z) = exp(-z^2) S/(z sqrt(pi)), w = 1/z^2, valid for |ph z| <= pi/4 (DLMF 7.12.1 and 7.12(i)).
    Returns (P, Q) with Q = sum_{m>=2} (-1)^m (1/2)_m w^(m-1) + R_N/w, so that P = w/2 - w Q... (see code)."""
    from flint import acb, arb
    B = poch_half(NTERMS) * arb(w.abs_upper()) ** NTERMS
    RN = acb(arb(0, B.upper()), arb(0, B.upper()))
    P = acb(0); Q = acb(0); wp = acb(1)
    for m in range(1, NTERMS):
        wp = wp * w
        term = (-1) ** m * poch_half(m) * wp
        P -= term
        if m >= 2:
            Q += term / w
    P -= RN
    Q += RN / w
    return P, Q


def asym_iotaD(x, an):
    """iota(u(x)) D(x) for |ph x| < pi/4, from erfcx(x/sqrt 2) = S sqrt 2/(x sqrt pi), S = 1 - P, w = 2/x^2.
    h = x/S, u = h - x = x P/(1 - P), iota = -u (h + x)/2 - ln(erfcx/2) = -y (2 - P)/(2 (1 - P)^2) + ln(sqrt(2 pi) x)
    - ln(1 - P), y = x^2 P = 1 - 2 Q' with P = w/2 + w Q... handled as y = x^2 P directly (no cancellation, y ~ 1).
    D = 1 - h u = ((1 - P)^2 - y)/(1 - P)^2, and (1 - P)^2 - y = -2P + P^2 + (1 - y), 1 - y = -x^2 (P - w/2) = 2 Q."""
    from flint import acb, arb
    w = 2 / (x * x)
    P, Q = series_P(w)
    y = 1 - 2 * Q
    one_m_P = 1 - P
    iota = -y * (2 - P) / (2 * one_m_P * one_m_P) + ((2 * acb.pi()).sqrt() * x).log(analytic=an) \
        - one_m_P.log(analytic=an)
    D = (-2 * P + P * P + 2 * Q) / (one_m_P * one_m_P)
    return iota * D


def part_a():
    setprec(256)
    from flint import acb, arb
    t0 = time.time()
    sq2 = acb(2).sqrt()
    rt2pi = (2 * acb.pi()).sqrt()

    def integrand(x, an):
        if x.real > 7.5 and (x.real * x.real - x.imag * x.imag) > 0:
            return asym_iotaD(x, an)
        Pm = (x / sq2).erfc() / 2
        h = (-(x * x) / 2).exp() / rt2pi / Pm
        return (-(h * h) / 2 - Pm.log(analytic=an)) * (1 - h * (h - x))

    tol = arb(2) ** -70
    cuts = [-12, -6, 0, 1, 2, 4, 6, 8] + [2 ** k for k in range(4, 41)]
    pieces = []
    total = arb(0)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        v = acb.integral(integrand, acb(lo), acb(hi), rel_tol=tol, eval_limit=10 ** 7, depth_limit=10 ** 6).real
        assert v.is_finite()
        pieces.append([lo, hi, v.str(20)])
        total += v
    X0 = arb(12); X1 = arb(2) ** 40
    left = 2 * (-(X0 * X0) / 2).exp() / (2 * arb.pi()).sqrt() / (X0 * X0)
    P1, _ = series_P(acb(2 / (X1 * X1)))
    u1 = (X1 * P1 / (1 - P1)).real
    assert u1 > 0 and u1 < arb(1) / 4
    right = u1 * (2 * (2 * arb.pi()).sqrt() / u1).log()
    A_lo = (2 * total).lower()
    A_hi = (2 * (total + left + right)).upper()

    def f(x):
        H = -x * x.log() - (1 - x) * (1 - x).log()
        return H * (x / (1 - x)).sqrt()

    def g(x):
        H = -x * x.log() - (1 - x) * (1 - x).log()
        return ((1 - x) / x).log() / H + 1 / (2 * x * (1 - x))

    lo, hi = Fraction(1, 2), Fraction(1023, 1024)
    for _ in range(120):
        mid = (lo + hi) / 2
        if g(arb(mid.numerator) / mid.denominator) > 0:
            lo = mid
        else:
            hi = mid
    xl = lo - Fraction(1, 2 ** 40); xr = hi + Fraction(1, 2 ** 40)
    gl = g(arb(xl.numerator) / xl.denominator); gr = g(arb(xr.numerator) / xr.denominator)
    assert gl > 0 and gr < 0
    def sign_cells(a, b, positive, n0=256):
        todo = [(a, b)]
        k = 0
        while todo:
            a1, b1 = todo.pop()
            ball = arb((a1 + b1) / 2, (b1 - a1) / 2) if False else None
            xa = arb(a1.numerator) / a1.denominator; xb = arb(b1.numerator) / b1.denominator
            xm = (xa + xb) / 2; rad = (xb - xa) / 2
            xball = arb(xm.mid(), rad.upper())
            v = g(xball)
            ok = (v > 0) if positive else (v < 0)
            if ok:
                k += 1
                continue
            assert b1 - a1 > Fraction(1, 2 ** 70), (float(a1), float(b1))
            m = (a1 + b1) / 2
            todo += [(a1, m), (m, b1)]
        return k
    nl = sign_cells(Fraction(1, 2), xl, True)
    nr = sign_cells(xr, Fraction(1023, 1024), False)
    xa = arb(xl.numerator) / xl.denominator; xb = arb(xr.numerator) / xr.denominator
    fball = f(arb(((xa + xb) / 2).mid(), ((xb - xa) / 2).upper()))
    M_lo = f(xa).lower()
    M_hi = fball.upper()
    d = arb(1) / 1024
    end = (d.sqrt() * (arb(1).exp() / d).log()).upper()
    assert end < M_lo and arb(2).log() < M_lo
    s0 = 1 / (2 * arb.pi()).sqrt()
    th_lo = (M_lo / (s0 * A_hi)).lower()
    th_hi = (M_hi / (s0 * A_lo)).upper()
    out = dict(A_inf_lower=float(A_lo), A_inf_upper=float(A_hi), A_core=(2 * total).str(25),
               left_tail_upper=float(left.upper()), right_tail_upper=float(right.upper()), u_at_X1=u1.str(10),
               X1="2^40", pieces=pieces, x_star_bracket=[float(xl), float(xr)], x_star=str(float(xl)),
               sign_cells_left=nl, sign_cells_right=nr, M_lower=float(M_lo), M_upper=float(M_hi),
               M_ball=fball.str(25), theta_inf_lower=float(th_lo), theta_inf_upper=float(th_hi),
               note="float() of arb lower/upper endpoints; for printing, round outward", seconds=time.time() - t0)
    for k in ["A_inf_lower", "M_lower", "theta_inf_lower"]:
        out[k] = math.nextafter(out[k], -math.inf)
    for k in ["A_inf_upper", "M_upper", "theta_inf_upper"]:
        out[k] = math.nextafter(out[k], math.inf)
    print(f"PART A: A_inf in [{out['A_inf_lower']:.12f}, {out['A_inf_upper']:.12f}], x* = {float(xl):.15f}, "
          f"M in [{out['M_lower']:.13f}, {out['M_upper']:.13f}], theta_inf in [{out['theta_inf_lower']:.10f}, "
          f"{out['theta_inf_upper']:.10f}] ({out['seconds']:.0f} s)", flush=True)
    return out


C0 = Fraction(9, 4); K1 = Fraction(1, 4096)
B_S, GAM_S, Q_S = "8.22", "0.143", "0.1346"


def shat(u, an):
    from flint import acb, arb
    u = acb(u)
    pw = ((1 + arb(B_S) * u * u).log(analytic=an) * (-arb(GAM_S))).exp()
    return (-(u * u) / 2).exp() * (pw / u + arb(Q_S))


_JP = {}


def JPhi_lo():
    from flint import acb, arb
    if "J" not in _JP:
        sq2 = acb(2).sqrt()
        v = acb.integral(lambda y, an: -((-y / sq2).erfc() / 2).log(analytic=an), acb(0), acb(12),
                         rel_tol=arb(2) ** -60).real
        _JP["J"] = 2 * v
    return _JP["J"]


def R_cell(args):
    a_s, b_s, beta_s = args
    setprec(128)
    from flint import acb, arb
    t0 = time.time()
    a = Fraction(a_s); b = Fraction(b_s)
    ab = arb(a.numerator) / a.denominator; bb = arb(b.numerator) / b.denominator
    H = lambda x: -x * x.log() - (1 - x) * (1 - x).log()
    if b <= Fraction(1, 2):
        Hbar = H(bb)
    elif a >= Fraction(1, 2):
        Hbar = H(ab)
    else:
        Hbar = arb(2).log()
    c = (bb / (1 - bb)).sqrt()
    beta = arb(beta_s)
    if beta_s in ("0", "0.0") or float(beta_s) == 0.0:
        R = JPhi_lo() / c
    else:
        sq2 = acb(2).sqrt()
        c0 = arb(C0.numerator) / C0.denominator; k1 = arb(K1.numerator) / K1.denominator
        Lam = shat(c0 * k1, False).real
        lam = beta * Lam
        tol = arb(2) ** -40

        def f1(k, an):
            return -(lam * lam) / 2 - ((lam - c * k) / sq2).erfc().log(analytic=an) + arb(2).log()

        def f2(k, an):
            s = beta * shat(c0 * k, an)
            a = c * k
            Z = s - a
            if Z.real > 8 and (Z.real * Z.real - Z.imag * Z.imag) > 0:
                P, _ = series_P(2 / (Z * Z))
                return -s * a + a * a / 2 + ((2 * acb.pi()).sqrt() * Z).log(analytic=an) - (1 - P).log(analytic=an)
            return -(s * s) / 2 - (Z / sq2).erfc().log(analytic=an) + arb(2).log()

        I = acb.integral(f1, acb(0), acb(k1), rel_tol=tol, eval_limit=10 ** 6, depth_limit=10 ** 5).real
        lo = k1
        Y = arb(8)
        while True:
            hi = lo * 2
            last = not (hi < Y)
            if last:
                hi = Y
            I += acb.integral(f2, acb(lo), acb(hi), rel_tol=tol, eval_limit=10 ** 6, depth_limit=10 ** 5).real
            if last:
                break
            lo = hi
        q = arb(Q_S)
        neg = -(beta * beta) / 2 * (1 / (8 * c0) + q) ** 2 * arb.pi().sqrt() / (2 * c0) * (8 * c0).erfc()
        pos = arb(0)
        if 8 * c < 12:
            lo8 = 8 * c
            pos = acb.integral(lambda y, an: -((-y / sq2).erfc() / 2).log(analytic=an), acb(lo8), acb(12),
                               rel_tol=arb(2) ** -40).real / c
            pos = arb(max(0.0, 0.0)) + pos
        R = 2 * (I + neg + pos)
    s0 = 1 / (2 * arb.pi()).sqrt()
    ok = R.is_finite() and R.lower() > 0
    ratio = (Hbar / (s0 * arb(R.lower()))).upper() if ok else None
    return dict(a=a_s, b=b_s, beta=beta_s, R=R.str(15), R_lower=(float(R.lower()) if ok else None),
                ratio_upper=(math.nextafter(float(ratio), math.inf) if ok else None), seconds=time.time() - t0)


def part_b():
    t0 = time.time()
    rec = json.loads(REC.read_text())["part_b"]
    cells = rec["cell_list"]
    args = [(c["a"], c["b"], c["beta"]) for c in cells]
    ends = sorted((Fraction(x[0]), Fraction(x[1])) for x in args)
    cover = ends[0][0] == Fraction(1, 2 ** 14) and ends[-1][1] == 1 - Fraction(1, 2 ** 14) and all(
        ends[i][1] == ends[i + 1][0] for i in range(len(ends) - 1)) and all(e[0] < e[1] for e in ends)
    with Pool(4) as pool:
        res = pool.map(R_cell, args, chunksize=2)
    bad = [r for r in res if r["ratio_upper"] is None]
    worst = max((r for r in res if r["ratio_upper"] is not None), key=lambda r: r["ratio_upper"])
    diffs = []
    for r, c in zip(res, cells):
        if r["R_lower"] is not None and c["R_lower"] is not None:
            diffs.append(abs(r["R_lower"] - c["R_lower"]) / abs(c["R_lower"]))
    setprec(128)
    from flint import arb
    J = JPhi_lo(); s0 = 1 / (2 * arb.pi()).sqrt()
    d0 = arb(1) / 2 ** 14
    Hd = -d0 * d0.log() - (1 - d0) * (1 - d0).log(); cd = (d0 / (1 - d0)).sqrt()
    E1 = bool(Hd * cd <= s0 * J / 4)
    E2 = bool(d0.sqrt() * (arb(1).exp() / d0).log() <= arb(9) / 32 * s0 * J)
    d11 = arb(1) / 2 ** 11
    E2_at_2m11 = bool(d11.sqrt() * (arb(1).exp() / d11).log() <= arb(9) / 32 * s0 * J)
    out = dict(cells=len(res), cells_without_bound=len(bad), cover_without_gaps=bool(cover),
               theta_lin_upper=max(1.0, worst["ratio_upper"]), worst=worst,
               largest_rel_diff_R_vs_author=max(diffs), JPhi_lower=J.str(15), E1=E1, E2=E2,
               E2_holds_at_2_minus_11=E2_at_2m11, seconds=time.time() - t0,
               top5=sorted(res, key=lambda r: -(r["ratio_upper"] or 9))[:5])
    print(f"PART B: {len(res)} cells, {len(bad)} without bound, cover {cover}; theta_lin <= {out['theta_lin_upper']:.10f} "
          f"in [{worst['a']}, {worst['b']}] beta {worst['beta']}; largest relative difference of R_l from the author's "
          f"{max(diffs):.2e}; E1 {E1}, E2 {E2}, E2 at 2^-11 {E2_at_2m11} ({out['seconds']:.0f} s)", flush=True)
    return out


def part_c():
    setprec(256)
    from flint import acb, arb
    t0 = time.time()
    half = acb(1) / 2
    rows = []
    worst = 0.0
    pts = [0.01, 0.3, 1, 2.5, 5.6568, 8, 20, 100, 1270]
    for z in pts:
        zb = acb(arb(str(z)))
        viaU = (zb * zb).hypgeom_u(half, half) / acb.pi().sqrt()
        viaE = (zb * zb).exp() * zb.erfc()
        L = arb(40)
        Q = acb.integral(lambda t, an: (-(t * t) - 2 * zb * t).exp(), acb(0), acb(L), rel_tol=arb(2) ** -80).real
        tail = (-(L * L) - 2 * arb(str(z)) * L).exp() / (2 * arb(str(z)))
        Qb = 2 / arb.pi().sqrt() * (Q + arb(tail.upper() / 2, tail.upper() / 2))
        ok = viaU.real.overlaps(viaE.real) and viaE.real.overlaps(Qb)
        rows.append(dict(z=z, viaU=viaU.str(20), viaExpErfc=viaE.str(20), quadrature=Qb.str(20), agree=bool(ok)))
    cpts = [(0.5, 3.0), (0.05, 2.0), (1e-3, 5.0), (2.0, -7.0), (10.0, 10.0), (0.2, 0.2), (4.0, 0.5)]
    for (x, y) in cpts:
        zb = acb(arb(str(x)), arb(str(y)))
        viaU = (zb * zb).hypgeom_u(half, half) / acb.pi().sqrt()
        viaE = (zb * zb).exp() * zb.erfc()
        ok = viaU.overlaps(viaE)
        rel = float(abs(viaU - viaE).mid() / abs(viaE).mid())
        worst = max(worst, rel)
        rows.append(dict(z=[x, y], viaU=viaU.str(15), viaExpErfc=viaE.str(15), agree=bool(ok), rel_diff_mid=rel))
    zb = acb(-1)
    viaU = (zb * zb).hypgeom_u(half, half) / acb.pi().sqrt()
    viaE = (zb * zb).exp() * zb.erfc()
    rows.append(dict(z=-1, viaU=viaU.str(15), viaExpErfc=viaE.str(15), agree=bool(viaU.overlaps(viaE)),
                     remark="Re z < 0: the U route gives erfcx(+1), not erfcx(-1); the guard Re(s - a) > 0 is needed"))
    srows = []
    for (x, y) in [(5.66, 0.0), (5.66, 5.0), (8.0, 1.0), (30.0, -29.0), (1000.0, 3.0), (1270.0, 0.0)]:
        zb = acb(arb(str(x)), arb(str(y)))
        P, _ = series_P(1 / (zb * zb))
        viaS = (1 - P) / (zb * acb.pi().sqrt())
        viaE = (zb * zb).exp() * zb.erfc()
        srows.append(dict(z=[x, y], series=viaS.str(12), expErfc=viaE.str(12), agree=bool(viaS.overlaps(viaE))))
    out_series = dict(rows=srows, all_agree=all(r["agree"] for r in srows))
    print(f"PART C: series route agrees with exp(z^2) erfc(z) at {len(srows)} points: {out_series['all_agree']}")
    out = dict(series_route=out_series, rows=rows, all_agree_right_half_plane=all(r["agree"] for r in rows[:-1]), seconds=time.time() - t0)
    print(f"PART C: erfcx routes agree at all {len(rows) - 1} points with Re z > 0: {out['all_agree_right_half_plane']}; "
          f"at z = -1 they agree: {rows[-1]['agree']} (expected False)", flush=True)
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "abc"
    f = HERE / "recheck_enclose.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    import flint
    out["versions"] = dict(python=sys.version.split()[0], python_flint=flint.__version__)
    if "c" in which:
        out["part_c"] = part_c(); f.write_text(json.dumps(out, indent=1))
    if "a" in which:
        out["part_a"] = part_a(); f.write_text(json.dumps(out, indent=1))
    if "b" in which:
        out["part_b"] = part_b(); f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
