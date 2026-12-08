r"""cover_face_limit_certify.py: a certified upper bound on the limit of the second-moment constants of regular covers
with many sets, from the face of shared sets. Paper 1A, Appendix on the core-thickening threshold.

Notation. Phi, phi: the standard normal distribution function and density; chi(x) = phi(x)/Phi(-x);
nu(x) = chi(x) - x, a decreasing bijection of the real line onto (0, inf); Upsilon(u, s) = -s^2/2 - ln Phi(u - s);
iota(u) = max_s Upsilon(u, s), attained at s = chi(x) with nu(x) = u, so that iota(nu(x)) = -chi(x)^2/2 - ln Phi(-x);
iota is positive and decreasing on (0, inf). A_inf = 2 int_0^inf iota, M = sup_x H(x) sqrt(x/(1 - x)),
theta_inf = M/(s0 A_inf), s0 = 1/sqrt(2 pi). For sig in (0, 1) and c > 0,
    f(d) = sig iota(c + (1 - sig) d) + 2 (1 - sig) iota(c - sig d) + sig (1 - sig) d^2/2   (c + (1 - sig) d > 0 < c - sig d),
    D_sig(c) = 2 iota(c) - inf_d f(d),     F(sig) = sig A_inf/(2 int_0^inf D_sig).
The limit of the second-moment constants of (m, r) covers is at most F(sig) theta_inf = sig M/(s0 . 2 int D_sig).

What is certified. A lower bound LB on 2 int_0^inf D_sig at sig = SIG (1/20 by default), hence upper bounds
    F(SIG) <= SIG A_inf_hi/LB    and    F(SIG) theta_inf <= SIG M_hi/(s0 LB),
with A_inf_hi = 2.3014159147 and M_hi = 1.0075755 the certified upper ends of the floor of the linear test.
Method. D_sig >= 0 everywhere, so the parts of (0, inf) outside [C_LO, C_HI] are dropped. On a cell [a, b] with a fixed
d (chosen in floating point; every feasible d is valid) and since iota decreases,
    D_sig(c) >= max( sig iota(b),  2 iota(b) - sig iota(a + (1 - sig) d) - 2 (1 - sig) iota(a - sig d) - sig (1 - sig) d^2/2 )
for every c in [a, b] (the first term is d = 0). Lower and upper bounds of iota at a point u come from the parametric
form: x is found in floating point with nu(x) near u, moved so that nu(x) >= u (lower bound) or nu(x) <= u (upper
bound) is certain in the ball arithmetic, and iota(u) is then bounded by iota(nu(x)). For x <= 3 the direct formulas
with erfc are used; for x > 3 the scaled form iota(nu(x)) = -nu(x)(chi(x) + x)/2 - ln(erfcx(x/sqrt 2)/2),
chi(x) = sqrt(2/pi)/erfcx(x/sqrt 2), with erfcx(z) = U(1/2, 1/2, z^2)/sqrt(pi) (Kummer's function, DLMF 13.6.6 with
Gamma(1/2, z^2) = sqrt(pi) erfc(z) for z > 0). Cells: geometric with ratio 1 + H_GEO on [C_LO, C_MID], uniform of
width W_UNI on [C_MID, C_HI].

Arb ball arithmetic through python-flint at 160 bits. Deterministic, no seed.
  python checks/cover_face_limit_certify.py [--sigma 1/20] [--h-exp 12] [--w-exp 16] [--processes 4]   # about 2 minutes
  (H_GEO = 2^-h-exp, W_UNI = 2^-w-exp)    # writes results/threshold-location/cover_face_limit_certified.json
"""
import json, math, sys, time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import special, optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runmeta

VERSION = "1.0"
RES = Path(__file__).resolve().parents[2] / "results" / "threshold-location"
def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


SIG = Fraction(_arg("--sigma", "1/20"))
C_LO, C_MID, C_HI = 1e-9, 0.05, 6.0
H_GEO, W_UNI = 2.0 ** -int(_arg("--h-exp", "12")), 2.0 ** -int(_arg("--w-exp", "16"))
A_INF_HI, M_HI = "2.3014159147", "1.0075755"
PREC = 160
PROCESSES = int(sys.argv[sys.argv.index("--processes") + 1]) if "--processes" in sys.argv else 4


def nu_f(x):
    x = np.asarray(x, float)
    return np.where(x < 30, math.sqrt(2 / math.pi) / special.erfcx(x / math.sqrt(2)) - x,
                    1 / x - 2 / x ** 3 + 10 / x ** 5 - 74 / x ** 7)


def x_of_u(u):
    """x with nu(x) = u, floating point (vectorized bisection in a transformed variable)."""
    u = np.asarray(u, float)
    lo = np.full(u.shape, -60.0); hi = np.maximum(2.0 / u, 10.0)
    for _ in range(200):
        mid = (lo + hi) / 2; v = nu_f(mid)
        hi = np.where(v < u, mid, hi); lo = np.where(v < u, lo, mid)
    return (lo + hi) / 2


def iota_f(u):
    x = x_of_u(u); nu = nu_f(x); h = nu + x
    xs = np.maximum(x, 3.0)
    return np.where(x <= 3, -h * h / 2 - special.log_ndtr(-x),
                    -nu * (h + x) / 2 - np.log(special.erfcx(xs / math.sqrt(2)) / 2))


def best_d(a, sig):
    """A good d for the cell starting at a (floating point; validity does not depend on it)."""
    lo = -a / (1 - sig) * (1 - 1e-6); hi = a / sig * (1 - 1e-6)
    f = lambda d: sig * iota_f(np.array([a + (1 - sig) * d]))[0] + 2 * (1 - sig) * iota_f(np.array([a - sig * d]))[0] \
        + sig * (1 - sig) * d * d / 2
    r = optimize.minimize_scalar(f, bounds=(lo, min(hi, 0.0)), method="bounded", options={"xatol": 1e-9})
    return r.x if r.fun < f(0.0) else 0.0


def _ctx():
    from flint import ctx
    ctx.prec = PREC


def iota_ball_at_x(x):
    """(nu(x), iota(nu(x))) as balls, x an exact float."""
    from flint import arb, acb
    X = arb(x)
    if x <= 3:
        Phim = (X / arb(2).sqrt()).erfc() / 2
        h = (-(X * X) / 2).exp() / (2 * arb.pi()).sqrt() / Phim
        return h - X, -(h * h) / 2 - Phim.log()
    z = acb(X / arb(2).sqrt()); half = acb(1) / 2
    ex = ((z * z).hypgeom_u(half, half) / acb.pi().sqrt()).real
    h = (arb(2) / arb.pi()).sqrt() / ex
    u = h - X
    return u, -u * (h + X) / 2 - (ex / 2).log()


def iota_bound(u, upper, x):
    """A certified upper (upper=True) or lower bound of iota(u) for an exact float u > 0, as an arb ball; x is a
    floating-point guess of the point with nu(x) = u (it only steers the search)."""
    from flint import arb
    step = 1e-12 * (1 + abs(x))
    for _ in range(60):
        xx = x + step if upper else x - step
        nu, val = iota_ball_at_x(xx)
        if upper and nu < arb(u):
            return val
        if (not upper) and nu > arb(u):
            return val
        step *= 4
    raise RuntimeError("no certified bracket at u = %r" % u)


def cell_task(args):
    _ctx()
    from flint import arb
    a, b, d, sigq, u1, u2, xb, x1, x2 = args
    sig = arb(sigq[0]) / sigq[1]
    lo_b = iota_bound(b, False, xb)
    base = sig * lo_b
    best = base
    if d != 0.0:
        D = arb(d)
        ok1 = arb(u1) <= arb(a) + (1 - sig) * D
        ok2 = arb(u2) <= arb(a) - sig * D
        if u1 > 0 and u2 > 0 and ok1 and ok2:
            g = 2 * lo_b - sig * iota_bound(u1, True, x1) - 2 * (1 - sig) * iota_bound(u2, True, x2) \
                - sig * (1 - sig) * D * D / 2
            if g.lower() > best.lower():
                best = g
    lower = best.lower()
    if not lower > 0:
        return 0.0, base_used(best, base)
    lf = math.nextafter(float(lower), -math.inf)
    assert arb(lf) <= lower
    return lf, base_used(best, base)


def base_used(best, base):
    return bool(best is base)


def main():
    _ctx()
    from flint import arb
    RES.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, settings=dict(sigma=str(SIG), c_lo=C_LO, c_mid=C_MID, c_hi=C_HI,
                                                          h_geo=H_GEO, w_uni=W_UNI, prec_bits=PREC))
    t0 = time.time(); sig = float(SIG)
    ends = [C_LO]
    while ends[-1] * (1 + H_GEO) < C_MID:
        ends.append(ends[-1] * (1 + H_GEO))
    ends.append(C_MID)
    k = 1
    while C_MID + k * W_UNI <= C_HI:
        ends.append(C_MID + k * W_UNI); k += 1
    ends = [float(e) for e in ends]
    tab_c = np.geomspace(C_LO, C_HI, 400); tab_d = np.array([best_d(c, sig) for c in tab_c])
    ds = np.interp(np.log(np.array(ends[:-1])), np.log(tab_c), tab_d)
    A = np.array(ends[:-1]); B = np.array(ends[1:])
    ds = np.minimum(np.maximum(ds, -0.75 * A / (1 - sig)), 0.75 * A / sig)
    U1 = np.nextafter(A + (1 - sig) * ds, 0.0); U2 = np.nextafter(A - sig * ds, 0.0)
    XB = x_of_u(B); X1 = x_of_u(U1); X2 = x_of_u(U2)
    tasks = [(float(A[i]), float(B[i]), float(ds[i]), (SIG.numerator, SIG.denominator), float(U1[i]), float(U2[i]),
              float(XB[i]), float(X1[i]), float(X2[i])) for i in range(len(A))]
    with Pool(PROCESSES) as pool:
        res = pool.map(cell_task, tasks, chunksize=2000)
    total = arb(0)
    for (lf, _), t in zip(res, tasks):
        total += (arb(t[1]) - arb(t[0])) * arb(lf)
    LB = 2 * total
    s0 = 1 / (2 * arb.pi()).sqrt()
    Fhi = arb(SIG.numerator) / SIG.denominator * arb(A_INF_HI) / LB
    Bhi = arb(SIG.numerator) / SIG.denominator * arb(M_HI) / (s0 * LB)
    out = dict(sigma=str(SIG), cells=len(tasks), two_int_D_lower=float(LB.lower()),
               F_upper=float(Fhi.upper()), bound_upper=float(Bhi.upper()),
               A_inf_hi=A_INF_HI, M_hi=M_HI,
               cells_with_d0_only=int(sum(1 for r in res if r[1])),
               seconds=round(time.time() - t0, 1))
    out["run"] = runmeta.public(runmeta.finish(meta))
    name = "cover_face_limit_certified.json" if "--out" not in sys.argv else _arg("--out", "")
    runmeta.write_json(RES / name, out)
    print(json.dumps({k: v for k, v in out.items() if k != "run"}, indent=1))


if __name__ == "__main__":
    main()
