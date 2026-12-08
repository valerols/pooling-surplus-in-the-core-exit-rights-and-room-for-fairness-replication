r"""certify_recheck.py: an independent certified lower bound on 2 int_0^inf D_sig at sig = 1/20 (independent check of
a working note, Section 2.4). Written by the independent checker; it shares no code with
cover_face_limit_certify.py.

Bounds used (Arb ball arithmetic through python-flint, 160 bits):
  lower bound of iota(b):  iota(b) >= Upsilon(b, s) for any s (definition of iota as a maximum); s from floating point.
  upper bound of iota(u):  iota is decreasing; iota(nu(x)) = -chi(x)^2/2 - ln Phi(-x) (Lemma 125(iii) (lem:hazard(iii))); with x chosen so
                           that nu(x) <= u is certain in Arb, iota(u) <= iota(nu(x)).
  per cell [a, b], with D_sig >= sig iota (Lemma 6, d = 0) and, for a d with a + (1 - sig) d > 0 and a - sig d > 0,
      D_sig(c) >= 2 iota(b) - sig iota(a + (1 - sig) d) - 2 (1 - sig) iota(a - sig d) - sig (1 - sig) d^2/2.
  Outside [C_LO, C_HI] the integrand (>= 0) is dropped. Cells: geometric ratio 1 + 2^-13 on [1e-4, 0.05], width 2^-16 on
  [0.05, 6]. Deterministic, no seed.
"""
import json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import special, optimize

OUT = Path(__file__).resolve().parent
SIGN, SIGD = 1, 20
C_LO, C_MID, C_HI = 1e-4, 0.05, 6.0
GEO, WID = 2.0 ** -13, 2.0 ** -16
M_HI = "1.0075755"
A_HI = "2.3014159147"


def ups_f(u, s):
    return -s * s / 2 - special.log_ndtr(u - s)


def smax_f(u):
    r = optimize.minimize_scalar(lambda s: -ups_f(u, s), bounds=(0.0, 1.0 / u + 1.0), method="bounded",
                                 options={"xatol": 1e-14 * (1 + 1 / u)})
    return r.x, -r.fun


def x_of_u_f(u):
    """x with chi(x) - x = u, floating point: chi(x) = s*(u), x = s* - u."""
    s, _ = smax_f(u)
    return s - u


def arb_ctx():
    from flint import ctx
    ctx.prec = 160


def Phi_neg(X):
    from flint import arb
    return (X / arb(2).sqrt()).erfc() / 2


def iota_low(b):
    """Certified lower bound (arb) of iota(b), b a float."""
    from flint import arb
    s, _ = smax_f(b)
    B, S = arb(b), arb(s)
    return -(S * S) / 2 - (Phi_neg(S - B)).log()


def iota_up(u):
    """Certified upper bound (arb) of iota(u), u a float > 0."""
    from flint import arb
    x0 = x_of_u_f(u)
    step = 1e-10 * (1 + abs(x0))
    for _ in range(80):
        X = arb(x0 + step)
        P = Phi_neg(X)
        ch = (-(X * X) / 2).exp() / (2 * arb.pi()).sqrt() / P
        nu = ch - X
        if nu < arb(u):
            return -(ch * ch) / 2 - P.log()
        step *= 3
    raise RuntimeError(u)


def cell(args):
    arb_ctx()
    from flint import arb
    a, b, d = args
    sig = arb(SIGN) / SIGD
    lb = iota_low(b)
    cand = [(sig * lb).lower()]
    if d != 0.0:
        s = SIGN / SIGD
        u1 = math.nextafter(a + (1 - s) * d, 0.0); u2 = math.nextafter(a - s * d, 0.0)
        D = arb(d)
        if u1 > 0 and u2 > 0 and arb(u1) <= arb(a) + (1 - sig) * D and arb(u2) <= arb(a) - sig * D:
            g = 2 * lb - sig * iota_up(u1) - 2 * (1 - sig) * iota_up(u2) - sig * (1 - sig) * D * D / 2
            cand.append(g.lower())
    best = max(cand, key=lambda z: float(z))
    if not best > 0:
        return "0", d == 0.0
    return repr(float(best)), False


def main():
    t0 = time.time()
    s = SIGN / SIGD
    ends = [C_LO]
    while ends[-1] * (1 + GEO) < C_MID:
        ends.append(ends[-1] * (1 + GEO))
    k = 0
    while C_MID + k * WID <= C_HI:
        ends.append(C_MID + k * WID); k += 1
    A = np.array(ends[:-1]); B = np.array(ends[1:])
    def fopt(c):
        f = lambda d: s * smax_f(c + (1 - s) * d)[1] + 2 * (1 - s) * smax_f(c - s * d)[1] + s * (1 - s) * d * d / 2
        r = optimize.minimize_scalar(f, bounds=(-0.75 * c / (1 - s), 0.0), method="bounded", options={"xatol": 1e-10})
        return r.x if r.fun < f(0.0) else 0.0
    tc = np.geomspace(C_LO, C_HI, 300); td = np.array([fopt(c) for c in tc])
    ds = np.interp(np.log(A), np.log(tc), td)
    ds = np.clip(ds, -0.75 * A / (1 - s), 0.75 * A / s)
    with Pool(4) as pool:
        res = pool.map(cell, [(float(A[i]), float(B[i]), float(ds[i])) for i in range(len(A))], chunksize=500)
    arb_ctx()
    from flint import arb
    total = arb(0)
    for (lv, _), a, b in zip(res, A, B):
        v = arb(float(lv))
        total += (arb(float(b)) - arb(float(a))) * v
    LB = 2 * total * (1 - arb(2) ** -50)
    s0 = 1 / (2 * arb.pi()).sqrt()
    sig = arb(SIGN) / SIGD
    F_hi = sig * arb(A_HI) / LB
    bound_hi = sig * arb(M_HI) / (s0 * LB)
    out = dict(sigma="1/20", cells=len(A), two_int_D_lower=float(LB.lower()), F_upper=float(F_hi.upper()),
               F_theta_inf_upper=float(bound_hi.upper()), c_range=[C_LO, C_HI], geo=GEO, width=WID,
               seconds=round(time.time() - t0, 1), python=sys.version.split()[0])
    (OUT / "certify_recheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
