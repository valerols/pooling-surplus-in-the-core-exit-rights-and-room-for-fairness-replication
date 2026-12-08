"""Independent check of thresholdproof-second-moment, Proposition C(a): the independent checker's own enclosure of A_7 = 2 int_0^inf L_7.

Not the author's script. Method (each piece re-derived in the independent check file, Section V5):
- [0, c0], c0 = 1/32: p_m(c) = V(c) (2 pi)^{-(m-1)/2} E[exp(-|Y|^2/2)], Y uniform on the regular simplex
  S_c = {y in H : y_j <= c}, V(c) = sqrt(m) (m c)^{m-1}/(m-1)!, E|Y|^2 = R^2/(m+1), |Y| <= R, R^2 = m(m-1)c^2.
  So L_m(c) lies in [Lam(c) + u - v, Lam(c) + u/(1-u0)], u = R^2/(2(m+1)), v = R^4/8, u0 = u(c0)
  (a different bound from the note's Lemma C3(b)).
- [c0, C], C = 7: cells, L_m convex (log-concavity of the Gaussian measure of dilates of a convex set),
  Hermite-Hadamard on each cell, p_m enclosed by recheck_pm.p_m (contour integral in Arb, own tail bound).
- [C, inf): 0 <= L_m <= 2m(1 - Phi(c/s)), s = sqrt(1 - 1/m), valid once m(1 - Phi(C/s)) <= 1/2;
  int_C^inf (1 - Phi(c/s)) dc = s (phi(C/s) - (C/s)(1 - Phi(C/s))).
Usage: python3 recheck_enclose_A7.py [m] [rho-1] [w] -> JSON on stdout.
"""
import sys, json, time, math
from multiprocessing import Pool
from flint import arb, ctx

def dy(x, bits=30):
    return round(x*2**bits)/2**bits

def grid(c0, rho1, w, C):
    g = [c0]
    while g[-1] < 1.0:
        g.append(min(dy(g[-1]*(1 + rho1)), 1.0))
    while g[-1] < C:
        g.append(min(dy(g[-1] + w), C))
    return g

def evalL(args):
    m, c = args
    import recheck_pm
    ctx.prec = 128
    p = recheck_pm.p_m(m, c, relbits=36)
    return c, (-p.log()).str(30, radius=True), p.log().rad().__float__() if hasattr(p.log().rad(), '__float__') else None

def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    rho1 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
    w = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    c0, C = 1.0/32, 7.0
    t0 = time.time()
    g = grid(c0, rho1, w, C)
    mids = [(a + b)/2 for a, b in zip(g[:-1], g[1:])]
    pts = sorted(set(g) | set(mids))
    with Pool(4) as pool:
        res = pool.map(evalL, [(m, c) for c in pts], chunksize=4)
    ctx.prec = 128
    L = {c: arb(s) for c, s, _ in res}
    lo = arb(0); hi = arb(0)
    for a, b in zip(g[:-1], g[1:]):
        wa = arb(b) - arb(a)
        lo += wa*L[(a + b)/2]
        hi += wa*(L[a] + L[b])/2
    M = arb(m); c0a = arb(c0)
    lnV0 = M.log()/2 + (M - 1)*M.log() - arb(math.factorial(m - 1)).log()
    intLam = c0a*(-lnV0 + (M - 1)/2*(2*arb.pi()).log()) + (M - 1)*c0a*(1 - c0a.log())
    k2 = M*(M - 1)
    u_int = k2/(2*(M + 1))*c0a**3/3
    v_int = k2**2/8*c0a**5/5
    u0 = k2*c0a**2/(2*(M + 1))
    lo0 = intLam + u_int - v_int
    hi0 = intLam + u_int/(1 - u0)
    s = (1 - 1/M).sqrt(); Cs = arb(C)/s
    Phi_c = lambda x: (x/arb(2).sqrt()).erfc()/2
    phi = lambda x: (-(x*x)/2).exp()/(2*arb.pi()).sqrt()
    assert (M*Phi_c(Cs) <= arb(0.5))
    tail_hi = 2*M*s*(phi(Cs) - Cs*Phi_c(Cs))
    A_lo = 2*(lo0 + lo).lower(); A_hi = 2*(hi0 + hi + tail_hi).upper()
    A = arb.union(arb(A_lo), arb(A_hi))
    s0 = 1/(2*arb.pi()).sqrt()
    out = {"m": m, "c0": c0, "C": C, "rho_minus_1": rho1, "w": w, "cells": len(g) - 1, "evaluations": len(pts),
           "A_lower": float(A_lo), "A_upper": float(A_hi), "A_ball": A.str(12, radius=True),
           "seconds": round(time.time() - t0, 1), "prec_bits_sum": 128}
    if m == 7:
        th7 = arb(7).log()*(6/arb(7).sqrt())/(s0*A)
        ratio = arb(21).log()/arb(7).log()*(arb(5)/12).sqrt()
        th72 = th7*ratio
        out.update({"theta7_lower": float(th7.lower()), "theta7_upper": float(th7.upper()),
                    "theta72_lower": float(th72.lower()), "theta72_upper": float(th72.upper()),
                    "ratio": ratio.str(15, radius=True)})
    out["L_sample"] = {repr(c): L[c].str(15, radius=True) for c in pts[::max(1, len(pts)//40)]}
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
