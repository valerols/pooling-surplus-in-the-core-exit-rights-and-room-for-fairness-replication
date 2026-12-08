"""Independent check of thresholdproof-second-moment, Proposition C(b), on a subset of k: certified upper bounds on theta_k.

Not the author's script. theta_k = ln k (k-1)/(sqrt k s0 A_k), so a certified lower bound on A_k gives one on theta_k.
A_k >= 2 [ int_0^c0 (Lam + u - v) + sum over cells (b - a) L_k((a+b)/2) ] (simplex bound on [0, c0], c0 = 1/(4k);
midpoint rule is a lower bound for the convex L_k; the part beyond the last cell is dropped, L_k >= 0).
Also b(500) of Lemma C4(b) of the note, re-derived in the independent check, in Arb.
Usage: python3 recheck_theta_k_upper.py k1 k2 ...
"""
import sys, json, time, math
from multiprocessing import Pool
from flint import arb, acb, ctx

def dy(x, bits=30):
    return round(x*2**bits)/2**bits

def evalL(args):
    m, c = args
    import recheck_pm
    p = recheck_pm.p_m(m, c, relbits=30)
    return c, (-p.log()).str(25, radius=True)

def A_lower(m, pool):
    c0 = dy(1.0/(4*m))
    g = [c0]
    while g[-1] < 1.0:
        g.append(min(dy(g[-1]*1.05), 1.0))
    Cend = 2.0*math.sqrt(2*math.log(m)) + 2.0
    while g[-1] < Cend:
        g.append(dy(g[-1] + 0.1))
    mids = [(a + b)/2 for a, b in zip(g[:-1], g[1:])]
    res = pool.map(evalL, [(m, c) for c in mids], chunksize=2)
    ctx.prec = 128
    L = {c: arb(s) for c, s in res}
    lo = arb(0)
    for a, b in zip(g[:-1], g[1:]):
        Lm = L[(a + b)/2]
        lo += (arb(b) - arb(a))*arb(Lm.lower())
    M = arb(m); c0a = arb(c0)
    lnV0 = M.log()/2 + (M - 1)*M.log() - arb(math.factorial(m - 1)).log()
    intLam = c0a*(-lnV0 + (M - 1)/2*(2*arb.pi()).log()) + (M - 1)*c0a*(1 - c0a.log())
    k2 = M*(M - 1)
    lo0 = intLam + k2/(2*(M + 1))*c0a**3/3 - k2**2/8*c0a**5/5
    return 2*(lo0 + lo).lower(), len(g) - 1

def b500():
    ctx.prec = 128
    s0 = 1/(2*arb.pi()).sqrt()
    G3 = acb.integral(lambda x, a: -((-x/acb(2).sqrt()).erfc()/2).log(), 0, 3).real
    q1 = (-arb(1)/arb(2).sqrt()).erfc() - 1
    c1 = -q1.log()
    m = arb(500)
    D = 2*G3*m.sqrt() - 2*arb(2).log() - 6*c1/m.sqrt()
    return (m.log()/(s0*D)), G3, q1

def main():
    ks = [int(a) for a in sys.argv[1:]] or [4, 5, 6, 8]
    out = {}
    ctx.prec = 128
    s0 = 1/(2*arb.pi()).sqrt()
    with Pool(4) as pool:
        for k in ks:
            t = time.time()
            Alo, cells = A_lower(k, pool)
            th_up = arb(k).log()*(k - 1)/(arb(k).sqrt()*s0*arb(Alo))
            out[k] = {"A_lower": float(Alo), "theta_upper": float(th_up.upper()), "cells": cells,
                      "seconds": round(time.time() - t, 1)}
            print(k, out[k], flush=True)
    b, G3, q1 = b500()
    out["b500"] = {"value": b.str(12, radius=True), "G3": G3.str(15, radius=True), "q1": q1.str(15, radius=True)}
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
