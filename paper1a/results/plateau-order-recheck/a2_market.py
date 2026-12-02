"""Independent check of a working note: one market (Lemmas 1, 2, 3, 8), computed independently.

- Lemma 1: E f(A) f(B) by mpmath quadrature of the note's integral, against markets simulated from the positions
  z_i = a + eps_i themselves (pivot cost (sign(Z(N)) Z(A) - |Z(N)|)^+, the form of the working note, Section 2),
  not from the note's representation through x and eta.
- phi(a): the closed form (2.1) against quadrature over the balance, and against the simulation.
- Lemma 2: the exact variance of the difference of two two-block gains from Lemma 1, the bound (3.1), and the
  simulated variance of D.
- Lemma 3(a), 3(b): scans in quadrature.
- Lemma 8: the exact moment generating functions by quadrature (closed form of the inner normal mean).
Master seed 20261122; seeds default_rng([20261122, 91, cell, chunk]). Output: a2_market.txt, a2_market.json.
"""
import json, math, os, sys, time
import numpy as np
import mpmath as mp

MASTER = 20261122
HERE = os.path.dirname(os.path.abspath(__file__))
mp.mp.dps = 25
lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

def h(s, tau):
    return (s*mp.sqrt(1 + tau) - mp.sqrt(s*s + s*tau))/mp.sqrt(2*mp.pi)

def phi_closed(a, n, tau):
    return (n - a)*h(n, tau)/n - h(n - a, tau)

def params(n, tau, a):
    v = 1 + mp.mpf(tau)/n
    sig2 = mp.mpf(tau)*a*(1 - mp.mpf(a)/n)
    return v, sig2, n - a

def phi_quad(a, n, tau):
    v, s2, u = params(n, tau, a); s = mp.sqrt(s2)
    pm = lambda x: mp.exp(-x*x/(2*v))/mp.sqrt(2*mp.pi*v)
    inner = lambda x: s*mp.npdf(u*x/s) - u*x*(1 - mp.ncdf(u*x/s))
    return mp.quad(lambda x: 2*pm(x)*inner(x), [0, 1, mp.inf])

def lemma1(n, tau, a, b, c):
    tau = mp.mpf(tau)
    v = 1 + tau/n
    sa2 = tau*a*(1 - mp.mpf(a)/n); sb2 = tau*b*(1 - mp.mpf(b)/n)
    ua, ub = n - a, n - b
    sAB = tau*(c - mp.mpf(a*b)/n)
    lo = -mp.sqrt(sa2*sb2)
    R = lambda r: sa2*sb2 - r*r + v*(ua*ua*sb2 - 2*r*ua*ub + ub*ub*sa2)
    if sAB - lo <= mp.mpf(10)**-15*tau*n:
        return mp.mpf(0)
    return mp.re(mp.quad(lambda r: (sAB - r)/mp.sqrt(mp.re(R(r)) if mp.re(R(r)) > 0 else mp.mpf(10)**-40), [lo, sAB]))/(2*mp.pi)

def simulate(n, tau, triples, nmark, cell, chunk=500000):
    """Return mean and se of f(A) f(B) and of f(A) for each triple, from markets simulated from positions."""
    sums = np.zeros(len(triples)); sq = np.zeros(len(triples))
    fsum = np.zeros(len(triples)); fsq = np.zeros(len(triples))
    done = 0; ch = 0
    while done < nmark:
        m = min(chunk, nmark - done)
        rng = np.random.default_rng([MASTER, 91, cell, ch])
        z = rng.standard_normal((m, 1)) + math.sqrt(tau)*rng.standard_normal((m, n))
        ZN = z.sum(1); sg = np.sign(ZN); aZN = np.abs(ZN)
        for j, (a, b, c) in enumerate(triples):
            A = list(range(a)); B = list(range(a - c, a - c + b))
            fA = np.maximum(sg*z[:, A].sum(1) - aZN, 0); fB = np.maximum(sg*z[:, B].sum(1) - aZN, 0)
            p = fA*fB
            sums[j] += p.sum(); sq[j] += (p*p).sum(); fsum[j] += fA.sum(); fsq[j] += (fA*fA).sum()
        done += m; ch += 1
    mean = sums/nmark; se = np.sqrt((sq/nmark - mean**2)/nmark)
    fm = fsum/nmark; fse = np.sqrt((fsq/nmark - fm**2)/nmark)
    return mean, se, fm, fse

t0 = time.time()
rec = {"master_seed": MASTER, "seed_rule": "default_rng([20261122, 91, cell, chunk])", "cells": []}

say("Part 1. Lemma 1 (quadrature of the note's integral) and phi against markets simulated from the positions.")
cells = [(6, 1/16), (10, 1/16), (10, 1.0), (15, 0.5), (8, 1.9)]
NM = 4_000_000
allz = []; phiz = []; phidiff = 0.0
for ci, (n, tau) in enumerate(cells):
    triples = []
    for a in range(1, n):
        for b in range(1, n):
            for c in range(max(0, a + b - n), min(a, b) + 1):
                if a + b - c <= n:
                    triples.append((a, b, c))
    rng = np.random.default_rng([MASTER, 91, 999, ci])
    pick = [triples[i] for i in rng.choice(len(triples), size=min(16, len(triples)), replace=False)]
    pick += [(1, 1, 1), (n - 1, n - 1, n - 1), (1, n - 1, 0) if n - 1 + 1 <= n else (1, 1, 0)]
    mean, se, fm, fse = simulate(n, tau, pick, NM, ci)
    for j, (a, b, c) in enumerate(pick):
        ex = float(lemma1(n, tau, a, b, c))
        if se[j] == 0:
            say(f"    triple {(a,b,c)}: product identically zero in the simulation; Lemma 1 gives {ex:.2e}")
            continue
        z = (mean[j] - ex)/se[j]
        allz.append(z)
        pc = float(phi_closed(a, n, tau)); pq = float(phi_quad(a, n, tau))
        phidiff = max(phidiff, abs(pc - pq)/pq)
        phiz.append((fm[j] - pc)/fse[j])
        rec["cells"].append({"n": n, "tau": tau, "a": a, "b": b, "c": c, "lemma1": ex, "sim": float(mean[j]),
                             "se": float(se[j]), "z": float(z), "phi": pc, "phi_sim": float(fm[j]),
                             "phi_se": float(fse[j]), "seed": [MASTER, 91, ci, "chunk"]})
    say(f"  n={n} tau={tau}: {len(pick)} triples, {NM} markets; z of E f(A)f(B): max |z| = "
        f"{max(abs(x) for x in allz[-len(pick):]):.2f}; rel se {float(np.min(se/np.maximum(mean,1e-300))):.4f} "
        f"to {float(np.max(se/np.maximum(mean,1e-300))):.4f}")
allz = np.array(allz); phiz = np.array(phiz)
say(f"  All {len(allz)} cells: rms z = {np.sqrt(np.mean(allz**2)):.2f}, mean z = {allz.mean():.2f}, "
    f"|z|>2: {(np.abs(allz)>2).sum()}, |z|>3: {(np.abs(allz)>3).sum()}, max |z| = {np.abs(allz).max():.2f}")
say(f"  phi: closed form (2.1) vs quadrature over the balance, largest relative difference {phidiff:.2e}; "
    f"vs simulation rms z {np.sqrt(np.mean(phiz**2)):.2f}, max |z| {np.abs(phiz).max():.2f}")
say("  Would have detected: a wrong factor, base point or sign in Lemma 1 of more than a few per cent in E f f "
    "(relative se per cell is printed above).")

say("Part 2. Lemma 2: exact E D^2 from Lemma 1 (4[k(a)+k(0)-k(c1)-k(c2)]) vs the double integral, vs (3.1), vs simulation.")
def ED2_lemma1(n, tau, a, c1):
    c2 = a - c1
    k = lambda c: lemma1(n, tau, a, a, c)
    return 4*(k(a) + k(0) - k(c1) - k(c2))
def ED2_double(n, tau, a, c1):
    tau = mp.mpf(tau); c2 = a - c1; v = 1 + tau/n
    s2 = tau*a*(1 - mp.mpf(a)/n); u = n - a
    kk = lambda w: 1/(2*mp.pi*mp.sqrt((tau*a - w)*(s2 + w - tau*a*a/n + 2*v*u*u)))
    return 4*mp.quad(lambda y: mp.quad(kk, [y, y + tau*c1]), [0, tau*c2])
def bound31(n, tau, a, c1):
    c2 = a - c1
    return (8/(3*math.pi))*tau**1.5*(a**1.5 - c1**1.5 - c2**1.5)/math.sqrt(2*(n - a)*(n - a + tau))
worst_ratio = (9, None); best_ratio = (0, None); ncase = 0; maxrel = 0
for n in (5, 9, 13, 21, 41):
    for tau in (1/64, 1/16, 1.0, 1.9, 4.0, 10.0):
        for a in range(2, (n - 1)//2 + 1):
            for c1 in range(1, a):
                e1 = float(ED2_lemma1(n, tau, a, c1))
                if n <= 13 and tau in (1/16, 1.9):
                    e2 = float(ED2_double(n, tau, a, c1)); maxrel = max(maxrel, abs(e1 - e2)/e1)
                r = bound31(n, tau, a, c1)/e1; ncase += 1
                worst_ratio = min(worst_ratio, (r, (n, tau, a, c1)))
                best_ratio = max(best_ratio, (r, (n, tau, a, c1)))
say(f"  {ncase} cases (n in 5,9,13,21,41; tau 1/64..10; every a <= (n-1)/2, every 1<=c1<=a-1): "
    f"bound/exact from {worst_ratio[0]:.4f} {worst_ratio[1]} to {best_ratio[0]:.6f} {best_ratio[1]} (must be <= 1); "
    f"two exact forms agree to {maxrel:.1e} (relative)")
simD = []
for ci, (n, tau, a, c1) in enumerate([(9, 1/16, 4, 2), (9, 1/16, 4, 1), (13, 1.0, 6, 3), (13, 1.0, 6, 1), (21, 0.25, 10, 5)]):
    q = 2*a; c2 = a - c1
    A = list(range(a)); Ap = list(range(a, q))
    B = list(range(c1)) + list(range(a, a + c2)); Bp = [i for i in range(q) if i not in B]
    m = 2_000_000; rng = np.random.default_rng([MASTER, 91, 50 + ci, 0])
    z = rng.standard_normal((m, 1)) + math.sqrt(tau)*rng.standard_normal((m, n))
    ZN = z.sum(1); sg = np.sign(ZN); aZN = np.abs(ZN)
    f = lambda S: np.maximum(sg*z[:, S].sum(1) - aZN, 0)
    D = f(A) + f(Ap) - f(B) - f(Bp)
    ex = float(ED2_lemma1(n, tau, a, c1)); est = (D*D).mean(); se = (D*D).std()/math.sqrt(m)
    simD.append({"n": n, "tau": tau, "a": a, "c1": c1, "exact": ex, "sim": est, "se": se, "meanD": D.mean(),
                 "meanD_se": D.std()/math.sqrt(m), "bound31": bound31(n, tau, a, c1), "seed": [MASTER, 91, 50 + ci, 0]})
    say(f"  n={n} tau={tau} a={a} c1={c1}: E D^2 exact {ex:.4e}, simulated {est:.4e} ({se:.1e}), z={(est-ex)/se:.2f}; "
        f"mean D {D.mean():.2e} ({D.std()/math.sqrt(m):.1e}); (3.1)/exact {bound31(n,tau,a,c1)/ex:.4f}")
rec["lemma2_sim"] = simD

say("Part 3. Lemma 3 in quadrature.")
worst3a = 0; neg3b = 0; min3b = 9; n3 = 0
for n in (4, 7, 12, 25, 40):
    for tau in (1/64, 1/16, 1.0, 1.9, 8.0):
        for a in range(1, n):
            ef2 = lemma1(n, tau, a, a, a)
            bnd = 2*mp.mpf(tau*a*(1 - a/n))**1.5/(3*mp.pi*(n - a)*mp.sqrt(1 + mp.mpf(tau)/n))
            worst3a = max(worst3a, float(ef2/bnd))
        for q in range(2, n):
            for a in range(1, q + 1):
                cov = lemma1(n, tau, a, q, a) - phi_closed(a, n, tau)*phi_closed(q, n, tau)
                n3 += 1; neg3b += cov < 0
                sd = mp.sqrt((lemma1(n, tau, a, a, a) - phi_closed(a, n, tau)**2)*(lemma1(n, tau, q, q, q) - phi_closed(q, n, tau)**2))
                min3b = min(min3b, float(cov/sd))
say(f"  3(a): largest E f^2 / (2 sigma^3/(3 pi u sqrt v)) = {worst3a:.4f} (must be <= 1)")
say(f"  3(b): {n3} pairs A in Q, negative covariances {neg3b}, smallest correlation {min3b:.4f}")

say("Part 4. Lemma 8 by quadrature of the exact moment generating functions.")
def mgf(n, tau, a, mu):
    v, s2, u = params(n, tau, a); s = mp.sqrt(s2)
    pm = lambda x: mp.exp(-x*x/(2*v))/mp.sqrt(2*mp.pi*v)
    def inner(x):
        t = u*x
        return mp.ncdf(t/s) + mp.exp(-mu*t + mu*mu*s2/2)*mp.ncdf(-(t/s - mu*s))
    return mp.quad(lambda x: 2*pm(x)*inner(x), [0, 1, mp.inf])
def Rnu(nu):
    nu = mp.mpf(nu)
    E = mp.mpf(1)/2 + mp.exp(nu**2/2)*mp.ncdf(nu) - 1 - nu/mp.sqrt(2*mp.pi) - nu**2/4
    return 6*E/(nu**3*mp.sqrt(2/mp.pi))
wa = 0; wb = 0; n8 = 0
for n in (4, 10, 30):
    for tau in (1/16, 1.0, 1.9):
        for a in sorted(set([1, n//2, n - 1])):
            v, s2, u = params(n, tau, a); s = mp.sqrt(s2)
            B = 2*s**3/(3*mp.pi*u*mp.sqrt(v)); ph = phi_closed(a, n, tau)
            for nu in (0.05, 0.3, 0.7, 1.0):
                mu = nu/s
                lb = mp.log(mgf(n, tau, a, mu)) - mu*ph
                wb = max(wb, float(lb/(mu**2*B*Rnu(1)/2)))
                la = mp.log(mgf(n, tau, a, -mu)) + mu*ph
                wa = max(wa, float(la/(mu**2*B/2))); n8 += 1
            for big in (3.0, 10.0):
                mu = big/s
                la = mp.log(mgf(n, tau, a, -mu)) + mu*ph
                wa = max(wa, float(la/(mu**2*B/2)))
say(f"  {n8} cases: largest ln E e^(mu(f-phi)) / (mu^2 B R(1)/2) = {wb:.4f}; largest ln E e^(-mu(f-phi)) / (mu^2 B/2) = {wa:.4f} (both must be <= 1)")

say(f"Runtime {time.time()-t0:.0f} s; numpy {np.__version__}, mpmath {mp.__version__}, python {sys.version.split()[0]}")
rec["runtime_s"] = time.time() - t0
open(os.path.join(HERE, "a2_market.txt"), "w").write("\n".join(lines) + "\n")
json.dump(rec, open(os.path.join(HERE, "a2_market.json"), "w"), indent=1, default=float)
