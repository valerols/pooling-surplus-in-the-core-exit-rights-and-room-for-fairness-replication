"""Independent check of a working note, check 2: Theorem 1, Corollary 2(e) and Proposition 3 by direct simulation.

Written by the independent checker. It imports only recheck_structure.py (the independent checker's own) and nothing from the note's scripts.

Model: n members, T independent markets, z_it = a_t + eps_it, a_t ~ N(0,1), eps_it ~ N(0,tau), price gap one, no
storage.  v(S) = sum_t min{Z+_t(S), Z-_t(S)}.  Market split: member i receives z+_it in a short market
(Z+(N) < Z-(N)) and z-_it in a long one.  The needs-based split is p = V w/W.  F is computed for every venture by
the duality formula over every minimal balanced collection listed by recheck_structure.minimal_balanced, L = sum_i
|p_i - x*_i|, Pi = (n-1)V - sum_i v(N minus i), r = F L/(2 Pi), with r = 0 when Pi/T <= 1e-12 (rounding; the event is counted).

Because v and x* do not depend on the weights, one set of simulated ventures is evaluated at every weight profile
of the same n and tau.  For the uniform law on {1,2} the per-venture quantity is
    r_mix = sum_k C(n,k) 2^-n r(k heavy members),
whose mean is E r under that law (the positions are exchangeable, so only k matters).

Seeds: master 20261117; chunk c of the run (n, tau, T) uses default_rng([MASTER, n, round(1e4 tau), T, c]); the
one-market Monte Carlo for s_n and the covariance uses default_rng([MASTER, n, round(1e4 tau), 0]).

Usage:  python recheck_sim.py run <n> <tau> <T> <N>      (writes sim_n{n}_tau{tau}_T{T}.npz and prints a line)
        python recheck_sim.py report                      (reads every npz, writes sim_report.txt and sim_report.json)
"""
import sys, json, math, glob, time, itertools
from math import comb
import numpy as np
from multiprocessing import Pool
import recheck_structure as A

MASTER = 20261117

def one_chunk(args):
    n, tau, T, B, c = args
    rng = np.random.default_rng([MASTER, n, round(1e4 * tau), T, c])
    nm = 1 << n
    v = np.zeros((B, nm)); x = np.zeros((B, n))
    sub = max(1, min(B, int(2e6 // T)))
    for s in range(0, B, sub):
        b = min(sub, B - s)
        z = rng.standard_normal((b, T, 1)) + math.sqrt(tau) * rng.standard_normal((b, T, n))
        zp = np.maximum(z, 0); zm = np.maximum(-z, 0)
        Zp = np.zeros((nm, b, T)); Zm = np.zeros((nm, b, T))
        for m in range(1, nm):
            low = (m & -m).bit_length() - 1
            Zp[m] = Zp[m & (m - 1)] + zp[:, :, low]; Zm[m] = Zm[m & (m - 1)] + zm[:, :, low]
            v[s:s + b, m] = np.minimum(Zp[m], Zm[m]).sum(axis=1)
        short = (Zp[nm - 1] < Zm[nm - 1])[:, :, None]
        x[s:s + b] = np.where(short, zp, zm).sum(axis=1)
    return v, x

def run(n, tau, T, N):
    t0 = time.time()
    B = 500 if T <= 20000 else 100
    chunks = [(n, tau, T, B, c) for c in range(N // B)]
    with Pool(4) as pool:
        res = pool.map(one_chunk, chunks)
    v = np.concatenate([r[0] for r in res]) / T; x = np.concatenate([r[1] for r in res]) / T
    name = f"sim_n{n}_tau{tau:g}_T{T}.npz"
    np.savez_compressed(name, v=v.astype(np.float64), x=x, n=n, tau=tau, T=T, B=B, chunks=len(chunks), master=MASTER)
    print(name, v.shape, f"{time.time() - t0:.0f} s")

def mask(g): return sum(1 << i for i in g)

def budget(n, w, v, MB):
    """F for each row of v (values of all groups, indexed by bitmask), by the duality formula."""
    W = sum(w); V = v[:, -1]
    F = np.ones(len(v))
    for subc, lam in MB:
        E = V.copy(); D = np.zeros(len(v))
        for g, l in zip(subc, lam):
            m = mask(g)
            E -= l * v[:, m]
            D += l * np.maximum(V * sum(w[i] for i in g) / W - v[:, m], 0)
        ok = D > 0
        ratio = np.where(ok, E / np.where(ok, D, 1), np.inf)
        F = np.minimum(F, ratio)
    return F

def LPi(n, w, v, x):
    W = sum(w); V = v[:, -1]
    L = sum(np.abs(V * w[i] / W - x[:, i]) for i in range(n))
    Pi = (n - 1) * V - sum(v[:, ((1 << n) - 1) ^ (1 << i)] for i in range(n))
    return L, Pi

def limits(n, w, tau, MB):
    F, binding, viol, gap, Z = A.analyse(n, w, tau, MB)
    hn = A.h(n, tau); W = sum(w)
    Lbar = hn * sum(abs(wi / W - 1 / n) for wi in w)
    Pibar = (n - 1) * hn - n * A.h(n - 1, tau)
    return F, Lbar, Pibar, F * Lbar / (2 * Pibar), binding, Z

def one_market(n, tau, M=4_000_000):
    """M single markets: the vector X = (m(S) for all S by bitmask, xi_i) minus its exact mean."""
    rng = np.random.default_rng([MASTER, n, round(1e4 * tau), 0])
    nm = 1 << n
    z = rng.standard_normal((M, 1)) + math.sqrt(tau) * rng.standard_normal((M, n))
    zp = np.maximum(z, 0); zm = np.maximum(-z, 0)
    X = np.zeros((M, nm + n)); Zp = np.zeros((nm, M)); Zm = np.zeros((nm, M))
    for m in range(1, nm):
        low = (m & -m).bit_length() - 1
        Zp[m] = Zp[m & (m - 1)] + zp[:, low]; Zm[m] = Zm[m & (m - 1)] + zm[:, low]
        X[:, m] = np.minimum(Zp[m], Zm[m]) - A.h(bin(m).count("1"), tau)
    short = (Zp[nm - 1] < Zm[nm - 1])[:, None]
    X[:, nm:] = np.where(short, zp, zm) - A.h(n, tau) / n
    return X

def derivative(n, w, tau, MB, d):
    """Phi'(d) and R'(d) of the note's Section 4, coded from the formulas, for rows d (deviation vectors)."""
    nm = 1 << n; full = nm - 1
    F, Lbar, Pibar, rinf, binding, Z = limits(n, w, tau, MB)
    W = sum(w); hn = A.h(n, tau)
    dN = d[:, full]
    if F < 1 - 1e-10:
        ells = []
        for subc in binding:
            Q = next(g for g in subc if hn * sum(w[i] for i in g) / W > A.h(len(g), tau))
            O = frozenset(range(n)) - Q
            wq = sum(w[i] for i in Q) / W
            ells.append((dN - d[:, mask(Q)] - d[:, mask(O)] - F * (dN * wq - d[:, mask(Q)])) / (hn * wq - A.h(len(Q), tau)))
        dPhi = np.min(ells, axis=0)
    else:
        dPhi = np.zeros(len(d))
        if Z:
            best = np.zeros(len(d))
            for subc, lam in MB:
                E = hn - sum(l * A.h(len(g), tau) for g, l in zip(subc, lam))
                tot = np.zeros(len(d))
                for g, l in zip(subc, lam):
                    if sorted(g) in Z:
                        tot += l * np.maximum(d[:, mask(g)] - dN * sum(w[i] for i in g) / W, 0)
                best = np.maximum(best, tot / E)
            dPhi = -best
    dL = np.zeros(len(d))
    for i in range(n):
        e = dN * w[i] / W - d[:, nm + i]
        c = w[i] / W - 1 / n
        dL += np.abs(e) if abs(c) < 1e-12 else np.sign(c) * e
    dP = (n - 1) * dN - sum(d[:, full ^ (1 << i)] for i in range(n))
    dR = (Lbar * dPhi + F * dL) / (2 * Pibar) - rinf * dP / Pibar
    return dPhi, dR

def ms(a):
    return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(len(a))), float(np.std(a, ddof=1))

SPECIAL = {(4, 1.0): [("kink, one member at the mean", [3.0, 2.0, 1.0, 2.0]),
                      ("tie of two cuts", None), ("boundary, two values", None),
                      ("regular, F<1", [3.0, 1.0, 1.0, 1.0]), ("three values, one member at the mean", [4.0, 2.0, 1.0, 1.0])],
           (3, 1.0): [("kink, ladder (3,2,1)", [3.0, 2.0, 1.0]), ("regular (3,1,1)", [3.0, 1.0, 1.0])]}

def report():
    out = {"master_seed": MASTER, "runs": []}
    lines = []
    cache = {}
    for name in sorted(glob.glob("sim_n*_tau*_T*.npz")):
        f = np.load(name)
        n = int(f["n"]); tau = float(f["tau"]); T = int(f["T"]); v = f["v"]; x = f["x"]; N = len(v)
        MB = A.minimal_balanced(n)
        if (n, tau) not in cache:
            X = one_market(n, tau)
            nm = 1 << n
            s_n = float(np.std(X[:, nm] - X[:, nm - 1] / n))
            cov = np.cov(X[:400000].T)
            rngG = np.random.default_rng([MASTER, n, round(1e4 * tau), 1])
            Gs = rngG.multivariate_normal(np.zeros(cov.shape[0]), cov, size=400000, method="svd")
            cache[(n, tau)] = (X[:400000].copy(), s_n, Gs)
            del X
        X1, s_n, Gs = cache[(n, tau)]
        hn = A.h(n, tau); Pibar = (n - 1) * hn - n * A.h(n - 1, tau)
        rec = {"file": name, "n": n, "tau": tau, "T": T, "ventures": N, "s_n": s_n, "Pibar": Pibar, "profiles": []}
        lines.append(f"=== n = {n}, tau = {tau:g}, T = {T}, {N} ventures;  s_n = {s_n:.5f}, Pibar = {Pibar:.5f}")
        rmix = np.zeros(N); g = 1.0; nzero = 0
        for k in range(n + 1):
            w = [2.0] * k + [1.0] * (n - k)
            Finf, Lbar, Pibar_, rinf, binding, Z = limits(n, w, tau, MB)
            F = budget(n, w, v, MB); L, Pi = LPi(n, w, v, x)
            bad = Pi <= 1e-12; nzero = int(bad.sum())
            r = np.where(bad, 0.0, F * L / (2 * np.where(bad, 1, Pi)))
            assert r.max() <= 1 + 1e-9 and r.min() >= -1e-9, (name, k, r.max(), r.min())
            pk = comb(n, k) / 2 ** n
            rmix += pk * r; g -= pk * rinf
            pred = n * s_n / (math.sqrt(2 * math.pi) * Pibar) if k in (0, n) else 0.0
            m, se, sd = ms(math.sqrt(T) * (r - rinf))
            mF, seF, sdF = ms(math.sqrt(T) * (F - Finf))
            floor = Finf * (n if k in (0, n) else 0) * s_n / (2 * Pibar)
            lines.append(f"  k={k}: F_inf={Finf:.6f} r_inf={rinf:.6f} | sqrtT(r-r_inf): mean {m:+.4f} (se {se:.4f}), "
                         f"Theorem 1 predicts {pred:+.4f}, z = {(m - pred) / se:+.1f}; Prop 3 ceiling {floor:+.4f} + C/sqrtT | "
                         f"sqrtT(F-F_inf): mean {mF:+.4f} (se {seF:.4f}) [Prop 3(a): <= C/sqrtT] | share r<r_inf {np.mean(r < rinf):.3f}")
            rec["profiles"].append({"law": "k heavy of weight 2", "k": k, "F_inf": Finf, "r_inf": rinf,
                                    "sqrtT_r_mean": m, "se": se, "sd": sd, "predicted_mean": pred,
                                    "sqrtT_F_mean": mF, "se_F": seF, "Pi_nonpositive": nzero})
        b = -2 ** (1 - n) * n * s_n / (math.sqrt(2 * math.pi) * Pibar)
        m, se, sd = ms(math.sqrt(T) * ((1 - rmix) - g))
        fl = -2 ** (1 - n) * n * s_n / (2 * Pibar)
        lines.append(f"  UNIFORM ON {{1,2}}: g(n) = {g:.6f}; sqrtT(mean(1-r) - g) = {m:+.4f} (se {se:.4f}); "
                     f"Corollary 2(e) b(n) = {b:+.4f}; z = {(m - b) / se:+.1f}; z against zero = {m / se:+.1f}; "
                     f"Proposition 3 floor coefficient {fl:+.4f} (the estimate must lie above it up to C/sqrtT)")
        rec["uniform"] = {"g": g, "estimate": m, "se": se, "b_predicted": b, "floor_coefficient": fl,
                          "ventures_with_Pi_nonpositive": nzero}
        for lab, w in SPECIAL.get((n, tau), []):
            if lab == "tie of two cuts":
                from scipy.optimize import brentq
                fz = lambda xx: A.rho([0], n, [3.0, xx, 1.0, 1.0], tau) - A.rho([0, 1], n, [3.0, xx, 1.0, 1.0], tau)
                w = [3.0, brentq(fz, 2.0, 2.9, xtol=1e-15, rtol=1e-15), 1.0, 1.0]
            if lab == "boundary, two values":
                c = 1 - A.h(2, tau) / A.h(4, tau); xx = c * 2 / (2 * (1 - c)); w = [xx, xx, 1.0, 1.0]
            Finf, Lbar, Pibar_, rinf, binding, Z = limits(n, w, tau, MB)
            F = budget(n, w, v, MB); L, Pi = LPi(n, w, v, x)
            bad = Pi <= 1e-12
            r = np.where(bad, 0.0, F * L / (2 * np.where(bad, 1, Pi)))
            dPhi, dR = derivative(n, w, tau, MB, Gs)
            pF = ms(dPhi); pR = ms(dR)
            mF, seF, sdF = ms(math.sqrt(T) * (F - Finf)); mR, seR, sdR = ms(math.sqrt(T) * (r - rinf))
            K = [i for i in range(n) if abs(w[i] / sum(w) - 1 / n) < 1e-12]
            lines.append(f"  SPECIAL {lab}: w = {[round(q, 6) for q in w]}, F_inf = {Finf:.6f}, r_inf = {rinf:.6f}, "
                         f"binding = {[[sorted(q) for q in s] for s in binding] if Finf < 1 - 1e-10 else 'cap'}, Z = {Z}, K = {K}")
            lines.append(f"      F: simulated mean {mF:+.4f} (se {seF:.4f}), sd {sdF:.4f}; Phi'(G): mean {pF[0]:+.4f} (se {pF[1]:.4f}), sd {pF[2]:.4f}; "
                         f"z = {(mF - pF[0]) / math.hypot(seF, pF[1]):+.1f}, sd ratio {sdF / pF[2] if pF[2] > 0 else float('nan'):.3f}")
            lines.append(f"      r: simulated mean {mR:+.4f} (se {seR:.4f}), sd {sdR:.4f}; R'(G):   mean {pR[0]:+.4f} (se {pR[1]:.4f}), sd {pR[2]:.4f}; "
                         f"z = {(mR - pR[0]) / math.hypot(seR, pR[1]):+.1f}, sd ratio {sdR / pR[2]:.3f}")
            rec["profiles"].append({"law": lab, "w": w, "F_inf": Finf, "r_inf": rinf, "sim_F": [mF, seF, sdF],
                                    "pred_F": list(pF), "sim_r": [mR, seR, sdR], "pred_r": list(pR)})
        out["runs"].append(rec)
    open("sim_report.txt", "w").write("\n".join(lines) + "\n")
    open("sim_report.json", "w").write(json.dumps(out, indent=1))
    print("\n".join(lines))

if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        report()
