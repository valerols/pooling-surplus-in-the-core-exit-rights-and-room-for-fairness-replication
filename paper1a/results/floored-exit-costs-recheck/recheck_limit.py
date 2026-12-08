"""Independent check of a working note: the limit game of the one-type Gaussian model.

Part A (n <= 9): the floored and unfloored limit budgets by the budget LP over all groups (recheck_small.budget),
independent of Theorem 3, compared with min{F, Z} (Theorem 3(b)), with the cut formula of Theorem 3(a), with the
binding size of Theorem 3(c), the cap of 3(d), the bound of Theorem 4(b), and the conditions of Theorem 5(a), (b).
Part B (large n): the cut formulas (Theorem 3(a) and E-Theorem 5(a), which rest on convexity) for the sharpness
example of Theorem 4(c), the weight-eight example after Theorem 5, and Theorem 5(c).
Deterministic grids (no randomness except weights in Part A, seeded from MASTER).
"""
import itertools, json, math, sys
import numpy as np
sys.path.insert(0, ".")
from recheck_small import budget, groups

MASTER = 20261117
S2P = math.sqrt(2 * math.pi)


def hfun(s, tau):
    return 0.0 if s == 0 else (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / S2P


def quantities(w, tau):
    n = len(w)
    h = [hfun(s, tau) for s in range(n + 1)]
    W = sum(w)
    pbar = [h[n] * wi / W for wi in w]
    srt = sorted(pbar, reverse=True)
    P = [0.0] + list(np.cumsum(srt))
    xbar = h[n] / n
    phi = [s * xbar - h[s] for s in range(n + 1)]
    Ebar = [h[n] - h[t] - h[n - t] for t in range(n + 1)]
    return h, pbar, P, xbar, phi, Ebar


def cut_formula(w, tau, gam, floor):
    """min{1, min_t (E + g(t) + g(n-t))/(D + g(t))} with g = min(gam, h) if floor else gam."""
    n = len(w)
    h, pbar, P, xbar, phi, Ebar = quantities(w, tau)
    g = [0.0] + [(min(gam(s), h[s]) if floor else gam(s)) for s in range(1, n)] + [0.0]
    best = 1.0
    for t in range(1, n):
        best = min(best, (Ebar[t] + g[t] + g[n - t]) / (P[t] - h[t] + g[t]))
    return best


def zeta_all(w, tau, gam):
    n = len(w)
    h, pbar, P, xbar, phi, Ebar = quantities(w, tau)
    return [None] + [(h[n] - max(h[n - t] - gam(n - t), 0.0)) / P[t] for t in range(1, n)]


def lp_limit(w, tau, gam, floor):
    n = len(w)
    h, pbar, *_ = quantities(w, tau)
    N = frozenset(range(n))
    u = {}
    for S in groups(n):
        val = h[len(S)] - gam(len(S))
        u[S] = max(val, 0.0) if floor else val
    u[N] = h[n]
    return budget(u, pbar, n)


def partA():
    st = dict(cases=0, thm3b_fail=0, thm3a_fail=0, thm3c_fail=0, thm3d_fail=0, thm4b_fail=0, thm5a_fail=0,
              thm5a2_fail=0, thm5b_fail=0, floor_binds=0, max_gap=0.0, max_dev_lp_formula=0.0)
    for n in range(2, 10):
        profiles = {"equal": [1.0] * n, "one_needy8": [8.0] + [1.0] * (n - 1), "one_needy50": [50.0] + [1.0] * (n - 1),
                    "two_level": [2.0] * (n // 2) + [1.0] * (n - n // 2), "needy_n2": [1.0] + [n ** -2.0] * (n - 1)}
        rng = np.random.default_rng([MASTER, 99, n])
        profiles["random"] = list(rng.uniform(0.3, 3.0, size=n))
        for tau in (1 / 16, 1.0, 4.0):
            for pname, w in profiles.items():
                h, pbar, P, xbar, phi, Ebar = quantities(w, tau)
                hn = h[n]
                kaps = sorted(set([0.0] + [h[s] * f for s in range(1, n) for f in (0.97, 1.0, 1.03)]
                                  + list(np.linspace(0, 1.2 * hn, 9))))
                scheds = []
                for kap in kaps:
                    scheds.append(("G", kap, lambda s, kap=kap: kap))
                    scheds.append(("M", kap, lambda s, kap=kap: kap * s / max(1, n - 1)))
                    scheds.append(("sqrt", kap, lambda s, kap=kap: kap * math.sqrt(s) / math.sqrt(n)))
                    scheds.append(("affine", kap, lambda s, kap=kap: 0.5 * kap + 0.5 * kap * s / n))
                for form, kap, gam in scheds:
                    st["cases"] += 1
                    Ff = lp_limit(w, tau, gam, True)
                    Fu = lp_limit(w, tau, gam, False)
                    z = zeta_all(w, tau, gam)
                    Z = min(z[1:])
                    if abs(Ff - min(Fu, Z)) > 1e-6: st["thm3b_fail"] += 1
                    ff = cut_formula(w, tau, gam, True)
                    st["max_dev_lp_formula"] = max(st["max_dev_lp_formula"], abs(ff - Ff), abs(cut_formula(w, tau, gam, False) - Fu))
                    if abs(ff - Ff) > 1e-6: st["thm3a_fail"] += 1
                    if Ff < Fu - 1e-6:
                        st["floor_binds"] += 1
                        ok = False
                        for t in range(1, n):
                            below_t = h[t] < gam(t); below_nt = h[n - t] < gam(n - t)
                            if below_t and not below_nt and abs(z[t] - Ff) < 1e-6 and z[t] < 1 and t < n / 2:
                                ok = True
                        if not ok: st["thm3c_fail"] += 1
                    capc = all(gam(s) >= h[s] - (hn - P[n - s]) - 1e-12 for s in range(1, n))
                    if (Ff > 1 - 1e-7) != capc: st["thm3d_fail"] += 1
                    if Ff < Fu / (2 - Fu) - 1e-7: st["thm4b_fail"] += 1
                    st["max_gap"] = max(st["max_gap"], Fu - Ff)
                    if pname != "equal":
                        wbar = sum(w) / n
                        om = max(w) / wbar
                        Lbar = sum(abs(p - xbar) for p in pbar)
                        c0 = tau / (2 * S2P)
                        if form == "G":
                            kfl = (Lbar / 2 - om * c0) / (om - 1)
                            if kap <= kfl and abs(Ff - Fu) > 1e-6: st["thm5a_fail"] += 1
                            if (2 - om) * Lbar / 2 >= om * c0 and abs(Ff - Fu) > 1e-6: st["thm5a2_fail"] += 1
                        if form == "M":
                            mad = sum(abs(wi / wbar - 1) for wi in w) / n
                            nM = c0 / min(pbar) * (1 + 2 * om / mad)
                            if n >= nM and abs(Ff - Fu) > 1e-6: st["thm5b_fail"] += 1
    return st


def partB():
    res = {}
    rows = []
    for tau in (1 / 16, 1.0):
        for n in (10, 100, 1000, 10000):
            w = [1.0] + [n ** -2.0] * (n - 1)
            hn = hfun(n, tau)
            kap = (math.sqrt(2) - 1) * hn
            gam = lambda s, kap=kap: kap
            Fu = cut_formula(w, tau, gam, False); Ff = cut_formula(w, tau, gam, True)
            rows.append(dict(tau=tau, n=n, F=Fu, Ffl=Ff, gap=Fu - Ff, target=3 - 2 * math.sqrt(2)))
    res["thm4c"] = rows
    dev = 0.0
    for n in range(3, 10):
        w = [1.0] + [n ** -2.0] * (n - 1)
        kap = (math.sqrt(2) - 1) * hfun(n, 1 / 16)
        gam = lambda s, kap=kap: kap
        dev = max(dev, abs(lp_limit(w, 1 / 16, gam, True) - cut_formula(w, 1 / 16, gam, True)))
    res["thm4c_lp_vs_formula_small_n"] = dev
    rows = []
    for tau in (1 / 16, 1.0):
        for n in (100, 1000, 4000):
            w = [8.0] + [1.0] * (n - 1)
            hn = hfun(n, tau)
            best = (0.0, None)
            for kap in [0.0] + list(np.geomspace(1e-4 * hn / n ** 2, 1.5 * hn / n, 400)):
                gam = lambda s, kap=kap: kap * s
                d = cut_formula(w, tau, gam, False) - cut_formula(w, tau, gam, True)
                if d > best[0]:
                    best = (d, kap)
            rows.append(dict(tau=tau, n=n, max_gap=best[0], at_kappa=best[1]))
    res["weight8_M"] = rows
    rows = []
    for tau in (1 / 16,):
        for n in (200, 1000):
            for q, hi in ((0.1, 3.0), (0.05, 4.0), (0.02, 2.5)):
                m = max(1, int(q * n))
                w = [hi] * m + [1.0] * (n - m)
                h, pbar, P, xbar, phi, Ebar = quantities(w, tau)
                wbar = sum(w) / n; om = max(w) / wbar
                Lbar = sum(abs(p - xbar) for p in pbar); c0 = tau / (2 * S2P)
                kfl = (Lbar / 2 - om * c0) / (om - 1)
                first = None
                for kap in np.linspace(0, 1.2 * h[n], 2401):
                    gam = lambda s, kap=kap: kap
                    if cut_formula(w, tau, gam, True) < cut_formula(w, tau, gam, False) - 1e-9:
                        first = kap; break
                rows.append(dict(tau=tau, n=n, share=m / n, hi=hi, omega=om, kappa_fl=kfl,
                                 first_binding=first, ratio=(first / kfl if (first and kfl > 0) else None)))
    res["thm5a_threshold"] = rows
    return res


if __name__ == "__main__":
    a = partA()
    print(json.dumps(a, indent=1))
    b = partB()
    print(json.dumps(b, indent=1, default=float))
    with open(sys.argv[1] if len(sys.argv) > 1 else "recheck_limit_out.json", "w") as f:
        json.dump(dict(master=MASTER, partA=a, partB=b), f, indent=1, default=float)
