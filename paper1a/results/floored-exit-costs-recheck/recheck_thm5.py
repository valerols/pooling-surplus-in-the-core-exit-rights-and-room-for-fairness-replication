"""Independent check: Theorem 5 of a working note at moderate n, with the cut formulas of Theorem 3(a) and
E-Theorem 5(a) (both rest on the convexity of the limit games, verified by hand in the independent check), checked against the
budget LP at n <= 9 in recheck_limit.py. Counts how often the hypotheses of 5(a), 5(a) second sentence and 5(b) hold
and whether the conclusion (equal budgets) fails. Weights seeded from MASTER."""
import json, math, sys
import numpy as np
sys.path.insert(0, ".")
from recheck_limit import cut_formula, quantities, hfun, S2P

MASTER = 20261117
st = dict(a_tested=0, a_nontrivial=0, a_fail=0, a2_tested=0, a2_fail=0, b_tested=0, b_nontrivial=0, b_fail=0)
for n in (20, 50, 120, 300):
    for tau in (1 / 16, 1.0):
        profs = [[2.0] * (n // 2) + [1.0] * (n - n // 2), [1.9] * (n // 10) + [1.0] * (n - n // 10),
                 [3.0] * (n // 10) + [1.0] * (n - n // 10), [6.0] + [1.0] * (n - 1)]
        rng = np.random.default_rng([MASTER, 5, n])
        profs.append(list(rng.uniform(0.5, 2.5, size=n)))
        for w in profs:
            h, pbar, P, xbar, phi, Ebar = quantities(w, tau)
            wbar = sum(w) / n; om = max(w) / wbar; c0 = tau / (2 * S2P)
            Lbar = sum(abs(p - xbar) for p in pbar); mad = sum(abs(x / wbar - 1) for x in w) / n
            kfl = (Lbar / 2 - om * c0) / (om - 1)
            nM = c0 / min(pbar) * (1 + 2 * om / mad)
            for kap in np.linspace(0, 1.1 * h[n], 121):
                g = lambda s, kap=kap: kap
                eq = abs(cut_formula(w, tau, g, True) - cut_formula(w, tau, g, False)) <= 1e-9
                below = any(h[t] < kap <= h[n - t] for t in range(1, n))
                if kap <= kfl:
                    st["a_tested"] += 1; st["a_nontrivial"] += below; st["a_fail"] += (not eq)
                if (2 - om) * Lbar / 2 >= om * c0:
                    st["a2_tested"] += 1; st["a2_fail"] += (not eq)
            if n >= nM:
                for kap in np.linspace(0, 1.2 * xbar, 121):
                    g = lambda s, kap=kap: kap * s
                    eq = abs(cut_formula(w, tau, g, True) - cut_formula(w, tau, g, False)) <= 1e-9
                    below = any(h[t] < kap * t and h[n - t] >= kap * (n - t) for t in range(1, n))
                    st["b_tested"] += 1; st["b_nontrivial"] += below; st["b_fail"] += (not eq)
print(json.dumps(st))
json.dump(dict(master=MASTER, stats=st), open(sys.argv[1] if len(sys.argv) > 1 else "recheck_thm5_out.json", "w"), indent=1)
