"""Checks of the independent check of the approach insertion.

Floating-point computations and one bootstrap; nothing here is certified. Run from the repository root:
    python paper1a/results/approach-review/review_checks.py > paper1a/results/approach-review/review_checks.txt
Master seed 20261117, tag 41 for the bootstrap (numpy default_rng([20261117, 41, n])).
Inputs are read only: paper1a/results/verify_tightness_light_{core,ext}.jsonl, paper1a/results/tightness_sim_test.json,
paper1a/results/joint-regime/stored_ventures.jsonl, paper1a/results/joint-regime/scaling.json (not needed).
"""
import json
import math
from math import comb, sqrt, pi, log

import numpy as np

R = "paper1a/results/"
SEED = 20261117


def h(s, tau):
    return (s * sqrt(1 + tau) - sqrt(s * s + s * tau)) / sqrt(2 * pi)


print("1. The fitted term of fig:tightsim against the mean of the main term of thm:approach-mean")
rows = []
for f in ["verify_tightness_light_core.jsonl", "verify_tightness_light_ext.jsonl"]:
    for line in open(R + f):
        d = json.loads(line)
        if d.get("r") is not None:
            rows.append(d)
fit = json.load(open(R + "tightness_sim_test.json"))["variants"]["(ii) all theta >= 100"]
stored = [json.loads(l) for l in open(R + "joint-regime/stored_ventures.jsonl")]
fresh = {10: (4.10, 0.17), 15: (9.00, 0.24), 20: (12.25, 0.40), 25: (16.84, 0.52)}
for n in (10, 15, 20, 25):
    cells = {}
    for d in rows:
        if d["n"] == n and d["theta"] >= 100:
            cells.setdefault(d["theta"], []).append(1 - d["r"])

    def ols(cs):
        x = np.concatenate([[t ** -0.5] * len(v) for t, v in cs.items()])
        y = np.concatenate([v for v in cs.values()])
        a = np.c_[np.ones_like(x), x]
        return np.linalg.lstsq(a, y, rcond=None)[0]

    g, b = ols(cells)
    rng = np.random.default_rng([SEED, 41, n])
    keys = sorted(cells)
    boot = []
    for _ in range(2000):
        cs = {t: list(rng.choice(cells[t], len(cells[t]))) for t in keys}
        boot.append(ols(cs)[1] * n ** 0.75)
    lo, hi = np.percentile(boot, [5, 95])
    c = [r for r in stored if r.get("F") is not None and r["central"] and r["theta"] >= 100 and r["n"] == n]
    lin = np.mean([r["lin"] for r in c])
    lin_se = np.std([r["lin"] for r in c], ddof=1) / sqrt(len(c))
    m = np.mean([r["m"] for r in c])
    print(f"  n={n}: fit g={g:.4f} (record {fit['g'][str(n)]:.4f}), b={b:.4f} (record {fit['b'][str(n)]:.4f}); "
          f"b n^(3/4) = {b * n ** 0.75:.2f}, 90% bootstrap [{lo:.2f}, {hi:.2f}]; "
          f"mean main term, stored central theta>=100 = {lin:.2f} (se {lin_se:.2f}); fresh theta=100 = "
          f"{fresh[n][0]:.2f} (se {fresh[n][1]:.2f}); mean of sqrt(T)(r_inf - r), stored = {m:.2f}; "
          f"main term inside the bootstrap interval: {lo <= lin <= hi and lo <= fresh[n][0] <= hi}")

print("\n2. Exactness and pooled ratios in the stored ventures")
comp = [r for r in stored if r.get("F") is not None]
cen = [r for r in comp if r["central"] and r["theta"] >= 100]
ex = [r for r in cen if abs(r["e"]) <= 1e-5]
print(f"  computed {len(comp)}, central theta>=100 {len(cen)}, exact to 1e-5 {len(ex)}, "
      f"largest |F_hat - F| among them {max(abs(r['e']) for r in ex):.3e}")
allt = [r for r in comp if r["theta"] >= 100]
print(f"  all computed ventures with theta>=100: {len(allt)}, exact {sum(abs(r['e']) <= 1e-5 for r in allt)}")
for n in sorted({r["n"] for r in cen}):
    cc = [r for r in cen if r["n"] == n]
    print(f"  n={n}: pooled mean lin / mean m = {np.mean([r['lin'] for r in cc]) / np.mean([r['m'] for r in cc]):.3f}")

print("\n3. Condition (S) and Pr(k not in S), weights uniform on {1, 2}, tau = 1/16")
tau = 1 / 16
for n in (10, 15, 20, 25, 30, 40):
    pib = (n - 1) * h(n, tau) - n * h(n - 1, tau)
    f1 = pib / n
    ks = [k for k in range(1, n) if h(n, tau) * (2 / (n + k) - 1 / n) > f1]
    marg = min(h(n, tau) * (2 / (n + k) - 1 / n) / f1 for k in ks)
    pout = sum(comb(n, k) for k in range(n + 1) if k not in ks) / 2 ** n
    print(f"  n={n}: (S) holds for k = {ks[0]}..{ks[-1]} (contiguous: {ks == list(range(ks[0], ks[-1] + 1))}), "
          f"smallest d_hi/f(1) = {marg:.4f}, Pr(k not in S) = {pout:.4g}")

print("\n4. The coefficient b_inf of rem:approach-sim against 2^(-n) and n 2^(-n) (values from predict.txt and"
      " boundary_recheck.txt)")
b = {4: -0.6144, 5: -0.4102, 6: -0.2563, 10: -2.876e-2, 15: -1.396e-3, 20: -5.918e-5, 25: -2.335e-6}
for n, v in b.items():
    print(f"  n={n}: b = {v:.4g}, b 2^n = {v * 2 ** n:.3f}, b 2^n / n = {v * 2 ** n / n:.3f}")

print("\n5. b_inf T^(-1/2) in Table tab:approach-long")
for n, v in ((4, -0.6140), (5, -0.4097), (6, -0.2560)):
    for T in (1e7, 1e8):
        print(f"  n={n}, T={T:.0e}: |b| T^(-1/2) = {abs(v) / sqrt(T):.2e}")

print("\n6. Constants")
C = 2 * sqrt(2 * log(2)) * sqrt(2 * pi) * sqrt(2 / (3 * pi)) / (0.5 - tau / 4)
print(f"  C(1/16) = {C:.4f}; bound at n = 10: {C * tau ** -0.25 * 10:.1f}")
r, a, sa, b_, sb = 27.18 / 4.10, 27.18, 0.96, 4.10, 0.17
print(f"  ratio 27.18/4.10 = {r:.3f}, delta-method standard error {r * sqrt((sa / a) ** 2 + (sb / b_) ** 2):.3f}")
