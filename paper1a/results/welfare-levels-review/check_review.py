"""Checks of the independent check of the welfare-levels insertion (a working note).

Parts:
  A  Lemma 140 (lem:wa-pin) on random convex games (n = 3..7), stable y from linear programs.
  B  Lemma 141 (lem:wa-abel) on random vectors, with e computed over all subgroups.
  C  Equation 60 (eq:wc-vbar) and Equation 76 (eq:wa-phi) on a grid of tau, n, s, q.
  D  The bookkeeping of C_8 (Step 4 of Proposition 68 (prop:anchor-welfare)) on random admissible values, and C_9 in sympy.
  E  delta <= beta/(4 tau) from the thresholds of Remark 21 (rem:welfare-anchor), on random constants.
  F  The limit formulas: two vectors with the same w_1 and mean but different limits; the record's formula values.
  G  The numbers typed in the paragraph "How fast the limit is approached", read from many-levels-recheck.
  H  The counts behind the paragraph "A numerical check of the proof", read from the two venture records.
Master seed 20261117; each random draw uses default_rng([20261117, part, k]). Floating point; nothing here is a
proof input. Run from the repository root: python paper1a/results/welfare-levels-review/check_review.py
"""
import itertools, json, math, os, sys
import numpy as np
from scipy.optimize import linprog
import sympy as sp

MASTER = 20261117
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(ROOT)
fails = {}


def note(part, ok, msg=None):
    fails.setdefault(part, [0, 0])
    fails[part][0] += 1
    if not ok:
        fails[part][1] += 1
        if msg:
            print("FAIL", part, msg)


def subsets(idx):
    for r in range(len(idx) + 1):
        for c in itertools.combinations(idx, r):
            yield c


for k in range(300):
    rng = np.random.default_rng([MASTER, 1, k])
    n = int(rng.integers(3, 8))
    a = rng.normal(size=n)
    b = rng.uniform(0, 1, size=n)
    groups = [tuple(c) for c in subsets(range(n))]
    u = {G: (a[list(G)].sum() + b[list(G)].sum() ** 2 if G else 0.0) for G in groups}
    N = tuple(range(n))
    A_ub, b_ub = [], []
    for G in groups:
        if 0 < len(G) < n:
            row = np.zeros(n); row[list(G)] = -1; A_ub.append(row); b_ub.append(-u[G])
    res = linprog(rng.normal(size=n), A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.ones((1, n)),
                  b_eq=[u[N]], bounds=[(None, None)] * n, method="highs")
    if res.status != 0:
        res = linprog(np.zeros(n), A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.ones((1, n)),
                      b_eq=[u[N]], bounds=[(None, None)] * n, method="highs")
    y = res.x
    xo = rng.normal(size=n); xo += (u[N] - xo.sum()) / n
    io = {G: xo[list(G)].sum() - u[G] for G in groups}
    t = int(rng.integers(1, n))
    perm = rng.permutation(n)
    S = tuple(sorted(perm[:t])); Sp = tuple(sorted(perm[t:]))
    aa = y[list(S)].sum() - u[S] + float(rng.uniform(0, 0.1))
    for Q in subsets(Sp):
        SQ = tuple(sorted(S + Q)); NQ = tuple(sorted(set(N) - set(Q)))
        lhs = io[S] - io[SQ] - aa
        mid = (y[list(Q)].sum() - xo[list(Q)].sum()) if Q else 0.0
        rhs = io[NQ]
        note("A", lhs <= mid + 1e-7 and mid <= rhs + 1e-7, (k, Q, lhs, mid, rhs))

worst = 0.0
for k in range(2000):
    rng = np.random.default_rng([MASTER, 2, k])
    m = int(rng.integers(1, 9))
    w = rng.uniform(0.1, 3, size=m)
    g = float(rng.normal())
    y = g + rng.normal(scale=float(rng.uniform(0.01, 2)), size=m)
    if k % 3 == 0:
        o = np.argsort(w); y = np.full(m, g); y[o] += np.where(np.arange(m) % 2 == 0, 1.0, -1.0)
    e = max(abs(y[list(Q)].sum() - g * len(Q)) for Q in subsets(range(m)))
    lhs = abs((w * y).sum() - g * w.sum())
    note("B", lhs <= 2 * w.max() * e + 1e-12, (k, lhs, 2 * w.max() * e))
    if e > 0:
        worst = max(worst, lhs / (2 * w.max() * e))
print(f"B: largest ratio |sum w y - g W| / (2 w_max e) = {worst:.4f}")

for tau in [1 / 16, 1 / 4, 1, 4, 16, 64]:
    B = math.sqrt(1 + tau); beta = B - 1; c0 = tau / (2 * math.sqrt(2 * math.pi)); a2 = beta / (4 * math.sqrt(2 * math.pi))
    h = lambda s: (s * B - math.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)
    for n in sorted(set([max(2, math.ceil(tau / beta)), 3, 5, 10, 31, 100, 1000])):
        if n < tau / beta:
            continue
        vbar = h(n) / n
        mid = (beta - tau / (2 * n)) / math.sqrt(2 * math.pi)
        note("C", 2 * a2 <= mid + 1e-15 and mid <= vbar + 1e-15 and vbar <= beta / math.sqrt(2 * math.pi) + 1e-15
             and tau / (2 * beta) <= c0 / vbar + 1e-12 and c0 / vbar <= tau / beta + 1e-12, ("vbar", tau, n))
        phi = lambda s: s * vbar - h(s)
        for s in range(1, n + 1):
            for q in range(0, n - s + 1):
                note("C", phi(s) - phi(s + q) >= c0 * q / n - c0 * tau / (2 * s) - 1e-12, ("phi2", tau, n, s, q))
        for q in range(0, n):
            note("C", phi(n - q) <= c0 * q / n + 1e-12, ("phi1", tau, n, q))

for k in range(20000):
    rng = np.random.default_rng([MASTER, 4, k])
    tau = float(rng.choice([1 / 16, 1 / 4, 1, 4, 16])); B = math.sqrt(1 + tau); beta = B - 1
    c0 = tau / (2 * math.sqrt(2 * math.pi))
    cstar = float(rng.uniform(0.01, 2)); C5 = float(rng.uniform(0, 50)); C6 = float(rng.uniform(0, 50))
    MAD = float(rng.uniform(0.01, 1)); om = float(rng.uniform(1.01, 5))
    CF = tau / (beta * MAD) + 2 * C5; e0 = MAD / (2 * (om - 1))
    n = int(rng.integers(2, 10 ** 6)); eta = float(rng.uniform(0, 1)) ** 3; eps = eta + 1 / n; T = float(rng.uniform(0.1, 10))
    t = float(rng.uniform(e0 * n, n - e0 * n)) if e0 < 0.5 else n / 2
    if not (t >= e0 * n and n - t >= e0 * n):
        continue
    delta = math.sqrt(3 / cstar) * eta
    zeta = float(rng.uniform(0, 1)) * 2 * C6 * eps * c0 * T
    e1 = T * c0 * (tau / (2 * t) + 2 * delta) + 2 * zeta
    e2 = T * c0 * (tau / (2 * (n - t)) + 2 * delta) + zeta
    e3 = C5 * eps * beta / math.sqrt(2 * math.pi) + c0 * tau / (2 * beta * n)
    bracket = 2 * e1 + 4 * e2 + 2 * T * e3 + 2 * CF * eta * T + 2 * CF * T * c0 / n
    C8 = c0 * (3 * tau / e0 + 12 * math.sqrt(3 / cstar) + 16 * C6 + 2 * CF + tau / beta) + 2 * CF + 2 * C5 * beta / math.sqrt(2 * math.pi)
    note("D", bracket <= C8 * eps * T * (1 + 1e-12), (k, bracket, C8 * eps * T))
C7, c0s, a2s = sp.symbols("C7 c0 a2", positive=True)
lhs = 4 * c0s * (C7 + sp.Rational(1, 2)) / (2 * a2s ** 2)
note("D", sp.simplify(lhs - c0s * (2 * C7 + 1) / a2s ** 2) == 0, "C9 second term")
print("D: C_9 second term 4 c0 (C7 + 1/2)/(2 a2^2) == c0 (2 C7 + 1)/a2^2:", sp.simplify(lhs - c0s * (2 * C7 + 1) / a2s ** 2) == 0)

largest = 0.0
for k in range(20000):
    rng = np.random.default_rng([MASTER, 5, k])
    tau = float(np.exp(rng.uniform(np.log(1 / 64), np.log(256)))); B = math.sqrt(1 + tau); beta = B - 1
    c0 = tau / (2 * math.sqrt(2 * math.pi)); a2 = beta / (4 * math.sqrt(2 * math.pi))
    cstar = float(rng.uniform(0.001, 5)); C5 = float(rng.uniform(0.01, 50)); C6 = float(rng.uniform(0, 50))
    MAD = float(rng.uniform(0.01, 1)); om = float(rng.uniform(1.01, 5))
    CF = tau / (beta * MAD) + 2 * C5; e0 = MAD / (2 * (om - 1))
    C7 = c0 * (2 + 1 / e0 + 2 * math.sqrt(3 / cstar) + 4 * C6) + CF * om * (beta / math.sqrt(2 * math.pi) + 0.5)
    epsg = min(a2 / (2 * C7 + 1), tau / (8 * beta * C5))
    n = math.ceil(1 / epsg * (1 + float(rng.uniform(0, 3))))
    theta = epsg ** -2 * (1 + float(rng.uniform(0, 3)))
    eta = theta ** -0.5; eps = eta + 1 / n; delta = math.sqrt(3 / cstar) * eta
    ok = (C7 + 0.5) * eps <= a2 * (1 + 1e-12) and delta <= beta / (4 * tau) * (1 + 1e-12) and beta / (4 * tau) < 1 / 8
    note("E", ok, (k, tau, (C7 + 0.5) * eps / a2, delta, beta / (4 * tau)))
    largest = max(largest, delta / (beta / (4 * tau)))
print(f"E: largest delta / (beta/(4 tau)) = {largest:.4f}")

def limits(levels, shares, tau):
    w = np.array(levels, float); r = np.array(shares, float); r = r / r.sum()
    beta = math.sqrt(1 + tau) - 1
    wbar = (r * w).sum(); Th = (r * (w / wbar) * np.log(w / wbar)).sum()
    up = w > wbar
    wt = (r[up] * w[up] * (w[up] - wbar)).sum() / (r[up] * (w[up] - wbar)).sum()
    return dict(wbar=wbar, Th=Th, wtilde=wt, market=tau * (1 - w.min() / wbar) / (2 * beta * Th),
                anchor=tau * (wt - w.min()) / (2 * beta * wbar * Th), MAD=(r * abs(w / wbar - 1)).sum())
L1 = limits([1, 2, 3], [1, 1, 1], 1.0); L2 = limits([1, 2.5], [1, 2], 1.0)
print("F: levels 1,2,3 equal shares: wbar=%.4f Th=%.5f limit (market split, tau=1)=%.4f" % (L1["wbar"], L1["Th"], L1["market"]))
print("F: levels 1,2.5 shares 1/3,2/3: wbar=%.4f Th=%.5f limit (market split, tau=1)=%.4f" % (L2["wbar"], L2["Th"], L2["market"]))
note("F", abs(L1["wbar"] - L2["wbar"]) < 1e-12 and abs(L1["market"] - L2["market"]) > 0.1, "same w1, wbar, different limits")
two = limits([1, 2], [1, 1], 1.0)
nF = 1 / (math.sqrt(2) - 1) / two["MAD"]
print("F: weights 1,2 equal: wtilde=%.4f ratio of limit share to limit nF = %.6f, 1/(18 Th) = %.6f" % (two["wtilde"], two["market"] / nF, 1 / (18 * two["Th"])))
note("F", abs(two["wtilde"] - 2) < 1e-12 and abs(two["market"] / nF - 1 / (18 * two["Th"])) < 1e-12, "two levels")
vec = {"A3": ([3, 2.4, 1], [1, 2, 3]), "B3": ([5, 1.2, 1], [1, 2, 2]), "C4": ([3, 2.2, 1.4, 1], [2, 1, 1, 2]),
       "D5": ([5, 4, 3, 2, 1], [1, 1, 1, 1, 1])}
cells = [json.loads(l) for l in open(os.path.join(RES, "many-levels-recheck", "cells.jsonl"))]
keys = sorted(cells[0].keys())
print("F: keys of cells.jsonl:", keys)
fk = next(k for k in keys if k in ("formula", "formula_V", "limit", "formula_limit"))
for c in cells:
    name = c["profile"]
    lv, sh = vec[name]
    L = limits(lv, sh, c["tau"])
    note("F", abs(L["anchor"] - c[fk]) <= 1e-6 * c[fk], (name, c["tau"], L["anchor"], c[fk]))

amk = "a_min"
for c in cells:
    c["a_min_lo"] = c["a_min"][0]
amk = "a_min_lo"
byp = {}
for c in cells:
    byp.setdefault((c["profile"], c["tau"]), []).append(c)
cs = []
for (name, tau), lst in sorted(byp.items()):
    lst.sort(key=lambda c: c["n"])
    ratios = [c[amk] / c[fk] for c in lst]
    note("G", all(ratios[i] < ratios[i + 1] for i in range(len(ratios) - 1)), ("monotone", name, tau))
    if tau <= 4:
        cs.append((name, tau, lst[-1]["n"] * (1 - ratios[-1])))
print("G: n(1 - ratio) at the largest size, tau <= 4:", ", ".join("%s/%g: %.3f" % x for x in cs))
print("G: range of c for tau <= 4: %.3f to %.3f" % (min(x[2] for x in cs), max(x[2] for x in cs)))
below = [(c["profile"], c["tau"], c["n"], 1 - c[amk] / c[fk]) for c in cells if c["n"] <= 60]
for b in sorted(below, key=lambda x: (x[1], x[0], x[2])):
    print("G: n <= 60: %s tau=%g n=%d: %.1f percent below the limit" % (b[0], b[1], b[2], 100 * b[3]))
wk = [k for k in keys if "width" in k or "amax" in k]
print("G: width-like keys:", wk)
d5 = sorted([c for c in cells if (c["profile"]) == "D5" and c["tau"] == 4], key=lambda c: c["n"])
print("G: D5 tau=4 ratios:", ", ".join("n=%d %.4f" % (c["n"], c[amk] / c[fk]) for c in d5))

s1 = json.load(open(os.path.join(RES, "welfare-two-sided", "ventures_prereg_summary.json")))
tot = {}
for c in s1["cells"]:
    for k, v in c["checks_applicable"].items():
        tot[k] = tot.get(k, 0) + v
print("H: pre-registered run:", s1["ventures"], "ventures,", s1["records"], "records, failed:", s1["failed_checks"])
print("H: evaluations per check:", tot)
s2 = json.load(open(os.path.join(RES, "welfare-two-sided-recheck", "ventures_recheck_summary.json")))
print("H: recheck run:", s2["cells"], "cells,", s2["records"], "records; B_b_lower evaluated",
      s2["checks"]["B_b_lower"]["evaluated"], "failed", s2["checks"]["B_b_lower"]["failed"])

print("\nSummary (part: evaluated, failed):", {k: tuple(v) for k, v in sorted(fails.items())})
sys.exit(1 if any(v[1] for v in fails.values()) else 0)
