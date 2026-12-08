"""Independent recheck for the independent check of a working note (recheckor's own code).

Checks look for errors; none is part of a proof. Master seed 20261202 (fixed integers); the Monte Carlo of part (E)
uses numpy.random.default_rng([20261202, 7, n]).
 (A) exact: the constants of Step 1 of Lemma 3.1 (x <= 1/2, p' in (4, 5]).
 (B) computed (mpmath, 30 digits, grid): the Taylor interpolation bounds of Lemma 3.1 Step 1 and Lemma 7.1.
 (C) exact: edge weights of Lemma 7.2 for m' + 2q <= 40, a grid of delta and beta_0 (own code), and the
     exponent ledger of Lemmas 2.1, 4.2, 6.1, 7.3 and the tilt condition (p - 1)(1/2 - beta_0) > 1/2.
 (D) computed (mpmath Fourier inversion): the remainder of the density expansion at the centre for a SKEWED law
     (Lomax with tail index alpha = 4.5, standardized; k_3 != 0), and Student t with nu = 4.5 (to recompute the
     record's numbers and its predicted constant from an independent derivation).
 (E) estimated (Monte Carlo): Lemma 4.2 for symmetric Pareto noise with tail index 4.5, coefficients of a halving.
Run: python recheck.py recheck.json
"""
import json
import math
import sys
import time
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "recheck.json"
res = {}
t0 = time.time()

x = Fr(1, 2)
zb = x**2 / 2 + x**3 / 6 + x**4 / 24 + x**4 / 12
res["A"] = dict(z_bound=str(zb), z_lt_fifth=zb < Fr(1, 5),
                z_over_x2=str(zb / x**2), z_over_x2_le_2=zb / x**2 <= 2,
                log_coef=str(Fr(1, 3) / (1 - Fr(1, 5))), log_coef_le_1=Fr(1, 3) / (1 - Fr(1, 5)) <= 1)

mp.mp.dps = 30


def taylor_rem(xx, o):
    s = mp.mpf(0)
    for k in range(o + 1):
        s += (1j * xx) ** k / mp.factorial(k)
    return abs(mp.exp(1j * xx) - s)


worst = {}
for delta in [mp.mpf("0.01"), mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.99"), mp.mpf(1)]:
    for o in [0, 1, 2, 4]:
        w = mp.mpf(0)
        for j in range(1, 801):
            xx = mp.mpf(j) / 40
            r = taylor_rem(xx, o)
            b1 = min(xx ** (o + 1) / mp.factorial(o + 1), 2 * xx**o / mp.factorial(o))
            b2 = xx ** (4 + delta) / 12 if o == 4 else 2 * xx ** (o + delta) / mp.factorial(o)
            w = max(w, r / b1, b1 / b2)
        worst[f"delta={float(delta)},o={o}"] = float(w)
res["B"] = dict(max_of_rem_over_min_and_min_over_interp=worst, all_le_1=all(v <= 1 + 1e-20 for v in worst.values()))


def order(m1, q):
    return {(1, 0): 1, (0, 1): 2, (1, 1): 1}.get((m1, q), 0)


cells = []
for delta in [Fr(1, 100), Fr(1, 7), Fr(1, 3), Fr(2, 3), Fr(1)]:
    pp = 4 + delta
    for b0 in [Fr(1, 10**6), (pp - 4) / (2 * pp) * Fr(999, 1000)]:
        ws = {}
        for q in range(0, 21):
            for m1 in range(0, 41 - 2 * q):
                if (m1, q) == (0, 0):
                    continue
                m = m1 + 2 * q
                o = order(m1, q)
                gr = (Fr(1, 2) - b0) * max(Fr(0), m + o - pp)
                ws[(m1, q)] = Fr(m + o, 2) - gr
        P1 = all(w >= 1 for w in ws.values())
        P2 = {k for k, w in ws.items() if w == 1} == {(1, 0), (2, 0)}
        P3 = all(w >= 2 for (m1, q), w in ws.items() if q >= 1)
        P4 = all(w in (1, Fr(3, 2), 2) or w >= 2 + delta / 2 for w in ws.values())
        twos = sorted(k for k, w in ws.items() if w == 2)
        cells.append(dict(delta=str(delta), beta0=str(b0), P1=P1, P2=P2, P3=P3, P4=P4, weight_two=twos,
                          min_above_two=str(min(w for w in ws.values() if w > 2) - 2)))
led = []
for p in [Fr(401, 100), Fr(9, 2), Fr(5), Fr(6)]:
    pp = min(p, Fr(5))
    b0 = (p - 4) / (4 * p)
    led.append(dict(p=str(p), beta0=str(b0),
                    trunc=str(2 - p * (Fr(1, 2) - b0)),
                    far=str(2 - p / 2),
                    near_remainder=str(1 - (pp - 2) / 2),
                    cycles=str(-(pp - 4) / 2),
                    tilt_mean=str((p - 1) * (Fr(1, 2) - b0) - Fr(1, 2)),
                    trunc_iff=(2 - p * (Fr(1, 2) - b0) < 0) == (b0 < (p - 4) / (2 * p))))
res["C"] = dict(cells=cells, all_ok=all(c["P1"] and c["P2"] and c["P3"] and c["P4"] for c in cells), ledger=led)

mp.mp.dps = 30


def remainder_series(logcf, k3, k4, ns):
    e0 = k4 / 8 - 5 * k3**2 / 24
    rows = []
    for n in ns:
        f = lambda u: mp.re(mp.exp(n * logcf(u / mp.sqrt(n))))
        q = mp.quad(f, [-60, -20, -8, -3, 0, 3, 8, 20, 60]) / (2 * mp.pi)
        rows.append(dict(n=n, q=float(q), R=float(q - (1 + e0 / n) / mp.sqrt(2 * mp.pi))))
    for a_, b_ in zip(rows, rows[1:]):
        b_["slope"] = math.log(abs(a_["R"]) / abs(b_["R"])) / math.log(b_["n"] / a_["n"])
    return rows


nu = mp.mpf("4.5")
a = nu / 2
s = mp.sqrt((nu - 2) / nu)


def logcf_t(u):
    xx = mp.sqrt(nu) * abs(u) * s
    if xx == 0:
        return mp.mpf(0)
    return mp.log(xx**a * mp.besselk(a, xx) / (mp.gamma(a) * 2 ** (a - 1)))


k4t = 6 / (nu - 4)
rows_t = remainder_series(logcf_t, 0, k4t, [200, 800, 3200, 12800])
c_t = mp.gamma(-a) / (mp.gamma(a) * 2 ** (2 * a)) * (nu * s * s) ** a
pred_t = c_t * 2 ** ((nu + 1) / 2) * mp.gamma((nu + 1) / 2) / (2 * mp.pi)
for r in rows_t:
    r["scaled"] = r["R"] * r["n"] ** (float(nu) / 2 - 1)
res["D_t45"] = dict(k4=float(k4t), predicted_scaled_limit=float(pred_t), rows=rows_t)

al = mp.mpf("4.5")
mom = [mp.mpf(1)] + [mp.factorial(k) / mp.fprod([al - j for j in range(1, k + 1)]) for k in range(1, 5)]
m1 = mom[1]
c2 = mom[2] - m1**2
c3 = mom[3] - 3 * m1 * mom[2] + 2 * m1**3
c4 = mom[4] - 4 * m1 * mom[3] + 6 * m1**2 * mom[2] - 3 * m1**4
sd = mp.sqrt(c2)
k3L = c3 / sd**3
k4L = c4 / sd**4 - 3


def cf_lomax(t):
    if t == 0:
        return mp.mpf(1)
    return al * mp.exp(-1j * t) * mp.expint(al + 1, -1j * t)


def logcf_L(u):
    t = u / sd
    return mp.log(cf_lomax(t)) - 1j * t * m1


h = mp.mpf("1e-4")
sanity = float(mp.re(-(logcf_L(h) + logcf_L(-h)) / h**2))
rows_L = remainder_series(logcf_L, k3L, k4L, [100, 400, 1600, 6400])
res["D_lomax45"] = dict(k3=float(k3L), k4=float(k4L), var_check=sanity, predicted_slope=float((al - 2) / 2), rows=rows_L)

alpha = 4.5
p = 4.25
var_raw = alpha / (alpha - 2)
sig = 1.0
mp_abs = alpha / (alpha - p) / var_raw ** (p / 2)
Cb = 1.0
est = []
for n, reps in [(200, 40000), (800, 20000), (3200, 6000)]:
    rng = np.random.default_rng([20261202, 7, n])
    yn = max(40.0, 4 * sig * math.sqrt(math.log(n)))
    ys = [3.0, yn]
    tau = math.sqrt(n) / (Cb * math.log(n))
    c = np.where(np.arange(n) < n // 2, 1.0, -1.0) / math.sqrt(n)
    acc = {y: np.zeros(4) for y in ys}
    acc2 = {y: np.zeros(4) for y in ys}
    viol = 0
    for _ in range(reps // 2000):
        e = rng.random((2000, n)) ** (-1 / alpha) * rng.choice([-1.0, 1.0], size=(2000, n)) / math.sqrt(var_raw)
        big = np.abs(e) > tau
        Y = e @ c
        Ys = np.where(big, 0.0, e) @ c
        Yb = Y - Ys
        D = big.any(axis=1)
        for y in ys:
            L = np.abs(Y) * (np.abs(Y) > y)
            T1 = np.abs(Ys) * (np.abs(Ys) > y)
            T2 = np.abs(Ys) * D
            T3 = np.abs(Yb)
            viol += int(np.sum(L > T1 + T2 + T3 + 1e-12))
            v = np.stack([L, T1, T2, T3], 1)
            acc[y] += v.sum(0)
            acc2[y] += (v**2).sum(0)
    for y in ys:
        m = acc[y] / reps
        se = np.sqrt(np.maximum(acc2[y] / reps - m**2, 0) / reps)
        bound = [None, 2 * y / n**4 + 4 * sig**2 / (y * n**4) + 16 / n**5,
                 math.sqrt(2) * sig * mp_abs * Cb**p * math.log(n) ** p * n ** (1 - p / 2),
                 mp_abs * Cb ** (p - 1) * math.log(n) ** (p - 1) * n ** (1 - p / 2)]
        test = (1, 2, 3) if y >= yn else (2, 3)
        est.append(dict(n=n, y=y, reps=reps, n_times_lhs=float(n * m[0]), se_n_times_lhs=float(n * se[0]),
                        terms=[float(v) for v in m[1:]], se_terms=[float(v) for v in se[1:]],
                        bounds=bound[1:], violations=viol,
                        within=all(m[i] <= bound[i] + 3 * se[i] for i in test)))
res["E"] = est
res["run"] = dict(master_seed=20261202, seeds="part (E): default_rng([20261202, 7, n])",
                  seconds=round(time.time() - t0, 1), numpy=np.__version__, mpmath=mp.__version__,
                  python=sys.version.split()[0])
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
