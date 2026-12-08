"""Recheck recheck (independent code) of record K4 of a working note: share of simulated
games of the one-type model (tau = 1, needs weights 2 and 1 in equal shares) with
-I^- >= sigma_lo sqrt(T)/2, and of games with N^+ = A. Estimated, with Wilson 95% intervals.
Seeds: numpy.random.default_rng([20261203, 4, n, T, k]). Output: k4.json next to this file.
"""
import json, math
import numpy as np
from scipy import stats

MASTER = 20261203
SQ2PI = math.sqrt(2 * math.pi)
J2, J4 = 0.05508243438210787, 0.009679962903753815

def sigma_lo(n, t, tau):
    c0 = tau / (2 * SQ2PI); su = math.sqrt(n * (n + tau)); cn = 1 - 1 / n; se2 = tau * (1 - 1 / n)
    G = 2 / (SQ2PI * su * cn) * se2 ** 1.5 * (J2 - se2 * J4 / (2 * cn ** 2 * su ** 2))
    return (1 - t / n) * math.sqrt(max(n * n * G - c0 ** 2, 0)) - math.sqrt(2 / (3 * math.pi) * tau ** 1.5 * t ** 0.5 * (1 - t / n) ** 1.5)

def wilson(k, m, z=1.959964):
    ph = k / m; den = 1 + z * z / m
    c = (ph + z * z / (2 * m)) / den; h = z * math.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m)) / den
    return [c - h, c + h]

def one_game(n, T, tau, rng):
    w = np.where(np.arange(n) < n // 2, 2.0, 1.0); A = w > w.mean()
    x = np.zeros(n); V = 0.0
    iA = 0.0; caps = np.zeros(n)
    for s0 in range(0, T, 2000):
        m = min(2000, T - s0)
        a = rng.standard_normal(m); z = a[None, :] + math.sqrt(tau) * rng.standard_normal((n, m))
        u = z.sum(0); short = u < 0
        x += np.where(short[None, :], np.maximum(z, 0), np.maximum(-z, 0)).sum(1)
        V += np.minimum(np.maximum(z, 0).sum(0), np.maximum(-z, 0).sum(0)).sum()
        sg = np.sign(u)
        caps += np.maximum(-sg[None, :] * (u[None, :] - z), 0).sum(1)
        iA_t = np.maximum(-sg * z[A].sum(0), 0); iA += iA_t.sum()
    p = V * w / w.sum(); Np = (p - x) > 0
    ok = bool(np.array_equal(Np, A))
    return ok, iA - caps[~A].sum(), caps.sum()

out = []
for n, theta, reps in ((100, 4.0, 300), (100, 16.0, 300), (400, 4.0, 100)):
    T = int(round(theta * n ** 1.5)); t = n // 2
    sl = sigma_lo(n, t, 1.0); thr = 0.5 * sl * math.sqrt(T)
    ev = 0; okc = 0; pos = 0
    for k in range(reps):
        rng = np.random.default_rng([MASTER, 4, n, T, k])
        ok, mIm, Pi = one_game(n, T, 1.0, rng)
        okc += ok; ev += (ok and mIm >= thr); pos += (mIm > 0)
    out.append(dict(n=n, theta=theta, T=T, reps=reps, sigma_lo=sl, share_event=ev / reps, wilson95=wilson(ev, reps),
                    share_NplusA=okc / reps, share_minus_Im_positive=pos / reps, Phi_minus_1=stats.norm.cdf(-1)))
    print(out[-1], flush=True)
json.dump({"script": "recheck_k4.py", "master_seed": MASTER, "rows": out},
          open(__file__.replace("recheck_k4.py", "k4.json"), "w"), indent=1)
