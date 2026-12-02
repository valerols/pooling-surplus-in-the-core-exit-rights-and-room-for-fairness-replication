"""fullcheck_pilimit.py: Monte Carlo test of Proposition 18 (prop:gen-pi-limit) with types that shift the cheapest-pair densities
(recheck part 3). Estimated, with Monte Carlo standard errors.

Model: K = 3, y_ik = A_k + b_ik + e_ik, A_k = 1 + G_k with G_k i.i.d. uniform on [0, 1]; types b_ik = b°_k + d_ik with
b° = (0, 0.2, 0.4) and d_ik fixed, uniform on [-0.1, 0.1] then centred over members (so the mean type is b° exactly);
noises e_ik i.i.d. uniform on [-h, h], h = 0.3. Lemma gen-state applies (the differences of uniform levels have a
bounded continuous density with bounded support), so f_jk = the density at zero of tau^{jk}_{b°} on O^{jk}(b°)
= int g(x - b°_j) g(x - b°_k) Pr(G_l + b°_l > x) dx (common level x), by quadrature (two step sizes).
c* = (1/2) sum_{j<k} f_jk (sigmabar_jk^2 + s_{b,jk}^2), sigma_jk^2 = 2 h^2/3. The estimate of E Pi_t (B markets per n)
is compared with c*_n of Step 1 (the finite-n mean of the subtracted term) and with c* computed at b° = 0 (wrong
centring), which the check must be able to reject.
Master seed 20261201; size n uses default_rng([MASTER, 6, n]); the types use default_rng([MASTER, 6, 0]) per n.
Usage: python3 fullcheck_pilimit.py <output.json>
"""
import itertools
import json
import sys
import time

import numpy as np

from fullcheck_common import MASTER

H = 0.3
BO = np.array([0.0, 0.2, 0.4])


def fjk(bo, m):
    x = np.linspace(-0.5, 2.5, m)
    g = lambda t: ((t >= 0) & (t <= 1)).astype(float)
    sf = lambda t: np.clip(1 - t, 0, 1)
    out = {}
    for j, k in itertools.combinations(range(3), 2):
        l = 3 - j - k
        integrand = g(x - bo[j]) * g(x - bo[k]) * np.where(x - bo[l] < 0, 1.0, sf(x - bo[l]))
        out[(j, k)] = float(np.trapezoid(integrand, x))
    return out


def run(n, B):
    trng = np.random.default_rng([MASTER, 6, 0, n])
    d = trng.uniform(-0.1, 0.1, size=(n, 3))
    d -= d.mean(axis=0)
    b = BO[None, :] + d
    rng = np.random.default_rng([MASTER, 6, n])
    vals = []
    done = 0
    while done < B:
        m = min(20000, B - done)
        A = 1 + rng.uniform(0, 1, size=(m, 1, 3))
        y = A + b[None] + rng.uniform(-H, H, size=(m, n, 3))
        yN = y.sum(axis=1)
        ks = yN.argmin(axis=1)
        Pi = np.zeros(m)
        for i in range(n):
            yNi = yN - y[:, i, :]
            Pi += yNi[np.arange(m), ks] - yNi.min(axis=1)
        vals.append(Pi)
        done += m
    v = np.concatenate(vals)
    sb2 = {}
    for j, k in itertools.combinations(range(3), 2):
        bjk = b[:, j] - b[:, k]
        sb2[(j, k)] = float(((bjk - bjk.mean()) ** 2).mean())
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))), sb2


if __name__ == "__main__":
    t0 = time.time()
    f_fine, f_coarse = fjk(BO, 600001), fjk(BO, 300001)
    f_zero = fjk(np.zeros(3), 600001)
    s2 = 2 * H * H / 3
    out = []
    for n, B in ((50, 1000000), (200, 1000000)):
        mean, se, sb2 = run(n, B)
        cstar = 0.5 * sum(f_fine[p] * (s2 + sb2[p]) for p in f_fine)
        cstar_n = 0.5 * sum(f_fine[p] * (n * sb2[p] / (n - 1) + s2) for p in f_fine)
        c_zero = 0.5 * sum(f_zero[p] * (s2 + sb2[p]) for p in f_zero)
        rec = dict(n=n, B=B, seed=[MASTER, 6, n], EPi=mean, se=se, cstar=cstar, cstar_n=cstar_n,
                   ratio=mean / cstar, z=(mean - cstar_n) / se, ratio_wrong_centring=mean / c_zero,
                   sb2={f"{p}": v for p, v in sb2.items()})
        out.append(rec)
        print(json.dumps(rec), flush=True)
    res = dict(script="fullcheck_pilimit.py", master=MASTER, f_jk={f"{p}": v for p, v in f_fine.items()},
               f_jk_coarse={f"{p}": v for p, v in f_coarse.items()}, f_jk_at_zero={f"{p}": v for p, v in f_zero.items()},
               cells=out, seconds=round(time.time() - t0, 1))
    with open(sys.argv[1], "w") as f:
        json.dump(res, f, indent=1)
    print(res["f_jk"], res["f_jk_coarse"], res["f_jk_at_zero"], res["seconds"])
