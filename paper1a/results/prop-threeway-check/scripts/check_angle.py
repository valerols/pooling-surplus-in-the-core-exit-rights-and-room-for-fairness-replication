"""Check 2 (falsification of Lemma 81 (lem:tw-angle)). G_k(theta; kappa) = E[g_k(t; theta)^2]/k! computed in floating point by
Gauss-Legendre quadrature in t, piecewise between the projections of the corners (independent of threeway_cert_lib).
  (a) period pi/3 and G_k(pi/3 - theta) = G_k(theta), at random (theta, kappa);
  (b) finite-difference slopes in theta (step 1e-5) and in kappa (cell [kappa, kappa + h], h = 1e-3) against
      lipschitz_theta / lipschitz_kappa of threeway_cert_lib on a grid of 60 kappa in [0.02, 4] x 61 theta in [0, pi/6];
  (c) agreement with the Arb routine angle_G of threeway_cert_lib at a few points (does the code compute G_k?).
Random points from default_rng([MASTER, 2, 0]). A constant that is too small by a factor (for example a missing factor
of three sides or of two boundary pieces) would show as a ratio slope/constant above 1."""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from common import *
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "checks"))
import threeway_cert_lib as C
from flint import arb

CORN = np.array([[0, 2 * S2], [S6, -S2], [-S6, -S2]])
phi = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
XG, WG = np.polynomial.legendre.leggauss(80)


def G(theta, kap):
    u = np.array([math.cos(theta), math.sin(theta)]); w = np.array([-math.sin(theta), math.cos(theta)])
    a = Q @ u; b = Q @ w; c = 2 * kap / S3
    tc = np.sort(kap * CORN @ u)
    out = np.zeros(3)
    for ta, tb in ((tc[0], tc[1]), (tc[1], tc[2])):
        if tb - ta < 1e-14:
            continue
        t = 0.5 * (ta + tb) + 0.5 * (tb - ta) * XG; wt = 0.5 * (tb - ta) * WG
        lo, hi = chord(t, np.full(3, c), np.stack([b, a], 1))
        hi = np.maximum(hi, lo)
        g0 = ndtr(hi) - ndtr(lo); g1 = phi(lo) - phi(hi); g2 = lo * phi(lo) - hi * phi(hi)
        out += [np.sum(wt * phi(t) * g * g) for g in (g0, g1, g2)]
    out[2] /= 2
    return out


def main():
    res = dict(master_seed=MASTER)
    g = rng(2, 0)
    sym = 0.0
    for _ in range(400):
        th = g.uniform(-3, 3); k = g.uniform(0.02, 4)
        v = G(th, k)
        sym = max(sym, np.max(np.abs(G(th + math.pi / 3, k) - v)), np.max(np.abs(G(math.pi / 3 - th, k) - v)))
    res["max_symmetry_error"] = float(sym)
    kaps = np.geomspace(0.02, 4, 60); ths = np.linspace(0, math.pi / 6, 61)
    rt = np.zeros(4); rk = np.zeros(4); arg_t = [None] * 4; arg_k = [None] * 4
    ht, hk = 1e-5, 1e-3
    for k in kaps:
        Lt = [float(x.upper()) for x in C.lipschitz_theta(k, k)]; Lt.append(sum(Lt))
        Lk = [float(x.upper()) for x in C.lipschitz_kappa(k, k + hk)]; Lk.append(sum(Lk))
        for th in ths:
            v0 = G(th, k); vt = G(th + ht, k); vk = G(th, k + hk)
            st = np.abs(np.append(vt - v0, (vt - v0).sum())) / ht
            sk = np.abs(np.append(vk - v0, (vk - v0).sum())) / hk
            for j in range(4):
                if st[j] / Lt[j] > rt[j]:
                    rt[j] = st[j] / Lt[j]; arg_t[j] = (float(k), float(th))
                if sk[j] / Lk[j] > rk[j]:
                    rk[j] = sk[j] / Lk[j]; arg_k[j] = (float(k), float(th))
    res.update(max_ratio_slope_theta_over_Lip=rt.tolist(), at_theta=arg_t, max_ratio_slope_kappa_over_Lip=rk.tolist(),
               at_kappa=arg_k)
    cmp = []
    for k, fr in ((0.05, 0.25), (0.7, 0.5), (1.3, 0.875), (3.1, 1.0)):
        A = C.angle_G(arb(k), fr)
        F = G(fr * math.pi / 6, k)
        cmp.append(dict(kappa=k, theta_frac=fr, arb=[x.str(10) for x in A], float=F.tolist(),
                        contained=[bool(abs(float(A[i].mid()) - F[i]) <= float(A[i].rad()) + 1e-9) for i in range(3)]))
    res["arb_vs_float"] = cmp
    res["verdict"] = "pass" if max(rt.max(), rk.max()) <= 1 and sym < 1e-9 and all(all(c["contained"]) for c in cmp) else "FAIL"
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "../outputs/check_angle.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
