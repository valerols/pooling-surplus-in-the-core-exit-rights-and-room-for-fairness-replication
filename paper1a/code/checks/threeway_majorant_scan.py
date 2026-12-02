"""Floating-point scan of a rotation-free majorant of J3 for Proposition 36 (prop:threeway) (route assessment, not a
certificate). For two three-way partitions with cross covariance K (singular values s1 >= s2), psi3 = ln(p2/p3^2) is
bounded above pointwise in kappa by the minimum of three expressions that depend on K only through (s1, s2):
  (H) Hermite, grouped by the power of s2:  ln(1 + [a^2 (s1^2+s2^2)/2 + s1^3 A0 + s1^2 s2 B1 + s1 s2^2 B2 + s2^3 B3]/p3^2),
      A0, B1, B2, B3 = sup over the direction of the first singular vector of the Hermite mass with k = 0, 1, 2, >= 3
      (Mehler's formula and Cauchy-Schwarz, as Equation 41 (eq:psi3herm), with the rest split by k);
  (W) width:  ln(1/p3) + ln erf(sqrt3 kappa / sqrt(1 - s2^2)) (the triangle's projection on a line is at most its side);
  (L) likelihood, as Equation 42 (eq:psi3lik) with the exact conditional variance s_T^2:
      -1/2 ln((1-s1^2)(1-s2^2)) + ln(1 + s_T^4 ||M||_F^2 e^{8 kappa^2 ||M||} / 2).
The scan reports the smallest ratio I3 / (s0 J3maj) over Dirichlet-random overlaps, the face of partitions sharing one
part, and the edges toward the relabellings, excluding ||K||_F < 0.05 and overlaps within off-mass 0.004 of a relabelling.
Seeds: default_rng([20261106, 900, part]). Run: python checks/threeway_majorant_scan.py   (a few seconds)
Out: ../results/threeway_majorant_scan.json
"""
import json, math
from pathlib import Path
import numpy as np
from scipy import special
from check_three_way import tri_stats, Q, PERMS, I_of

ROOT = Path(__file__).resolve().parents[2]
PHI0 = 1 / math.sqrt(2 * math.pi)
KS = np.concatenate([np.logspace(-7, -1, 300), np.linspace(0.1, 1, 300)[1:], np.linspace(1, 9, 400)[1:]])
XG, WG = np.polynomial.legendre.leggauss(600)


def chord(theta, t, k):
    u = np.array([math.cos(theta), math.sin(theta)]); w = np.array([-math.sin(theta), math.cos(theta)])
    c = 2 * k / math.sqrt(3); lo = np.full_like(t, -np.inf); hi = np.full_like(t, np.inf)
    for q in Q:
        a, b = q @ u, q @ w
        if abs(b) < 1e-14:
            lo = np.where(a * t > c, np.inf, lo); continue
        bd = (c - a * t) / b
        hi, lo = (np.minimum(hi, bd), lo) if b > 0 else (hi, np.maximum(lo, bd))
    return lo, np.maximum(hi, lo)


def phi(x):
    xf = np.where(np.isfinite(x), x, 0.0)
    return np.where(np.isfinite(x), np.exp(-xf * xf / 2) / math.sqrt(2 * math.pi), 0.0)


def tables():
    st = [tri_stats(2 * k / math.sqrt(3)) for k in KS]
    P3 = np.array([s[0] for s in st]); AL = np.array([s[3] for s in st]); ST2 = np.array([s[4] for s in st])
    hi = np.zeros((len(KS), 3)); lo = np.zeros((len(KS), 3))
    for i, k in enumerate(KS):
        tm = min(2 * math.sqrt(2) * k, 12); t = tm * XG; w = tm * WG * np.exp(-t * t / 2) / math.sqrt(2 * math.pi)
        v = []
        for th in np.linspace(0, math.pi / 3, 25):
            l, h = chord(th, t, k)
            g0 = special.ndtr(h) - special.ndtr(l); g1 = phi(l) - phi(h)
            g2 = np.where(np.isfinite(l), l, 0) * phi(l) - np.where(np.isfinite(h), h, 0) * phi(h)
            v.append((np.sum(w * g0 * g0), np.sum(w * g1 * g1), np.sum(w * g2 * g2) / 2))
        v = np.array(v); hi[i] = v.max(0); lo[i] = v.min(0)
    rho = P3 - P3 ** 2 - AL ** 2
    A0 = np.clip(hi[:, 0] - P3 ** 2 - AL ** 2 / 2, 0, rho); B1 = np.clip(hi[:, 1], 0, rho)
    B2 = np.clip(hi[:, 2] - AL ** 2 / 2, 0, rho); B3 = np.clip(P3 - lo.sum(1), 0, rho)
    return P3, AL, ST2, A0, B1, B2, B3


P3, AL, ST2, A0, B1, B2, B3 = tables()
J31 = 2 * np.trapezoid(-np.log(P3), KS)


def J3maj(s1, s2):
    herm = np.log1p((0.5 * AL ** 2 * (s1 * s1 + s2 * s2) + s1 ** 3 * A0 + s1 ** 2 * s2 * B1 + s1 * s2 ** 2 * B2
                     + s2 ** 3 * B3) / P3 ** 2)
    psi = np.minimum(herm, -np.log(P3) + np.log(special.erf(math.sqrt(3) * KS / math.sqrt(max(1 - s2 * s2, 1e-300)))))
    if s1 < 0.999999:
        M2 = s1 ** 2 / (1 - s1 ** 2) ** 2 + s2 ** 2 / (1 - s2 ** 2) ** 2; Mop = s1 / (1 - s1 ** 2)
        lik = -0.5 * math.log((1 - s1 ** 2) * (1 - s2 ** 2)) + np.log1p(
            0.5 * ST2 ** 2 * M2 * np.exp(np.minimum(8 * KS ** 2 * Mop, 700)))
        psi = np.minimum(psi, lik)
    return 2 * np.trapezoid(psi, KS)


def info(mu):
    s = np.linalg.svd(Q.T @ (3 * mu) @ Q, compute_uv=False)
    offm = min(1 - 3 * np.sum(mu * P) for P in PERMS)
    J = J3maj(*s)
    return dict(ratio=I_of(mu) / (PHI0 * J) if J > 0 else None, s1=float(s[0]), s2=float(s[1]), offmass=float(offm))


def main():
    rand = []
    for part, alpha in enumerate((0.02, 0.05, 0.1, 0.3, 1, 3)):
        rng = np.random.default_rng([20261106, 900, part])
        for _ in range(600):
            mu = sum(a * P for a, P in zip(rng.dirichlet(np.full(6, alpha)), PERMS))
            r = info(mu)
            if r["s1"] ** 2 + r["s2"] ** 2 < 0.05 ** 2 or r["offmass"] < 0.004 or r["ratio"] is None:
                continue
            rand.append(r)
    rand.sort(key=lambda r: r["ratio"])
    face = [dict(a=float(a), **info(np.array([[1 / 3, 0, 0], [0, a, 1 / 3 - a], [0, 1 / 3 - a, a]])))
            for a in np.linspace(1 / 6, 0.333, 10)]
    edge = [dict(eps=e, perm=j, **info((1 - e) * PERMS[0] + e * PERMS[j]))
            for j in range(1, 6) for e in (0.3, 0.1, 0.03, 0.01, 0.005, 0.004)]
    out = dict(J31_trapezoid=J31, theta_first_trapezoid=math.log(3) / (PHI0 * J31), random_count=len(rand),
               random_smallest=rand[:10], face=face, edge=edge,
               min_random=rand[0]["ratio"], min_face=min(f["ratio"] for f in face),
               min_edge=min(e["ratio"] for e in edge))
    (ROOT / "results" / "threeway_majorant_scan.json").write_text(json.dumps(out, indent=1))
    print(f"theta_first (trapezoid) {out['theta_first_trapezoid']:.4f}; random overlaps {len(rand)}, smallest majorant "
          f"ratio {out['min_random']:.4f}; face {out['min_face']:.4f}; edges (eps >= 0.004) {out['min_edge']:.4f}")


if __name__ == "__main__":
    main()
