"""Numerical evidence on the second moment of three-way partitions (Appendix D.2.1 (app:mirror), "A heuristic count";
Figure 16 (fig:threeway)).

Smooth model, equal types, standard normal noise. A three-way partition into equal parts has no gains from trade in a
market when the complements of its three parts are all on the grand coalition's side. For two such partitions with overlap
matrix mu (3x3, row and column sums 1/3), the part sums give G, G' in R^3 with Cov(G, G') = 3 mu. In the plane
L = {sum = 0}, d = Q'G and d' = Q'G' are standard normal with Cov(d, d') = K = Q'(3 mu)Q, and the event is that d and d'
lie in the equilateral triangle T_c = {q_a . d <= c, a = 1, 2, 3}, c = 2 kappa / sqrt 3. Let
  p3(kappa) = P(d in T_c),  p2(kappa; mu) = P(d in T_c, d' in T_c),  J(mu) = int ln(p2 / p3^2) dy over the real line,
  I(mu) = sum mu ln(9 mu), the rate at which two uniform partitions have overlap mu.
The second-moment method works below theta when I(mu) > theta phi(0) J(mu) for every overlap other than the six
relabellings mu = P/3, where the ratio equals the first-moment constant ln 3 / (phi(0) J3).

1. p3 by Gauss-Legendre quadrature on T_c. p2 in the singular basis of K (threeway_infimum_lib.p2_direct, since 11
   November 2026; before, outer over d in T_c and inner over d' given d, which lost up to 1.6e-4 when s1 = 1),
   checked against a Monte Carlo of 4 million draws at four values of kappa for two overlaps.
2. The ratio I / (phi(0) J) along the path from independent partitions (mu = 1/9) to identical ones, along the face of
   partitions that share one part exactly, and at 160 random overlaps (convex combinations of the relabellings with
   Dirichlet weights), excluding the neighbourhoods of the relabellings and of independence.
3. The proof of Proposition 40 (prop:threeway) (Appendix D.2.1 (app:mirror), Steps 4 and 6):
   (a) the triangle's symmetry: E[d 1_T] = 0 and E[(d d' - I) 1_T] = alpha I, at several kappa;
   (b) the bounds (Equation 37 (eq:psi3herm)) and (Equation 38 (eq:psi3lik)) on psi3, and psi3 >= -ln 1024 for kappa <= 1, at random overlaps;
   (c) J_a = int alpha^2 / (2 p3^2) and the local constant 1 / (2 phi(0) J_a);
   (d) the infimum theta_three: the ratio on the grid of overlaps whose weights on the six relabellings are multiples
       of 1/6, then Nelder-Mead from the six lowest grid points, kept to I <= ln 3 - 0.05 (away from the relabellings),
       and along the segments from a
       relabelling toward each of the other five, up to distance 0.005 in the weights.

Seeds: default_rng([20261019, 10, part]). Run: python checks/check_three_way.py   (about nine minutes on the PC,
about half an hour on one core of a Linux container)
     python checks/check_three_way.py --tex-only   (the macros from the saved record, no computation)
Out: ../results/three_way.json and ../theory/three-way-data.tex (macros, do not edit by hand)
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from scipy import optimize, special

import threeway_infimum_lib as L3

ROOT = Path(__file__).resolve().parents[2]
MASTER = 20261019
PHI0 = 1 / math.sqrt(2 * math.pi)
Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0, -2 / math.sqrt(6)]])
XO, WO = np.polynomial.legendre.leggauss(28)
XI, WI = np.polynomial.legendre.leggauss(40)
KAP = np.concatenate([np.logspace(-5, -1, 40), np.linspace(0.1, 1, 30)[1:], np.linspace(1, 9, 60)[1:]])
PERMS = [np.eye(3)[list(p)] / 3 for p in itertools.permutations(range(3))]
U = np.full((3, 3), 1 / 9)


def floor_to(x, d):
    """A lower bound rounded down to d decimals (outward rounding)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_FLOOR))


def ceil_to(x, d):
    """An upper bound rounded up to d decimals (outward rounding)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_CEILING))


def tri_nodes(c, box=9.0):
    """Tensor Gauss-Legendre nodes on T_c clipped to [-box, box]^2: y from -rho to 2 rho, |x| <= sqrt2 (c - y/sqrt6)."""
    rho = c * math.sqrt(1.5)
    ylo, yhi = -min(rho, box), min(2 * rho, box)
    y = 0.5 * (yhi - ylo) * (XO + 1) + ylo
    wy = 0.5 * (yhi - ylo) * WO
    half = np.minimum(math.sqrt(2) * (c - y / math.sqrt(6)), box)
    xx, wx = half[:, None] * XO[None, :], half[:, None] * WO[None, :]
    pts = np.stack([xx, np.broadcast_to(y[:, None], xx.shape)], -1).reshape(-1, 2)
    return pts, (wy[:, None] * wx).ravel()


def p3(c):
    pts, w = tri_nodes(c)
    return float(np.sum(w * np.exp(-(pts ** 2).sum(1) / 2)) / (2 * math.pi))


def p2(c, K):
    """P(d in T_c, d' in T_c) for cross covariance K. In the current version computed in the singular basis of K by
    threeway_infimum_lib.p2_direct (32 Gauss-Legendre nodes per smooth piece), which is exact in the limit also when K has
    a singular value 1. The earlier rule is kept as p2_tensor for the record (results/outward-rounding/run_log.md)."""
    return L3.p2_direct(c * math.sqrt(3) / 2, K, 32)


def p2_tensor(c, K):
    """The rule used in an earlier version. It conditions d' on d in fixed coordinates and floors the conditional
    variances at 1e-14. When K has a singular value 1 and the degenerate direction is not the y axis, sx is floored, the
    inner probability is a step function of d, and the 28 x 28 tensor rule on the triangle loses up to 1.6e-4."""
    pts, w = tri_nodes(c)
    m = pts @ K
    S = np.eye(2) - K.T @ K
    syy = max(S[1, 1], 1e-14)
    bx = S[0, 1] / syy
    sx = math.sqrt(max(S[0, 0] - S[0, 1] ** 2 / syy, 1e-14))
    rho = c * math.sqrt(1.5)
    my = m[:, 1:2]
    lo = np.maximum(-rho, my - 9 * math.sqrt(syy))
    hi = np.maximum(np.minimum(2 * rho, my + 9 * math.sqrt(syy)), lo)
    y = 0.5 * (hi - lo) * (XI[None, :] + 1) + lo
    wy = 0.5 * (hi - lo) * WI[None, :]
    half = math.sqrt(2) * (c - y / math.sqrt(6))
    dens = np.exp(-(y - my) ** 2 / (2 * syy)) / math.sqrt(2 * math.pi * syy)
    mx = m[:, 0:1] + bx * (y - my)
    inner = special.ndtr((half - mx) / sx) - special.ndtr((-half - mx) / sx)
    return float(np.sum(w * np.exp(-(pts ** 2).sum(1) / 2) / (2 * math.pi) * np.sum(wy * dens * inner, axis=1)))


def J_of(mu):
    K = Q.T @ (3 * mu) @ Q
    vals = np.array([math.log(max(p2(2 * k / math.sqrt(3), K), 1e-300)) - 2 * math.log(p3(2 * k / math.sqrt(3)))
                     for k in KAP])
    return 2 * (np.trapezoid(vals, KAP) + vals[0] * KAP[0])


def I_of(mu):
    m = mu[mu > 0]
    return float(np.sum(m * np.log(9 * m)))


def ratio(mu):
    return I_of(mu) / (PHI0 * J_of(mu))


def tri_stats(c):
    pts, w = tri_nodes(c, box=12.0)
    dens = w * np.exp(-(pts ** 2).sum(1) / 2) / (2 * math.pi)
    p = float(dens.sum())
    A = np.einsum("n,ni,nj->ij", dens, pts, pts) - p * np.eye(2)
    return p, A, dens @ pts, float(np.trace(A) / 2), float(dens @ (pts ** 2).sum(1) / (2 * p))


def proof_checks():
    rng = np.random.default_rng([MASTER, 10, 3])
    sym = 0.0
    for kap in (0.05, 0.3, 1.0, 2.5):
        p, A, cen, al, _ = tri_stats(2 * kap / math.sqrt(3))
        sym = max(sym, float(np.abs(cen).max()), float(np.abs(A - al * np.eye(2)).max()))
    worst_h = worst_l = worst_low = -np.inf
    for _ in range(120):
        mu = sum(w * P for w, P in zip(rng.dirichlet(np.full(6, 0.5)), PERMS))
        if rng.uniform() < 0.5:
            mu = 0.8 * U + 0.2 * mu
        K = Q.T @ (3 * mu) @ Q
        sv = np.linalg.svd(K, compute_uv=False)
        if sv[0] > 0.98:
            continue
        for kap in (0.03, 0.2, 0.6, 1.0, 2.0, 4.0):
            c = 2 * kap / math.sqrt(3)
            p, _A, _c, al, sT2 = tri_stats(c)
            ps = math.log(max(p2(c, K), 1e-300)) - 2 * math.log(p3(c))
            rho = p - p * p - al * al
            worst_h = max(worst_h, ps - (al * al / (2 * p * p) * np.sum(K * K) + sv[0] ** 3 * rho / p ** 2))
            if kap <= 1:
                worst_low = max(worst_low, -math.log(1024) - ps)
                if sv[0] <= 0.5:
                    bound = np.sum(K * K) * (1 / (2 * (1 - sv[0] ** 2)) + 8 * kap ** 4 * math.exp(16 * kap ** 2)
                                             / (1 - sv[0] ** 2) ** 2)
                    worst_l = max(worst_l, ps - bound)
    ks = np.concatenate([np.linspace(1e-4, 1, 200), np.linspace(1, 9, 300)[1:]])
    vals = []
    for k in ks:
        p, _A, _c, al, _ = tri_stats(2 * k / math.sqrt(3))
        vals.append(al * al / (2 * p * p))
    Ja = 2 * (np.trapezoid(vals, ks) + ks[0] * 0.5)
    return dict(symmetry_gap=sym, herm_gap=worst_h, lik_gap=worst_l, low_gap=worst_low, Ja=Ja,
                local=1 / (2 * PHI0 * Ja))


def birkhoff(wts):
    return sum(w * P for w, P in zip(wts, PERMS))


def infimum_search(first):
    grid = []
    for comp in itertools.product(range(7), repeat=6):
        if sum(comp) != 6:
            continue
        w = np.array(comp) / 6
        mu = birkhoff(w)
        if np.abs(mu - U).max() < 1e-9 or I_of(mu) > math.log(3) - 1e-9:
            continue
        grid.append((ratio(mu), w))
    grid.sort(key=lambda r: (round(r[0], 12), tuple(r[1])))
    best = grid[0][0]; best_at = grid[0][1]
    for r0, w0 in grid[:6]:
        def f(z):
            mu = birkhoff(np.exp(z) / np.exp(z).sum())
            return ratio(mu) if I_of(mu) <= math.log(3) - 0.05 else 10.0
        res = optimize.minimize(f, np.log(w0 + 0.02), method="Nelder-Mead",
                                options=dict(maxiter=120, xatol=1e-3, fatol=1e-4))
        if res.fun < best:
            best, best_at = res.fun, np.exp(res.x) / np.exp(res.x).sum()
    edge = []
    for P in PERMS[1:]:
        for eps in (0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
            edge.append(((1 - eps) * PERMS[0] + eps * P, eps))
    edge_vals = [ratio(mu) for mu, _ in edge]
    je = int(np.argmin(edge_vals))
    return dict(grid_points=len(grid), grid_min=grid[0][0], refined_min=best, edge_min=min(edge_vals),
                edge_at_005=min(v for v, (_, e) in zip(edge_vals, edge) if e == 0.005), first=first,
                grid_min_weights=grid[0][1].tolist(), refined_min_weights=np.asarray(best_at).tolist(),
                edge_min_at=dict(perm=1 + je // 6, eps=edge[je][1]),
                edge_values=[dict(perm=1 + i // 6, eps=e, ratio=v) for i, (v, (_, e)) in enumerate(zip(edge_vals, edge))])


def validate():
    rng = np.random.default_rng([MASTER, 10, 1])
    worst = 0.0
    for mu in (np.array([[1 / 3, 0, 0], [0, 1 / 6, 1 / 6], [0, 1 / 6, 1 / 6]]),
               np.array([[0.2, 0.1, 1 / 30], [0.1, 0.1, 2 / 15], [1 / 30, 2 / 15, 1 / 6]])):
        K = Q.T @ (3 * mu) @ Q
        L = np.linalg.cholesky(np.block([[np.eye(2), K], [K.T, np.eye(2)]]) + 1e-12 * np.eye(4))
        X = rng.standard_normal((4_000_000, 4)) @ L.T
        for kap in (0.1, 0.5, 1.0, 2.0):
            c = 2 * kap / math.sqrt(3)
            ind = np.all(X[:, :2] @ Q.T <= c, axis=1) & np.all(X[:, 2:] @ Q.T <= c, axis=1)
            mc = ind.mean()
            worst = max(worst, abs(p2(c, K) - mc) / math.sqrt(mc * (1 - mc) / ind.size))
    return worst


def main():
    z = validate()
    print(f"1. quadrature against Monte Carlo: largest gap {z:.2f} standard errors; J at independence {J_of(U):.1e}")
    assert z < 4 and abs(J_of(U)) < 1e-5
    J3 = 2 * np.trapezoid([-math.log(p3(2 * k / math.sqrt(3))) for k in KAP], KAP)
    first = math.log(3) / (PHI0 * (J3 + 2 * KAP[0] * (1 - math.log(KAP[0]))))
    path = [(s, ratio((1 - s) * U + s * PERMS[0])) for s in np.linspace(0.05, 0.98, 20)]
    face = [((a - 1 / 6) * 6, ratio(np.array([[1 / 3, 0, 0], [0, a, 1 / 3 - a], [0, 1 / 3 - a, a]])))
            for a in np.linspace(1 / 6, 0.33, 15)]
    rng = np.random.default_rng([MASTER, 10, 2])
    rand = []
    for alpha in (0.2, 0.5, 1.0, 3.0):
        for _ in range(40):
            mu = sum(w * P for w, P in zip(rng.dirichlet(np.full(6, alpha)), PERMS))
            if min(np.abs(mu - P).max() for P in PERMS) < 0.02 or np.abs(mu - U).max() < 0.005:
                continue
            rand.append(ratio(mu))
    print("2. along the path to identical partitions: " + ", ".join(f"{s:.2f}: {r:.3f}" for s, r in path))
    print("   along the face of partitions sharing one part: " + ", ".join(f"{t:.2f}: {r:.3f}" for t, r in face))
    print(f"   random overlaps: {len(rand)}, smallest ratio {min(rand):.3f}; first-moment constant about {first:.3f}")
    pc = proof_checks()
    print(f"3(a-c). symmetry gap {pc['symmetry_gap']:.1e}; psi3 minus Hermite bound <= {pc['herm_gap']:.1e}; "
          f"psi3 minus likelihood bound <= {pc['lik_gap']:.1e}; -ln 1024 minus psi3 <= {pc['low_gap']:.2f}; "
          f"J_a = {pc['Ja']:.4f}, local constant {pc['local']:.3f}")
    assert pc["symmetry_gap"] < 1e-8 and pc["herm_gap"] < 1e-8 and pc["lik_gap"] < 1e-8 and pc["low_gap"] < 0
    first3 = math.log(3) / (PHI0 * J3)
    inf = infimum_search(first3)
    print(f"3(d). grid of {inf['grid_points']} overlaps: smallest ratio {inf['grid_min']:.3f}, after refinement "
          f"{inf['refined_min']:.3f}; toward the relabellings: smallest {inf['edge_min']:.3f}, at distance 0.005 "
          f"{inf['edge_at_005']:.3f}; first-moment constant {first3:.3f}")
    out = dict(path=path, face=face, random=sorted(rand), validation_gap_se=z, proof=pc, infimum=inf)
    (ROOT / "results" / "three_way.json").write_text(json.dumps(out, indent=1))
    write_tex(out)


def write_tex(out):
    """The macros of theory/three-way-data.tex from the record (the dictionary saved in results/three_way.json)."""
    path, face, rand, pc, inf = out["path"], out["face"], out["random"], out["proof"], out["infimum"]
    coords = lambda pts: " ".join(f"({x:.4g},{y:.4g})" for x, y in pts)
    facemin = min(r for t, r in face if t < 0.5)
    mac = {"twpath": coords(path), "twface": coords(face), "twfacemin": floor_to(facemin, 2),
           "twrandmin": floor_to(min(rand), 2), "twrandcount": str(len(rand)),
           "twJa": "%.3f" % pc["Ja"], "twlocal": ceil_to(pc["local"], 2), "twgridn": str(inf["grid_points"]),
           "twgridmin": floor_to(min(inf["grid_min"], inf["refined_min"]), 2), "twedgemin": floor_to(inf["edge_min"], 2)}
    with open(ROOT / "theory" / "three-way-data.tex", "w") as fh:
        fh.write("% generated by code/checks/check_three_way.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print("macros:", {k: v for k, v in mac.items() if not k.startswith("twp") and k != "twface"})

if __name__ == "__main__":
    import sys
    if "--tex-only" in sys.argv:
        write_tex(json.loads((ROOT / "results" / "three_way.json").read_text()))
    else:
        main()
