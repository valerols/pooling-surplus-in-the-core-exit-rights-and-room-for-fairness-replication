r"""threeway_infimum_prototype.py: floating-point prototype of the certified cover for the infimum in Proposition
Proposition 36 (prop:threeway) (Phase 1, step 4 of results/certificate-families/PREREG-threeway-infimum.md). Not a certificate.

It uses on each box the worst-case bounds the certificate will use, not values at points:
 * kappa is cut into cells; on a cell W and L are bounded by monotonicity (p3 at the lower end, erf, s_T^2 and the
   exponential at the upper end), and the Hermite majorants by the larger of their two end values (a proxy, the cells
   being 0.002 wide where they matter); Jbar_upper(g1, g2) is the upper sum plus explicit head and tail bounds;
 * the table of Jbar_upper lives on the grid g = 1 - (i/N)^2, and a box uses the node above its upper bounds of s1, s2;
 * I3 is bounded below on a box termwise and by the tangent plane at the centre (convexity), the larger of the two;
 * the leaf rules (E), (S), (R), (U), (C) of the PREREG, boxes halved along their widest side.
Majorants: H (Lemma 3, angle suprema), W (Lemma 2), L (Lemma 4), and Hc, a variant of H without angles (see
majorant_Hc): by the symmetry of the triangle the Hermite components of degree 3, 4 and 5 of its indicator are single
functions (Im z^3, the radial one, Im z^3 (|z|^2 - 8)), on which K acts by explicit polynomials of (s1, s2).
Run: python checks/threeway_infimum_prototype.py table      # the kappa tables and Jbar_upper, a few minutes
     python checks/threeway_infimum_prototype.py cover [target_factor] [min_width_exponent] [majorant set]
Out: ../results/threeway_infimum_prototype_table.npz, ../results/threeway_infimum_prototype.json
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import special
import threeway_infimum_lib as L

ROOT = Path(__file__).resolve().parents[2]
PHI0 = L.PHI0
J31_LO, J31_HI = 3.72283342024194 - 3e-15, 3.72283342290861 + 2e-15
LN3 = math.log(3)
THETA = LN3 / (PHI0 * J31_HI)
NG = 256
KCELLS = np.concatenate([np.geomspace(1e-5, 0.1, 921), np.linspace(0.1, 3, 1451)[1:], np.linspace(3, 8, 251)[1:]])
C_E = 1.0344


def build_tables():
    t0 = time.time()
    tab = L.tables(KCELLS, nth=31, n=120)
    L.add_moments(tab)
    print("kappa tables", round(time.time() - t0, 1), "s; max |p3 - p3b|", np.abs(tab["p3"] - tab["p3b"]).max(),
          "max |alpha - alphab|", np.abs(tab["alpha"] - tab["alphab"]).max(), flush=True)
    return tab


def psibar_cells(tab, s1, s2, use="HWLC"):
    """Upper bounds of the majorants on the kappa cells [k_l, k_{l+1}], and their minimum."""
    k = tab["kappa"]; p = tab["p3"]; klo, khi = k[:-1], k[1:]
    out = []
    if "H" in use:
        H = L.majorants(tab, s1, s2)[0]; out.append(np.maximum(H[:-1], H[1:]))
    if "C" in use:
        Hc = L.majorant_Hc(tab, s1, s2); out.append(np.maximum(Hc[:-1], Hc[1:]))
    if "W" in use:
        out.append(-np.log(p[:-1]) + np.log(special.erf(math.sqrt(3) * khi / math.sqrt(max(1 - s2 * s2, 1e-300)))))
    if "L" in use and s1 < 1 - 1e-12:
        M2 = s1 ** 2 / (1 - s1 ** 2) ** 2 + s2 ** 2 / (1 - s2 ** 2) ** 2; Mop = s1 / (1 - s1 ** 2)
        sT2 = np.maximum(tab["sT2"][:-1], tab["sT2"][1:])
        out.append(-0.5 * math.log((1 - s1 ** 2) * (1 - s2 ** 2)) + np.log1p(0.5 * sT2 ** 2 * M2 * np.exp(np.minimum(8 * khi ** 2 * Mop, 700))))
    return np.min(np.array(out), axis=0)


def Jbar_upper(tab, s1, s2, use="HWLC"):
    k = tab["kappa"]; body = 2 * np.sum(np.diff(k) * psibar_cells(tab, s1, s2, use))
    k0 = k[0]; head = 2 * k0 * (2 - 2 * math.log(k0) - math.log(1 - k0 * k0 / 2))
    if s1 < 1 - 1e-12 and "L" in use:
        M2 = s1 ** 2 / (1 - s1 ** 2) ** 2 + s2 ** 2 / (1 - s2 ** 2) ** 2; Mop = s1 / (1 - s1 ** 2)
        head = min(head, 2 * k0 * (-0.5 * math.log((1 - s1 ** 2) * (1 - s2 ** 2)) + math.log1p(0.5 * 16 * k0 ** 4 * M2 * math.exp(min(8 * k0 * k0 * Mop, 700)))))
    tail = 2 * 3 * math.exp(-k[-1] ** 2) / (1 - 3 * math.exp(-k[-1] ** 2))
    return body + head + tail


def Jbar_trapz(tab, s1, s2, use="HWLC"):
    k = tab["kappa"]; H, W, Lk = L.majorants(tab, s1, s2); arr = []
    if "H" in use: arr.append(H)
    if "C" in use: arr.append(L.majorant_Hc(tab, s1, s2))
    if "W" in use: arr.append(W)
    if "L" in use: arr.append(Lk)
    return 2 * np.trapezoid(np.min(np.array(arr), axis=0), k)


def gnode(i):
    return 1 - (i / NG) ** 2


def make_table():
    tab = build_tables(); t0 = time.time(); out = {}
    for use in ("HWL", "CWL", "HWLC"):
        T = np.full((NG + 1, NG + 1), np.nan)
        for i1 in range(NG + 1):
            for i2 in range(i1, NG + 1):
                T[i1, i2] = Jbar_upper(tab, gnode(i1), gnode(i2), use)
        out[use] = T; print(use, "table", round(time.time() - t0, 1), "s", flush=True)
    np.savez(ROOT / "results" / "threeway_infimum_prototype_table.npz", **{"T_" + u: T for u, T in out.items()},
             **{"tab_" + a: b for a, b in tab.items()})
    for s1, s2 in ((1, 0), (1, 0.5), (1, 0.8), (1, 0.9), (1, 0.95), (0.9, 0.9), (0.7, 0.3), (0.3, 0.1)):
        print(s1, s2, {u: (round(Jbar_trapz(tab, s1, s2, u), 4), round(Jbar_upper(tab, s1, s2, u), 4)) for u in ("HWL", "CWL", "HWLC")}, flush=True)
    k = tab["kappa"]; p = tab["p3"]
    for r0 in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
        h = (tab["alpha"] ** 2 / 2 + r0 * tab["rho"]) / p ** 2
        l = 1 / (2 * (1 - r0 ** 2)) + tab["sT2"] ** 2 * np.exp(np.minimum(8 * k * k * r0 / (1 - r0 ** 2), 700)) / (2 * (1 - r0 ** 2) ** 2)
        c = np.minimum(h, l); cc = np.maximum(c[:-1], c[1:]); integ = 2 * np.sum(np.diff(k) * cc) + 2 * k[0] * l[0]
        print("N2 r0", r0, "int c", round(integ, 4), "2(1+3r0) ln3 int c / J31", round(2 * (1 + 3 * r0) * LN3 * integ / J31_LO, 4), flush=True)
    for m0 in (0.004, 0.006, 0.008, 0.0085):
        print("N1 m0", m0, round(2 * C_E * LN3 * math.sqrt(1 - 3 * m0) / (J31_HI * math.sqrt(m0) * math.log(2 * math.e / m0)), 4), flush=True)


A = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [-1, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, -1, -1],
              [-1, 0, -1, 0], [0, -1, 0, -1], [1, 1, 1, 1]], float)
B = np.array([0, 0, 1 / 3, 0, 0, 1 / 3, 1 / 3, 1 / 3, -1 / 3])
E9 = [np.outer(np.eye(3)[i], np.eye(3)[j]) for i in range(3) for j in range(3)]
KA = np.array([[(L.Q.T @ (3 * (sum(A[e, v] * E9[e] for e in range(9)))) @ L.Q)[i, j] for v in range(4)] for i in range(2) for j in range(2)])
KB = np.array([(L.Q.T @ (3 * sum(B[e] * E9[e] for e in range(9))) @ L.Q)[i, j] for i in range(2) for j in range(2)])
CF = np.array([[.5, 0, 0, .5], [0, -.5, .5, 0], [.5, 0, 0, -.5], [0, .5, .5, 0]])
FA, FB = CF @ KA, CF @ KB
PERM_ROWS = [[i * 3 + p[i] for i in range(3)] for p in __import__("itertools").permutations(range(3))]


def rng_affine(Am, Bm, c, h):
    mid = c @ Am.T + Bm; rad = h @ np.abs(Am).T
    return mid - rad, mid + rad


def flog(x):
    return np.where(x > 0, x * np.log(9 * np.maximum(x, 1e-300)), 0.0)


def classify(lo, hi, T, m0, r0, target, sym8=False):
    """lo, hi: (n, 4). Returns codes (0 undecided, 1 E, 2 S, 3 R, 4 U, 5 C) and the ratio I_lower/(s0 Jbar_upper)."""
    c = (lo + hi) / 2; h = (hi - lo) / 2; n = len(c)
    elo, ehi = rng_affine(A, B, c, h)
    code = np.zeros(n, int)
    code[(ehi < 0).any(1)] = 1
    s = (elo[:, 1:] > ehi[:, :1]).any(1)
    if sym8:
        s |= (elo[:, 2] > ehi[:, 1]) | (elo[:, 6] > ehi[:, 3]) | (elo[:, 3] > ehi[:, 1])
    code[(code == 0) & s] = 2
    msum = np.stack([elo[:, r].sum(1) for r in PERM_ROWS], 1)
    mids = c @ A.T + B
    for j, r in enumerate(PERM_ROWS):
        coef = A[r].sum(0); msum[:, j] = mids[:, r].sum(1) - h @ np.abs(coef)
    code[(code == 0) & (msum.max(1) >= 1 - m0)] = 3
    el = np.maximum(elo, 0); eh = np.maximum(ehi, 0)
    f2 = 9 * np.maximum((el - 1 / 9) ** 2, (eh - 1 / 9) ** 2).sum(1)
    code[(code == 0) & (f2 <= r0 * r0)] = 4
    x0 = 1 / (9 * math.e)
    tmin = np.where((el <= x0) & (eh >= x0), -x0, np.minimum(flog(el), flog(eh)))
    Iterm = tmin.sum(1)
    ok = (mids > 1e-12).all(1)
    mc = np.where(ok[:, None], mids, 1 / 9)
    grad = np.log(9 * mc) @ A
    Itan = np.where(ok, flog(mc).sum(1) - (np.abs(grad) * h).sum(1), -np.inf)
    Ilow = np.maximum(np.maximum(Iterm, Itan), 0)
    flo, fhi = rng_affine(FA, FB, c, h)
    amax = np.maximum(np.abs(flo), np.abs(fhi)); amin = np.where((flo <= 0) & (fhi >= 0), 0, np.minimum(np.abs(flo), np.abs(fhi)))
    aU = np.hypot(amax[:, 0], amax[:, 1]); aL = np.hypot(amin[:, 0], amin[:, 1])
    bU = np.hypot(amax[:, 2], amax[:, 3]); bL = np.hypot(amin[:, 2], amin[:, 3])
    s1 = np.minimum(aU + bU, 1.0); s2 = np.minimum(np.maximum(np.maximum(aU - bL, bU - aL), 0), s1)
    i1 = np.floor(NG * np.sqrt(np.maximum(1 - s1, 0)) * (1 - 1e-12)).astype(int)
    i2 = np.floor(NG * np.sqrt(np.maximum(1 - s2, 0)) * (1 - 1e-12)).astype(int)
    i2 = np.maximum(i2, i1)
    J = T[i1, i2]
    ratio = np.where(J > 0, Ilow / (PHI0 * np.maximum(J, 1e-300)), np.inf)
    code[(code == 0) & (ratio >= target)] = 5
    return code, ratio, s1, s2


def cover(T, m0, r0, factor, min_exp, sym8=False, verbose=True):
    target = factor * THETA; t0 = time.time()
    lo = np.zeros((1, 4)); hi = np.full((1, 4), 1 / 3)
    counts = np.zeros(6, int); vol = np.zeros(6); worst = dict(ratio=math.inf); fails = []; depth = 0; nbox = 0
    minC = dict(ratio=math.inf)
    while len(lo):
        code = np.zeros(len(lo), int); ratio = np.zeros(len(lo)); S1 = np.zeros(len(lo)); S2 = np.zeros(len(lo))
        for a in range(0, len(lo), 400000):
            sl = slice(a, a + 400000); code[sl], ratio[sl], S1[sl], S2[sl] = classify(lo[sl], hi[sl], T, m0, r0, target, sym8)
        nbox += len(lo); v = np.prod(hi - lo, axis=1)
        for cd in range(1, 6):
            counts[cd] += np.sum(code == cd); vol[cd] += v[code == cd].sum()
        mC = code == 5
        if mC.any():
            j = np.argmin(np.where(mC, ratio, np.inf))
            if ratio[j] < minC["ratio"]:
                minC = dict(ratio=float(ratio[j]), lo=lo[j].tolist(), hi=hi[j].tolist(), s1=float(S1[j]), s2=float(S2[j]), depth=depth)
        und = code == 0; w = hi - lo; wide = w.max(1)
        stuck = und & (wide <= (1 / 3) * 2.0 ** (-min_exp) * 1.0000001)
        if stuck.any():
            counts[0] += stuck.sum(); vol[0] += v[stuck].sum()
            j = np.argmin(np.where(stuck, ratio, np.inf))
            if ratio[j] < worst["ratio"]:
                worst = dict(ratio=float(ratio[j]), lo=lo[j].tolist(), hi=hi[j].tolist(), s1=float(S1[j]), s2=float(S2[j]), depth=depth)
            if len(fails) < 200:
                for j in np.nonzero(stuck)[0][:20]:
                    fails.append(dict(ratio=float(ratio[j]), lo=lo[j].tolist(), s1=float(S1[j]), s2=float(S2[j])))
        go = und & ~stuck
        l, hh = lo[go], hi[go]; ax = np.argmax(hh - l, axis=1); mid = (l + hh) / 2
        l2 = l.copy(); h1 = hh.copy(); idx = np.arange(len(l))
        h1[idx, ax] = mid[idx, ax]; l2[idx, ax] = mid[idx, ax]
        lo = np.concatenate([l, l2]); hi = np.concatenate([h1, hh]); depth += 1
        if verbose:
            print(f"depth {depth}: next {len(lo)}, boxes so far {nbox}, leaves E,S,R,U,C {counts[1:].tolist()}, stuck {counts[0]}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    return dict(m0=m0, r0=r0, target_factor=factor, target=target, min_width=1 / 3 * 2.0 ** (-min_exp), boxes=int(nbox),
                leaves=dict(zip(["stuck", "E", "S", "R", "U", "C"], counts.tolist())), volume_sum=float(vol.sum()),
                root_volume=(1 / 3) ** 4, smallest_C_ratio=minC, worst_stuck=worst, stuck_examples=fails[:40],
                seconds=round(time.time() - t0, 1), sym8=sym8)


def main():
    if sys.argv[1] == "table":
        make_table(); return
    factor = float(sys.argv[2]) if len(sys.argv) > 2 else 1.01
    min_exp = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    use = sys.argv[4] if len(sys.argv) > 4 else "HWLC"
    m0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.008
    r0 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
    sym8 = (sys.argv[7] == "sym8") if len(sys.argv) > 7 else False
    T = np.load(ROOT / "results" / "threeway_infimum_prototype_table.npz")["T_" + use]
    out = cover(T, m0, r0, factor, min_exp, sym8); out["majorants"] = use
    name = f"threeway_infimum_prototype_{use}_{factor}_{min_exp}_{m0}_{r0}{'_sym8' if sym8 else ''}.json"
    with open(ROOT / "results" / name, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k != "stuck_examples"}, indent=1))


if __name__ == "__main__":
    main()
