r"""certify_threeway_infimum.py: computer-assisted proof that the infimum in Proposition 22 (prop:threeway) is attained at
the relabellings, in interval (ball) arithmetic with Arb (python-flint). Plan:
results/certificate-families/PREREG-threeway-infimum.md (commit 869e007); phase 1: results/threeway-infimum-certificate/;
proof note: a working note. Standard normal shocks and noise, zero types, s0 = 1/sqrt(2 pi).

Claim: I3(mu) J31 >= ln 3 J3(mu) for every overlap mu, hence theta_three = ln 3/(s0 J31).
Stages (each saves its blocks as they finish; a rerun skips saved blocks, so the run can stop and resume):
  check   known values: J31 recomputed with this script's p3 must overlap the enclosure in
          results/threeway_constant_certified.json; spot values of the primitives against floating point.
  tables  for every cell [kl, kr] of kappa: enclosures of p3, alpha, M3, M4, M5 and, for kappa in [0.04, 3.2], the
          angle extremes G0sup, G1sup, G2sup, Gsuminf (threeway_cert_lib).
  local   (N1) near a relabelling at off-mass m0 = 0.008 and (N2) near independence at ||K||_F <= r0 = 0.2.
  nodes   Jbar(g1, g2) >= int psi3 for every overlap whose singular values are at most (g1, g2), on the grid
          g_i = 1 - (i/256)^2: the integral over the cells of the smallest of the four majorants W, L, H, Hc,
          plus explicit head (kappa < 1e-4) and tail (kappa > 6) bounds.
  cover   dyadic boxes of x = (mu11, mu12, mu21, mu22) in [0, 1/3]^4, each closed as empty (E), a symmetric copy (S),
          near a relabelling (R), near independence (U) or by the cover test I_low J31_lo >= ln3_hi Jbar (C).
  summary the preregistered decision rule (outcome A, B or C) and results/threeway_infimum_certified.json.
Run (from paper1a/code):  python checks/certify_threeway_infimum.py run PROCESSES
  or one stage:           python checks/certify_threeway_infimum.py STAGE PROCESSES
Deterministic, no seed. Results do not depend on the number of processes.
"""
import json, math, os, sys, time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import threeway_cert_lib as C
from flint import arb, acb

ROOT = HERE.parents[1]
REC = ROOT / "results" / "threeway-infimum-certificate"
RUN = REC / "run"
M0 = Fraction(8, 1000)
R0 = Fraction(2, 10)
NG = 256
KA, KB = 1e-4, 6.0
ANG_LO, ANG_HI = 0.04, 3.2
MAXD = 14
TOP_D = 2


def cell_edges():
    e = [KA]
    while e[-1] * 1.01 < 0.1:
        e.append(e[-1] * 1.01)
    for a, b, h in ((0.1, 0.3, 0.001), (0.3, 1.6, 0.0005), (1.6, 3.2, 0.002), (3.2, 6.0, 0.02)):
        n = round((b - a) / h)
        e += [a + (b - a) * i / n for i in range(n)]
    e.append(KB)
    return e


EDGES = cell_edges()
NCELL = len(EDGES) - 1
CELL_BLOCK = 100


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1); fh.write("\n")
    os.replace(tmp, path)


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg, flush=True)


def J31_enclosure():
    d = json.load(open(ROOT / "results" / "threeway_constant_certified.json"))
    lo_, hi_ = arb(d["J31"][0]), arb(d["J31"][1])
    return arb(lo_.lower()), arb(hi_.upper())


LN3 = arb(3).log()
S0 = 1 / C.SQ2PI


def stage_check(nproc):
    out = RUN / "check.json"
    if out.exists():
        log("check: saved"); return json.load(open(out))
    t0 = time.time()
    eps, Y = arb("0.001"), arb(8)
    def p3c(k):
        return acb.integral(C._moment_integrand(k, "p3"), -1, 2, rel_tol=1e-12, abs_tol=1e-14)
    core = acb.integral(lambda k, an: (1 / p3c(k)).log(analytic=an), acb(eps), acb(Y), rel_tol=1e-12, abs_tol=1e-14).real
    A = 6 * arb(3).sqrt() / (2 * C.PI)
    near_lo = eps * (2 - 2 * eps.log() - A.log()); near_hi = near_lo + 4 * eps ** 3 / 3
    tail = (-(Y * Y)).exp() / (2 * Y * (1 - (-(Y * Y)).exp()))
    lo_, hi_ = 2 * (core + near_lo), 2 * (core + near_hi + tail)
    jl, jh = J31_enclosure()
    overlap = float(lo_.lower()) <= float(jh.upper()) and float(jl.lower()) <= float(hi_.upper())
    import numpy as np
    import threeway_infimum_lib as FL
    tab = FL.add_moments(FL.tables(np.array([0.3, 0.8, 1.5]), nth=61, n=200))
    spots = []
    for i, k in enumerate((0.3, 0.8, 1.5)):
        p = C.cell_primitives(k, k + 1e-3, True)
        spots.append(dict(kappa=k, p3=p["p3"], p3_float=float(tab["p3"][i]), alpha=p["alpha"], alpha_float=float(tab["alpha"][i]),
                          m3_from_M3=[x * x / 24 for x in p["M3"]], m3_float=float(tab["m3"][i]),
                          A0_cert=p["G0sup"] - p["p3"][0] ** 2 - min(abs(x) for x in p["alpha"]) ** 2 / 2, A0_float=float(tab["A0"][i])))
    res = dict(J31_this_script=[lo_.str(15), hi_.str(15)], J31_recorded=[jl.str(15), jh.str(15)], overlap=overlap,
               spots=spots, seconds=round(time.time() - t0, 1))
    dump(out, res)
    log(f"check: J31 in [{float(lo_.lower()):.12f}, {float(hi_.upper()):.12f}], recorded [{float(jl.lower()):.12f}, "
        f"{float(jh.upper()):.12f}], overlap {overlap}")
    if not overlap:
        raise SystemExit("known-value check failed")
    return res


def _table_task(args):
    lo_i, hi_i = args
    C._GCACHE.clear()
    rows = []
    for i in range(lo_i, hi_i):
        kl, kr = EDGES[i], EDGES[i + 1]
        ang = kr > ANG_LO and kl < ANG_HI
        p = C.cell_primitives(kl, kr, ang)
        rows.append(dict(i=i, kl=kl, kr=kr, angles=ang, **p))
    return rows


def stage_tables(nproc):
    nblk = (NCELL + CELL_BLOCK - 1) // CELL_BLOCK
    with Pool(nproc) as pool:
        for b in range(nblk):
            out = RUN / "tables" / f"block_{b:03d}.json"
            if out.exists():
                continue
            t0 = time.time()
            a, z = b * CELL_BLOCK, min(NCELL, (b + 1) * CELL_BLOCK)
            chunks = [(i, min(z, i + 5)) for i in range(a, z, 5)]
            rows = [r for part in pool.map(_table_task, chunks, chunksize=1) for r in part]
            dump(out, dict(block=b, cells=[a, z], rows=rows, seconds=round(time.time() - t0, 1)))
            log(f"tables: block {b + 1}/{nblk} (cells {a}-{z - 1}, kappa {EDGES[a]:.4g}-{EDGES[z]:.4g}) "
                f"in {time.time() - t0:.0f} s")


def load_tables():
    rows = []
    for f in sorted((RUN / "tables").glob("block_*.json")):
        rows += json.load(open(f))["rows"]
    rows.sort(key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(NCELL)), "tables incomplete"
    for r, (kl, kr) in zip(rows, zip(EDGES[:-1], EDGES[1:])):
        assert r["kl"] == kl and r["kr"] == kr
    return rows


class Cell:
    """Arb quantities of one cell that do not depend on the node."""
    __slots__ = ("w", "kr", "p3l", "p3u", "a2l", "a2u", "rhou", "m3u", "m4u", "m5u", "restu", "sT2u", "lnp3l",
                 "G0", "G1", "G2", "Gi", "ang", "A0", "B1", "B2", "B3")

    def __init__(self, r):
        self.w = arb(r["kr"]) - arb(r["kl"]); self.kr = arb(r["kr"])
        self.p3l, self.p3u = arb(r["p3"][0]), arb(r["p3"][1])
        A = C.iv(r["alpha"]); P = C.iv(r["p3"])
        a2 = A * A
        self.a2l, self.a2u = arb(a2.lower()), arb(a2.upper())
        rho = P - P * P - a2
        self.rhou = arb(rho.upper())
        ms = []
        for nm, nrm in (("M3", 24), ("M4", 64), ("M5", 384)):
            M = C.iv(r[nm]); m = M * M / nrm
            ms.append((arb(m.lower()), arb(m.upper())))
        (m3l, self.m3u), (m4l, self.m4u), (m5l, self.m5u) = ms
        rest = self.rhou - m3l - m4l - m5l
        self.restu = arb(rest.upper()) if float(rest.upper()) > 0 else arb(0)
        sT2 = 1 + A / P
        cap = 4 * self.kr * self.kr
        self.sT2u = arb(sT2.upper()) if float(sT2.upper()) < float(cap.upper()) else cap
        self.lnp3l = self.p3l.log()
        self.ang = r["angles"]
        z = arb(0)
        cl = lambda x: z if float(x.upper()) < 0 else (self.rhou if float(x.lower()) > float(self.rhou.upper()) else x)
        if self.ang:
            self.G0, self.G1, self.G2, self.Gi = arb(r["G0sup"]), arb(r["G1sup"]), arb(r["G2sup"]), arb(r["Gsuminf"])
            mn = lambda x: x if float(x.upper()) <= float(self.rhou.upper()) else self.rhou
            self.A0 = mn(cl(self.G0 - self.p3l * self.p3l - self.a2l / 2))
            self.B1 = mn(cl(self.G1))
            self.B2 = mn(cl(self.G2 - self.a2l / 2))
            self.B3 = mn(cl(self.p3u - self.Gi))
        else:
            self.A0 = self.B1 = self.B2 = self.B3 = self.rhou


def node_g(i):
    return 1 - arb(i * i) / arb(NG * NG)


def jbar(cells, i1, i2):
    """Upper bound of J3 = 2 int_0^inf psi3 for every overlap with s1 <= g(i1), s2 <= g(i2)."""
    g1, g2 = node_g(i1), node_g(i2)
    one = arb(1)
    lam2 = (g1 * g1 + g2 * g2) / 2
    a = (g1 + g2) / 2; b = (g1 - g2) / 2
    lam3 = a ** 3 + b ** 3; lam4 = a ** 4 + 4 * a * a * b * b + b ** 4
    lam5 = a ** 3 * (a * a + 4 * b * b) + b ** 3 * (4 * a * a + b * b)
    g16 = g1 ** 6
    hasL = i1 > 0
    if hasL:
        c0 = -((one - g1 * g1) * (one - g2 * g2)).log() / 2
        M2 = g1 * g1 / (one - g1 * g1) ** 2 + g2 * g2 / (one - g2 * g2) ** 2
        Mop = g1 / (one - g1 * g1)
    hasW = i2 > 0
    if hasW:
        sw = C.SQ3 / (one - g2 * g2).sqrt()
    tot = arb(0)
    for c in cells:
        cands = []
        wv = -c.lnp3l
        if hasW:
            wv = wv + (sw * c.kr).erf().log()
        cands.append(wv)
        if hasL:
            cands.append(c0 + (one + c.sT2u * c.sT2u * M2 * (8 * c.kr * c.kr * Mop).exp() / 2).log())
        num = c.a2u * lam2 + g1 ** 3 * c.A0 + g1 * g1 * g2 * c.B1 + g1 * g2 * g2 * c.B2 + g2 ** 3 * c.B3
        p3l2 = c.p3l * c.p3l
        cands.append((one + num / p3l2).log())
        if c.ang:
            n2 = (c.p3u * c.p3u * (one - g1 ** 3) + c.a2u * (one - g1) * (g1 * g1 + g2 * g2) / 2 + g1 ** 3 * c.G0
                  + g1 * g1 * g2 * c.G1 + g1 * g2 * g2 * c.G2 + g2 ** 3 * (c.p3u - c.Gi))
            if float(n2.lower()) > 0:
                cands.append((n2 / p3l2).log())
        numc = c.a2u * lam2 + c.m3u * lam3 + c.m4u * lam4 + c.m5u * lam5 + g16 * c.restu
        cands.append((one + numc / p3l2).log())
        best = min(cands, key=lambda x: float(x.upper()))
        tot += c.w * arb(best.upper())
    ka = arb(KA)
    head = ka * (2 - 2 * ka.log()) - ka * (one - ka * ka / 2).log()
    if hasL:
        hl = ka * (c0 + (one + 8 * ka ** 4 * M2 * (8 * ka * ka * Mop).exp()).log())
        if float(hl.upper()) < float(head.upper()):
            head = hl
    kb = arb(KB)
    tail = (-(kb * kb)).exp() / (2 * kb * (1 - (-(kb * kb)).exp()))
    J = 2 * (head + tot + tail)
    return float(J.upper()) + abs(float(J.upper())) * 1e-12 + 1e-300


_CELLS = None


def _init_cells():
    global _CELLS
    _CELLS = [Cell(r) for r in load_tables()]


def _node_task(i1):
    return [(i1, i2, jbar(_CELLS, i1, i2)) for i2 in range(i1, NG + 1)]


def stage_nodes(nproc):
    rows_per_block = 16
    nblk = (NG + 1 + rows_per_block - 1) // rows_per_block
    pool = None
    for b in range(nblk):
        out = RUN / "nodes" / f"block_{b:03d}.json"
        if out.exists():
            continue
        if pool is None:
            pool = Pool(nproc, initializer=_init_cells)
        t0 = time.time()
        i1s = list(range(b * rows_per_block, min(NG + 1, (b + 1) * rows_per_block)))
        vals = [v for part in pool.map(_node_task, i1s, chunksize=1) for v in part]
        dump(out, dict(block=b, i1=[i1s[0], i1s[-1]], values=vals, seconds=round(time.time() - t0, 1)))
        log(f"nodes: block {b + 1}/{nblk} (i1 {i1s[0]}-{i1s[-1]}) in {time.time() - t0:.0f} s")
    if pool:
        pool.close()


def load_nodes():
    T = {}
    for f in sorted((RUN / "nodes").glob("block_*.json")):
        for i1, i2, v in json.load(open(f))["values"]:
            T[(i1, i2)] = v
    assert len(T) == (NG + 1) * (NG + 2) // 2, "node table incomplete"
    return T


def stage_local(nproc):
    out = RUN / "local.json"
    if out.exists():
        log("local: saved"); return json.load(open(out))
    jl, jh = J31_enclosure()
    Ce = acb.integral(lambda t, an: -(t.erf().log(analytic=an)), acb("0.000001"), acb(9), rel_tol=1e-12, abs_tol=1e-14).real
    Ce_lo = arb(Ce.lower())
    m0 = arb(M0.numerator) / M0.denominator
    lhs = 2 * Ce_lo * LN3 * (1 - m0).sqrt()
    rhs = jh * m0.sqrt() * (2 * arb(1).exp() / m0).log()
    N1 = float(lhs.lower()) >= float(rhs.upper())
    r0 = arb(R0.numerator) / R0.denominator
    one = arb(1)
    integ = arb(0)
    for r in load_tables():
        c = Cell(r)
        H0 = (c.a2u / 2 + r0 * c.rhou) / (c.p3l * c.p3l)
        L0 = 1 / (2 * (1 - r0 * r0)) + c.sT2u * c.sT2u * (8 * c.kr * c.kr * r0 / (1 - r0 * r0)).exp() / (2 * (1 - r0 * r0) ** 2)
        integ += c.w * arb(min(H0, L0, key=lambda x: float(x.upper())).upper())
    ka, kb = arb(KA), arb(KB)
    head = ka * (1 / (2 * (1 - r0 * r0)) + 16 * ka ** 4 * (8 * ka * ka * r0 / (1 - r0 * r0)).exp() / (2 * (1 - r0 * r0) ** 2))
    tail = (1 + r0) / (1 - (-(kb * kb)).exp()) ** 2 * (-(kb * kb)).exp() / (2 * kb)
    intc = 2 * (head + integ + tail)
    lhs2 = 2 * (1 + 3 * r0) * LN3 * intc
    N2 = float(lhs2.upper()) <= float(jl.lower())
    res = dict(m0=str(M0), r0=str, C_e_lower=Ce_lo.str(15), N1_lhs=lhs.str(12), N1_rhs=rhs.str(12), N1_holds=N1,
               N1_ratio_lower=float((lhs / rhs).lower()), int_c_r0_upper=intc.str(12), N2_lhs=lhs2.str(12),
               N2_J31_lower=jl.str(15), N2_holds=N2, N2_ratio_upper=float((lhs2 / jl).upper()))
    dump(out, res)
    log(f"local: (N1) {N1} (ratio >= {res['N1_ratio_lower']:.4f}); (N2) {N2} (ratio <= {res['N2_ratio_upper']:.4f})")
    return res


AF = [((1, 0, 0, 0), 0), ((0, 1, 0, 0), 0), ((-1, -1, 0, 0), 1), ((0, 0, 1, 0), 0), ((0, 0, 0, 1), 0),
      ((0, 0, -1, -1), 1), ((-1, 0, -1, 0), 1), ((0, -1, 0, -1), 1), ((1, 1, 1, 1), -1)]
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
THIRD = arb(1) / 3


def _kform():
    """K = Q^T (3 mu) Q as affine forms in x: returns 4 rows (k11, k12, k21, k22) of (coef[4], const) in arb."""
    Q = [[1 / C.SQ2, 1 / C.SQ6], [-1 / C.SQ2, 1 / C.SQ6], [arb(0), -2 / C.SQ6]]
    rows = []
    for i in range(2):
        for j in range(2):
            coef = [arb(0)] * 4; const = arb(0)
            for e, (cf, c0) in enumerate(AF):
                a_, b_ = divmod(e, 3)
                w = 3 * Q[a_][i] * Q[b_][j]
                coef = [coef[v] + w * cf[v] for v in range(4)]
                const += w * c0 * THIRD
            rows.append((coef, const))
    k11, k12, k21, k22 = rows
    comb = lambda p, q, sp, sq: ([(p[0][v] * sp + q[0][v] * sq) / 2 for v in range(4)], (p[1] * sp + q[1] * sq) / 2)
    return [comb(k11, k22, 1, 1), comb(k21, k12, 1, -1), comb(k11, k22, 1, -1), comb(k21, k12, 1, 1)]


KF = None


def lin_range(coef, const, xl, xh):
    lo_, hi_ = const, const
    for v in range(4):
        c = coef[v]
        if float(c.mid()) == 0 and float(c.rad()) == 0:
            continue
        p, q = c * xl[v], c * xh[v]
        lo_ += p if float(p.mid()) < float(q.mid()) else q
        hi_ += q if float(p.mid()) < float(q.mid()) else p
    return arb(lo_.lower()), arb(hi_.upper())


def flog(t):
    return t * (9 * t).log()


def box_eval(box, T, J31l, LN3h, m0, r0):
    """Box: tuple of (d, n) per coordinate. Returns (code, ratio_lower or None, info)."""
    xl = [THIRD * n / 2 ** d for d, n in box]; xh = [THIRD * (n + 1) / 2 ** d for d, n in box]
    ent = []
    for cf, c0 in AF:
        coef = [arb(c) for c in cf]
        ent.append(lin_range(coef, arb(c0) * THIRD, xl, xh))
    if any(float(h.upper()) < 0 for l, h in ent):
        return "E", None
    if any(float(l.lower()) > float(ent[0][1].upper()) for l, h in ent[1:]):
        return "S", None
    for p in PERMS:
        coef = [arb(0)] * 4; const = arb(0)
        for a_ in range(3):
            cf, c0 = AF[3 * a_ + p[a_]]
            coef = [coef[v] + cf[v] for v in range(4)]; const += c0 * THIRD
        lo_, hi_ = lin_range(coef, const, xl, xh)
        if float(lo_.lower()) >= float((1 - m0).upper()):
            return "R", None
    dev = arb(0)
    for l, h in ent:
        l2, h2 = (l - arb(1) / 9) ** 2, (h - arb(1) / 9) ** 2
        dev += h2 if float(h2.upper()) > float(l2.upper()) else l2
    if float((9 * dev).upper()) <= float((r0 * r0).lower()):
        return "U", None
    tstar = 1 / (9 * arb(1).exp())
    Iterm = arb(0)
    for l, h in ent:
        l = l if float(l.lower()) > 0 else arb(0)
        if float(l.upper()) <= float(tstar.lower()) and float(h.lower()) >= float(tstar.upper()):
            Iterm += -tstar
        else:
            fl = flog(l) if float(l.lower()) > 0 else arb(0)
            fh = flog(h)
            Iterm += arb(fl.lower()) if float(fl.lower()) < float(fh.lower()) else arb(fh.lower())
    xc = [(a_ + b_) / 2 for a_, b_ in zip(xl, xh)]
    ec = [sum((arb(cf[v]) * xc[v] for v in range(4)), arb(c0) * THIRD) for cf, c0 in AF]
    Itan = None
    if all(float(e.lower()) > 0 for e in ec):
        Ic = sum((flog(e) for e in ec), arb(0))
        lg = [(9 * e).log() for e in ec]
        corr = arb(0)
        for v in range(4):
            gv = sum((lg[e] * AF[e][0][v] for e in range(9)), arb(0))
            corr += abs(gv) * (xh[v] - xl[v]) / 2
        Itan = Ic - corr
    Ilow = Iterm if Itan is None or float(Itan.lower()) < float(Iterm.lower()) else Itan
    Ilow = arb(Ilow.lower()) if float(Ilow.lower()) > 0 else arb(0)
    rng = [lin_range(cf, c0, xl, xh) for cf, c0 in KF]
    sqmax = lambda lh: max(lh[0] ** 2, lh[1] ** 2, key=lambda x: float(x.upper()))
    sqmin = lambda lh: arb(0) if float(lh[0].lower()) <= 0 <= float(lh[1].upper()) else min(lh[0] ** 2, lh[1] ** 2, key=lambda x: float(x.lower()))
    amax = (sqmax(rng[0]) + sqmax(rng[1])).sqrt(); bmax = (sqmax(rng[2]) + sqmax(rng[3])).sqrt()
    amin = (sqmin(rng[0]) + sqmin(rng[1])).sqrt(); bmin = (sqmin(rng[2]) + sqmin(rng[3])).sqrt()
    s1 = arb((amax + bmax).upper()); s1 = s1 if float(s1.upper()) < 1 else arb(1)
    d1, d2 = amax - bmin, bmax - amin
    s2 = arb(max(float(d1.upper()), float(d2.upper()), 0.0))
    s2 = s2 if float(s2.upper()) < float(s1.upper()) else s1

    def idx(s):
        v = arb(NG) * (1 - s).sqrt() if float(s.upper()) < 1 else arb(0)
        i = max(0, int(math.floor(float(v.lower()))))
        while i > 0 and float(node_g(i).lower()) < float(s.upper()):
            i -= 1
        return i
    i1 = idx(s1); i2 = max(idx(s2), i1)
    J = T[(i1, i2)]
    if J <= 0:
        return "C", float("inf")
    ok = float((Ilow * J31l).lower()) >= float((LN3h * arb(J)).upper())
    ratio = float((Ilow / (S0 * arb(J))).lower())
    return ("C" if ok else None), ratio


def _cover_task(top):
    T, J31l, LN3h, m0, r0 = _COVER
    counts = dict(E=0, S=0, R=0, U=0, C=0, stuck=0)
    vol = Fraction(0)
    minC = None; minStuck = None; stuck_ex = []
    stack = [top]
    nbox = 0
    while stack:
        box = stack.pop(); nbox += 1
        code, ratio = box_eval(box, T, J31l, LN3h, m0, r0)
        dsum = sum(d for d, n in box)
        if code is not None:
            counts[code] += 1; vol += Fraction(1, 2 ** dsum)
            if code == "C" and ratio is not None and (minC is None or ratio < minC[0]):
                minC = (ratio, box)
            continue
        ds = [d for d, n in box]
        v = min(range(4), key=lambda j: ds[j])
        if ds[v] >= MAXD:
            counts["stuck"] += 1; vol += Fraction(1, 2 ** dsum)
            if minStuck is None or ratio < minStuck[0]:
                minStuck = (ratio, box)
            if len(stuck_ex) < 20:
                stuck_ex.append((ratio, box))
            continue
        d, n = box[v]
        for k in (0, 1):
            nb = list(box); nb[v] = (d + 1, 2 * n + k); stack.append(tuple(nb))
    return dict(top=top, counts=counts, volume=str(vol), boxes=nbox, minC=minC, minStuck=minStuck, stuck_examples=stuck_ex)


_COVER = None


def _init_cover():
    global _COVER, KF
    KF = _kform()
    jl, jh = J31_enclosure()
    _COVER = (load_nodes(), jl, arb(LN3.upper()), arb(M0.numerator) / M0.denominator, arb(R0.numerator) / R0.denominator)


def top_boxes():
    import itertools
    return [tuple((TOP_D, n) for n in ns) for ns in itertools.product(range(2 ** TOP_D), repeat=4)]


def stage_cover(nproc, blocks=None):
    tops = top_boxes()
    per = 16
    nblk = (len(tops) + per - 1) // per
    pool = None
    for b in range(nblk):
        if blocks is not None and b not in blocks:
            continue
        out = RUN / "cover" / f"block_{b:03d}.json"
        if out.exists():
            continue
        if pool is None:
            pool = Pool(nproc, initializer=_init_cover)
        t0 = time.time()
        res = pool.map(_cover_task, tops[b * per:(b + 1) * per], chunksize=1)
        dump(out, dict(block=b, results=res, seconds=round(time.time() - t0, 1)))
        nb = sum(r["boxes"] for r in res); st = sum(r["counts"]["stuck"] for r in res)
        log(f"cover: block {b + 1}/{nblk}: {nb} boxes, {st} not closed, {time.time() - t0:.0f} s")
    if pool:
        pool.close()


def stage_summary(nproc):
    loc = json.load(open(RUN / "local.json"))
    res = []
    for f in sorted((RUN / "cover").glob("block_*.json")):
        res += json.load(open(f))["results"]
    assert len(res) == len(top_boxes()), "cover incomplete"
    vol = sum(Fraction(r["volume"]) for r in res)
    counts = {k: sum(r["counts"][k] for r in res) for k in res[0]["counts"]}
    minC = min((r["minC"] for r in res if r["minC"]), key=lambda x: x[0], default=None)
    stuck = [r["minStuck"] for r in res if r["minStuck"]]
    jl, jh = J31_enclosure()
    th_lo = float((LN3 / (S0 * jh)).lower())
    if not (loc["N1_holds"] and loc["N2_holds"]):
        outcome = "C"
    elif counts["stuck"] == 0:
        outcome = "A"
    else:
        outcome = "B"
    L = min([th_lo] + [s[0] for s in stuck]) if stuck else th_lo
    out = dict(outcome=outcome, theta_first_lower=th_lo, theta_first_upper=float((LN3 / (S0 * jl)).upper()),
               certified_lower_bound=L if outcome == "B" else th_lo, local=loc, counts=counts,
               volume_fraction=str(vol), volume_complete=(vol == 1), smallest_C_ratio=minC,
               smallest_stuck=min(stuck, key=lambda x: x[0]) if stuck else None, NG=NG, MAXD=MAXD,
               cells=NCELL, m0=str(M0), r0=str)
    dump(ROOT / "results" / "threeway_infimum_certified.json", out)
    log(f"DONE outcome {outcome}: volume fraction {vol}, leaves {counts}, smallest C ratio "
        f"{minC[0]:.5f}" if minC else f"DONE outcome {outcome}: volume fraction {vol}, leaves {counts}, no C leaf")
    return out


def main():
    stage = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    stages = ["check", "tables", "local", "nodes", "cover", "summary"] if stage == "run" else [stage]
    log(f"start {stage} with {nproc} processes; {NCELL} cells, NG = {NG}, MAXD = {MAXD}")
    for s in stages:
        globals()["stage_" + s](nproc)


if __name__ == "__main__":
    main()
