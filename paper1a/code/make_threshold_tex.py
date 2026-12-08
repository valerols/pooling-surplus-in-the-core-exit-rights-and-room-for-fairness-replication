"""Data for the threshold and band results (Section 3, Theorem 5 (thm:band); Section 4, Theorem 7 (thm:floor) and
Proposition 30 (prop:mirror)): writes ../theory/threshold-data.tex and ../theory/generated/bracket-bounds.tex.

The outward-rounded macros (fifteen, and also certlowlo and certlowhi; the bracket ends
thrlow, thrmir, thrmirror, thrcothree, thrcothreeup, thrthreecertlo, thrthreecerthi, thrthreelocal,
thrzeroslack, thrlin, and the bounds thrcokpeak, thrcokfortyeight, thrqheld, thrcrude, thrlocal, thrqtwo, thrqlow,
momPZlow) go to generated/bracket-bounds.tex, a file of their own, and threshold-data.tex inputs it in their place. The reproducibility record results/outward-rounding/ hashes that file, so edits to
threshold-data.tex by other work no longer break the record. bracket-bounds.tex is written with LF line endings.

Certified lower end. thrlow, the printed lower end of the
bracket, is the certified lower bound of theta_low = ln 2 / (s0 J1) from ../results/bracket_certified.json
(checks/certify_bracket.py, Arb interval arithmetic; record results/bracket-certificate/), rounded down to three
decimals, and no longer the minimum of this script's floating-point grid. Two more macros give the certified range of
theta_low to four decimals: certlowlo (lower end, rounded down) and certlowhi (upper end, rounded up). The grid value
is still computed and must lie inside the certified range (asserted).

Inputs (no solving):
  ../results/glove_scan.jsonl          the scan of random games (glove_scan.py): exact F for glove markets and
                                       smooth positions, n members, T markets
  ../results/lower_band_check.jsonl    the small brute-force check of the band (lower_band_check.py): F, the upper
                                       end min(1, 2 Pi/L), the market-split anchor alpha-bar(x*) and the closed form
                                       min(1, cut constant / largest gap), n = 6, 8, 12

Constants of the smooth model (shocks and noise standard normal, sigma = 1), first-moment counts:
  J1        integral over y of ln(1 / P(|Z| <= |y|)), by quadrature
  mirror    T/n^{3/2} at which the expected number of mirroring cuts crosses one, ln 2 / (phi(0) J1)
  cothree   the same for the complements of the parts of a three-way partition
  cok       the same for equal k-way partitions, k = 2..12, 16, 24, 32, 48: theta_k = ln k / (phi(0) J_k), J_k from the
            deterministic one-dimensional integral of checks/kway_independent.py (error about 1e-9; theta_3 inside its
            Arb enclosure). In an earlier version kway_bounds bracketed p_k(c) = P(max_j (G_j - mean G) <= c) by Monte
            Carlo (seed [20261018, 4, k], 4 million draws) and the bounds of the regular simplex; its Monte Carlo cells
            moved theta_k by up to 4e-4, so that bracket was not an enclosure (results/kway-independent/).
  zeroslack the largest crossing for groups with zero slack at the market split, which a zero budget needs, over
            group shares 1 - theta (quadrature and a grid over theta)

The slack floor (Theorem 7 (thm:floor), Step 1; Figure 14 (fig:floor)): n E iota_t(S) / side(S) in the scan's smooth model
  z_it = a_t + 2 het q_i + eps_it, a_t and eps_it standard normal, q_i uniform on [-1/2, 1/2], het = 0.6,
computed exactly by two-dimensional Gauss-Hermite quadrature of the closed form of Lemma 29 (lem:shock),
  E[iota_t(S) | eps] = s [phi(a_S) - phi(a_N) - a_S (Phi(a_N) - Phi(a_S))],
for n = 20, 80, 320 (types drawn with default_rng([20261018, n, 60, 0])) and the worst group of each of five sizes.

The moment counts of Proposition 30 (prop:mirror) (Figure R15 (fig:moments)) are read from ../results/threshold_moments.jsonl,
written by threshold_moments.py: medians and ranges over the seeded draws.

Rounding: every bracket end or bound written to the macros is rounded outward to the stated
precision, lower bounds down (floor_to) and upper bounds up (ceil_to). The bracket ends theta_low, theta_mir,
theta_three and theta_up are stated to three decimals. theta_three enters twice: \thrcothree (rounded down) where it
is the lower end of the zero-budget range, and \thrcothreeup (rounded up) where it is the upper bound
theta_three <= ln 3/(s0 J_{3,1}). Both come from the certified enclosure in ../results/threeway_constant_certified.json
(checks/certify_threeway_constant.py). Its equality with the infimum of Proposition 40 (prop:threeway) is certified in
../results/threeway_infimum_certified.json. \thrthreecertlo and \thrthreecerthi give that enclosure to seven decimals
(rounded outward), and \thrthreelocal the certified second bound 1/(2 s0 J_a) of Proposition 40 (prop:threeway) rounded up to three
(../results/threeway_ja_certified.json, checks/certify_threeway_ja.py).

Estimates and their intervals: the shares of zero budgets per marker and the share of games in
which the anchor reaches half of F are estimated from random games. The script writes ../results/threshold_estimates.json
with, for the markers (cells with n >= 8), the games per cell and the largest binomial standard error and Wilson
interval half-width, and, for the band, the count, the share and its 95 percent Wilson interval. No random draw.

Run: python make_threshold_tex.py   (about half a minute; run threshold_moments.py first)
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

import numpy as np
from scipy import optimize, integrate, special
from scipy.stats import norm
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "checks"))
import kway_independent as KI                      # noqa: E402
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "theory", "threshold-data.tex")
OUT_BRACKET = os.path.join(HERE, "..", "theory", "generated", "bracket-bounds.tex")
BRACKET = ("thrlow", "certlowlo", "certlowhi",
           "thrmir", "thrmirror", "thrcothree", "thrcothreeup", "thrzeroslack", "thrlin",
           "thrlincert", "thrinflo", "thrinfhi",
           "thrthreecertlo", "thrthreecerthi", "thrthreelocal",
           "thrcokpeak", "thrcokfortyeight", "thrqheld", "thrcrude", "thrlocal", "thrqtwo", "thrqlow",
           "momPZlow")
PHI0 = 1 / math.sqrt(2 * math.pi)
LN2 = math.log(2)


def floor_to(x, d):
    """A lower bound rounded down to d decimals (outward rounding of the float's shortest decimal form)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_FLOOR))


def ceil_to(x, d):
    """An upper bound rounded up to d decimals (outward rounding of the float's shortest decimal form)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_CEILING))


def cothree_bounds():
    """Lower and upper ends for theta_three's first-moment constant: the certified enclosure (it must exist)."""
    path = os.path.join(RES, "threeway_constant_certified.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run checks/certify_threeway_constant.py first")
    with open(path) as fh:
        c = json.load(fh)
    return c["theta_first_lower"], c["theta_first_upper"]


def certified_theta_low():
    """Certified enclosure [lo, hi] of theta_low = ln 2 / (s0 J1) from bracket_certified.json: lo is its mir_lower
    (ln 2 / (s0 times the upper bound of J1)), hi comes from the lower ball of J1, midpoint minus radius."""
    with open(os.path.join(RES, "bracket_certified.json")) as fh:
        c = json.load(fh)
    mid, rad = c["J1"][0].strip("[]").split(" +/- ")
    return float(c["mir_lower"]), LN2 / (PHI0 * (float(mid) - float(rad)))


Z95 = 1.959963984540054


def wilson(z, k, c=Z95):
    p = z / k
    mid, half = (p + c * c / (2 * k)) / (1 + c * c / k), c * math.sqrt(p * (1 - p) / k + c * c / (4 * k * k)) / (1 + c * c / k)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def scan_cell_stats():
    """Per marker cell (n >= 8): games, zero budgets, binomial s.e. and Wilson interval (the same cells as scan_points)."""
    best = {}
    for line in open(os.path.join(RES, "glove_scan.jsonl")):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ok"):
            best[(r["model"], r["het"], r["T"], r["n"], r["k"])] = r
    cells = defaultdict(list)
    for r in best.values():
        if r["n"] >= 8:
            cells[(r["model"], r["n"], r["T"])].append(r["F"] < 1e-9)
    out = []
    for (m, n, T), z in sorted(cells.items()):
        k, zz = len(z), int(sum(z))
        out.append(dict(model=m, n=n, T=T, x=T / n ** 1.5, ventures=k, zero=zz, share_zero=zz / k,
                        se_share=math.sqrt(zz / k * (1 - zz / k) / k), wilson95=wilson(zz, k)))
    return out


def scan_points():
    best = {}
    for line in open(os.path.join(RES, "glove_scan.jsonl")):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ok"):
            best[(r["model"], r["het"], r["T"], r["n"], r["k"])] = r
    recs = [r for r in best.values() if r["n"] >= 8]
    cells = defaultdict(list)
    for r in recs:
        cells[(r["model"], r["n"], r["T"])].append(r["F"] < 1e-9)
    pts = {m: sorted((T / n ** 1.5, float(np.mean(z))) for (mm, n, T), z in cells.items() if mm == m)
           for m in ("glove", "smooth")}
    phase = {(m, c): sorted((n, T) for (mm, n, T), z in cells.items() if mm == m and
                            {"all": np.mean(z) == 1, "some": 0 < np.mean(z) < 1, "none": np.mean(z) == 0}[c])
             for m in ("glove", "smooth") for c in ("all", "some", "none")}
    sizes = [len(z) for z in cells.values()]
    pts["smooth_by_n"] = {n: sorted((T / n ** 1.5, float(np.mean(z))) for (mm, nn, T), z in cells.items()
                                    if mm == "smooth" and nn == n) for n in sorted({n for _, n, _ in cells})}
    assert sorted(p for v in pts["smooth_by_n"].values() for p in v) == pts["smooth"]
    return pts, len(recs), min(sizes), max(sizes), sorted({r["n"] for r in recs}), sorted({r["T"] for r in recs}), phase


def transition(pts):
    """Range of T/n^{3/2} over the cells whose share of zero budgets is strictly between zero and one."""
    xs = [x for x, y in pts if 0 < y < 1]
    return min(xs), max(xs)


XG, WG = np.polynomial.hermite_e.hermegauss(120)
WG = WG / WG.sum()
U1, U2 = np.meshgrid(XG, XG, indexing="ij")
W12 = np.outer(WG, WG)


def mean_slack(n, s, BS, BN):
    """E iota_t(S) for a group of s members with type sum BS, game type sum BN (closed form, quadrature)."""
    U = math.sqrt(s) * U1
    W = math.sqrt(n - s) * U2
    aS = -(BS + U) / s
    aN = -(BN + U + W) / n
    val = s * (norm.pdf(aS) - norm.pdf(aN) - aS * (norm.cdf(aN) - norm.cdf(aS)))
    return float((val * W12).sum())


def floor_points(het=0.6):
    out = {}
    for n in (20, 80, 320):
        rng = np.random.default_rng([20261018, n, int(round(100 * het)), 0])
        b = 2 * het * rng.uniform(-0.5, 0.5, n)
        BN, bs = b.sum(), np.sort(b)
        pts = []
        for s in (1, n // 4, n // 2, 3 * n // 4, n - 1):
            side = min(s, n - s)
            worst = min(n * mean_slack(n, s, BS, BN) / side for BS in np.linspace(bs[:s].sum(), bs[-s:].sum(), 41))
            pts.append((s / n, worst))
        out[n] = pts
    return out


def moment_points():
    path = os.path.join(RES, "threshold_moments.jsonl")
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    out = {}
    for n in sorted({r["n"] for r in rows}):
        first, pz = [], []
        for ratio in sorted({r["ratio"] for r in rows if r["n"] == n}):
            g = [r for r in rows if r["n"] == n and r["ratio"] == ratio]
            f = np.array([r["first"] for r in g]); z = np.exp(-np.array([r["lnQ"] for r in g]))
            first.append((ratio, np.median(f), f.min(), f.max()))
            pz.append((ratio, np.median(z), z.min(), z.max()))
        out[n] = (first, pz, len([r for r in rows if r["n"] == n and r["ratio"] == ratio]))
    qlow = max(math.exp(r["lnQ"]) for r in rows if r["ratio"] <= 0.4)
    return out, qlow


def errbars(pts):
    return " ".join(f"({x:.3g},{m:.4g}) += (0,{hi - m:.4g}) -= (0,{m - lo:.4g})" for x, m, lo, hi in pts)


def band_points():
    recs = [json.loads(l) for l in open(os.path.join(RES, "lower_band_check.jsonl"))]
    pos = [r for r in recs if r["F"] > 1e-9]
    half = np.mean([r["a_xs"] >= 0.5 * r["F"] for r in pos])
    band_points.reached = int(sum(r["a_xs"] >= 0.5 * r["F"] for r in pos))
    order_ok = all(r["low"] <= r["a_xs"] + 1e-9 and r["a_xs"] <= r["F"] + 1e-9 and r["F"] <= r["bound"] + 1e-9
                   for r in pos)
    return pos, half, order_ok, sorted({r["n"] for r in recs}), len(recs)


def constants():
    pm = lambda y: special.erf(y / math.sqrt(2))
    f = lambda y: -math.log(max(pm(y), 1e-300))
    J1 = 2 * (integrate.quad(f, 0, 1, limit=400, points=[1e-8, 1e-4, 1e-2])[0] + integrate.quad(f, 1, 60, limit=400)[0])
    mirror = LN2 / (PHI0 * J1)
    Jp = 2 * integrate.quad(lambda y: -math.log(0.5 * (1 + math.erf(y / math.sqrt(2)))), 0, 60, limit=400)[0]
    H = lambda t: -t * math.log(t) - (1 - t) * math.log(1 - t)
    th = np.linspace(0.005, 0.5, 4000)
    tau = np.array([H(t) * math.sqrt((1 - t) / t) / (PHI0 * Jp) for t in th])
    i = int(np.argmax(tau))
    return J1, mirror, float(tau[i]), float(th[i])


def kway_bounds(k):
    """theta_k = ln k / (phi(0) J_k), the first-moment threshold of equal k-way partitions, from the deterministic
    integral of checks/kway_independent.py; returned twice (as lower and upper end) for the callers below."""
    th = KI.theta_shares([1 / k] * k)
    return th, th


def coords(pairs, fmt="{:.4g}"):
    return " ".join(f"({fmt.format(x)},{fmt.format(y)})" for x, y in pairs)


P_ABS = lambda y: special.erf(y / math.sqrt(2))
H_ENT = lambda x: -x * math.log(x) - (1 - x) * math.log1p(-x)
I_OVL = lambda r: (1 + r) / 2 * math.log1p(r) + ((1 - r) / 2 * math.log1p(-r) if r < 1 else 0.0)


XL, WL = np.polynomial.legendre.leggauss(400)


def p2(k, r):
    """P_2(kappa, r) = P(|X_1| <= kappa, |X_2| <= kappa) for standard normals with correlation r, as
    2 int_0^kappa phi(x) [Phi((kappa - r x)/s) - Phi((-kappa - r x)/s)] dx with s = sqrt(1 - r^2), by Gauss-Legendre
    quadrature (agrees with adaptive quadrature to a relative 3e-13 for r up to 0.9995)."""
    if r >= 1:
        return P_ABS(k)
    s, u = math.sqrt(1 - r * r), min(k, 10.0)
    x, w = 0.5 * u * (XL + 1), 0.5 * u * WL
    return 2 * float(np.sum(w * np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
                            * (special.ndtr((k - r * x) / s) - special.ndtr((-k - r * x) / s))))


def halfline(f):
    """Integral of f(|y|) over the real line."""
    return 2 * (integrate.quad(f, 0, 1, limit=400, points=[1e-8, 1e-5, 1e-3, 0.03])[0]
                + integrate.quad(f, 1, 40, limit=400)[0])


def j_psi(r):
    """J_psi(r) = integral of psi(|y|, r) = ln(P_2(|y|, r) / P(|y|)^2): two cuts with overlap r mirroring together."""
    return halfline(lambda y: math.log(max(p2(y, r), 1e-300) / max(P_ABS(y), 1e-300) ** 2))


def lam_cut(x):
    """Lambda(x) = integral of ln(1 / q_x(|y|)), q_x(k) = Phi(c k) + Phi(k / c) - 1, c = sqrt(x / (1 - x)): a cut
    with a share x of the members mirroring the grand coalition."""
    c = math.sqrt(x / (1 - x))
    return halfline(lambda y: -math.log(max(norm.cdf(c * y) + norm.cdf(y / c) - 1, 1e-300)))


def bracket_constants():
    """Constants and curves of Proposition 25 (prop:bracket) in the smooth model (standard normal shocks and noise,
    s0 = phi(0)):
      theta_low = (1/s0) inf_r I(r) / J_psi(r)      second moment over all halvings (part a)
      theta_mir = (1/s0) sup_x H(x) / Lambda(x)     expected number of mirroring cuts of every size (part b)
    with J2 = int a(|y|) dy, the limit of J_psi(r) / r^2. The infimum is reached at r = 1 and the supremum at
    x = 1/2, where both equal ln 2 / (s0 J1); checks/check_bracket.py verifies this with bracketing grids. For
    comparison, 'crude' is the constant that the bound psi <= r^2 a + ln(1 + r^4 b) of Step 3 of the proof of
    Proposition 30 (prop:mirror) gives in place of psi."""
    phi = lambda y: math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
    a = lambda y: 2 * y * y * phi(y) ** 2 / max(P_ABS(y), 1e-300) ** 2
    b = lambda y: (1 - P_ABS(y)) / max(P_ABS(y), 1e-300)
    J1 = halfline(lambda y: -math.log(max(P_ABS(y), 1e-300)))
    J2 = halfline(a)
    J3 = lambda r: halfline(lambda y: math.log1p(r ** 4 * b(y)))
    rs = [0.02 * i for i in range(1, 50)] + [0.985, 0.99, 0.995, 0.999, 0.9999, 0.99999, 1.0]
    exact = [(r, I_OVL(r) / (PHI0 * j_psi(r))) for r in rs]
    crude = [(r, I_OVL(r) / (PHI0 * min(J1, J2 * r * r + J3(r)))) for r in rs]
    low, r_low = min((v, r) for r, v in exact)
    crude_low = min(v for r, v in crude)
    xs = [0.02 * i for i in range(1, 50)]
    mir = [(x, H_ENT(x) / (PHI0 * lam_cut(x))) for x in xs]
    mir_hi, x_mir = max((v, x) for x, v in mir)
    Jp = halfline(lambda y: -math.log(norm.cdf(y)))
    zs = [(x, H_ENT(x) * math.sqrt(x / (1 - x)) / (PHI0 * Jp)) for x in [0.02 * i for i in range(1, 50)] + [0.99, 0.995, 0.999]]
    sJ2 = PHI0 * J2
    return dict(J1=J1, J2=J2, sJ2=sJ2, theta_low=low, r_low=r_low, crude=crude_low, theta_mir=mir_hi, x_mir=x_mir,
                exact=exact, crudecurve=crude, mircurve=mir, zscurve=zs, local=1 / (2 * sJ2),
                q02=math.sqrt(1 - 2 * 0.2 * sJ2), qlow=math.sqrt(1 - 2 * low * sJ2))


def words(xs):
    xs = [f"{x:,}".replace(",", "{,}") for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def main():
    pts, ninst, cmin, cmax, ns, Ts, phase = scan_points()
    band, half, order_ok, band_ns, band_total = band_points()
    J1, mirror, zeroslack, theta = constants()
    co_lo, co_hi = cothree_bounds()
    inf = json.load(open(os.path.join(RES, "threeway_infimum_certified.json")))
    ja = json.load(open(os.path.join(RES, "threeway_ja_certified.json")))
    assert inf["outcome"] == "A" and ja["check_float"]["agree_to_1e_3"]
    kw = {k: kway_bounds(k) for k in list(range(2, 13)) + [16, 24, 32, 48]}
    kpeak = max(kw, key=lambda k: sum(kw[k]))
    slo, shi = transition(pts["smooth"]); glo, ghi = transition(pts["glove"])
    floor = floor_points()
    floormin = min(y for pts_n in floor.values() for x, y in pts_n)
    moments = moment_points()
    br = bracket_constants()
    cert_lo, cert_hi = certified_theta_low()
    assert cert_lo <= br["theta_low"] <= cert_hi, "the floating-point theta_low lies outside its certified range"
    upper = json.load(open(os.path.join(RES, "threshold", "upper_certified.json")))
    floor_a = json.load(open(os.path.join(RES, "threshold-recheck", "recheck_enclose.json")))["part_a"]
    assert upper["part_b"]["cells_without_bound"] == 0 and upper["part_b"]["cover_without_gaps"]
    assert upper["part_b"]["E1"] and upper["part_b"]["E2"]
    assert (upper["part_a"]["theta_inf_lower"] <= float(floor_a["theta_inf_lower"])
            <= float(floor_a["theta_inf_upper"]) <= upper["part_a"]["theta_inf_upper"]), "the two enclosures of theta_inf disagree"
    assert float(floor_a["theta_inf_upper"]) < upper["part_b"]["theta_lin_upper"], "the floor lies above the certified bound"
    assert order_ok, "the band's order (closed form <= anchor <= F <= upper end) fails in the stored check"
    lines = [
        "% generated by make_threshold_tex.py; do not edit",
        f"\\newcommand{{\\thrglovepts}}{{{coords(pts['glove'])}}}",
        f"\\newcommand{{\\thrsmoothpts}}{{{coords(pts['smooth'])}}}",
        *[f"\\newcommand{{\\thrsmoothptsn{chr(64 + i)}}}{{{coords(v)}}} % n = {n}"
          for i, (n, v) in enumerate(sorted(pts["smooth_by_n"].items()), 1)],
        "\\newcommand{\\thrinstances}{" + f"{ninst:,}".replace(",", "{,}") + "}",
        f"\\newcommand{{\\thrcellmin}}{{{cmin}}}",
        f"\\newcommand{{\\thrcellmax}}{{{cmax}}}",
        f"\\newcommand{{\\thrnlist}}{{{words(ns)}}}",
        f"\\newcommand{{\\thrTlist}}{{{words(Ts)}}}",
        f"\\newcommand{{\\bandupper}}{{{coords([(r['F'], r['bound']) for r in band])}}}",
        f"\\newcommand{{\\bandanchor}}{{{coords([(r['F'], r['a_xs']) for r in band])}}}",
        f"\\newcommand{{\\bandlow}}{{{coords([(r['F'], r['low']) for r in band])}}}",
        f"\\newcommand{{\\bandcount}}{{{len(band)}}}",
        f"\\newcommand{{\\bandtotal}}{{{band_total}}}",
        f"\\newcommand{{\\bandnlist}}{{{words(band_ns)}}}",
        f"\\newcommand{{\\bandanchorhalf}}{{{round(100 * half)}}}",
        f"\\newcommand{{\\thrJone}}{{{J1:.3f}}}",
        f"\\newcommand{{\\thrmirror}}{{{floor_to(mirror, 3)}}}",
        f"\\newcommand{{\\thrcothree}}{{{floor_to(co_lo, 3)}}}",
        f"\\newcommand{{\\thrcothreeup}}{{{ceil_to(co_hi, 3)}}}",
        f"\\newcommand{{\\thrthreecertlo}}{{{floor_to(inf['theta_first_lower'], 7)}}}",
        f"\\newcommand{{\\thrthreecerthi}}{{{ceil_to(inf['theta_first_upper'], 7)}}}",
        f"\\newcommand{{\\thrthreelocal}}{{{ceil_to(ja['local_upper'], 3)}}}",
        f"\\newcommand{{\\thrcokpeak}}{{{ceil_to(max(hi for lo, hi in kw.values()), 2)}}}",
        f"\\newcommand{{\\thrcokpeakk}}{{{kpeak}}}",
        f"\\newcommand{{\\thrcokfortyeight}}{{{ceil_to(kw[48][1], 2)}}}",
        f"\\newcommand{{\\thrqheld}}{{{ceil_to(1 - br['qlow'], 2)}}}",
        f"\\newcommand{{\\thrzeroslack}}{{{ceil_to(zeroslack, 3)}}}",
        f"\\newcommand{{\\thrzeroslacktheta}}{{{theta:.2f}}}",
        f"\\newcommand{{\\thrlin}}{{{ceil_to(upper['part_b']['theta_lin_upper'], 3)}}}",
        f"\\newcommand{{\\thrlincert}}{{{ceil_to(upper['part_b']['theta_lin_upper'], 7)}}}",
        f"\\newcommand{{\\thrinflo}}{{{floor_to(float(floor_a['theta_inf_lower']), 7)}}}",
        f"\\newcommand{{\\thrinfhi}}{{{ceil_to(float(floor_a['theta_inf_upper']), 7)}}}",
        f"\\newcommand{{\\thrsmoothlo}}{{{slo:.2g}}}",
        f"\\newcommand{{\\thrsmoothhi}}{{{shi:.2g}}}",
        f"\\newcommand{{\\thrglovelo}}{{{glo:.2g}}}",
        f"\\newcommand{{\\thrglovehi}}{{{ghi:.2g}}}",
        *[f"\\newcommand{{\\ph{m}{c}}}{{{coords(phase[(m, c)], '{:g}')}}}" for m in ("glove", "smooth")
          for c in ("all", "some", "none")],
        f"\\newcommand{{\\floortwenty}}{{{coords(floor[20])}}}",
        f"\\newcommand{{\\flooreighty}}{{{coords(floor[80])}}}",
        f"\\newcommand{{\\floorthreetwenty}}{{{coords(floor[320])}}}",
        f"\\newcommand{{\\floormin}}{{{floormin:.2f}}}",
        f"\\newcommand{{\\floorlimit}}{{{PHI0 / 2:.2f}}}",
        f"\\newcommand{{\\thrJtwo}}{{{br['J2']:.3f}}}",
        f"\\newcommand{{\\thrsJtwo}}{{{br['sJ2']:.4f}}}",
        f"\\newcommand{{\\thrlow}}{{{floor_to(cert_lo, 3)}}}",
        f"\\newcommand{{\\certlowlo}}{{{floor_to(cert_lo, 4)}}}",
        f"\\newcommand{{\\certlowhi}}{{{ceil_to(cert_hi, 4)}}}",
        f"\\newcommand{{\\thrmir}}{{{floor_to(br['theta_mir'], 3)}}}",
        f"\\newcommand{{\\thrcrude}}{{{floor_to(br['crude'], 2)}}}",
        f"\\newcommand{{\\thrlocal}}{{{ceil_to(br['local'], 2)}}}",
        f"\\newcommand{{\\thrqtwo}}{{{floor_to(br['q02'], 2)}}}",
        f"\\newcommand{{\\thrqlow}}{{{floor_to(br['qlow'], 2)}}}",
        f"\\newcommand{{\\brexact}}{{{coords(br['exact'])}}}",
        f"\\newcommand{{\\brcrude}}{{{coords(br['crudecurve'])}}}",
        f"\\newcommand{{\\brmirror}}{{{coords(br['mircurve'])}}}",
        f"\\newcommand{{\\brzeroslack}}{{{coords(br['zscurve'])}}}",
    ]
    if moments:
        mom, qlow = moments
        names = {100: "a", 200: "b", 400: "c"}
        for n, (first, pz, draws) in mom.items():
            lines += [f"\\newcommand{{\\momfirst{names[n]}}}{{{errbars(first)}}}",
                      f"\\newcommand{{\\mompz{names[n]}}}{{{errbars(pz)}}}"]
        lines += [f"\\newcommand{{\\momdraws}}{{{words([mom[n][2] for n in sorted(mom)])}}}",
                  f"\\newcommand{{\\momQlow}}{{{qlow:.2f}}}",
                  f"\\newcommand{{\\momPZlow}}{{{floor_to(1 / qlow, 2)}}}"]
    sc = scan_cell_stats()
    hw = lambda c: (c["wilson95"][1] - c["wilson95"][0]) / 2
    est = dict(markers=dict(cells=sc, ventures_min=min(c["ventures"] for c in sc), ventures_max=max(c["ventures"] for c in sc),
                            max_se_share=max(c["se_share"] for c in sc), max_wilson_halfwidth=max(hw(c) for c in sc)),
               band_anchor_half=dict(reached=band_points.reached, ventures=len(band), share=float(half),
                                     se_share=math.sqrt(half * (1 - half) / len(band)),
                                     wilson95=wilson(band_points.reached, len(band))),
               rule="share: binomial s.e. sqrt(p (1 - p) / k) and 95 percent Wilson interval; no random draw")
    assert est["band_anchor_half"]["reached"] / len(band) == half
    with open(os.path.join(RES, "threshold_estimates.json"), "w", newline="\n") as fh:
        json.dump(est, fh, indent=1)
        fh.write("\n")
    lines += [f"\\newcommand{{\\bandanchorhalflo}}{{{math.floor(100 * est['band_anchor_half']['wilson95'][0])}}}",
              f"\\newcommand{{\\bandanchorhalfhi}}{{{math.ceil(100 * est['band_anchor_half']['wilson95'][1])}}}",
              f"\\newcommand{{\\thrsharesemax}}{{{est['markers']['max_se_share']:.2f}}}",
              f"\\newcommand{{\\thrwilsonhalfmax}}{{{est['markers']['max_wilson_halfwidth']:.2f}}}"]
    ex_n, ex_hours = 50, 24 * 365
    ex_lo = inf["theta_first_lower"] * ex_n ** 1.5
    ex_hi = upper["part_b"]["theta_lin_upper"] * ex_n ** 1.5
    assert 200 <= ex_lo < ex_hi < 1000, "a few hundred no longer describes the bracket at fifty members"
    ex_word = {50: "fifty"}[ex_n]
    lines += [f"\\newcommand{{\\threxmembers}}{{{ex_word}}}",
              f"\\newcommand{{\\Threxmembers}}{{{ex_word.capitalize()}}}",
              "\\newcommand{\\threxhours}{" + f"{ex_hours:,}".replace(",", "{,}") + "}"]
    is_br = lambda l: any(l.startswith(f"\\newcommand{{\\{m}}}{{") for m in BRACKET)
    bracket = [l for l in lines if is_br(l)]
    assert len(bracket) == len(BRACKET) - (moments is None), "every outward-rounded macro is written exactly once"
    first = next(i for i, l in enumerate(lines) if is_br(l))
    rest = [l for l in lines if not is_br(l)]
    rest.insert(first, "\\input{generated/bracket-bounds}")
    os.makedirs(os.path.dirname(OUT_BRACKET), exist_ok=True)
    with open(OUT_BRACKET, "w", newline="\n") as fh:
        fh.write("\n".join(["% generated by make_threshold_tex.py; do not edit",
                            "% outward-rounded bracket ends and bounds (record: results/outward-rounding/)",
                            *bracket]) + "\n")
    open(OUT, "w").write("\n".join(rest) + "\n")
    print(f"scan: {ninst} instances, {cmin} to {cmax} per cell, n = {ns}, T = {Ts}")
    print(f"band: {len(band)} of {band_total} instances with F > 0, anchor >= F/2 in {100 * half:.0f}%")
    print(f"transition ranges: smooth {slo:.2f} to {shi:.2f}, glove {glo:.2f} to {ghi:.2f}; slack floor min {floormin:.3f}")
    print(f"bracket: J1 = {br['J1']:.5f}, J2 = {br['J2']:.5f}; theta_low = {br['theta_low']:.4f} at r = {br['r_low']:.3f} "
          f"(crude bound {br['crude']:.4f}); theta_mir = {br['theta_mir']:.4f} at x = {br['x_mir']:.2f}; "
          f"ln2/(s0 J1) = {LN2 / (PHI0 * br['J1']):.4f}; small-overlap limit {br['local']:.3f}; "
          f"proven 1/Q limits {br['q02']:.3f} at 0.2 and {br['qlow']:.3f} at theta_low")
    print(f"perspective: {ex_n} members, scale {ex_n ** 1.5:.1f} markets, bracket {ex_lo:.1f} to {ex_hi:.1f} markets "
          f"(a few hundred); {ex_hours} hours a year")
    print(f"J1 = {J1:.5f}, mirroring cuts {mirror:.4f}, three-way co-parts {co_lo:.4f}, "
          f"zero-slack groups {zeroslack:.4f} at theta = {theta:.3f}")
    print("equal k-way partitions, first-moment threshold between: " +
          ", ".join(f"k = {k}: [{lo:.4f}, {hi:.4f}]" for k, (lo, hi) in kw.items()) + f"; peak near k = {kpeak}")


if __name__ == "__main__":
    main()
