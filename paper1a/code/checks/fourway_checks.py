r"""fourway_checks.py: numerical checks of the statements of a working note (k = 4). Floating point and
quasi-Monte Carlo; a check that passes is evidence, never proof. Each check says in the note what it would have detected.

K1  Lemma Sym, quasi-Monte Carlo: J(K) against (J(|K|) + J(|K^T|))/2 for K = O_1 diag(sigma) O_2^T with random
    rotations, 2^17 points. Weak: the margins are of the size of the sampling error of J (about 0.01).
K1b Lemma Sym, deterministic: K = h e v^T with e a halving direction and v a vertex direction. Then
    p_2(K) = E_h[g_e(x) g_v(y)], p_2(|K^T|) = E_h[g_e(x) g_e(y)], p_2(|K|) = E_h[g_v(x) g_v(y)] for a pair (x, y) of
    standard normals with correlation h, with g_e(t) = erf((3 kappa - t)/2) erf((3 kappa + t)/2) on |t| <= 3 kappa and
    g_v(t) the Gaussian measure of the triangle of inradius (3 kappa + t/sqrt 3)/sqrt(8/3), on
    -3 sqrt(3) kappa <= t <= sqrt(3) kappa. Gauss-Legendre quadrature (240 nodes per variable). Also E[g_e] = E[g_v] =
    p_4(kappa) against kway_independent.ln_p.
K2  Lemma Mono, quasi-Monte Carlo with common random numbers: for random frames V, ln p_2(kappa, V diag(sigma) V^T)
    nondecreasing in each sigma_i and midpoint-convex in t.
K2b Lemma Mono, deterministic, for K = h e e^T: p_2 nondecreasing in h, ln p_2 midpoint-convex in t = -ln h, and
    (p_2 - p_4^2)/h^2 -> alpha_4^2/2 as h -> 0 with alpha_4 = -kappa p_4'/3 (item (iii) and the formula of Proposition S).
K3  Proposition N: (a) (1 - sigma_3^2)/((8/3) m (1 - 4m)) >= 1 and (b) m ln(3e/m)/(ln 4 - I_4) >= 1 on random overlaps
    with off-mass in (1e-9, 1/4), exact linear algebra; (c) the width majorant on 8 overlaps, quasi-Monte Carlo.
K4  Proposition I: I_4 >= |K|_F^2/(2(1 + 4 r0)) on random overlaps with |K|_F <= r0 = 0.13.
K4b Proposition I, deterministic: psi_4(kappa, h e e^T) <= h^2 min(A, B)(kappa) for h = 0.02, 0.05, 0.1, 0.13.
K5  The corners of Section 5: J at the structured overlaps (shared parts, shared halving) against the values of
    a working note (probe and check K9 there), 2^17 points.
K7  Section 5, the corners: J(u u^T) and J(I - u u^T) for u a vertex, halving and edge direction and 8 random
    directions (2^16 points).
K8  Section 6: how often |K(mu)| is an overlap, and, when both |K| and |K^T| are, whether
    I(mu) >= (I(|K|) + I(|K^T|))/2 (20,000 random overlaps, exact linear algebra).
K6  Section 2: the entropy form. L_2/J_{4,1} - 1 - H/ln 4 equals (I J_{4,1} - ln 4 J)/(J_{4,1} ln 4).
Master seed 20261123; each check uses default_rng([20261123, 7, number of the check]).
Run: python checks/fourway_checks.py      (from paper1a/code)
Out: ../results/thresholdproof-c4/checks.json
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
import fourway_lib as L
import kway_independent as KI
from scipy.special import erf

OUT = Path(__file__).resolve().parents[2] / "results" / "thresholdproof-c4"
KG = np.concatenate([np.geomspace(1e-3, 0.05, 6), np.linspace(0.05, 1.6, 20)[1:], np.linspace(1.6, 4.0, 9)[1:]])
PERMS = [np.eye(4)[list(p)] for p in itertools.permutations(range(4))]


def lnp2_curve(K, m=16):
    """Ln p_2 on KG: psi_hat + 2 ln p_4 (exact p_4 below KAPPA0; above it the sample marginals)."""
    return L.psi_curve(K, m=m, kgrid=KG) + 2 * L.lnp4(KG)


def absK(K):
    w, V = np.linalg.eigh(K.T @ K)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def rand_mu(rng, near=None):
    if near is not None:
        n = int(rng.integers(1, 6))
        w = rng.dirichlet(np.ones(n)) * near * rng.random()
        mu = (1 - w.sum()) * np.eye(4) + sum(wi * PERMS[i] for wi, i in zip(w, rng.integers(1, 24, size=n)))
        return mu / 4
    if rng.random() < 0.5:
        n = int(rng.integers(2, 12)); w = rng.dirichlet(np.full(n, rng.choice([0.2, 0.5, 1.0])))
        return sum(wi * PERMS[i] for wi, i in zip(w, rng.integers(0, 24, size=n))) / 4
    A = rng.random((4, 4)) ** rng.choice([1, 3, 6])
    for _ in range(500):
        A /= A.sum(1, keepdims=True); A /= A.sum(0, keepdims=True)
    return A / 4


GLX, GLW = np.polynomial.legendre.leggauss(240)


def P3(r):
    """Gaussian measure of the equilateral triangle of inradius r centred at the origin (vectorized)."""
    r = np.atleast_1d(np.asarray(r, float))
    y = 0.5 * (GLX[None, :] + 1) * 3 * r[:, None] - r[:, None]
    f = np.exp(-y * y / 2) / math.sqrt(2 * math.pi) * erf((2 * r[:, None] - y) / math.sqrt(6))
    return (f * GLW[None, :]).sum(1) * 1.5 * r


def slice_fun(kind, kap):
    """Nodes t, weights w (with the normal density) and values g(t) of the slice function on its support."""
    lo, hi = (-3 * kap, 3 * kap) if kind == "e" else (-3 * math.sqrt(3) * kap, math.sqrt(3) * kap)
    t = 0.5 * (GLX + 1) * (hi - lo) + lo
    w = GLW * (hi - lo) / 2
    g = erf((3 * kap - t) / 2) * erf((3 * kap + t) / 2) if kind == "e" else P3((3 * kap + t / math.sqrt(3)) / math.sqrt(8 / 3))
    return t, w, g


def pair_expect(fa, fb, h):
    """E_h[g_a(x) g_b(y)] for standard normals with correlation h < 1."""
    (ta, wa, ga), (tb, wb, gb) = fa, fb
    X, Y = ta[:, None], tb[None, :]
    dens = np.exp(-(X * X - 2 * h * X * Y + Y * Y) / (2 * (1 - h * h))) / (2 * math.pi * math.sqrt(1 - h * h))
    return float((wa * ga) @ dens @ (wb * gb))


def offmass(mu):
    return 1 - max(float((P * mu).sum()) for P in PERMS)


def main():
    t0 = time.time()
    out = {"seed": L.MASTER_SEED, "sobol_points_default": 2 ** 16}
    L.lnp4(KG)

    rng = np.random.default_rng([L.MASTER_SEED, 7, 1])
    rows = []
    for i in range(8):
        sig = np.sort(0.3 + 0.7 * rng.random(3))[::-1]
        K = L.rot(rng.normal(size=3) * 2) @ np.diag(sig) @ L.rot(rng.normal(size=3) * 2).T
        a = L.J_of_K(K, m=17); b = L.J_of_K(absK(K), m=17); c = L.J_of_K(absK(K.T), m=17)
        rows.append({"sv": sig.round(4).tolist(), "J_K": a, "J_absK": b, "J_absKT": c, "margin": 0.5 * (b + c) - a})
    worst = min(r["margin"] for r in rows)
    out["K1"] = {"cases": len(rows), "sobol_points": 2 ** 17, "smallest_margin": worst, "largest_margin": max(r["margin"] for r in rows), "rows": rows}
    print("K1: (J(|K|) + J(|K^T|))/2 - J(K) between %.4f and %.4f over %d matrices" % (worst, out["K1"]["largest_margin"], len(rows)), flush=True)

    rows = []; wb_ = np.inf; wp = 0.0
    for kap in [0.1, 0.3, 0.6, 1.0, 1.5]:
        fe, fv = slice_fun("e", kap), slice_fun("v", kap)
        p4 = math.exp(KI.ln_p(4, 1.5 * kap))
        pe = float((fe[1] * fe[2] * np.exp(-fe[0] ** 2 / 2)).sum() / math.sqrt(2 * math.pi))
        pv = float((fv[1] * fv[2] * np.exp(-fv[0] ** 2 / 2)).sum() / math.sqrt(2 * math.pi))
        wp = max(wp, abs(pe / p4 - 1), abs(pv / p4 - 1))
        for h in [0.2, 0.5, 0.8, 0.95]:
            ev, ee, vv = pair_expect(fe, fv, h), pair_expect(fe, fe, h), pair_expect(fv, fv, h)
            rows.append({"kappa": kap, "h": h, "p2_K": ev, "p2_absKT": ee, "p2_absK": vv, "ln_margin": 0.5 * (math.log(ee) + math.log(vv)) - math.log(ev)})
            wb_ = min(wb_, rows[-1]["ln_margin"])
    out["K1b"] = {"cases": len(rows), "smallest_ln_margin": wb_, "largest_ln_margin": max(r["ln_margin"] for r in rows),
                  "largest_rel_error_of_p4_from_slices": wp, "rows": rows}
    print("K1b: ln margin between %.5f and %.5f over %d cases; p_4 from the two slicings within %.1e" % (wb_, out["K1b"]["largest_ln_margin"], len(rows), wp), flush=True)

    rng = np.random.default_rng([L.MASTER_SEED, 7, 2])
    wm = np.inf; wc = np.inf
    for i in range(10):
        V = L.rot(rng.normal(size=3) * 2)
        s1 = np.sort(rng.random(3) * 0.9)[::-1]; s2 = np.minimum(1.0, s1 + rng.random(3) * 0.1 * (rng.random(3) < 0.7))
        wm = min(wm, float((lnp2_curve((V * s2) @ V.T) - lnp2_curve((V * s1) @ V.T)).min()))
        t1 = rng.random(3) * 2; t2 = rng.random(3) * 2
        f = lambda t: lnp2_curve((V * np.exp(-t)) @ V.T)
        wc = min(wc, float((0.5 * (f(t1) + f(t2)) - f(0.5 * (t1 + t2))).min()))
    out["K2"] = {"cases": 10, "smallest_increase_in_ln_p2": wm, "smallest_midpoint_convexity_gap": wc}
    print("K2: smallest increase %.4f, smallest convexity gap %.4f" % (wm, wc), flush=True)

    hs = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95])
    wmono = np.inf; wconv = np.inf; rows = []
    hh = 1e-5
    for kap in [0.15, 0.3, 0.6, 1.0, 1.5]:
        fe = slice_fun("e", kap)
        v = np.array([pair_expect(fe, fe, h) for h in hs])
        wmono = min(wmono, float(np.diff(v).min() / v.max()))
        for (ha, hb) in [(0.05, 0.8), (0.1, 0.9), (0.2, 0.5), (0.02, 0.95)]:
            hm = math.sqrt(ha * hb)
            wconv = min(wconv, 0.5 * (math.log(pair_expect(fe, fe, ha)) + math.log(pair_expect(fe, fe, hb))) - math.log(pair_expect(fe, fe, hm)))
        cc = 1.5 * kap
        p4 = math.exp(KI.ln_p(4, cc))
        dl = -(KI.ln_p(4, cc * (1 + hh)) - KI.ln_p(4, cc * (1 - hh))) / (2 * hh * cc)
        alpha = p4 * cc * dl / 3
        rows.append({"kappa": kap, "second_order_at_h_0.02": (v[0] - p4 * p4) / hs[0] ** 2, "alpha_sq_over_2": alpha * alpha / 2})
    out["K2b"] = {"smallest_relative_increase": wmono, "smallest_midpoint_convexity_gap": wconv, "second_order": rows}
    print("K2b: smallest relative increase %.2e, smallest convexity gap %.2e; second order: %s" % (
        wmono, wconv, [(round(r["second_order_at_h_0.02"], 6), round(r["alpha_sq_over_2"], 6)) for r in rows]), flush=True)

    rng = np.random.default_rng([L.MASTER_SEED, 7, 3])
    wa = np.inf; wb = np.inf; n3 = 0
    for i in range(20000):
        mu = rand_mu(rng, near=rng.choice([0.002, 0.02, 0.2, 1.0])) if i % 2 else rand_mu(rng)
        m = offmass(mu)
        if m >= 0.25 or m <= 1e-9:
            continue
        n3 += 1
        s3 = np.linalg.svd(L.K_of_mu(mu))[1][2]
        wa = min(wa, (1 - s3 ** 2) / ((8 / 3) * m * (1 - 4 * m)))
        wb = min(wb, m * math.log(3 * math.e / m) / (L.LN4 - L.I_of_mu(mu)))
    ww = np.inf
    for i in range(8):
        mu = rand_mu(rng, near=rng.choice([0.02, 0.2, 1.0]))
        K = L.K_of_mu(mu); s3 = np.linalg.svd(K)[1][2]
        bound = L.lnp4(KG) + np.log(erf(3 * KG / math.sqrt(max(1 - s3 ** 2, 1e-300))))
        ww = min(ww, float((bound - lnp2_curve(K)).min()))
    out["K3"] = {"overlaps": n3, "smallest_ratio_a": float(wa), "smallest_ratio_b": float(wb), "width_cases": 8,
                 "smallest_slack_width_in_ln": ww}
    print("K3: smallest ratio (a) %.4f, (b) %.4f over %d overlaps; width majorant slack in ln %.2e" % (wa, wb, n3, ww), flush=True)

    rng = np.random.default_rng([L.MASTER_SEED, 7, 4])
    r0 = 0.13
    wI = np.inf; n4 = 0
    for i in range(4000):
        D = rand_mu(rng) - 1 / 16
        f = np.linalg.norm(L.K_of_mu(D + 1 / 16))
        mu = 1 / 16 + (r0 * rng.random() ** 0.3 / f) * D
        f = np.linalg.norm(L.K_of_mu(mu))
        if mu.min() < 0 or f > r0 or f < 1e-6:
            continue
        n4 += 1
        wI = min(wI, L.I_of_mu(mu) / (f ** 2 / (2 * (1 + 4 * r0))))
    out["K4"] = {"r0": r0, "overlaps": n4, "smallest_ratio_I": float(wI)}
    print("K4: smallest I/(|K|_F^2/(2(1 + 4 r0))) = %.4f over %d overlaps" % (wI, n4), flush=True)

    hh = 1e-5
    rows = []; wpsi = np.inf
    for kap in np.concatenate([np.geomspace(0.02, 0.2, 6), np.linspace(0.25, 3.0, 12)]):
        cc = 1.5 * kap
        lp = KI.ln_p(4, cc); p4 = math.exp(lp)
        dl = -(KI.ln_p(4, cc * (1 + hh)) - KI.ln_p(4, cc * (1 - hh))) / (2 * hh * cc)
        A = (0.5 - 1.5 * r0) * (cc * dl) ** 2 / 9 + r0 * (math.exp(-lp) - 1)
        B = 1 / (2 * (1 - r0 ** 2)) + 81 * kap ** 4 * math.exp(min(27 * kap ** 2, 600)) / (2 * (1 - r0 ** 2) ** 2)
        fe = slice_fun("e", kap)
        pe = float((fe[1] * fe[2] * np.exp(-fe[0] ** 2 / 2)).sum() / math.sqrt(2 * math.pi))
        for h in [0.02, 0.05, 0.1, 0.13]:
            psi = math.log(pair_expect(fe, fe, h)) - 2 * math.log(pe)
            rows.append({"kappa": float(kap), "h": h, "psi_over_h2": psi / h ** 2, "A": A, "B": B})
            wpsi = min(wpsi, min(A, B) - psi / h ** 2)
    out["K4b"] = {"r0": r0, "cases": len(rows), "smallest_slack_of_min_AB_minus_psi_over_h2": wpsi, "rows": rows}
    print("K4b: smallest min(A, B) - psi/h^2 = %.4f over %d cases" % (wpsi, len(rows)), flush=True)

    def Jfull(mu):
        return L.J_of_K(L.K_of_mu(mu), m=17)
    out["K5_K6_sobol_points"] = 2 ** 17
    cases = {}
    mu = np.zeros((4, 4)); mu[0, 0] = .25; mu[1:, 1:] = 1 / 12; cases["share one part"] = mu
    mu = np.zeros((4, 4)); mu[0, 0] = .25; mu[1, 1] = .25; mu[2:, 2:] = 1 / 8; cases["share two parts"] = mu
    mu = np.zeros((4, 4)); mu[:2, :2] = 1 / 8; mu[2:, 2:] = 1 / 8; cases["share a halving"] = mu
    cases["relabelling"] = np.eye(4) / 4
    cases["path t = 0.2"] = 0.8 * np.eye(4) / 4 + 0.2 / 16
    rows = {}
    for name, mu in cases.items():
        J = Jfull(mu); I = L.I_of_mu(mu); H = L.LN4 - I; L2 = 2 * L.J41 - J
        rows[name] = {"I": I, "J": J, "ratio": I / (L.S0 * J), "allowed_J": L.J41 * I / L.LN4,
                      "entropy_form": L2 / L.J41 - 1 - H / L.LN4, "C4_form_over_J41_ln4": (I * L.J41 - L.LN4 * J) / (L.J41 * L.LN4)}
        print("K5/K6 %-18s I = %.4f  J = %.4f  ratio = %.4f  entropy form %.4f = %.4f" % (
            name, I, J, I / (L.S0 * J), rows[name]["entropy_form"], rows[name]["C4_form_over_J41_ln4"]), flush=True)
    out["K5_K6"] = rows
    rng = np.random.default_rng([L.MASTER_SEED, 7, 7])
    dirs = {"vertex": np.ones(3) / math.sqrt(3), "halving": np.array([1., 0, 0]), "edge": np.array([0, 1., 1.]) / math.sqrt(2)}
    for i in range(8):
        v = rng.normal(size=3); dirs["random %d" % i] = v / np.linalg.norm(v)
    rows = {}
    for name, u in dirs.items():
        rows[name] = {"u": u.round(4).tolist(), "J_rank_one": L.J_of_K(np.outer(u, u)), "J_corank_one": L.J_of_K(np.eye(3) - np.outer(u, u))}
        print("K7 %-9s J(uu^T) = %.4f   J(I - uu^T) = %.4f" % (name, rows[name]["J_rank_one"], rows[name]["J_corank_one"]), flush=True)
    out["K7"] = {"rows": rows, "allowed_at_100": L.J41 * 0.5623351446188083 / L.LN4, "allowed_at_110": L.J41 * (0.75 * L.LN4) / L.LN4}

    rng = np.random.default_rng([L.MASTER_SEED, 7, 8])
    bad = 0; viol = 0; both = 0; worstmin = 0.0; worstgap = 0.0
    for i in range(20000):
        mu = rand_mu(rng); K = L.K_of_mu(mu)
        muR = L.mu_of_K(absK(K)); muL = L.mu_of_K(absK(K.T))
        mn = min(muR.min(), muL.min())
        if mn < -1e-12:
            bad += 1; worstmin = min(worstmin, mn); continue
        both += 1
        gap = L.I_of_mu(mu) - 0.5 * (L.I_of_mu(np.clip(muR, 0, None)) + L.I_of_mu(np.clip(muL, 0, None)))
        if gap < -1e-10:
            viol += 1; worstgap = min(worstgap, gap)
    out["K8"] = {"overlaps": 20000, "absK_or_absKT_not_an_overlap": bad, "most_negative_entry": worstmin, "both_overlaps": both,
                 "I_below_average_of_symmetrized": viol, "largest_shortfall": worstgap}
    print("K8: |K| or |K^T| not an overlap in %d of 20000; I below the average of the two in %d of %d (largest shortfall %.4f)" % (bad, viol, both, worstgap), flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(exist_ok=True)
    json.dump(out, open(OUT / "checks.json", "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
