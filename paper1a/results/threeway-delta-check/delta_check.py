r"""delta_check.py: falsification checks for the independent check of the changes to Proposition 40 (prop:threeway)
(a working note). Record: results/threeway-delta-check/.

Nothing here is a proof. Each part says what it would have detected.

A. J_a by a route that shares no code and no formula with certify_threeway_ja.py. In polar coordinates, with
   rho = sqrt2 kappa the inradius of T(kappa) and U(t) = rho^2 / (2 cos^2 t),
       p3(kappa)    = 1 - (3/pi) int_0^{pi/3} exp(-U(t)) dt,
       alpha(kappa) =   - (3/pi) int_0^{pi/3} U(t) exp(-U(t)) dt      (alpha = E[(|d|^2/2 - 1) 1_T(d)]),
   because int_0^R (r^2/2 - 1) r exp(-r^2/2) dr = -(R^2/2) exp(-R^2/2). J_a = int_0^inf (alpha/p3)^2 dkappa, by mpmath
   (tanh-sinh) at two working precisions, with the head [0, 1e-6] bounded by [eps - 8 eps^3/3, eps]. Compared with the
   certified enclosure of results/threeway_ja_certified.json. A Monte Carlo of alpha and p3 at three kappa is a third
   source. Would detect: a wrong moment (|d|^2 in place of |d|^2/2), a wrong inradius, a factor 2 in J_a, a wrong s0.
B. Arithmetic of the printed numbers: the interval of ln 3/(s0 J31) from the enclosure of J31, the bound 1/(2 s0 J_a),
   the macros 0.7397087, 0.7397088, 1.935, 0.739, and the model-free floor (1 - 2 ln 3 J_a/J31)^2.
C. The broader equality of Proposition 41 (prop:tw-main) rests on one claim: with normal noise and equal types the pair (d, d') is
   standard normal with cross covariance K(mu) = 3 Q' mu Q and independent of the venture's net position, whatever the
   noise variance, the common type and the law of the shocks. Monte Carlo on the raw model z_it = a_t + b_i + eps_it,
   n = 12, in five variants: three that satisfy the assumptions (benchmark; Laplace shocks with sigma = 2.7, b = -1.3;
   uniform shocks with sigma = 0.4, b = 5) and two controls that break them (unequal types; Laplace noise). For each:
   (1) the event "the three complements have zero slack" computed from raw group positions by the sign rule against
   the event "d or -d in T(kappa_t)"; (2) mean and covariance of (d, d') against (0, [[I, K], [K', I]]); (3) the
   frequency of "both partitions have no gains" against the same frequency under the pure standard normal law with the
   model's own kappa_t. Would detect: a dependence on sigma, b or the shock law, a wrong K(mu), a wrong triangle. The
   first control must fail (2) and (3), which shows that the check can fail.
D. The opening map of the subsection says that on the face of partitions that share one part the cover keeps a
   margin of a few per cent over the constant, and nowhere is it smaller. With the certified node table Jbar of the
   record results/threeway-infimum-certificate/run/nodes/ (read, not recomputed): the pointwise ratio
   I3(mu)/(s0 Jbar(node above the singular values of K(mu))) on the face, at random overlaps, after local search, and
   near the edge of the relabelling region, all outside the two local regions (m > 0.008, ||K||_F > 0.2). In floating
   point. Would detect: a point where the table bound fails (ratio below ln 3/(s0 J31)), or a smallest pointwise margin
   that is not a few per cent or not on that face.
E. Transcription of Lemma 83 (lem:tw-relab) in the new letters: with m(mu) = 1 - max_P sum P_ab mu_ab over the six permutation
   matrices, (a) 1 - s2^2 >= 3 m (1 - m) and (b) ln 3 - I3 <= m ln(2e/m) at random overlaps with m <= 1/2, and
   condition (N1) at m_star = 0.008 with c_erf by mpmath, with the upper end of J31, against the printed "ratio at
   least 1.0425". Would detect: a slip in the renamed formulas, and a printed bound on the wrong side.

F. The sentences after Proposition 40 (prop:threeway) say that toward a relabelling the ratio I3/(s0 J3) "stays above 0.82 until it
   reaches ln 3/(s0 J31) at the relabelling itself". The ratio is continuous, so this cannot hold on the whole
   segment. With the paper's own script (check_three_way.ratio, imported, not edited): the ratio on the two kinds of
   segment at weights 0.005 (the nearest point the paper computes), 0.003, 0.002, 0.001 and 0.0005 on the other
   relabelling. Would detect: nothing new if the values stayed above 0.82; they do not.

Seeds: numpy default_rng([20261116, part, k]) with master seed 20261116, part and k as written at each draw; the seeds
are saved in the output. Parts A (quadrature), B, F and the (N1) line of E are deterministic.
Run (from this folder, needs numpy, scipy, mpmath):  python delta_check.py [OUTFILE]   (about one and a half minutes)
Out: delta_check.json, or OUTFILE when given, and the console lines (console.txt is a saved copy).
"""
import glob
import itertools
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import optimize

HERE = Path(__file__).resolve().parent
RES = HERE.parent
MASTER = 20261116
S0 = 1 / math.sqrt(2 * math.pi)
Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0, -2 / math.sqrt(6)]])
PERMS = [np.eye(3)[list(p)] for p in itertools.permutations(range(3))]
U9 = np.full((3, 3), 1 / 9)
M_STAR, R0 = 0.008, 0.2
OUT = {}


def say(s):
    print(s, flush=True)


def p3_alpha(kap):
    rho2 = 2 * mp.mpf(kap) ** 2
    Uf = lambda t: rho2 / (2 * mp.cos(t) ** 2)
    e = mp.quad(lambda t: mp.exp(-Uf(t)), [0, mp.pi / 6, mp.pi / 3])
    a = mp.quad(lambda t: Uf(t) * mp.exp(-Uf(t)), [0, mp.pi / 6, mp.pi / 3])
    return 1 - 3 / mp.pi * e, -3 / mp.pi * a


def ja_polar(dps, breaks):
    mp.mp.dps = dps
    f = lambda k: (lambda pa: (pa[1] / pa[0]) ** 2)(p3_alpha(k))
    return mp.quad(f, breaks)


def part_a():
    cert = json.load(open(RES / "threeway_ja_certified.json"))
    eps = mp.mpf("1e-6")
    t0 = time.time()
    core1 = ja_polar(30, [eps, mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf("0.5"), 1, 2, 3, 4, 6, 8, 12])
    core2 = ja_polar(22, [eps, mp.mpf("0.003"), mp.mpf("0.05"), mp.mpf("0.3"), mp.mpf("0.8"), mp.mpf("1.5"), mp.mpf("2.5"), 4, 7, 12])
    mp.mp.dps = 30
    head_lo, head_hi = eps - 8 * eps ** 3 / 3, eps
    tail_hi = mp.exp(-144) / (12 * (1 - mp.exp(-144)) ** 2)
    lo, hi = core1 + head_lo, core1 + head_hi + tail_hi
    inside = cert["J_a_lower"] <= float(lo) and float(hi) <= cert["J_a_upper"]
    loc = 1 / (2 * S0 * float((lo + hi) / 2))
    seed = [MASTER, 1, 0]
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((4_000_000, 2))
    proj = d @ Q.T
    mc = []
    for kap in (0.3, 1.0, 2.0):
        ins = np.all(proj <= 2 * kap / math.sqrt(3), axis=1)
        w = ((d ** 2).sum(1) / 2 - 1) * ins
        p, a = p3_alpha(kap)
        mc.append(dict(kappa=kap, p3_quad=float(p), p3_mc=float(ins.mean()),
                       p3_z=float((ins.mean() - float(p)) / math.sqrt(float(p) * (1 - float(p)) / ins.size)),
                       alpha_quad=float(a), alpha_mc=float(w.mean()),
                       alpha_z=float((w.mean() - float(a)) / (w.std() / math.sqrt(w.size)))))
    OUT["A"] = dict(J_a_polar_30_digits=mp.nstr(core1 + (head_lo + head_hi) / 2, 16),
                    J_a_polar_interval=[mp.nstr(lo, 16), mp.nstr(hi, 16)],
                    two_precisions_differ_by=float(abs(core1 - core2)),
                    certified=[cert["J_a_lower"], cert["J_a_upper"]], polar_interval_inside_certified=bool(inside),
                    local_1_over_2s0Ja=loc, certified_local=[cert["local_lower"], cert["local_upper"]],
                    monte_carlo=mc, seed=seed, seconds=round(time.time() - t0, 1))
    say(f"A. J_a (polar, mpmath 30 digits) in [{mp.nstr(lo, 14)}, {mp.nstr(hi, 14)}]; certified "
        f"[{cert['J_a_lower']:.12f}, {cert['J_a_upper']:.12f}]; inside: {inside}; two precisions differ by "
        f"{float(abs(core1 - core2)):.1e}; 1/(2 s0 J_a) = {loc:.10f}; Monte Carlo largest |z| "
        f"{max(max(abs(r['p3_z']), abs(r['alpha_z'])) for r in mc):.2f}")
    assert inside and abs(core1 - core2) < 1e-12
    return (lo + hi) / 2


def part_b(ja_mid):
    mp.mp.dps = 30
    j31 = [mp.mpf("3.72283342024"), mp.mpf("3.72283342291")]
    s0 = 1 / mp.sqrt(2 * mp.pi)
    th = [mp.log(3) / (s0 * j31[1]), mp.log(3) / (s0 * j31[0])]
    cert = json.load(open(RES / "threeway_ja_certified.json"))
    loc_hi = 1 / (2 * s0 * mp.mpf(cert["J_a_lower"]))
    floor_c = 2 * mp.log(3) * mp.mpf(cert["J_a_upper"]) / j31[0]
    checks = {
        "interval [0.7397087951, 0.7397087957] contains ln3/(s0 J31) for the printed J31": bool(mp.mpf("0.7397087951") <= th[0] and th[1] <= mp.mpf("0.7397087957")),
        "macros 0.7397087 <= lower and upper <= 0.7397088": bool(mp.mpf("0.7397087") <= th[0] and th[1] <= mp.mpf("0.7397088")),
        "0.739 (thrcothree) < lower end": bool(mp.mpf("0.739") < th[0]),
        "1/(2 s0 J_a) <= 1.935 (thrthreelocal)": bool(loc_hi <= mp.mpf("1.935")),
        "app-comp text: J_a in [0.647987424, 0.647987428]": bool(0.647987424 <= cert["J_a_lower"] and cert["J_a_upper"] <= 0.647987428),
        "app-comp text: 1/(2 s0 J_a) in [1.934164282, 1.934164291]": bool(1.934164282 <= cert["local_lower"] and cert["local_upper"] <= 1.934164291),
        "Table tab:comp-checks row: [0.647987425, 0.647987427] contains the certified enclosure": bool(0.647987425 <= cert["J_a_lower"] and cert["J_a_upper"] <= 0.647987427),
        "record README: [0.647987424610, 0.647987427277] contains the certified enclosure": bool(0.647987424610 <= cert["J_a_lower"] and cert["J_a_upper"] <= 0.647987427277),
    }
    OUT["B"] = dict(theta_three_from_printed_J31=[mp.nstr(th[0], 14), mp.nstr(th[1], 14)], local_upper=mp.nstr(loc_hi, 14),
                    two_theta_three_s0_Ja_upper=mp.nstr(floor_c, 10), probability_floor=mp.nstr((1 - floor_c) ** 2, 10),
                    checks=checks)
    say(f"B. ln3/(s0 J31) in [{mp.nstr(th[0], 13)}, {mp.nstr(th[1], 13)}]; 1/(2 s0 J_a) <= {mp.nstr(loc_hi, 13)}; "
        f"2 theta_three s0 J_a <= {mp.nstr(floor_c, 8)}, so (1 - 2 theta s0 J_a)^2 >= {mp.nstr((1 - floor_c) ** 2, 6)} for every theta < theta_three")
    for k, v in checks.items():
        say(f"   {'true ' if v else 'FALSE'}  {k}")


def tri_event(d, kap):
    """d or -d in T(kappa): q_a . d <= 2 kappa / sqrt3 for the three rows q_a of Q."""
    c = 2 * kap / math.sqrt(3)
    pr = d @ Q.T
    return np.all(pr <= c[:, None], axis=1) | np.all(-pr <= c[:, None], axis=1)


def tri_event_signed(d, kap, sgn):
    c = 2 * kap / math.sqrt(3)
    pr = (d * sgn[:, None]) @ Q.T
    return np.all(pr <= c[:, None], axis=1)


def model_run(name, counts, sigma, types, shock, noise, T, k):
    n = 12
    part1 = np.repeat([0, 1, 2], 4)
    part2 = np.empty(n, int)
    for a in range(3):
        part2[np.where(part1 == a)[0]] = np.repeat([0, 1, 2], counts[a])
    mu = np.array([[np.sum((part1 == a) & (part2 == b)) for b in range(3)] for a in range(3)]) / n
    K = Q.T @ (3 * mu) @ Q
    seed = [MASTER, 3, k]
    rng = np.random.default_rng(seed)
    a_t = shock(rng, T)
    eps = noise(rng, (T, n)) * sigma
    z = a_t[:, None] + np.asarray(types)[None, :] + eps
    R = z.sum(1)
    kap = np.abs(R) / (sigma * math.sqrt(n))
    sgn = np.where(R >= 0, 1.0, -1.0)
    out = {}
    ev = []
    dd = []
    for part in (part1, part2):
        ZS = np.stack([z[:, part == a].sum(1) for a in range(3)], axis=1)
        ZC = R[:, None] - ZS
        raw = np.all(ZC * R[:, None] >= 0, axis=1)
        G = ZS - R[:, None] / 3
        d = G @ Q / (sigma * math.sqrt(n / 3))
        geo = tri_event_signed(d, kap, sgn)
        out.setdefault("event_mismatches", 0)
        out["event_mismatches"] += int(np.sum(raw != geo))
        ev.append(raw); dd.append(d)
    X = np.hstack(dd)
    Sig = np.block([[np.eye(2), K], [K.T, np.eye(2)]])
    mean_z = np.abs(X.mean(0)) / (X.std(0) / math.sqrt(T))
    C = (X.T @ X) / T
    cov_z = np.abs(C - Sig).max() / math.sqrt(2 / T)
    corr_R = max(abs(np.corrcoef(X[:, j], R)[0, 1]) for j in range(4)) * math.sqrt(T)
    corr_absR = max(abs(np.corrcoef(X[:, j] ** 2, np.abs(R))[0, 1]) for j in range(4)) * math.sqrt(T)
    both = ev[0] & ev[1]
    w, V = np.linalg.eigh(Sig)
    Lh = V * np.sqrt(np.clip(w, 0, None))
    rng2 = np.random.default_rng([MASTER, 3, 100 + k])
    Y = rng2.standard_normal((T, 4)) @ Lh.T
    ref1 = tri_event_signed(Y[:, :2], kap, np.ones(T))
    ref = ref1 & tri_event_signed(Y[:, 2:], kap, np.ones(T))
    p_pool = (both.mean() + ref.mean()) / 2
    z_both = (both.mean() - ref.mean()) / math.sqrt(2 * p_pool * (1 - p_pool) / T)
    p1 = (ev[0].mean() + ref1.mean()) / 2
    z_one = (ev[0].mean() - ref1.mean()) / math.sqrt(2 * p1 * (1 - p1) / T)
    out.update(name=name, seed=seed, seed_reference=[MASTER, 3, 100 + k], markets=T, overlap_counts=counts,
               singular_values=np.linalg.svd(K, compute_uv=False).round(6).tolist(),
               mean_largest_z=float(mean_z.max()), covariance_largest_z=float(cov_z),
               corr_with_R_times_sqrtT=float(corr_R), corr_of_squares_with_absR_times_sqrtT=float(corr_absR),
               freq_one_partition=float(ev[0].mean()), freq_one_reference=float(ref1.mean()), z_one=float(z_one),
               freq_both=float(both.mean()), freq_both_reference=float(ref.mean()), z_both=float(z_both))
    return out


def part_c():
    T = 600_000
    normal = lambda rng, size: rng.standard_normal(size)
    lap_unit = lambda rng, size: rng.laplace(0, 1 / math.sqrt(2), size)
    b0 = np.zeros(12)
    uneq = np.concatenate([np.full(4, 0.9), np.full(4, -0.2), np.full(4, -0.7)])
    variants = [
        ("benchmark: standard normal shocks and noise, zero types", 1.0, b0, lambda r, T: r.standard_normal(T), normal, True),
        ("Laplace shocks (scale 0.8), sigma = 2.7, common type -1.3", 2.7, b0 - 1.3, lambda r, T: r.laplace(0, 0.8, T), normal, True),
        ("uniform shocks on [-7, -3], sigma = 0.4, common type 5", 0.4, b0 + 5.0, lambda r, T: r.uniform(-7, -3, T), normal, True),
        ("CONTROL unequal types (0.9, -0.2, -0.7 by part), normal shocks and noise", 1.0, uneq, lambda r, T: r.standard_normal(T), normal, False),
        ("CONTROL Laplace noise, equal types, normal shocks", 1.0, b0, lambda r, T: r.standard_normal(T), lap_unit, False),
    ]
    rows = []
    k = 0
    for counts in ([[2, 1, 1], [1, 2, 1], [1, 1, 2]], [[4, 0, 0], [0, 2, 2], [0, 2, 2]], [[3, 1, 0], [0, 3, 1], [1, 0, 3]]):
        for name, sigma, types, shock, noise, ok in variants:
            r = model_run(name, counts, sigma, types, shock, noise, T, k); k += 1
            r["assumptions_hold"] = ok
            rows.append(r)
            say(f"C. {name[:60]:60s} counts {counts[0]}..: mismatches {r['event_mismatches']}, mean z {r['mean_largest_z']:.1f}, "
                f"cov z {r['covariance_largest_z']:.1f}, corr(d,R) z {r['corr_with_R_times_sqrtT']:.1f}, one z {r['z_one']:+.2f}, both z {r['z_both']:+.2f}")
    good = [r for r in rows if r["assumptions_hold"]]
    ctrl = [r for r in rows if "unequal" in r["name"]]
    summary = dict(
        event_mismatches_all_variants=sum(r["event_mismatches"] for r in rows),
        valid_variants=len(good),
        valid_largest_mean_z=max(r["mean_largest_z"] for r in good),
        valid_largest_cov_z=max(r["covariance_largest_z"] for r in good),
        valid_largest_corr_z=max(r["corr_with_R_times_sqrtT"] for r in good),
        valid_largest_abs_z_one=max(abs(r["z_one"]) for r in good),
        valid_largest_abs_z_both=max(abs(r["z_both"]) for r in good),
        control_unequal_types_smallest_mean_z=min(r["mean_largest_z"] for r in ctrl),
        control_unequal_types_smallest_abs_z_both=min(abs(r["z_both"]) for r in ctrl))
    OUT["C"] = dict(rows=rows, summary=summary)
    say("C. summary: " + json.dumps(summary))
    assert summary["event_mismatches_all_variants"] == 0
    assert summary["valid_largest_mean_z"] < 4.5 and summary["valid_largest_cov_z"] < 4.5
    assert summary["valid_largest_abs_z_one"] < 4.5 and summary["valid_largest_abs_z_both"] < 4.5
    assert summary["control_unequal_types_smallest_mean_z"] > 20


def load_table():
    T = np.full((257, 257), np.nan)
    for f in sorted(glob.glob(str(RES / "threeway-infimum-certificate" / "run" / "nodes" / "block_*.json"))):
        for i1, i2, v in json.load(open(f))["values"]:
            T[i1, i2] = v
    return T


def stats(mu):
    K = Q.T @ (3 * mu) @ Q
    s = np.linalg.svd(K, compute_uv=False)
    m = 1 - max(float((P * mu).sum()) for P in PERMS)
    pos = mu[mu > 1e-300]
    I3 = float(np.sum(pos * np.log(9 * pos)))
    return K, min(float(s[0]), 1.0), min(float(s[1]), 1.0), m, I3, float(np.sqrt((K * K).sum()))


def node(s):
    i = int(math.floor(256 * math.sqrt(max(1 - s, 0.0))))
    while i > 0 and 1 - (i / 256) ** 2 < s:
        i -= 1
    return i


def table_ratio(mu, T):
    """I3/(s0 Jbar) at the node above the singular values; None inside the two local regions or outside the simplex."""
    if mu.min() < -1e-12:
        return None
    _, s1, s2, m, I3, kf = stats(mu)
    if m <= M_STAR or kf <= R0:
        return None
    i1 = node(s1); i2 = max(node(s2), i1)
    J = T[i1, i2]
    r = math.inf if J <= 0 else I3 / (S0 * J)
    return r, s1, s2, m, kf


def birkhoff(w):
    return sum(wi * P for wi, P in zip(w, PERMS)) / 3


def part_d():
    T = load_table()
    assert np.isfinite(T[np.triu_indices(257)]).all()
    const = math.log(3) / (S0 * 3.72283342291)
    best = dict(face=None, random=None, search=None, edge=None)

    def note(kind, mu, val):
        if val is None:
            return
        if best[kind] is None or val[0] < best[kind]["ratio"]:
            best[kind] = dict(ratio=val[0], s1=val[1], s2=val[2], m=val[3], normK=val[4], mu=np.round(mu, 6).tolist())
    nface = 0
    for x in np.linspace(1 / 6, 1 / 3, 20001):
        mu = np.array([[1 / 3, 0, 0], [0, x, 1 / 3 - x], [0, 1 / 3 - x, x]])
        v = table_ratio(mu, T); nface += v is not None
        note("face", mu, v)
    seed = [MASTER, 4, 0]
    rng = np.random.default_rng(seed)
    pool = []
    nrand = 0
    for al in (0.2, 0.5, 1.0, 3.0):
        for w in rng.dirichlet(np.full(6, al), 60_000):
            mu = birkhoff(w)
            v = table_ratio(mu, T)
            if v is not None:
                nrand += 1
                note("random", mu, v); pool.append((v[0], w))
    pool.sort(key=lambda r: r[0])

    def f(zv):
        w = np.exp(zv - zv.max()); w /= w.sum()
        v = table_ratio(birkhoff(w), T)
        return 10.0 if v is None else v[0]
    for r0_, w0 in pool[:30]:
        res = optimize.minimize(f, np.log(w0 + 1e-6), method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-7, fatol=1e-9))
        w = np.exp(res.x - res.x.max()); w /= w.sum()
        mu = birkhoff(w)
        note("search", mu, table_ratio(mu, T))
    seed_e = [MASTER, 4, 1]
    rng = np.random.default_rng(seed_e)
    nedge = 0
    for _ in range(120_000):
        m = rng.uniform(M_STAR, 0.03)
        w = np.concatenate([[1 - m], m * rng.dirichlet(np.full(5, rng.choice([0.2, 1.0])))])
        mu = birkhoff(w)
        v = table_ratio(mu, T)
        if v is not None:
            nedge += 1
            note("edge", mu, v)
    for k, b in best.items():
        b["margin_over_constant"] = b["ratio"] / const - 1
    lowest = min(best.values(), key=lambda b: b["ratio"])
    OUT["D"] = dict(constant_lower_end=const, table_nodes=int(np.isfinite(T).sum()), best=best,
                    points=dict(face=nface, random=nrand, edge=nedge, searches=30), seeds=dict(random=seed, edge=seed_e),
                    smallest_pointwise_margin=lowest["margin_over_constant"],
                    certified_cover_smallest_leaf_ratio=json.load(open(RES / "threeway_infimum_certified.json"))["smallest_C_ratio"][0])
    for k, b in best.items():
        say(f"D. {k:6s}: smallest I3/(s0 Jbar) = {b['ratio']:.4f} (margin {100 * b['margin_over_constant']:.2f} per cent) at "
            f"s = ({b['s1']:.4f}, {b['s2']:.4f}), m = {b['m']:.4f}")
    say(f"D. certified cover, smallest ratio on a table leaf: {OUT['D']['certified_cover_smallest_leaf_ratio']:.10f} "
        f"(margin {100 * (OUT['D']['certified_cover_smallest_leaf_ratio'] / const - 1):.6f} per cent)")
    assert lowest["ratio"] >= const


def part_e():
    seed = [MASTER, 5, 0]
    rng = np.random.default_rng(seed)
    worst_a = worst_b = -math.inf
    cnt = 0
    for al in (0.05, 0.2, 1.0):
        for w in rng.dirichlet(np.full(6, al), 40_000):
            mu = birkhoff(w)
            _, s1, s2, m, I3, _ = stats(mu)
            if not 0 < m <= 0.5:
                continue
            cnt += 1
            worst_a = max(worst_a, 3 * m * (1 - m) - (1 - s2 ** 2))
            worst_b = max(worst_b, (math.log(3) - I3) - m * math.log(2 * math.e / m))
    mp.mp.dps = 30
    c_erf = mp.quad(lambda t: -mp.log(mp.erf(t)), [0, mp.mpf("0.5"), 1, 2, 4, 8, mp.inf])
    j31_hi = mp.mpf("3.72283342291")
    lhs = 2 * c_erf * mp.log(3) * mp.sqrt(1 - mp.mpf(M_STAR))
    rhs = j31_hi * mp.sqrt(mp.mpf(M_STAR)) * mp.log(2 * mp.e / mp.mpf(M_STAR))
    OUT["E"] = dict(points=cnt, seed=seed, largest_violation_a=worst_a, largest_violation_b=worst_b,
                    c_erf=mp.nstr(c_erf, 15), N1_ratio=mp.nstr(lhs / rhs, 8),
                    N1_ratio_at_least_1_0425_as_printed=bool(lhs / rhs >= mp.mpf("1.0425")),
                    N1_ratio_at_least_1_0424=bool(lhs / rhs >= mp.mpf("1.0424")))
    say(f"E. {cnt} overlaps with 0 < m <= 1/2: largest 3m(1-m) - (1 - s2^2) = {worst_a:.2e}, largest "
        f"(ln3 - I3) - m ln(2e/m) = {worst_b:.2e} (both must be <= 0 up to rounding); c_erf = {mp.nstr(c_erf, 12)}, "
        f"(N1) ratio at m_star = 0.008: {mp.nstr(lhs / rhs, 8)}, so the printed 'at least 1.0425' is "
        f"{OUT['E']['N1_ratio_at_least_1_0425_as_printed']} and 'at least 1.0424' is {OUT['E']['N1_ratio_at_least_1_0424']}")
    assert worst_a < 1e-12 and worst_b < 1e-12 and lhs >= rhs


def part_f():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parents[1] / "code" / "checks"))
    import check_three_way as c3
    rows = []
    for eps in (0.005, 0.003, 0.002, 0.001, 0.0005):
        swap = c3.ratio((1 - eps) * c3.PERMS[0] + eps * c3.PERMS[1])
        cyc = c3.ratio((1 - eps) * c3.PERMS[0] + eps * c3.PERMS[3])
        rows.append(dict(weight=eps, ratio_toward_transposition=swap, ratio_toward_cycle=cyc))
        say(f"F. weight {eps:6.4f} on the other relabelling: I3/(s0 J3) = {swap:.4f} (shares one part), {cyc:.4f} (shares none)")
    OUT["F"] = dict(rows=rows, printed_edge_minimum=0.82, constant=math.log(3) / (S0 * 3.72283342291),
                    below_printed_minimum=bool(min(r["ratio_toward_transposition"] for r in rows) < 0.82),
                    note="floating-point quadrature of check_three_way.py; its accuracy falls near a relabelling, "
                         "so the values show the direction, not three digits")
    assert rows[0]["ratio_toward_transposition"] > 0.82 > rows[-1]["ratio_toward_transposition"]


def main():
    t0 = time.time()
    ja = part_a()
    part_b(ja)
    part_c()
    part_d()
    part_e()
    part_f()
    OUT["meta"] = dict(master_seed=MASTER, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                       mpmath=mp.__version__, seconds=round(time.time() - t0, 1),
                       date="2026-11-16", note="floating point and Monte Carlo; tested, not verified")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "delta_check.json"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="\n") as fh:
        json.dump(OUT, fh, indent=1); fh.write("\n")
    os.replace(tmp, out)
    say(f"done in {OUT['meta']['seconds']} s")


if __name__ == "__main__":
    main()
