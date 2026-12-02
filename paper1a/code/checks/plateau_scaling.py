r"""plateau_scaling.py: the proved bounds of a working note evaluated at the sizes of the the study
note, and the growth of the cover deficit and of its two-block lower bound at larger classes.

Part 1 (closed forms and quadrature, no randomness). For tau = 1/16, weights {1, 2} and k = floor(n/2) heavy
        members: the limit quantities A_k, F_inf, chi = phi(l)/d(H), psi = phi(k)/d(H); the proved lower and upper
        bounds on W(Lt) and W(H) (Theorems A and B); the resulting bounds on the plateau m0 (Theorem C); the bound
        of the working note (C(tau) tau^(-1/4) n); and, where the working note computed it, the plateau value (mean of
        lin at theta = 100, copied from paper1a/results/joint-regime/scaling.txt, Part 1).
Part 2 (Monte Carlo, finite T as in the stored simulations: T = round(theta n^(3/2)), theta = 100, n = 2q).
        For a class of q members: the centred pivot costs g = (f_T - T phi)/sqrt(T) of all 2^q subsets, their cover
        deficit by linear program (so the mean is W_T(Q)), the two-block maximum (the largest gain of a partition
        into at most two blocks) by enumeration, and the two-block
        value found by local search (single flips, 3 starts), to calibrate Part 3.
Part 3 (Monte Carlo). The two-block value by local search for classes up to q = 320 (n = 2q, theta = 100), where
        neither the linear program nor the enumeration can run. A local search gives a lower estimate of the two-block
        maximum, which is itself a lower bound on the cover deficit. 5 starts (3 at q = 320). Also theta = 400 at
        two sizes.
Part 4 (a fit, not a law). The two-term form w(q) = c q^(5/4) - b q fitted by weighted least squares to the means
        of Part 2 (normalised cover deficit at n = 2q); its local exponent; and the plateau it gives through the
        formula of Theorem C(a), against the plateau values of the working note. The form is suggested by the
        recursion W(q) >= W(q1) + W(q2) of Lemma 7 with a two-block gain of order q^(5/4); it is a description of
        the estimated range, and its values beyond q = 20 are extrapolations.
Every mean has its standard error. Local exponents: log ratios of successive means over log ratios of q, with the
standard error from the two relative errors.

Seeds: numpy.random.default_rng([20261122, 3, part, q, theta, rep]) for the markets of a venture, and
[20261122, 3, part, q, theta, rep, 1] for the starts of the local search; written into every line of the record.
Record: paper1a/results/plateau-order/scaling.json and scaling.txt, replicate lines in scaling.jsonl.
Run: python paper1a/code/checks/plateau_scaling.py     (about 10 minutes, one process)
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

import plateau_common as pc
import jointregime_common as rc
import runmeta

VERSION = "1.1"
TAG = 3
TAU = 1.0 / 16
PLATEAU_R5 = {10: (4.10, 0.17), 15: (9.00, 0.24), 20: (12.25, 0.40), 25: (16.84, 0.52), 30: (21.30, 0.51),
              40: (27.18, 0.96)}
PART2 = [(4, 120), (6, 120), (8, 120), (10, 120), (12, 100), (14, 60), (16, 40), (18, 24), (20, 12)]
PART3 = [(10, 100, 200), (20, 100, 200), (40, 100, 100), (80, 100, 50), (160, 100, 20), (320, 100, 8),
         (20, 400, 100), (40, 400, 50)]


def draw_class(rng, n, q, tau, T, chunk=20000):
    """The markets of a venture as far as a class Q of q members sees them: x_t and eta_it for i in Q, for the
    markets in which some subset of Q has a positive pivot cost (sum_i (eta_i + x)^+ > n x). Exact: the other
    markets contribute zero to every f_T(A). Returns x (active), eta (q x active), and T."""
    xs, es = [], []
    done = 0
    while done < T:
        B = min(chunk, T - done)
        a = rng.standard_normal(B)
        eq = rng.standard_normal((q, B)) * math.sqrt(tau)
        rest = rng.standard_normal(B) * math.sqrt(tau * (n - q))
        eb = (eq.sum(0) + rest) / n
        m = a + eb
        x = np.abs(m)
        eta = (eq - eb[None, :]) * np.sign(m)[None, :]
        act = np.maximum(eta + x[None, :], 0.0).sum(0) > n * x
        xs.append(x[act])
        es.append(eta[:, act])
        done += B
    return np.concatenate(xs), np.concatenate(es, axis=1)


def pivot_table(x, eta, n, budget=2.0e7):
    """f_T(A) = sum_t (eta_t(A) - (n - |A|) x_t)^+ for every subset A of the class (bitmask order, f[0] = 0)."""
    q = eta.shape[0]
    zeta = eta + x[None, :]
    f = np.zeros(1 << q)
    chunk = max(1, int(budget // (1 << q)))
    for s in range(0, zeta.shape[1], chunk):
        zc = zeta[:, s:s + chunk]
        S = np.zeros((1 << q, zc.shape[1]))
        for j in range(q):
            S[1 << j:1 << (j + 1), :] = S[:1 << j, :] + zc[j][None, :]
        S -= n * x[s:s + chunk][None, :]
        np.maximum(S, 0.0, out=S)
        f += S.sum(1)
    f[0] = 0.0
    return f


def two_block_local(x, eta, n, tau, T, rng, starts=3):
    """Local search for max_A Y_A, Y_A = [f_T(Q) - f_T(A) - f_T(Q - A) - T (phi(q) - phi(a) - phi(q - a))]/sqrt(T).
    Single flips in random order, accepted when Y increases; stops after a full sweep without a flip. Returns the
    best value over the starts and the number of sweeps."""
    q = eta.shape[0]
    SQ = eta.sum(0)
    ph = pc.phi(np.arange(q + 1), n, tau)
    fQ = float(np.maximum(SQ - (n - q) * x, 0.0).sum())

    def cost(S, a):
        return float(np.maximum(S - (n - a) * x, 0.0).sum() + np.maximum(SQ - S - (n - q + a) * x, 0.0).sum()
                     - T * (ph[a] + ph[q - a]))

    best, sweeps_tot = -math.inf, 0
    for _ in range(starts):
        mem = np.zeros(q, dtype=bool)
        mem[rng.permutation(q)[:q // 2]] = True
        S = eta[mem].sum(0)
        a = int(mem.sum())
        cur = cost(S, a)
        while True:
            moved = False
            sweeps_tot += 1
            for i in rng.permutation(q):
                if mem[i]:
                    S2, a2 = S - eta[i], a - 1
                else:
                    S2, a2 = S + eta[i], a + 1
                c2 = cost(S2, a2)
                if c2 < cur - 1e-12:
                    S, a, cur = S2, a2, c2
                    mem[i] = not mem[i]
                    moved = True
            if not moved:
                break
        val = (fQ - T * ph[q] - cur) / math.sqrt(T)
        best = max(best, val)
    return best, sweeps_tot


def part1():
    rows = []
    for n in [10, 15, 20, 25, 30, 40, 100, 400, 1000, 10000]:
        k = n // 2
        l = n - k
        lp = rc.limit_profile(n, k, TAU)
        phl, phk = float(pc.phi(l, n, TAU)), float(pc.phi(k, n, TAU))
        A = lp["L"] / (2.0 * lp["Pi"] * (lp["dH"] + phl))
        Finf = lp["F_inf"]
        chi, psi = phl / lp["dH"], phk / lp["dH"]
        S_holds = lp["dH"] / k > float(pc.phi(1, n, TAU))
        loL, _ = pc.W_lower(n, TAU, l)
        loH, _ = pc.W_lower(n, TAU, k)
        upL_i, upH_i = pc.W_upper_implicit(n, TAU, l), pc.W_upper_implicit(n, TAU, k)
        upL_e, upH_e = pc.W_upper_explicit(n, TAU, l), pc.W_upper_explicit(n, TAU, k)
        m_lo = A * ((1.0 - Finf) * loL + loH)
        m_up_i = A * ((1.0 - Finf) * upL_i + upH_i)
        m_up_e = A * ((1.0 - Finf) * upL_e + upH_e)
        C_up = 3.26 * pc.SBAR_C * math.sqrt(2.0 * math.pi) / (0.5 - TAU / 4.0)
        thmC_up = C_up * TAU ** -0.25 * n ** 0.75
        thmC_lo = (0.015 * math.sqrt(2.0 * math.pi) / (0.5 + TAU / 8.0) * TAU ** -0.25 * (k / n) ** 2.25 * n ** 0.75
                   if k >= 4 else 0.0)
        old = 2.0 * math.sqrt(2.0 * math.log(2.0)) * math.sqrt(2.0 * math.pi) * pc.SBAR_C / (0.5 - TAU / 4.0) \
            * TAU ** -0.25 * n
        rows.append(dict(n=n, k=k, S_holds=bool(S_holds), A_k=A, F_inf=Finf, r_inf=lp["r_inf"], chi=chi, psi=psi,
                         W_lower_L=loL, W_lower_H=loH, W_upper_implicit_L=upL_i, W_upper_implicit_H=upH_i,
                         m0_lower=m_lo, m0_upper_implicit=m_up_i, m0_upper_explicit=m_up_e,
                         thmC_lower=thmC_lo, thmC_upper=thmC_up, old_upper=old,
                         plateau_r5=PLATEAU_R5.get(n)))
    return rows


def part2(jsonl):
    rows = []
    theta = 100
    for q, reps in PART2:
        n = 2 * q
        T = int(round(theta * n ** 1.5))
        unit = TAU ** 0.75 / math.sqrt(n)
        ph = pc.phi(np.arange(q + 1), n, TAU)
        size = pc.popcounts(q)
        D, T2, LS = [], [], []
        t0 = time.time()
        for rep in range(reps):
            seed = [pc.MASTER, TAG, 2, q, theta, rep]
            rng = np.random.default_rng(seed)
            x, eta = draw_class(rng, n, q, TAU, T)
            f = pivot_table(x, eta, n)
            g = (f - T * ph[size]) / math.sqrt(T)
            g[0] = 0.0
            delta = pc.cover_deficit(g, q)
            two = pc.two_block_max(g, q)
            ls, sw = two_block_local(x, eta, n, TAU, T, np.random.default_rng(seed + [1]))
            D.append(delta), T2.append(two), LS.append(ls)
            jsonl.write(json.dumps(dict(part=2, q=q, n=n, theta=theta, T=T, rep=rep, seed=seed, active=int(len(x)),
                                        Delta=delta, two=two, local=ls, sweeps=sw)) + "\n")
        D, T2, LS = np.array(D), np.array(T2), np.array(LS)

        def ms(v):
            return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))

        rows.append(dict(q=q, n=n, theta=theta, T=T, ventures=reps, unit=unit, Delta=ms(D), two=ms(T2), local=ms(LS),
                         local_above_two=int((LS > T2 + 1e-9).sum()), local_equals_two=int((np.abs(LS - T2) < 1e-9).sum()),
                         lower_bound=pc.W_lower(n, TAU, q)[0], upper_implicit=pc.W_upper_implicit(n, TAU, q),
                         seconds=round(time.time() - t0, 1)))
        print(f"part 2: q={q} done in {rows[-1]['seconds']} s", flush=True)
    return rows


def part3(jsonl):
    rows = []
    for q, theta, reps in PART3:
        n = 2 * q
        T = int(round(theta * n ** 1.5))
        unit = TAU ** 0.75 / math.sqrt(n)
        LS, act = [], []
        t0 = time.time()
        for rep in range(reps):
            seed = [pc.MASTER, TAG, 3, q, theta, rep]
            rng = np.random.default_rng(seed)
            x, eta = draw_class(rng, n, q, TAU, T)
            ls, sw = two_block_local(x, eta, n, TAU, T, np.random.default_rng(seed + [1]),
                                     starts=5 if q <= 160 else 3)
            LS.append(ls), act.append(len(x))
            jsonl.write(json.dumps(dict(part=3, q=q, n=n, theta=theta, T=T, rep=rep, seed=seed, active=int(len(x)),
                                        local=ls, sweeps=sw)) + "\n")
            jsonl.flush()
        LS = np.array(LS)
        rows.append(dict(q=q, n=n, theta=theta, T=T, ventures=reps, unit=unit,
                         local=(float(LS.mean()), float(LS.std(ddof=1) / math.sqrt(len(LS)))),
                         mean_active=float(np.mean(act)),
                         lower_bound=pc.W_lower(n, TAU, q)[0], upper_implicit=pc.W_upper_implicit(n, TAU, q),
                         seconds=round(time.time() - t0, 1)))
        print(f"part 3: q={q} theta={theta} done in {rows[-1]['seconds']} s", flush=True)
    return rows


def part4(p2):
    """Weighted least squares of y = W_T/(unit q) on x = q^(1/4): y = c x - b. Then the plateau of Theorem C(a) with
    W(Q) replaced by unit (c q^(5/4) - b q), for tau = 1/16, weights {1, 2}, k = floor(n/2)."""
    x = np.array([r["q"] ** 0.25 for r in p2])
    y = np.array([r["Delta"][0] / r["unit"] / r["q"] for r in p2])
    se = np.array([r["Delta"][1] / r["unit"] / r["q"] for r in p2])
    w = 1.0 / se ** 2
    X = np.stack([x, -np.ones_like(x)], axis=1)
    cov = np.linalg.inv(X.T @ (w[:, None] * X))
    c, b = cov @ (X.T @ (w * y))
    chi2 = float((w * (y - (c * x - b)) ** 2).sum())
    wfit = lambda q: max(0.0, c * q ** 1.25 - b * q)
    rows = []
    for n in [10, 15, 20, 25, 30, 40, 100, 400, 1000, 10000]:
        k = n // 2
        l = n - k
        lp = rc.limit_profile(n, k, TAU)
        phl = float(pc.phi(l, n, TAU))
        A = lp["L"] / (2.0 * lp["Pi"] * (lp["dH"] + phl))
        unit = TAU ** 0.75 / math.sqrt(n)
        m0 = A * unit * ((1.0 - lp["F_inf"]) * wfit(l) + wfit(k))
        q = n / 2.0
        expo = (1.25 * c * q ** 0.25 - b) / (c * q ** 0.25 - b)
        rows.append(dict(n=n, k=k, m0_fit=m0, plateau_r5=PLATEAU_R5.get(n), local_exponent_w=expo,
                         in_range=bool(p2[0]["q"] <= min(k, l) and max(k, l) <= p2[-1]["q"])))
    return dict(c=float(c), b=float(b), c_se=float(math.sqrt(cov[0, 0])), b_se=float(math.sqrt(cov[1, 1])),
                chi2=chi2, dof=len(p2) - 2, rows=rows)


def slope(q1, m1, q2, m2):
    """Local exponent between two sizes and its standard error; m = (mean, se)."""
    e = math.log(m2[0] / m1[0]) / math.log(q2 / q1)
    se = math.sqrt((m1[1] / m1[0]) ** 2 + (m2[1] / m2[0]) ** 2) / math.log(q2 / q1)
    return e, se


def write_txt(out, path):
    L = []
    L.append(f"plateau_scaling.py version {VERSION}, master seed {pc.MASTER}, {out['run']['started']}")
    L.append("")
    L.append("Part 1. tau = 1/16, weights {1, 2}, k = floor(n/2). Bounds on the plateau m0 = A_k [(1 - F_inf) W(Lt) + W(H)].")
    L.append("| n | k | (S) | A_k | F_inf | chi | psi | m0 lower (Thm B evaluated) | plateau (se) | "
             "m0 upper (Thm A implicit) | m0 upper (Thm A explicit) | Thm C lower | Thm C upper | the study bound C n |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out["part1"]:
        pl = f"{r['plateau_r5'][0]:.2f} ({r['plateau_r5'][1]:.2f})" if r["plateau_r5"] else "not computed"
        L.append(f"| {r['n']} | {r['k']} | {'yes' if r['S_holds'] else 'no'} | {r['A_k']:.3f} | {r['F_inf']:.5f} | "
                 f"{r['chi']:.5f} | {r['psi']:.5f} | {r['m0_lower']:.3f} | {pl} | {r['m0_upper_implicit']:.1f} | "
                 f"{r['m0_upper_explicit']:.1f} | {r['thmC_lower']:.3f} | {r['thmC_upper']:.1f} | {r['old_upper']:.1f} |")
    L.append("The same divided by n^(3/4):")
    L.append("| n | m0 lower / n^(3/4) | plateau / n^(3/4) | m0 upper implicit / n^(3/4) | m0 upper explicit / n^(3/4) |")
    L.append("|---|---|---|---|---|")
    for r in out["part1"]:
        s = r["n"] ** 0.75
        pl = f"{r['plateau_r5'][0] / s:.3f}" if r["plateau_r5"] else "not computed"
        L.append(f"| {r['n']} | {r['m0_lower'] / s:.4f} | {pl} | {r['m0_upper_implicit'] / s:.3f} | "
                 f"{r['m0_upper_explicit'] / s:.3f} |")
    L.append("")
    L.append("Part 2. Finite T (theta = 100, n = 2q). Values divided by tau^(3/4) n^(-1/2); standard errors in brackets.")
    L.append("| q | n | T | ventures | lower bound (Thm B) | mean two-block maximum, enumeration (se) | mean local search (se) | "
             "mean cover deficit W_T (se) | upper implicit (Thm A, for W) | W_T / q^(5/4) | two/W_T | local = two in |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out["part2"]:
        u = r["unit"]
        L.append(f"| {r['q']} | {r['n']} | {r['T']} | {r['ventures']} | {r['lower_bound'] / u:.3f} | "
                 f"{r['two'][0] / u:.3f} ({r['two'][1] / u:.3f}) | {r['local'][0] / u:.3f} ({r['local'][1] / u:.3f}) | "
                 f"{r['Delta'][0] / u:.3f} ({r['Delta'][1] / u:.3f}) | {r['upper_implicit'] / u:.2f} | "
                 f"{r['Delta'][0] / u / r['q'] ** 1.25:.4f} | {r['two'][0] / r['Delta'][0]:.3f} | "
                 f"{r['local_equals_two']} of {r['ventures']} |")
    p2 = out["part2"]
    L.append(f"Local search above the enumerated maximum (must be 0): "
             f"{sum(r['local_above_two'] for r in p2)} of {sum(r['ventures'] for r in p2)} ventures.")
    L.append("Local exponents in q (n = 2q, so the unit moves with n; exponents are of the normalised values):")
    L.append("| from q | to q | cover deficit (se) | two-block (se) |")
    L.append("|---|---|---|---|")
    for i in range(0, len(p2) - 2, 2):
        r1, r2 = p2[i], p2[i + 2]
        n1 = (r1["Delta"][0] / r1["unit"], r1["Delta"][1] / r1["unit"])
        n2 = (r2["Delta"][0] / r2["unit"], r2["Delta"][1] / r2["unit"])
        t1 = (r1["two"][0] / r1["unit"], r1["two"][1] / r1["unit"])
        t2 = (r2["two"][0] / r2["unit"], r2["two"][1] / r2["unit"])
        e, se = slope(r1["q"], n1, r2["q"], n2)
        e2, se2 = slope(r1["q"], t1, r2["q"], t2)
        L.append(f"| {r1['q']} | {r2['q']} | {e:.2f} ({se:.2f}) | {e2:.2f} ({se2:.2f}) |")
    qs = np.log([r["q"] for r in p2])
    ys = np.log([r["Delta"][0] / r["unit"] for r in p2])
    b, a = np.polyfit(qs, ys, 1)
    L.append(f"Power fit of the normalised mean cover deficit over q = {p2[0]['q']} to {p2[-1]['q']}: "
             f"{math.exp(a):.3f} q^{b:.2f} (a fit to this range).")
    L.append("")
    L.append("Part 3. Two-block value by local search (a lower estimate of the two-block maximum), n = 2q.")
    L.append("| q | n | theta | T | ventures | mean active markets | lower bound (Thm B) | mean local search (se) | "
             "upper implicit (Thm A, for W) | local / q^(5/4) | local / q^(3/2) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out["part3"]:
        u = r["unit"]
        L.append(f"| {r['q']} | {r['n']} | {r['theta']} | {r['T']} | {r['ventures']} | {r['mean_active']:.0f} | "
                 f"{r['lower_bound'] / u:.2f} | {r['local'][0] / u:.2f} ({r['local'][1] / u:.2f}) | "
                 f"{r['upper_implicit'] / u:.1f} | {r['local'][0] / u / r['q'] ** 1.25:.4f} | "
                 f"{r['local'][0] / u / r['q'] ** 1.5:.4f} |")
    p3 = [r for r in out["part3"] if r["theta"] == 100]
    L.append("Local exponents in q of the normalised local-search value (theta = 100):")
    L.append("| from q | to q | exponent (se) |")
    L.append("|---|---|---|")
    for r1, r2 in zip(p3[:-1], p3[1:]):
        e, se = slope(r1["q"], (r1["local"][0] / r1["unit"], r1["local"][1] / r1["unit"]),
                      r2["q"], (r2["local"][0] / r2["unit"], r2["local"][1] / r2["unit"]))
        L.append(f"| {r1['q']} | {r2['q']} | {e:.2f} ({se:.2f}) |")
    p4 = out["part4"]
    L.append("")
    L.append("Part 4. A two-term fit to the means of Part 2 (a fit to the estimated range q = 4 to 20, not a law).")
    L.append(f"Normalised cover deficit at n = 2q: w(q) = c q^(5/4) - b q with c = {p4['c']:.3f} ({p4['c_se']:.3f}), "
             f"b = {p4['b']:.3f} ({p4['b_se']:.3f}); chi-square {p4['chi2']:.1f} on {p4['dof']} degrees of freedom.")
    L.append("| n | k | plateau from the fit, Theorem C(a) | plateau (se) | fit / n^(3/4) | local exponent of w at q = n/2 | "
             "class sizes inside the fitted range |")
    L.append("|---|---|---|---|---|---|---|")
    for r in p4["rows"]:
        pl = f"{r['plateau_r5'][0]:.2f} ({r['plateau_r5'][1]:.2f})" if r["plateau_r5"] else "not computed"
        L.append(f"| {r['n']} | {r['k']} | {r['m0_fit']:.2f} | {pl} | {r['m0_fit'] / r['n'] ** 0.75:.3f} | "
                 f"{r['local_exponent_w']:.2f} | {'yes' if r['in_range'] else 'no (extrapolation)'} |")
    L.append("The plateau is a mean over random profiles with at most n - 3 heavy members; the fit is at k = floor(n/2).")
    L.append("")
    L.append(f"Runtime {out['run']['seconds']} s.")
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    pc.RECORD.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=pc.MASTER,
                         seeds="default_rng([20261122, 3, part, q, theta, rep]) for the markets; the same list with a "
                               "final 1 for the starts of the local search",
                         repetitions=dict(part2=[dict(q=q, ventures=r) for q, r in PART2],
                                          part3=[dict(q=q, theta=th, ventures=r) for q, th, r in PART3]),
                         settings=dict(tau=TAU, lp="jointregime_common.cover_min (HiGHS dual simplex; constraint generation "
                                                   "above q = 13, tolerance 1e-10 of the largest |g|)",
                                       local_search="single flips, random order; 3 starts in Part 2; 5 starts in Part 3 (3 at q = 320)", threads=1))
    out = dict(part1=part1())
    with open(pc.RECORD / "scaling.jsonl", "w", newline="\n", encoding="utf-8") as jsonl:
        out["part2"] = part2(jsonl)
        out["part3"] = part3(jsonl)
    out["part4"] = part4(out["part2"])
    out["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(pc.RECORD / "scaling.json", out)
    write_txt(out, pc.RECORD / "scaling.txt")
    print(open(pc.RECORD / "scaling.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
