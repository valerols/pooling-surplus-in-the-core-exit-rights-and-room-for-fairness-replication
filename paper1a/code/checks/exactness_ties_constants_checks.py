"""exactness_ties_constants_checks.py: numerical checks and certified constants for three refinements of the exactness
results (the first-order law of the tightness ratio at fixed membership when several cuts tie, the remainder of the
limit constant n g(n) when one needs level equals the mean, and explicit constants of the second-order law).

Run from paper1a:   python code/checks/exactness_ties_constants_checks.py [--quick]
Reads nothing. Writes results/exactness-ties-constants/checks.json and console-checks.txt, and prints the same summary.
Master seed 20261207; every block that draws random numbers uses numpy.random.default_rng([20261207, block, ...]) with
fixed integers, written into its record. Takes about five minutes on one core (--quick: about twenty seconds).

The checks look for errors in proofs. No statement rests on them, except the numbers marked "certified", which are
enclosures in ball arithmetic (python-flint) or exact rationals.

A1  A rate for functions that are affine between hyperplanes [computed]. For two laws on three points of the plane
    and f(y) = max(0, y1, y2), the exact mean E f(S_T) (a sum over the multinomial counts) minus sqrt(T) E f(G), for T
    up to 2048, against the explicit constant C_P of the lemma.
A2  The same rate for market statistics of the model [estimated]: a profile of five members in which three cuts tie;
    the mean of the smallest of the three differentials at G_T against its normal limit, for several T.
A3  The tied profile [certified, computed, estimated]: the weights, their order and the three equal ratios in ball
    arithmetic; the budget of the limit game by its linear program; the local form of the budget (smallest of three
    ratios) at random perturbations; the closed form of the mean of the smallest of three centred normal variables
    against simulation; and games of the model with the budget from its linear program, sqrt(T)(r - r_inf) against the
    first-order term.
A4  No third competing cut in the limit constant [computed]: for two laws with four and five needs levels, one of
    them the mean, the gap between the better of the two competing cuts and every other upper set, over the profiles
    whose class shares lie within 0.04 of their probabilities.
B1  A lattice sum near the origin [computed]: exact probabilities by convolution powers, against the local term and the
    skewness term, with the scaled remainders at several n.
B2  The class shares near S = 0 [computed]: exact sums over the multinomial counts of three classes.
B3  n g(n) with a level at the mean [computed]: exact multinomial sums against the limit, the n^(-1/2) term, and n times
    the remainder, for four laws.
C1  Constants of the second-order law for one profile (four members, weights 2, 1, 1, 1, noise variance 1) [certified]:
    the minimal balanced collections (exact rationals), the budget of the limit game, the margins, the gap of its
    linear program, the radius, and upper bounds for the constants A_r, B_r and the numbers of markets T_0 and T_1.
C2  The same profile [computed, estimated]: the radius tested on perturbed games with the linear program of the budget,
    and the moments that enter A_r and B_r estimated by simulation.
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

import flint
import numpy as np
import scipy
from flint import arb
from scipy.optimize import linprog
from scipy.special import gammaln

SEED = 20261207
VERSION = "1"
OUTDIR = Path(__file__).resolve().parents[2] / "results" / "exactness-ties-constants"
QUICK = "--quick" in sys.argv
F0 = 1.0 / math.sqrt(2.0 * math.pi)
LINES: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LINES.append(s)
    print(s, flush=True)



def hval(s, tau):
    """h(s) = (s sqrt(1 + tau) - sqrt(s^2 + s tau))/sqrt(2 pi), the mean value of a coalition of s members."""
    s = np.asarray(s, float)
    return (s * math.sqrt(1 + tau) - np.sqrt(s * s + s * tau)) * F0


def kap(s, tau):
    s = np.asarray(s, float)
    return (tau ** 2 / 4) / (s + tau / 2 + np.sqrt(s * s + s * tau))


def coalitions(n):
    """All nonempty coalitions as 0/1 rows, the grand coalition last."""
    rows = [[(b >> i) & 1 for i in range(n)] for b in range(1, 2 ** n)]
    return np.array(rows, float)


def lp_budget(u, p, coal):
    """The budget of the game with values u (one per row of coal, grand coalition last) and target p, by the linear
    program of the definition: the largest F with a stable anchor whose mix with the target is stable."""
    n = coal.shape[1]
    prop = coal[:-1]
    up = u[:-1]
    pS = prop @ p
    A1 = np.hstack([-prop, -up[:, None]])
    A2 = np.hstack([-prop, -pS[:, None]])
    A = np.vstack([A1, A2]); b = np.concatenate([-up, -up])
    Aeq = np.hstack([np.ones((1, n)), [[u[-1]]]]); beq = [u[-1]]
    c = np.zeros(n + 1); c[-1] = -1
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=[(None, None)] * n + [(0, 1)], method="highs",
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    if res.status != 0:
        return float("nan")
    return float(res.x[-1])


def market_values(z, coal):
    """One row per market: the values v_t(S) of all coalitions (columns as rows of coal) and the market split."""
    zp = np.maximum(z, 0); zm = np.maximum(-z, 0)
    v = np.minimum(zp @ coal.T, zm @ coal.T)
    sig = np.sign(z.sum(1))[:, None]
    xi = (np.abs(z) - sig * z) / 2
    return v, xi


def draw_positions(rng, M, n, tau):
    return rng.standard_normal((M, 1)) + math.sqrt(tau) * rng.standard_normal((M, n))



def block_A1():
    say("A1  rate for a function affine between hyperplanes: exact E f(S_T) - sqrt(T) E f(G), f = max(0, y1, y2)")
    out = []
    laws = [("symmetric", [(2, -1), (-1, 2), (-1, -1)], [1 / 3, 1 / 3, 1 / 3]),
            ("skewed", [(3, 0), (-1, 2), (-1, -1)], [0.25, 0.25, 0.5])]
    Ts = [4, 8, 16, 32, 64, 128, 256, 512, 1024] + ([] if QUICK else [2048])
    for name, pts, pr in laws:
        pts = np.array(pts, float); pr = np.array(pr)
        assert abs(pr @ pts).max() < 1e-12
        Sig = (pts * pr[:, None]).T @ pts
        Sinv = np.linalg.inv(Sig)
        sd = lambda a: math.sqrt(a @ Sig @ a)
        forms = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, -1.0])]
        EfG = sum(sd(a) for a in forms) / (2 * math.sqrt(2 * math.pi))
        r, K = 2, 3
        L = max(sd(forms[0]), sd(forms[1]))
        beta3 = float(sum(p * (y @ Sinv @ y) ** 1.5 for p, y in zip(pr, pts)))
        rhobar = float(sum(sum(p * abs(a @ y) ** 3 for p, y in zip(pr, pts)) / sd(a) ** 3 for a in forms))
        nu3 = (r * (r + 2)) ** 0.75; J0 = math.sqrt(6 * r); I0 = math.sqrt(6 * r * (r + 2)) / 2
        CP = L * ((beta3 + nu3) / 3 * (J0 * (1 + 1.57 * rhobar) + 1.85 * K * I0) + 3.47 * math.sqrt(r))
        rows = []
        for T in Ts:
            n1 = np.arange(T + 1)[:, None]; n2 = np.arange(T + 1)[None, :]; n3 = T - n1 - n2
            ok = n3 >= 0; n3c = np.where(ok, n3, 0)
            lp = (gammaln(T + 1) - gammaln(n1 + 1) - gammaln(n2 + 1) - gammaln(n3c + 1)
                  + n1 * math.log(pr[0]) + n2 * math.log(pr[1]) + n3c * math.log(pr[2]))
            P = np.where(ok, np.exp(lp), 0.0)
            S1 = n1 * pts[0, 0] + n2 * pts[1, 0] + n3c * pts[2, 0]
            S2 = n1 * pts[0, 1] + n2 * pts[1, 1] + n3c * pts[2, 1]
            Ef = float((P * np.maximum(0, np.maximum(S1, S2))).sum())
            rows.append(dict(T=T, diff=Ef - math.sqrt(T) * EfG, mass=float(P.sum())))
        worst = max(abs(x["diff"]) for x in rows)
        say(f"    {name}: E f(G) = {EfG:.6f}; diff at T = {Ts[0]}, 64, {Ts[-1]}: {rows[0]['diff']:+.5f}, "
            f"{rows[4]['diff']:+.5f}, {rows[-1]['diff']:+.5f}; largest |diff| {worst:.5f}; C_P = {CP:.1f}")
        out.append(dict(law=name, points=pts.tolist(), probabilities=pr.tolist(), EfG=EfG, L=L, beta3=beta3,
                        rhobar=rhobar, C_P=CP, rows=rows, largest_abs_diff=worst, bound_holds=bool(worst <= CP)))
    return out



def tied_profile_arb(tau_num, tau_den, F_num, F_den, prec=200):
    """The weights of the family of the proposition, as balls. Returns the balls and the three ratios."""
    flint.ctx.prec = prec
    tau = arb(tau_num) / arb(tau_den); F = arb(F_num) / arb(F_den)
    h = lambda s: arb(s) * (1 + tau).sqrt() - (arb(s) * arb(s) + arb(s) * tau).sqrt()
    n = 5
    E = {t: h(n) - h(n - t) - h(t) for t in (1, 2, 3)}
    pi = {1: E[1] / (F * h(n)), 2: (h(2) + E[2] / F) / h(n), 3: (h(3) + E[3] / F) / h(n)}
    w = [pi[1], pi[2] - pi[1], pi[3] - pi[2], (1 - pi[3]) / 2, (1 - pi[3]) / 2]
    ratios = [E[t] / (h(n) * pi[t] - h(t)) for t in (1, 2, 3)]
    adm = [h(n) * pi[t] - h(t) - E[t] for t in (1, 2, 3)]
    return w, ratios, adm, F


def tied_setup(tau, F):
    n = 5
    h = lambda s: float(hval(s, tau))
    E = {t: h(n) - h(n - t) - h(t) for t in (1, 2, 3)}
    pi = {1: E[1] / (F * h(n)), 2: (h(2) + E[2] / F) / h(n), 3: (h(3) + E[3] / F) / h(n)}
    w = np.array([pi[1], pi[2] - pi[1], pi[3] - pi[2], (1 - pi[3]) / 2, (1 - pi[3]) / 2])
    coal = coalitions(n)
    sizes = coal.sum(1)
    mu_u = hval(sizes, tau)
    idx = {tuple(int(x) for x in row): k for k, row in enumerate(coal)}
    cuts = []
    for t in (1, 2, 3):
        Q = tuple(1 if i < t else 0 for i in range(n)); Qc = tuple(1 - x for x in Q)
        cuts.append((idx[Q], idx[Qc], pi[t], h(n) * pi[t] - h(t)))
    Lbar = h(n) * np.abs(w - 1 / n).sum()
    Pibar = (n - 1) * h(n) - n * h(n - 1)
    return dict(n=n, w=w, coal=coal, mu_u=mu_u, cuts=cuts, Lbar=Lbar, Pibar=Pibar, hn=h(n), F=F,
                r_inf=F * Lbar / (2 * Pibar))


def ell_matrix(S):
    """Coefficient rows of the three differentials l_Q as linear forms of the coalition values (columns of coal)."""
    m = S["coal"].shape[0]
    rows = []
    for iQ, iQc, piQ, den in S["cuts"]:
        c = np.zeros(m)
        c[-1] += 1 - S["F"] * piQ; c[iQ] += -1 + S["F"]; c[iQc] += -1
        rows.append(c / den)
    return np.array(rows)


def block_A2(S, tau):
    say("A2  the rate for market statistics: E min_j l_j(G_T) against its normal limit, three tied cuts, n = 5")
    Lm = ell_matrix(S)
    rng = np.random.default_rng([SEED, 2, 0])
    M0 = 400_000 if QUICK else 2_000_000
    acc = np.zeros((3, 3)); mean = np.zeros(3); done = 0
    covs = []
    for b in range(20):
        z = draw_positions(rng, M0 // 20, S["n"], tau)
        v, _ = market_values(z, S["coal"])
        l = (v - S["mu_u"]) @ Lm.T
        covs.append(np.cov(l.T)); mean += l.mean(0) / 20
    covs = np.array(covs); cov = covs.mean(0)
    kap_ = lambda C, i, j: math.sqrt(C[i, i] + C[j, j] - 2 * C[i, j])
    pairs = [(0, 1), (0, 2), (1, 2)]
    kb = np.array([[kap_(C, i, j) for i, j in pairs] for C in covs])
    kappa = kb.mean(0); kse = kb.std(0, ddof=1) / math.sqrt(20)
    Emin_G = -kappa.sum() / (2 * math.sqrt(2 * math.pi))
    Emin_se = math.sqrt((kse ** 2).sum()) / (2 * math.sqrt(2 * math.pi))
    say(f"    kappa_12, kappa_13, kappa_23 = {kappa[0]:.4f}, {kappa[1]:.4f}, {kappa[2]:.4f} (se {kse.max():.4f}); "
        f"E min l(G) = {Emin_G:.5f} (se {Emin_se:.5f}); means of l_j at one market {np.abs(mean).max():.1e}")
    rows = []
    plan = [(16, 200_000), (64, 100_000), (256, 50_000)] if not QUICK else [(16, 50_000), (64, 25_000)]
    for T, reps in plan:
        rng = np.random.default_rng([SEED, 2, T])
        vals = []
        chunk = max(1, 2_000_000 // T)
        left = reps
        while left > 0:
            k = min(chunk, left); left -= k
            z = draw_positions(rng, k * T, S["n"], tau)
            v, _ = market_values(z, S["coal"])
            l = ((v - S["mu_u"]) @ Lm.T).reshape(k, T, 3).sum(1) / math.sqrt(T)
            vals.append(l.min(1))
        vals = np.concatenate(vals)
        m, se = vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))
        rows.append(dict(T=T, reps=reps, seed=[SEED, 2, T], mean=float(m), se=float(se),
                         sqrtT_diff=float(math.sqrt(T) * (m - Emin_G)),
                         sqrtT_diff_se=float(math.sqrt(T) * math.sqrt(se ** 2 + Emin_se ** 2))))
        say(f"    T = {T:4d}: E min l(G_T) = {m:.5f} (se {se:.5f}); sqrt(T) (difference) = "
            f"{rows[-1]['sqrtT_diff']:+.3f} (se {rows[-1]['sqrtT_diff_se']:.3f})")
    return dict(markets_for_covariance=M0, seed_covariance=[SEED, 2, 0], kappa=kappa.tolist(), kappa_se=kse.tolist(),
                cov=cov.tolist(), Emin_G=Emin_G, Emin_G_se=Emin_se, rows=rows), cov, kappa, kse


def block_A3(S, tau, cov, kappa, kse):
    say("A3  the tied profile: n = 5, tau = 1, F = 7/10")
    out = {}
    w, ratios, adm, F = tied_profile_arb(1, 1, 7, 10)
    order = all((w[i] - w[i + 1]) > 0 for i in range(3)) and (w[3] > 0)
    notavg = all(not (wi - arb(1) / 5).contains(0) for wi in w)
    admok = all(a > 0 for a in adm)
    req = all(r.overlaps(F) and float(r.rad()) < 1e-40 for r in ratios)
    out["certified"] = dict(weights=[float(x.mid()) for x in w], weights_radius=max(float(x.rad()) for x in w),
                            strict_order_and_positive=bool(order), no_weight_equals_average=bool(notavg),
                            cuts_admissible=bool(admok), three_ratios_equal_F_within_1e_40=bool(req),
                            precision_bits=200)
    say(f"    certified: w = {[round(float(x.mid()), 5) for x in w]}; strict order and positive {order}; "
        f"no weight is the average {notavg}; three cuts admissible {admok}; ratios enclose 7/10 {req}")
    p = S["mu_u"][-1] * S["w"]
    Flp = lp_budget(S["mu_u"], p, S["coal"])
    out["limit_budget_lp"] = Flp
    say(f"    computed: budget of the limit game by its linear program {Flp:.10f} (F = 0.7)")
    Lm = ell_matrix(S)
    rng = np.random.default_rng([SEED, 3, 1])
    dirs = []
    for _ in range(40 if QUICK else 150):
        d = rng.standard_normal(S["coal"].shape[0]); d /= np.abs(d).max()
        d[S["coal"].sum(1) == 1] = 0.0
        dirs.append(d)
    loc = []
    for eps in (1e-3, 3e-4, 1e-4, 3e-5):
        worst = 0.0; nmin = np.zeros(3, int)
        for d in dirs:
            u = S["mu_u"] + eps * d
            Fx = lp_budget(u, u[-1] * S["w"], S["coal"])
            lin = Lm @ d
            nmin[int(np.argmin(lin))] += 1
            worst = max(worst, abs(Fx - S["F"] - eps * lin.min()) / eps ** 2)
        loc.append(dict(eps=eps, directions=len(dirs), worst_error_over_eps2=worst, binding_counts=nmin.tolist()))
        say(f"    computed: eps = {eps:.0e}: largest |Phi(mu + eps d) - F - eps min_j l_j(d)|/eps^2 = {worst:.2f}; "
            f"which cut is smallest: {nmin.tolist()}")
    out["local_form"] = dict(seed=[SEED, 3, 1], rows=loc)
    rng = np.random.default_rng([SEED, 3, 2])
    Ccho = np.linalg.cholesky(cov + 1e-15 * np.eye(3))
    g = rng.standard_normal((2_000_000, 3)) @ Ccho.T
    mmc = (-g.min(1)).mean(); mse = (-g.min(1)).std(ddof=1) / math.sqrt(len(g))
    closed = kappa.sum() / (2 * math.sqrt(2 * math.pi))
    out["closed_form_three"] = dict(seed=[SEED, 3, 2], draws=2_000_000, simulated=float(mmc), se=float(mse),
                                    closed_form=float(closed))
    say(f"    estimated: E[-min of three normal forms] simulated {mmc:.5f} (se {mse:.5f}), closed form {closed:.5f}")
    tie = S["Lbar"] / (2 * S["Pibar"]) * closed
    tie_se = S["Lbar"] / (2 * S["Pibar"]) * math.sqrt((kse ** 2).sum()) / (2 * math.sqrt(2 * math.pi))
    out["b_inf"] = dict(value=float(tie), se=float(tie_se), r_inf=float(S["r_inf"]), Lbar=float(S["Lbar"]),
                        Pibar=float(S["Pibar"]))
    say(f"    b_inf(w) = {tie:.4f} (se {tie_se:.4f}); r_inf = {S['r_inf']:.5f}")
    n = S["n"]; coal = S["coal"]; W = S["w"].sum()
    rowsg = []
    plan = [(1000, 2000), (4000, 2000), (16000, 1500)] if not QUICK else [(1000, 300), (4000, 300)]
    for T, games in plan:
        rng = np.random.default_rng([SEED, 3, 3, T])
        a = np.empty(games); c = np.empty(games); bad = 0
        for gi in range(games):
            z = draw_positions(rng, T, n, tau)
            v, xi = market_values(z, coal)
            u = v.sum(0); xs = xi.sum(0)
            p = u[-1] * S["w"] / W
            Fx = lp_budget(u, p, coal)
            if not np.isfinite(Fx):
                bad += 1; a[gi] = np.nan; c[gi] = np.nan; continue
            Lx = np.abs(p - xs).sum()
            Pi = (n - 1) * u[-1] - sum(u[k] for k in range(len(u)) if coal[k].sum() == n - 1)
            r = Fx * Lx / (2 * Pi)
            d = u / T - S["mu_u"]; dy = xs / T - S["hn"] / n
            lin = Lm @ d
            e = d[-1] * S["w"] / W - dy
            sgn = np.sign(S["w"] / W - 1 / n)
            Lp = (sgn * e).sum()
            Pd = (n - 1) * d[-1] - sum(d[k] for k in range(len(d)) if coal[k].sum() == n - 1)
            Rp = (S["Lbar"] * lin.min() + S["F"] * Lp) / (2 * S["Pibar"]) - S["r_inf"] * Pd / S["Pibar"]
            a[gi] = math.sqrt(T) * (r - S["r_inf"])
            c[gi] = math.sqrt(T) * (r - S["r_inf"] - Rp)
        ok = np.isfinite(a)
        m1 = a[ok].mean(); s1 = a[ok].std(ddof=1) / math.sqrt(ok.sum())
        m2 = c[ok].mean(); s2 = c[ok].std(ddof=1) / math.sqrt(ok.sum())
        rowsg.append(dict(T=T, games=games, failed=bad, seed=[SEED, 3, 3, T], sqrtT_mean_r_minus_rinf=float(m1),
                          se=float(s1), sqrtT_mean_r_minus_first_order=float(m2), se_first_order=float(s2),
                          T_mean_r_minus_first_order=float(math.sqrt(T) * m2),
                          T_se=float(math.sqrt(T) * s2)))
        say(f"    estimated: T = {T:5d}, {games} games: sqrt(T) E(r - r_inf) = {m1:+.4f} (se {s1:.4f}) against "
            f"-b_inf = {-tie:+.4f}; sqrt(T) E(r - r_inf - R'(d)) = {m2:+.4f} (se {s2:.4f}), times sqrt(T): "
            f"{math.sqrt(T) * m2:+.2f} (se {math.sqrt(T) * s2:.2f})")
    out["games"] = rowsg
    return out



def counts_window(n, q, width):
    """Count vectors whose first m - 1 classes lie within `width` standard deviations of their means."""
    m = len(q)
    rng_ = []
    for qi in q[:-1]:
        sd = math.sqrt(n * qi * (1 - qi))
        rng_.append(np.arange(max(0, int(math.floor(n * qi - width * sd))), min(n, int(math.ceil(n * qi + width * sd))) + 1))
    grids = np.meshgrid(*rng_, indexing="ij")
    C = np.stack([g.ravel() for g in grids], 1)
    last = n - C.sum(1)
    ok = last >= 0
    return np.hstack([C[ok], last[ok][:, None]])


def log_multinomial(C, q):
    n = C.sum(1)
    return gammaln(n + 1) - gammaln(C + 1).sum(1) + (C * np.log(np.asarray(q))[None, :]).sum(1)


def cut_ratios(C, lv, tau):
    """n (1 - rho_U) for every upper set (ends of classes) and count vectors C; -inf where the cut is not admissible."""
    C = np.asarray(C, float); lv = np.asarray(lv, float)
    n = C.sum(1); beta = math.sqrt(1 + tau) - 1
    W = C @ lv; wbar = W / n
    mad = (C * np.abs(lv[None, :] - wbar[:, None])).sum(1) / (n * wbar)
    hn = beta * n - tau / 2 + kap(n, tau)
    g = lambda s: np.sqrt(1 + tau / s)
    Pi = tau / (g(n - 1) + g(n))
    tc = np.cumsum(C, 1); Wc = np.cumsum(C * lv[None, :], 1)
    out = []
    for j in range(len(lv) - 1):
        t = tc[:, j]; ok = (t > 0) & (t < n); tt = np.where(ok, t, 1)
        pi = Wc[:, j] / W
        E = tau / 2 + kap(n, tau) - kap(tt, tau) - kap(n - tt, tau)
        D = beta * n * (pi - tt / n) + (tau / 2) * (1 - pi) + kap(n, tau) * pi - kap(tt, tau)
        adm = ok & (D > E)
        rho = np.where(adm, E / np.where(adm, D, 1), np.inf) * hn * mad / (2 * Pi)
        out.append(n * (1 - rho))
    return np.array(out).T, hn * mad / (2 * Pi)


def n_one_minus_r(C, lv, tau):
    with np.errstate(invalid="ignore"):
        R, scale = cut_ratios(C, lv, tau)
    n = np.asarray(C, float).sum(1)
    best = R.max(1)
    val = np.maximum(best, n * (1 - scale))
    val = np.where((np.asarray(C) > 0).sum(1) <= 1, n, val)
    return val


def predicted(lv, q, tau, eta):
    """Limit (d_A + d_B)/2 and the coefficient K_Q for a law with a level at its mean; levels in decreasing order."""
    lv = np.asarray(lv, float); q = np.asarray(q, float)
    beta = math.sqrt(1 + tau) - 1
    mQ = float(q @ lv); j0 = int(np.argmin(np.abs(lv - mQ))); assert abs(lv[j0] - mQ) < 1e-12
    sig = math.sqrt(float(q @ (lv - mQ) ** 2)); sk = float(q @ (lv - mQ) ** 3) / sig ** 3

    def dX(s, with_atom):
        s = np.asarray(s, float)
        cls = (lv > mQ + 1e-12) | ((np.abs(lv - mQ) < 1e-12) & with_atom)
        rho = s[cls].sum(); pi = (s[cls] * lv[cls]).sum() / (s @ lv); G = pi - rho
        return (tau / 4) * (1 / rho + 1 / (1 - rho) - 1) + tau / (2 * beta) - tau / 2 + tau * (1 - pi) / (2 * beta * G)

    dA, dB = dX(q, False), dX(q, True)
    Delta = dA - dB
    GQ = float(q @ np.abs(lv - mQ)) / (2 * mQ)
    chi = q[j0] / (mQ * GQ)
    v = q * (lv - mQ)
    e = 1e-6
    Dv = ((dX(q + e * v, False) - dX(q + e * v, True)) - (dX(q - e * v, False) - dX(q - e * v, True))) / (2 * e)
    lat = abs(Delta) / 2 + sum(max(abs(Delta) - chi * N * eta, 0.0) for N in range(1, 100000))
    KQ = eta * F0 / sig * lat + sk * F0 / 6 * (dB - dA) + F0 / sig * Dv
    return dict(limit=(dA + dB) / 2, K_Q=KQ, d_A=dA, d_B=dB, sigma=sig, skewness=sk, chi=chi, eta=eta)


def counts_share_window(n, q, width):
    """Count vectors whose first m - 1 class shares lie within `width` of their probabilities, the last one too."""
    rng_ = [np.arange(max(0, int(math.ceil(n * (qi - width)))), min(n, int(math.floor(n * (qi + width)))) + 1)
            for qi in q[:-1]]
    grids = np.meshgrid(*rng_, indexing="ij")
    C = np.stack([g.ravel() for g in grids], 1)
    last = n - C.sum(1)
    ok = (last >= n * (q[-1] - width)) & (last <= n * (q[-1] + width))
    return np.hstack([C[ok], last[ok][:, None]])


def block_A4():
    say("A4  no third competing cut in the limit constant (class shares within 0.04 of their probabilities)")
    out = []
    laws = [([4, 3, 2, 1], [0.1, 0.2, 0.3, 0.4], 2, (100, 200, 400, 800)),
            ([5, 4, 3, 2, 1], [0.15, 0.2, 0.3, 0.2, 0.15], 3, (100, 200, 400))]
    for lv, q, mean, ns in laws:
        assert abs(np.dot(lv, q) - mean) < 1e-12
        jA = max(j for j, l in enumerate(lv) if l > mean)
        for tau in (1 / 16, 1.0):
            rows = []
            for n in ns:
                C = counts_share_window(n, q, 0.04)
                with np.errstate(invalid="ignore"):
                    R, _ = cut_ratios(C, lv, tau)
                two = np.maximum(R[:, jA], R[:, jA + 1])
                others = np.delete(R, [jA, jA + 1], axis=1).max(1)
                gap = (two - others) / n
                rows.append(dict(levels=lv, shares=q, tau=tau, n=n, profiles=int(len(C)),
                                 smallest_gap_over_n=float(gap.min()),
                                 profiles_where_a_third_cut_binds=int((gap <= 0).sum())))
            out.extend(rows)
            if len(lv) == 5:
                wide = []
                for n in (100, 200):
                    C = counts_window(n, q, 4.0)
                    with np.errstate(invalid="ignore"):
                        R, _ = cut_ratios(C, lv, tau)
                    two = np.maximum(R[:, jA], R[:, jA + 1])
                    others = np.delete(R, [jA, jA + 1], axis=1).max(1)
                    P = np.exp(log_multinomial(C, q))
                    wide.append(dict(levels=lv, shares=q, tau=tau, n=n, window="four standard deviations",
                                     profiles=int(len(C)), profiles_where_a_third_cut_binds=int((two <= others).sum()),
                                     probability_of_these_profiles=float(P[two <= others].sum())))
                out.extend(wide)
                say(f"    levels {lv}, tau = {tau:.4f}, wider set (four standard deviations), n = 100, 200: profiles "
                    "where a third cut binds: " + ", ".join(f"{x['profiles_where_a_third_cut_binds']} of {x['profiles']}"
                                                            f" (probability {x['probability_of_these_profiles']:.1e})"
                                                            for x in wide))
            say(f"    levels {lv}, tau = {tau:.4f}, n = {list(ns)}: smallest (better of the two - best other upper "
                "set)/n = " + ", ".join(f"{x['smallest_gap_over_n']:.4f}" for x in rows)
                + "; profiles where a third cut binds: "
                + ", ".join(str(x['profiles_where_a_third_cut_binds']) for x in rows))
    return out


def block_B3():
    say("B3  n g(n) with a level at the mean: exact sums, limit, K_Q, and n times the remainder")
    out = []
    laws = [("{3,2,1} equal shares", [3, 2, 1], [1 / 3, 1 / 3, 1 / 3], 1.0, [100, 400, 1600, 6400]),
            ("{4,2,1}, P(4) = P(2) = 1/4", [4, 2, 1], [0.25, 0.25, 0.5], 1.0, [100, 400, 1600, 6400]),
            ("{5,3,1}, shares 0.3, 0.4, 0.3 (span 2)", [5, 3, 1], [0.3, 0.4, 0.3], 2.0, [100, 400, 1600, 6400]),
            ("{4,3,2,1}, shares 0.1, 0.2, 0.3, 0.4", [4, 3, 2, 1], [0.1, 0.2, 0.3, 0.4], 1.0, [100, 200, 400, 800])]
    if QUICK:
        laws = [(a, b, c, d, e[:3]) for a, b, c, d, e in laws]
    for name, lv, q, eta, ns in laws:
        for tau in (1 / 16, 1.0):
            pr = predicted(lv, q, tau, eta)
            rows = []
            for n in ns:
                C = counts_window(n, q, 9.0)
                P = np.exp(log_multinomial(C, q))
                val = float((P * n_one_minus_r(C, lv, tau)).sum())
                mass = float(P.sum())
                rows.append(dict(n=n, n_g=val, mass_kept=mass,
                                 n_times_remainder=n * (val - pr["limit"] - pr["K_Q"] / math.sqrt(n)),
                                 sqrt_n_times_first_remainder=math.sqrt(n) * (val - pr["limit"])))
            out.append(dict(law=name, levels=lv, shares=q, tau=tau, **pr, rows=rows))
            say(f"    {name}, tau = {tau:.4f}: limit {pr['limit']:.6f}, K_Q = {pr['K_Q']:+.5f}; n (n g(n) - limit - "
                f"K_Q n^-1/2) at n = {ns}: " + ", ".join(f"{x['n_times_remainder']:+.3f}" for x in rows))
    return out



def pmf_power(values, probs, n):
    """Exact law of the sum of n copies of an integer variable (values, probs), by repeated convolution."""
    lo = min(values); width = max(values) - lo
    base = np.zeros(width + 1);
    for v_, p_ in zip(values, probs):
        base[v_ - lo] += p_
    res = np.array([1.0]); cur = base.copy(); k = n
    while k:
        if k & 1:
            res = np.convolve(res, cur)
        k >>= 1
        if k:
            cur = np.convolve(cur, cur)
    return res, lo * n


def block_B1():
    say("B1  a lattice sum near the origin: scaled remainders (bounded if the lemma holds)")
    out = []
    laws = [("{3,2,1} equal", [1, 0, -1], [1 / 3, 1 / 3, 1 / 3], 1), ("{4,2,1} skewed", [2, 0, -1], [0.25, 0.25, 0.5], 1),
            ("{5,3,1} span 2", [1, 0, -1], [0.3, 0.4, 0.3], 2)]
    ns = [100, 400, 1600, 6400] + ([] if QUICK else [25600])
    for name, vals, pr, eta in laws:
        vals_ = np.array(vals, float) * eta; pr_ = np.array(pr)
        sig = math.sqrt(float(pr_ @ vals_ ** 2)); sk = float(pr_ @ vals_ ** 3) / sig ** 3
        rows = []
        for n in ns:
            pmf, off = pmf_power(vals, pr, n)
            at = lambda N: float(pmf[N - off]) if 0 <= N - off < len(pmf) else 0.0
            main = eta * F0 / (sig * math.sqrt(n))
            loc = {N: n ** 1.5 * (at(N) - main) for N in (-3, -1, 0, 1, 3)}
            neg = float(pmf[: -off].sum()); pos = float(pmf[-off + 1:].sum())
            sgn = n ** 1.5 * (neg - pos - sk * F0 / (3 * math.sqrt(n)))
            rows.append(dict(n=n, scaled_local_remainder=loc, scaled_sign_remainder=sgn))
        out.append(dict(law=name, values_over_eta=vals, probabilities=pr, eta=eta, sigma=sig, skewness=sk, rows=rows))
        say(f"    {name}: n^(3/2)(Pr(S = 0) - eta f_0/(sigma sqrt n)) = "
            + ", ".join(f"{x['scaled_local_remainder'][0]:+.4f}" for x in rows)
            + "; n^(3/2)(Pr(S<0) - Pr(S>0) - sk f_0/(3 sqrt n)) = "
            + ", ".join(f"{x['scaled_sign_remainder']:+.4f}" for x in rows))
    return out


def block_B2():
    say("B2  the class shares near S = 0: exact multinomial sums (bounded if the lemma holds)")
    out = []
    laws = [("{3,2,1} equal", [3, 2, 1], [1 / 3, 1 / 3, 1 / 3], 1.0), ("{4,2,1} skewed", [4, 2, 1], [0.25, 0.25, 0.5], 1.0)]
    ns = [100, 400, 1600] + ([] if QUICK else [6400])
    for name, lv, q, eta in laws:
        lv_ = np.array(lv, float); q_ = np.array(q); mQ = float(q_ @ lv_)
        sig = math.sqrt(float(q_ @ (lv_ - mQ) ** 2)); v = q_ * (lv_ - mQ)
        rows = []
        for n in ns:
            C = counts_window(n, q, 10.0)
            P = np.exp(log_multinomial(C, q))
            S = np.rint((C @ (lv_ - mQ)) / eta).astype(int)
            dev = C / n - q_[None, :]
            sq = (dev ** 2).sum(1)
            r = dict(n=n)
            for N in (0, -1, 2):
                sel = S == N
                r[f"n32_E_sq_dev_S={N}"] = float(n ** 1.5 * (P[sel] * sq[sel]).sum())
                r[f"n_E_abs_dev_S={N}"] = float(n * (P[sel] * np.sqrt(sq[sel])).sum())
                r[f"n32_abs_E_dev_S={N}"] = float(n ** 1.5 * np.abs((P[sel, None] * dev[sel]).sum(0)).max())
            neg = S < 0
            r["n32_E_dev_S<0_plus_main"] = float(n ** 1.5 * np.abs((P[neg, None] * dev[neg]).sum(0)
                                                                 + F0 / (sig * math.sqrt(n)) * v).max())
            rows.append(r)
        out.append(dict(law=name, levels=lv, shares=q, rows=rows))
        say(f"    {name}: n^(3/2) E[|s-q|^2; S=0] = " + ", ".join(f"{x['n32_E_sq_dev_S=0']:.4f}" for x in rows)
            + "; n E[|s-q|; S=0] = " + ", ".join(f"{x['n_E_abs_dev_S=0']:.4f}" for x in rows)
            + "; n^(3/2) |E[s-q; S<0] + f_0 v/(sigma sqrt n)| = "
            + ", ".join(f"{x['n32_E_dev_S<0_plus_main']:.4f}" for x in rows))
    return out



def minimal_balanced(n):
    """All minimal balanced collections on n members: (list of coalitions as bit masks, weights as Fractions)."""
    proper = list(range(1, 2 ** n - 1))
    found = []
    for k in range(2, n + 1):
        for fam in itertools.combinations(proper, k):
            A = [[Fraction((S >> i) & 1) for S in fam] + [Fraction(1)] for i in range(n)]
            rank = 0; piv = []
            for col in range(k):
                pr_ = next((r for r in range(rank, n) if A[r][col] != 0), None)
                if pr_ is None:
                    break
                A[rank], A[pr_] = A[pr_], A[rank]
                pv = A[rank][col]
                A[rank] = [x / pv for x in A[rank]]
                for r in range(n):
                    if r != rank and A[r][col] != 0:
                        f = A[r][col]; A[r] = [x - f * y for x, y in zip(A[r], A[rank])]
                piv.append(col); rank += 1
            if rank < k:
                continue
            if any(A[r][k] != 0 for r in range(rank, n)):
                continue
            lam = [A[i][k] for i in range(k)]
            if all(l > 0 for l in lam):
                found.append((fam, lam))
    return found


def block_C1():
    say("C1  certified constants, n = 4, weights (2, 1, 1, 1), tau = 1")
    flint.ctx.prec = 200
    n = 4; tau = arb(1); wts = [arb(2), arb(1), arb(1), arb(1)]; W = arb(5)
    sq2pi = (2 * arb.pi()).sqrt()
    h = lambda s: (arb(s) * (1 + tau).sqrt() - (arb(s) * arb(s) + arb(s) * tau).sqrt()) / sq2pi if s > 0 else arb(0)
    mbc = minimal_balanced(n)
    size = lambda S: bin(S).count("1")
    wS = lambda S: sum((wts[i] for i in range(n) if (S >> i) & 1), arb(0))
    pbar = lambda S: h(n) * wS(S) / W
    Q = 1
    Qc = (2 ** n - 1) ^ Q
    eQ = h(n) - h(1) - h(n - 1)
    mQ = pbar(Q) - h(1)
    mQp = h(n - 1) - pbar(Qc)
    Finf = eQ / mQ
    Lbar = h(n) * sum((abs(wi / W - arb(1) / n) for wi in wts), arb(0))
    Pibar = (n - 1) * h(n) - n * h(n - 1)
    rinf = Finf * Lbar / (2 * Pibar)
    cmin = min((h(n) * abs(wi / W - arb(1) / n) for wi in wts), key=lambda x: float(x.mid()))
    gaps = []
    for fam, lam in mbc:
        E = h(n) - sum((arb(l.numerator) / l.denominator * h(size(S)) for S, l in zip(fam, lam)), arb(0))
        D = arb(0)
        for S, l in zip(fam, lam):
            x = pbar(S) - h(size(S))
            if x > 0:
                D += arb(l.numerator) / l.denominator * x
            elif not (x < 0):
                raise RuntimeError("sign of an excess claim not decided")
        g = E - Finf * D
        gaps.append((set(fam) == {Q, Qc}, g, fam, lam))
    cut_gap = [g for is_cut, g, _, _ in gaps if is_cut]
    others = [(g, fam, lam) for is_cut, g, fam, lam in gaps if not is_cut]
    assert len(cut_gap) == 1 and cut_gap[0].contains(0)
    assert all(g > 0 for g, _, _ in others)
    gstar, gfam, glam = min(others, key=lambda t: float(t[0].mid()))
    gstar_lower = min((g.lower() for g, _, _ in others), key=float)
    sharp = []
    for g, fam, lam in others:
        Lam = sum((arb(l.numerator) / l.denominator for l in lam), arb(0))
        D = arb(0)
        for S, l in zip(fam, lam):
            x = pbar(S) - h(size(S))
            if x > 0:
                D += arb(l.numerator) / l.denominator * x
        sharp.append(g / ((1 + Lam) * (arb(7) / 2 + Finf) + 10 * D / mQ))
    sharp_gap_term = min(sharp, key=lambda x: float(x.mid()))
    terms = dict(mQ_over_4=mQ / 4, mQprime_over_4=mQp / 4, eQ_over_6=eQ / 6, cmin_over_4=cmin / 4,
                 Lbar_over_2n_plus_2=Lbar / (2 * (n + 1)), Pibar_over_4n_minus_2=Pibar / (2 * (2 * n - 1)),
                 gap_term=gstar / (arb(9) / 2 * (n + 1) + 10 * h(n) / mQ))
    epsR = min(terms.values(), key=lambda x: float(x.mid()))
    for x in terms.values():
        assert (x > epsR) or x is epsR
    terms_sharp = dict(terms); terms_sharp["gap_term"] = sharp_gap_term
    epsS = min(terms_sharp.values(), key=lambda x: float(x.mid()))
    for x in terms_sharp.values():
        assert (x > epsS) or x is epsS
    mom = {3: 2 * (2 / arb.pi()).sqrt(), 4: arb(3), 8: arb(105)}
    Bp = {p: 2 * arb(n) ** p * (1 + tau) ** (arb(p) / 2) * mom[p] for p in (3, 4, 8)}
    l1 = dict(E=arb(3) / eQ, J=arb(n + 1) / Lbar, D=(1 + wS(Q) / W) / mQ, P=arb(2 * n - 1) / Pibar)
    mu3 = max((v ** 3 * Bp[3] for v in l1.values()), key=lambda x: float(x.mid()))
    mu4 = sum((v ** 4 * Bp[4] for v in l1.values()), arb(0))
    mu8 = sum((v ** 8 * Bp[8] for v in l1.values()), arb(0))
    mdim = 2 ** n - 1 + n
    M8 = mdim * Bp[8]
    Ar = rinf * (12 * mu3 + 120 * mu4)
    a = 715 * mu8; b = 715 * M8 / epsR ** 8
    Br = b + rinf * (4 * a ** (arb(1) / 8) * b ** (arb(7) / 8) + 8 * a ** (arb(1) / 4) * b ** (arb(3) / 4)
                     + 12 * a ** (arb(3) / 8) * b ** (arb(5) / 8))
    T0 = (Br / Ar).sqrt()
    bS = 715 * M8 / epsS ** 8
    BrS = bS + rinf * (4 * a ** (arb(1) / 8) * bS ** (arb(7) / 8) + 8 * a ** (arb(1) / 4) * bS ** (arb(3) / 4)
                       + 12 * a ** (arb(3) / 8) * bS ** (arb(5) / 8))
    T0S = (BrS / Ar).sqrt()
    B4 = 6 * arb(n) ** 4 * (1 + tau) ** 2
    K0 = arb(2) ** (arb(n + 2) / 2) * B4.sqrt() * (arb(1) / 16 + tau / (16 * n)).exp()
    assert epsS < K0 / (4 * n)
    cexp = 5 * epsS ** 2 / (16 * K0)
    amax = a if a > 1 else arb(1)
    pref = (1 + 24 * rinf * amax ** (arb(3) / 8)) * arb(2 * mdim) ** (arb(5) / 8)
    Tf = 1.0 / float(cexp.mid())
    for _ in range(60):
        Tf = math.log(float(pref.mid()) * Tf ** 2 / float(Ar.mid())) / float(cexp.mid())
    T1 = arb(float(f"{1.01 * Tf:.2e}"))
    assert pref * (-cexp * T1).exp() * T1 ** 2 < Ar
    assert T1 > 2 / cexp
    assert 2 * mdim * (-T1 * epsS ** 2 / (2 * K0)).exp() < 1
    f = lambda x: float(x.mid())
    rec = dict(n=n, weights=[2, 1, 1, 1], tau=1, precision_bits=200, minimal_balanced_collections=len(mbc),
               F_inf=f(Finf), r_inf=f(rinf), h_n=f(h(n)), Lbar=f(Lbar), Pibar=f(Pibar), e_Q=f(eQ), m_Q=f(mQ),
               m_Q_prime=f(mQp), c_min=f(cmin), gamma_star=f(gstar), gamma_star_lower_bound=float(gstar_lower),
               gamma_star_attained_by=dict(coalitions=[[i + 1 for i in range(n) if (S >> i) & 1] for S in gfam],
                                           weights=[str(l) for l in glam]),
               radius_terms={k: f(v) for k, v in terms.items()}, eps_gap=f(sharp_gap_term), eps_C_from_gamma_star=f(epsR),
               crude_bounds=dict(mu3_star=f(mu3), mu4=f(mu4), mu8=f(mu8), M8=f(M8)),
               A_r_upper=f(Ar), B_r_upper=f(Br), T0_upper=f(T0),
               eps_C=f(epsS), B_r_upper_with_eps_C=f(BrS), T0_upper_with_eps_C=f(T0S), K_0=f(K0), T_1=f(T1),
               largest_relative_radius_of_a_printed_ball=max(float(x.rad()) / abs(f(x)) for x in
                                                             (Finf, rinf, gstar, epsR, epsS, Ar, Br, T0, BrS, T0S, K0)))
    say(f"    {len(mbc)} minimal balanced collections; F_inf = {f(Finf):.6f}, r_inf = {f(rinf):.6f}; margins m_Q = "
        f"{f(mQ):.5f}, m_Q' = {f(mQp):.5f}, e_Q = {f(eQ):.5f}, c_min = {f(cmin):.5f}, Lbar = {f(Lbar):.5f}, Pibar = "
        f"{f(Pibar):.5f}")
    say(f"    gamma_* = {f(gstar):.6f} (collection {rec['gamma_star_attained_by']}); eps_gap = "
        f"{f(sharp_gap_term):.3e}; eps_C = {f(epsS):.3e} (with gamma_* in place of eps_gap: {f(epsR):.3e})")
    say(f"    crude certified bounds: A_r <= {f(Ar):.3e}, B_r <= {f(BrS):.3e}, T_0 <= {f(T0S):.3e} (with gamma_*: "
        f"B_r <= {f(Br):.3e}, T_0 <= {f(T0):.3e})")
    say(f"    exponential bound: K_0 = {f(K0):.1f}; the exponential part is below A_r/T^2 from T_1 = {f(T1):.2e} on; "
        f"largest relative radius of a printed ball {rec['largest_relative_radius_of_a_printed_ball']:.1e}")
    return rec, dict(Finf=f(Finf), epsR=f(epsS), rinf=f(rinf), eQ=f(eQ), mQ=f(mQ), Lbar=f(Lbar), Pibar=f(Pibar),
                     gstar=f(gstar))


def block_C2(c1):
    say("C2  the same profile: the radius tested with the linear program; moments estimated")
    n = 4; tau = 1.0; w = np.array([2.0, 1, 1, 1]); W = w.sum()
    coal = coalitions(n); sizes = coal.sum(1); mu_u = hval(sizes, tau)
    iQ = 0; iQc = int(np.where((coal == np.array([0, 1, 1, 1])).all(1))[0][0])
    assert (coal[iQ] == np.array([1, 0, 0, 0])).all()
    out = {}
    rng = np.random.default_rng([SEED, 5, 1])
    rows = []
    for mult in (1.0, 10.0, 100.0, 1000.0):
        eps = c1["epsR"] * mult; worst = 0.0; fails = 0
        for _ in range(60 if QUICK else 200):
            d = rng.choice([-1.0, 1.0], size=len(mu_u)) * eps
            d[sizes == 1] = 0.0
            u = mu_u + d
            Fx = lp_budget(u, u[-1] * w / W, coal)
            rho = (u[-1] - u[iQ] - u[iQc]) / (u[-1] * w[0] / W - u[iQ])
            err = abs(Fx - rho)
            worst = max(worst, err); fails += err > 1e-7
        rows.append(dict(radius_over_eps_C=mult, largest_abs_difference=worst, points_where_the_form_fails=int(fails)))
        say(f"    computed: |d|_inf = {mult:g} eps_C: largest |budget by linear program - E_Q/D_Q| = {worst:.2e}; "
            f"points where the closed form fails: {fails}")
    out["radius_test"] = dict(seed=[SEED, 5, 1], rows=rows)
    rng = np.random.default_rng([SEED, 5, 2])
    M = 400_000 if QUICK else 2_000_000
    nb = 20
    est = []
    for b in range(nb):
        z = draw_positions(rng, M // nb, n, tau)
        v, xi = market_values(z, coal)
        dv = v - mu_u; dxi = xi - mu_u[-1] / n
        E = (dv[:, -1] - dv[:, iQ] - dv[:, iQc]) / c1["eQ"]
        D = (dv[:, -1] * w[0] / W - dv[:, iQ]) / c1["mQ"]
        sgn = np.sign(w / W - 1 / n)
        J = ((dv[:, -1:] * w[None, :] / W - dxi) * sgn[None, :]).sum(1) / c1["Lbar"]
        Pd = ((n - 1) * dv[:, -1] - dv[:, sizes == n - 1].sum(1)) / c1["Pibar"]
        forms = np.stack([E, J, D, Pd], 1)
        mu3 = (np.abs(forms) ** 3).mean(0).max(); mu4 = (forms ** 4).mean(0).sum(); mu8 = (forms ** 8).mean(0).sum()
        M8 = (dv ** 8).mean(0).sum() + (dxi ** 8).mean(0).sum()
        cov = np.cov(forms.T)
        cr = c1["rinf"] * (cov[2, 2] + cov[3, 3] + cov[0, 1] - cov[0, 2] - cov[0, 3] - cov[1, 2] - cov[1, 3] + cov[2, 3])
        est.append([mu3, mu4, mu8, M8, cr])
    est = np.array(est); m = est.mean(0); se = est.std(0, ddof=1) / math.sqrt(nb)
    mu3, mu4, mu8, M8, cr = m
    Ar = c1["rinf"] * (12 * mu3 + 120 * mu4)
    a = 715 * mu8; b = 715 * M8 / c1["epsR"] ** 8
    Br = b + c1["rinf"] * (4 * a ** 0.125 * b ** 0.875 + 8 * a ** 0.25 * b ** 0.75 + 12 * a ** 0.375 * b ** 0.625)
    out["moments"] = dict(seed=[SEED, 5, 2], markets=M, batches=nb, mu3_star=float(mu3), mu3_star_se=float(se[0]),
                          mu4=float(mu4), mu4_se=float(se[1]), mu8=float(mu8), mu8_se=float(se[2]), M8=float(M8),
                          M8_se=float(se[3]), c_r=float(cr), c_r_se=float(se[4]), A_r=float(Ar), B_r=float(Br),
                          T0=float(math.sqrt(Br / Ar)))
    say(f"    estimated ({M} markets): mu_3* = {mu3:.3f}, mu_4 = {mu4:.2f} (se {se[1]:.2f}), mu_8 = {mu8:.3e} "
        f"(se {se[2]:.1e}), M_8 = {M8:.3e}; c_r = {cr:+.4f} (se {se[4]:.4f})")
    say(f"    with these moments: A_r = {Ar:.3e}, B_r = {Br:.3e}, T_0 = {math.sqrt(Br / Ar):.3e}")
    return out


def main():
    t0 = time.time()
    rec = dict(script="exactness_ties_constants_checks.py", version=VERSION, master_seed=SEED, quick=QUICK,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               python_flint=flint.__version__)
    rec["A1"] = block_A1()
    tau = 1.0
    S = tied_setup(tau, 0.7)
    rec["A2"], cov, kappa, kse = block_A2(S, tau)
    rec["A3"] = block_A3(S, tau, cov, kappa, kse)
    rec["A4"] = block_A4()
    rec["B1"] = block_B1()
    rec["B2"] = block_B2()
    rec["B3"] = block_B3()
    rec["C1"], c1 = block_C1()
    rec["C2"] = block_C2(c1)
    rec["seconds"] = round(time.time() - t0, 1)
    say(f"done in {rec['seconds']} s")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    with open(OUTDIR / "checks.json", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    with open(OUTDIR / "console-checks.txt", "w", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
