r"""approach_common.py: Shared functions: the law of approach at fixed membership.

The model is that of Lemma 133 (lem:fixedn): n members of one
type, positions z_it = a_t + eps_it with standard normal shocks a_t and normal noises eps_it of variance tau, all
independent, price gap one, no storage, needs weights w, target p = V w/W, market split x*.

What is here (no computation runs at import):
  h, limit_case           the limit game and the quantities of the theorem: F_inf by Proposition 58(a) (prop:gnw(a)) (a minimum
                          over all group sizes), the cuts that attain it, the kinks of L, r_inf;
  market_draws, coords    seeded markets and, per market, the coordinates the first-order terms need: the matched
                          units of N, of every N minus i, of each named group, and the market split;
  Derivative              the directional derivatives of the note's Theorem 1, evaluated on rows of deviations;
  kink_sd, b_equal_weights the first-order term of equal weights, by quadrature and by Monte Carlo;
  separation_profile      the competitors of the binding cut among two-group cuts, with gaps and noise;
  group_table, sim_means  all 2^n group values of T simulated markets, averaged (for small n);
  budget_lp               the budget of a game given by all its group values (lib.game_small.needs_budget, HiGHS);
  record helpers          SHA-256, versions, UTC time.

Seeds: every random stream is numpy.random.default_rng([MASTER, tag, ...]) with MASTER = 20261116. The tags are listed
in each script's docstring. Truth sources: closed forms (h, F_inf, r_inf), a linear program (the budget of a realized
game), Monte Carlo (covariances and simulated games).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
REPO = PAPER.parent
RESULTS = PAPER / "results"
RECORD = RESULTS / "fixed-n-approach"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MASTER = 20261116
SQRT2PI = math.sqrt(2.0 * math.pi)


def h(s, tau):
    """Expected matched units per market of a group of s members, Lemma 134(a) (lem:gn(a))."""
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / SQRT2PI


def limit_case(w, tau, tol=1e-11):
    """The limit quantities for needs weights w (any order) and noise variance tau.

    F_inf is computed by Proposition 58(a) (prop:gnw(a)): the minimum, over t = 1..n-1 with P_t > h(n) - h(n-t), of
    (h(n) - h(n-t) - h(t)) / (P_t - h(t)), where P_t = h(n) W_t / W and W_t is the sum of the t largest weights.
    Returned: a dict with the weights sorted in decreasing order ("w"), F_inf, the sizes t that attain it within tol
    ("active"), whether each of them ends a class of equal weights ("active_is_upper"), the sizes t at which
    P_t = h(n) - h(n-t) within tol ("boundary": the complement of the top t is worth exactly its target), the members
    whose target equals the market split in the limit ("kinks"), L_bar, Pi_bar and r_inf.
    """
    w = np.sort(np.asarray(w, dtype=float))[::-1]
    n = len(w)
    W = w.sum()
    hn = float(h(n, tau))
    t = np.arange(1, n)
    Wt = np.cumsum(w)[:-1]
    P = hn * Wt / W
    Mt = hn - h(n - t, tau)
    ht = h(t, tau)
    scale = hn
    adm = P > Mt + tol * scale
    ratio = np.full(n - 1, np.inf)
    ratio[adm] = (Mt[adm] - ht[adm]) / (P[adm] - ht[adm])
    boundary = [int(x) for x in t[np.abs(P - Mt) <= tol * scale]]
    F = float(min(1.0, ratio.min())) if n > 1 else 1.0
    active = [int(x) for x in t[np.abs(ratio - F) <= tol]] if F < 1.0 - tol else []
    upper = [bool(w[x - 1] > w[x] + 1e-14) for x in active]
    kinks = [int(i) for i in range(n) if abs(w[i] * n - W) <= 1e-12 * W]
    Lbar = hn * float(np.abs(w / W - 1.0 / n).sum())
    Pibar = (n - 1) * hn - n * float(h(n - 1, tau))
    return dict(w=w, n=n, W=float(W), tau=float(tau), hn=hn, F_inf=F, ratio=ratio, active=active,
                active_is_upper=upper, boundary=boundary, kinks=kinks, L_bar=Lbar, Pi_bar=Pibar,
                r_inf=F * Lbar / (2.0 * Pibar))


def regime(case):
    """One word for the case of Theorem 1: 'regular', 'kink', 'tie', 'boundary' or a combination with '+'."""
    tags = []
    if case["F_inf"] < 1.0 - 1e-11 and len(case["active"]) >= 2:
        tags.append("tie")
    if case["F_inf"] >= 1.0 - 1e-11 and case["boundary"]:
        tags.append("boundary")
    if case["kinks"]:
        tags.append("kink")
    return "+".join(tags) if tags else "regular"


def market_draws(rng, M, n, tau):
    """M markets of n members: z = a + eps, a standard normal, eps normal with variance tau."""
    return rng.standard_normal((M, 1)) + math.sqrt(tau) * rng.standard_normal((M, n))


def coords(Z, groups=()):
    """Per market: mN (M,), the matched units of N minus i (M, n), the market split (M, n), and the matched units of
    each group in `groups` (boolean masks of length n) as columns (M, len(groups))."""
    pos = np.maximum(Z, 0.0)
    neg = np.maximum(-Z, 0.0)
    s = pos.sum(1)
    d = neg.sum(1)
    mN = np.minimum(s, d)
    mdrop = np.minimum(s[:, None] - pos, d[:, None] - neg)
    xi = np.where((s < d)[:, None], pos, np.where((s > d)[:, None], neg, 0.5 * (pos + neg)))
    mg = np.empty((Z.shape[0], len(groups)))
    for j, g in enumerate(groups):
        g = np.asarray(g, dtype=bool)
        mg[:, j] = np.minimum(pos[:, g].sum(1), neg[:, g].sum(1))
    return mN, mdrop, xi, mg


class Derivative:
    """The first-order terms of the note's Theorem 1 for one limit case, with the members sorted by decreasing weight.

    A deviation d of the vector (v/T, x*/T) from its mean enters through the coordinates
        dN (N), ddrop[i] (N minus i), dxi[i] (market split), dQ[j], dC[j] (top-t_j group and its complement),
    where t_j runs over the sizes in `cuts`: the active sizes when F_inf < 1, the boundary sizes when F_inf = 1.
    Every method takes arrays whose first axis indexes draws.
    """

    def __init__(self, case):
        self.c = case
        n = case["n"]
        self.n = n
        w = case["w"]
        self.share = w / case["W"]
        self.capped = case["F_inf"] >= 1.0 - 1e-11
        self.cuts = list(case["boundary"]) if self.capped else list(case["active"])
        tau = case["tau"]
        hn = case["hn"]
        self.groups = []
        self.Dbar, self.Ebar, self.WQ = [], [], []
        for t in self.cuts:
            q = np.zeros(n, dtype=bool)
            q[:t] = True
            self.groups += [q, ~q]
            wq = float(self.share[:t].sum())
            self.WQ.append(wq)
            self.Dbar.append(hn * wq - float(h(t, tau)))
            self.Ebar.append(hn - float(h(t, tau)) - float(h(n - t, tau)))
        self.sign = np.sign(self.share - 1.0 / n)
        self.sign[case["kinks"]] = 0.0
        self.kink = np.zeros(n, dtype=bool)
        self.kink[case["kinks"]] = True

    def columns(self, Z):
        """The coordinates of each market of Z as one matrix (M, 1 + 2n + 2 len(cuts)) and their means."""
        mN, mdrop, xi, mg = coords(Z, self.groups)
        X = np.column_stack([mN, mdrop, xi, mg])
        c = self.c
        n = self.n
        mu = np.r_[c["hn"], np.full(n, float(h(n - 1, c["tau"]))), np.full(n, c["hn"] / n),
                   [float(h(int(g.sum()), c["tau"])) for g in self.groups]]
        return X, mu

    def split(self, D):
        n = self.n
        dN = D[:, 0]
        ddrop = D[:, 1:1 + n]
        dxi = D[:, 1 + n:1 + 2 * n]
        dg = D[:, 1 + 2 * n:]
        return dN, ddrop, dxi, dg

    def dF(self, D):
        """Phi'(d). F_inf < 1: the minimum over the active cuts of the linear forms l_Q. F_inf = 1: minus the largest
        of delta_S(d)^+ / E_bar over the boundary cuts (exact when there is at most one), and zero when there is none."""
        dN, _, _, dg = self.split(D)
        if not self.cuts:
            return np.zeros(D.shape[0])
        F = self.c["F_inf"]
        out = []
        for j in range(len(self.cuts)):
            dQ, dC = dg[:, 2 * j], dg[:, 2 * j + 1]
            if self.capped:
                delta = dC - dN * (1.0 - self.WQ[j])
                out.append(-np.maximum(delta, 0.0) / self.Ebar[j])
            else:
                out.append((dN - dQ - dC - F * (dN * self.WQ[j] - dQ)) / self.Dbar[j])
        if self.capped and len(self.cuts) > 1:
            raise NotImplementedError("several boundary cuts: the general formula of the note needs all collections")
        return np.min(np.column_stack(out), axis=1)

    def dL(self, D):
        dN, _, dxi, _ = self.split(D)
        e = dN[:, None] * self.share[None, :] - dxi
        return (e * self.sign[None, :]).sum(1) + np.abs(e[:, self.kink]).sum(1)

    def dPi(self, D):
        dN, ddrop, _, _ = self.split(D)
        return (self.n - 1) * dN - ddrop.sum(1)

    def dr(self, D):
        c = self.c
        return ((c["L_bar"] * self.dF(D) + c["F_inf"] * self.dL(D)) / (2.0 * c["Pi_bar"])
                - c["r_inf"] * self.dPi(D) / c["Pi_bar"])


def predicted_law(case, M, seed, draws=400000):
    """Mean and standard deviation of Phi'(G) and r'(G) for G normal with the covariance of one market.

    The covariance of the coordinates is estimated from M seeded markets (Monte Carlo). For a regular case the two
    forms are linear, so the means are zero and the standard deviations are those of the per-market values. Otherwise
    `draws` normal vectors with the estimated covariance are pushed through the derivative. Returns a dict."""
    der = Derivative(case)
    rng = np.random.default_rng(seed)
    n = case["n"]
    acc = None
    done = 0
    lin = regime(case) == "regular"
    sF = sr = 0.0
    while done < M:
        m = min(200000, M - done)
        X, mu = der.columns(market_draws(rng, m, n, case["tau"]))
        Dv = X - mu[None, :]
        if lin:
            a, b = der.dF(Dv), der.dr(Dv)
            sF += float((a * a).sum())
            sr += float((b * b).sum())
        else:
            acc = Dv.T @ Dv if acc is None else acc + Dv.T @ Dv
        done += m
    if lin:
        return dict(regime="regular", mean_F=0.0, sd_F=math.sqrt(sF / M), mean_r=0.0, sd_r=math.sqrt(sr / M),
                    markets=M, seed=[int(x) for x in seed])
    cov = acc / M
    val, vec = np.linalg.eigh(cov)
    root = vec * np.sqrt(np.maximum(val, 0.0))[None, :]
    g = np.random.default_rng(list(seed) + [1]).standard_normal((draws, cov.shape[0])) @ root.T
    a, b = der.dF(g), der.dr(g)
    return dict(regime=regime(case), mean_F=float(a.mean()), sd_F=float(a.std()), mean_r=float(b.mean()),
                sd_r=float(b.std()), se_mean_F=float(a.std() / math.sqrt(draws)),
                se_mean_r=float(b.std() / math.sqrt(draws)), markets=M, draws=draws, seed=[int(x) for x in seed])


def kink_sd(n, tau):
    """s_n, the standard deviation per market of xi_1 - m(N)/n, by quadrature (truth source: quadrature).

    xi_i is member i's amount in the market split and m(N) the matched units of the grand coalition. By exchangeability
    Var(xi_1 - m/n) = (1 - 1/n)(E xi_1^2 - E xi_1 xi_2). With S the sum of all positions,
    E xi_1^2 = 2 E[z_1^2 ; z_1 > 0, S < 0] and E xi_1 xi_2 = 2 E[z_1 z_2 ; z_1 > 0, z_2 > 0, S < 0]."""
    from scipy import integrate
    from scipy.stats import norm
    v1 = 1.0 + tau
    c1 = (n + tau) / v1
    s1 = math.sqrt(max(n * n + n * tau - (n + tau) ** 2 / v1, 0.0))
    f1 = lambda x: x * x * norm.pdf(x, scale=math.sqrt(v1)) * (norm.cdf(-c1 * x / s1) if s1 > 0 else 0.0)
    e11 = 2.0 * integrate.quad(f1, 0.0, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    if n == 2:
        e12 = 0.0
    else:
        a = (n + tau) / (2.0 + tau)
        s2 = math.sqrt(n * n + n * tau - 2.0 * (n + tau) ** 2 / (2.0 + tau))
        det = v1 * v1 - 1.0
        def f2(y, x):
            dens = math.exp(-(v1 * x * x - 2.0 * x * y + v1 * y * y) / (2.0 * det)) / (2.0 * math.pi * math.sqrt(det))
            return x * y * dens * norm.cdf(-a * (x + y) / s2)
        e12 = 2.0 * integrate.dblquad(f2, 0.0, np.inf, 0.0, np.inf, epsabs=1e-13, epsrel=1e-10)[0]
    return math.sqrt((1.0 - 1.0 / n) * (e11 - e12))


def kink_sd_mc(n, tau, M, seed):
    """The same s_n from M seeded markets (truth source: Monte Carlo), with the mean of xi_1 - m/n as a check."""
    rng = np.random.default_rng(seed)
    acc = 0.0
    accm = 0.0
    done = 0
    while done < M:
        m = min(200000, M - done)
        mN, _, xi, _ = coords(market_draws(rng, m, n, tau))
        e = xi - mN[:, None] / n
        acc += float((e * e).sum())
        accm += float(e.sum())
        done += m
    return math.sqrt(acc / (M * n)), accm / (M * n)


def b_equal_weights(n, tau, s_n=None):
    """b(w) for equal weights, Theorem 1(d): minus n s_n / (sqrt(2 pi) Pi_bar). Negative."""
    s_n = kink_sd(n, tau) if s_n is None else s_n
    Pibar = (n - 1) * float(h(n, tau)) - n * float(h(n - 1, tau))
    return -n * s_n / (SQRT2PI * Pibar)


def separation_profile(n, k, tau, markets, seed, all_collections=False):
    """For weights two (k members) and one (n - k members): the competitors of the binding constraint of the limit
    game among two-group cuts, each with its gap, the standard deviation per market of the first-order noise in the
    comparison, and T_1 = (sd / gap)^2, the number of markets at which the gap equals one standard deviation.

    F_inf < 1: the binding cut is {H, N - H}. A competitor is another cut {A, B}, of type (j, l) when A holds j heavy
    and l light members, with gap = its ratio E/D at the limit game minus F_inf and sd that of the difference of the
    two first-order forms. One more competitor is the bound F <= 1 itself ("cap"), with gap 1 - F_inf and the sd of
    the binding form.
    F_inf = 1: the target is stable in the limit game. A competitor is a proper group S of type (j, l), with
    gap = p(S) - h(|S|), the room of S under its target, and sd that of m(S) - m(N) w(S)/W.
    With all_collections=True (n up to about 12) and F_inf < 1, one more competitor is the minimal balanced collection
    with the smallest ratio after the binding cut, found by second_best_collection over all collections, overlapping
    or not. Otherwise collections of overlapping groups are not examined. Returns a dict with the competitors sorted
    by decreasing T_1.
    Truth sources: closed forms for the gaps, Monte Carlo (seeded) for the standard deviations."""
    w = np.array([2.0] * k + [1.0] * (n - k))
    cs = limit_case(w, tau)
    F, hn, W = cs["F_inf"], cs["hn"], cs["W"]
    hh = lambda s: float(h(s, tau))
    capped = F >= 1.0 - 1e-11
    types, groups = [], []
    for j in range(0, k + 1):
        for l in range(0, n - k + 1):
            a = j + l
            if a == 0 or a == n:
                continue
            A = np.zeros(n, dtype=bool)
            A[:j] = True
            A[k:k + l] = True
            pA = hn * (2.0 * j + l) / W
            if capped:
                types.append(dict(j=j, l=l, gap=pA - hh(a), wA=(2.0 * j + l) / W,
                                  count=math.comb(k, j) * math.comb(n - k, l)))
                groups += [A, ~A]
                continue
            if (j, l) == (k, 0) or (j, l) == (0, n - k) or (j, l) > (k - j, n - k - l):
                continue
            xA, xB = pA - hh(a), (hn - pA) - hh(n - a)
            E = hn - hh(a) - hh(n - a)
            D = max(xA, 0.0) + max(xB, 0.0)
            mult = math.comb(k, j) * math.comb(n - k, l)
            if (j, l) == (k - j, n - k - l):
                mult //= 2
            types.append(dict(j=j, l=l, rho=E / D, gap=E / D - F, wA=(2.0 * j + l) / W, claimA=xA > 0, claimB=xB > 0,
                              D=D, count=mult))
            groups += [A, ~A]
    rng = np.random.default_rng(seed)
    Z = market_draws(rng, markets, n, tau)
    Q = np.zeros(n, dtype=bool)
    Q[:k] = True
    mN, _, _, mg = coords(Z, [Q, ~Q] + groups)
    dN = mN - hn
    out = dict(n=n, k=k, tau=tau, F_inf=F, capped=bool(capped), seed=[int(x) for x in seed], markets=markets)
    if not capped:
        if cs["active"] != [k]:
            raise RuntimeError(f"n = {n}, k = {k}: active sizes {cs['active']}")
        dQ = mg[:, 0] - hh(k)
        dC = mg[:, 1] - hh(n - k)
        wQ = 2.0 * k / W
        lQ = (dN - dQ - dC - F * (dN * wQ - dQ)) / (hn * wQ - hh(k))
        out["sd_binding"] = float(lQ.std())
    for idx, t in enumerate(types):
        a = t["j"] + t["l"]
        dA = mg[:, 2 + 2 * idx] - hh(a)
        dB = mg[:, 3 + 2 * idx] - hh(n - a)
        if capped:
            t["sd"] = float((dA - dN * t["wA"]).std())
        else:
            dD = np.zeros(markets)
            if t["claimA"]:
                dD += dN * t["wA"] - dA
            if t["claimB"]:
                dD += dN * (1.0 - t["wA"]) - dB
            t["sd"] = float(((dN - dA - dB - t["rho"] * dD) / t["D"] - lQ).std())
        t["T_1"] = (t["sd"] / t["gap"]) ** 2 if t["gap"] > 0 else math.inf
    if not capped:
        types.append(dict(j=None, l=None, cap=True, gap=1.0 - F, sd=out["sd_binding"], count=1,
                          T_1=(out["sd_binding"] / (1.0 - F)) ** 2))
    if all_collections and not capped:
        types.append(collection_competitor(n, k, tau, markets, list(seed) + [1]))
    types.sort(key=lambda t: -t["T_1"])
    out.update(types=len(types), nearest=types[:5], T_1=types[0]["T_1"] if types else 0.0)
    return out


def second_best_collection(n, k, tau):
    """Weights two (k members) and one, F_inf < 1: the smallest ratio E/D at the limit game over all minimal balanced
    collections other than the binding cut {H, N - H}, with a collection that attains it.

    A minimal balanced collection other than the cut cannot contain both H and N - H, so it lies in the face
    lambda_H = 0 or in the face lambda_{N-H} = 0 of the polytope of balanced weight vectors, and the vertices of these
    faces are minimal balanced collections. On each face the ratio of two linear functions is minimized by one linear
    program (the Charnes-Cooper substitution y = s lambda, with sum_S y_S c_S = 1). Truth source: a linear program
    (scipy HiGHS) over all 2^n - 2 groups. Returns (ratio, {bitmask: weight}), member 0 heaviest."""
    from scipy.optimize import linprog
    cs = limit_case([2.0] * k + [1.0] * (n - k), tau)
    member = membership(n)
    sizes = member.sum(1)
    full = (1 << n) - 1
    hs = h(sizes, tau)
    pS = member @ (cs["hn"] * cs["w"] / cs["W"])
    claim = np.maximum(pS - hs, 0.0)
    proper = np.arange(1, full)
    Q = (1 << k) - 1
    A = np.vstack([np.hstack([member[proper].T, -np.ones((n, 1))]), np.r_[claim[proper], 0.0]])
    b = np.r_[np.zeros(n), 1.0]
    cost = np.r_[-hs[proper], cs["hn"]]
    best = None
    for excl in (Q, full ^ Q):
        bounds = [(0, None)] * (len(proper) + 1)
        bounds[excl - 1] = (0, 0)
        r = linprog(cost, A_eq=A, b_eq=b, bounds=bounds, method="highs",
                    options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
        if r.status != 0:
            raise RuntimeError(f"linear program failed with status {r.status}")
        lam = r.x[:-1] / r.x[-1]
        supp = {int(proper[i]): float(lam[i]) for i in np.nonzero(lam > 1e-9)[0]}
        if best is None or r.fun < best[0]:
            best = (float(r.fun), supp)
    return best


def collection_stats(n, k, tau, supp, markets, seed):
    """For a balanced collection given as {bitmask: weight} (member 0 heaviest; weights two for the first k members
    and one for the others): its ratio E/D at the limit game, its gap to F_inf, the standard deviation per market of
    the difference between its first-order form and that of the binding cut {H, N - H} (Monte Carlo), and T_1."""
    cs = limit_case([2.0] * k + [1.0] * (n - k), tau)
    F, hn, W = cs["F_inf"], cs["hn"], cs["W"]
    hh = lambda s: float(h(s, tau))
    masks = sorted(supp)
    groups = [np.array([(S >> i) & 1 for i in range(n)], dtype=bool) for S in masks]
    cover = sum(supp[S] * g for S, g in zip(masks, groups))
    if not np.allclose(cover, 1.0, atol=1e-9):
        raise ValueError("the collection is not balanced")
    Q = np.zeros(n, dtype=bool)
    Q[:k] = True
    Z = market_draws(np.random.default_rng(seed), markets, n, tau)
    mN, _, _, mg = coords(Z, [Q, ~Q] + groups)
    dN = mN - hn
    dQ, dC = mg[:, 0] - hh(k), mg[:, 1] - hh(n - k)
    wQ = 2.0 * k / W
    lQ = (dN - dQ - dC - F * (dN * wQ - dQ)) / (hn * wQ - hh(k))
    dE = dN.copy()
    dD = np.zeros(markets)
    E, D = hn, 0.0
    kink = False
    for idx, S in enumerate(masks):
        g = groups[idx]
        lam = supp[S]
        a = int(g.sum())
        wS = float(cs["w"][g].sum() / W)
        dS = mg[:, 2 + idx] - hh(a)
        dE -= lam * dS
        E -= lam * hh(a)
        x = hn * wS - hh(a)
        kink = kink or abs(x) <= 1e-12 * hn
        if x > 0:
            D += lam * x
            dD += lam * (dN * wS - dS)
    rho = E / D
    sd = float(((dE - rho * dD) / D - lQ).std())
    gap = rho - F
    return dict(collection=True, gap=gap, sd=sd, T_1=(sd / gap) ** 2 if gap > 0 else math.inf, rho=rho,
                support=[[format(S, f"0{n}b")[::-1], round(supp[S], 6)] for S in masks], count=None,
                has_a_group_worth_exactly_its_target=bool(kink), j=None, l=None)


def collection_competitor(n, k, tau, markets, seed):
    """The entry of second_best_collection for separation_profile, with the statistics of collection_stats."""
    rho, supp = second_best_collection(n, k, tau)
    out = collection_stats(n, k, tau, supp, markets, seed)
    if abs(out["rho"] - rho) > 1e-8:
        raise RuntimeError(f"ratio of the support {out['rho']} differs from the program's value {rho}")
    return out


def pattern_collection(n, k, which):
    """Two families of overlapping collections that the linear programs return for n up to 15.
    'A': the groups H plus one light member, each with weight 1/(n-k), and the light members with weight
         (n-k-1)/(n-k). Needs n - k >= 2.
    'B': the groups 'light members plus one heavy member', each with weight 1/k, and H with weight (k-1)/k. Needs
         k >= 2.  Returns {bitmask: weight} or None."""
    H = (1 << k) - 1
    L = ((1 << n) - 1) ^ H
    if which == "A" and n - k >= 2:
        supp = {H | (1 << j): 1.0 / (n - k) for j in range(k, n)}
        supp[L] = (n - k - 1.0) / (n - k)
        return supp
    if which == "B" and k >= 2:
        supp = {L | (1 << i): 1.0 / k for i in range(k)}
        supp[H] = (k - 1.0) / k
        return supp
    return None


def separation_index(T, T_1):
    """Kappa = sqrt(T / T_1): the smallest gap to a competitor, in standard deviations of the noise at T markets."""
    return math.inf if T_1 == 0 else math.sqrt(T / T_1)


def membership(n):
    """member[S, i] = 1 if i is in the group with bitmask S."""
    return np.array([[(m >> i) & 1 for i in range(n)] for m in range(1 << n)], dtype=float)


def sim_means(rng, n, T, tau, member, chunk=100000):
    """v(S)/T for every group S (bitmask order) and x*/T, from T seeded markets."""
    acc_m = np.zeros(member.shape[0])
    acc_x = np.zeros(n)
    done = 0
    while done < T:
        c = min(chunk, T - done)
        Z = market_draws(rng, c, n, tau)
        pos = np.maximum(Z, 0.0)
        neg = np.maximum(-Z, 0.0)
        acc_m += np.minimum(pos @ member.T, neg @ member.T).sum(0)
        s = pos.sum(1)
        d = neg.sum(1)
        acc_x += np.where((s < d)[:, None], pos, np.where((s > d)[:, None], neg, 0.5 * (pos + neg))).sum(0)
        done += c
    return acc_m / T, acc_x / T


def budget_lp(st, v, p):
    """The budget of the game v (values of all groups, bitmask order) with target p, by one linear program."""
    from lib import game_small as gs
    return gs.needs_budget(st, v, p)


def ratio_from_means(st, v, x, w):
    """F, L, Pi and r = F L / (2 Pi) of a realized game. w in member order. r is None when Pi <= 0."""
    n = st.n
    w = np.asarray(w, dtype=float)
    p = v[st.full] * w / w.sum()
    F = budget_lp(st, v, p)
    L = float(np.abs(p - x).sum())
    Pi = float((n - 1) * v[st.full] - sum(v[st.full ^ (1 << i)] for i in range(n)))
    return F, L, Pi, (F * L / (2.0 * Pi) if Pi > 0 else None)


def sha256(path):
    hsh = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            hsh.update(block)
    return hsh.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def versions():
    import scipy
    out = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), machine=platform.machine(), cpu_count=os.cpu_count(),
               threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    try:
        import highspy
        out["highspy"] = getattr(highspy, "__version__", "unknown")
    except Exception:
        out["highspy"] = "not installed (scipy's bundled HiGHS is used)"
    return out


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=_default)
        f.write("\n")


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


class Stopwatch:
    def __init__(self):
        self.t0 = time.time()
        self.start = utc_now()

    def done(self):
        return dict(start_utc=self.start, end_utc=utc_now(), seconds=round(time.time() - self.t0, 2))
