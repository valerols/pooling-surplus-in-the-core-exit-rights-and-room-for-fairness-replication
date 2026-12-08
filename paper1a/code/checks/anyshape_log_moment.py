"""anyshape_log_moment.py -- checks of the lower end of the threshold with noise of any shape when the noise has a
fourth moment with a logarithm, E[eps^4 (ln(1 + |eps|))^(5/2)] finite, in place of a moment of order above four
(Proposition 44(b) (prop:universal(b)) and (c)).

Purpose (checks that look for errors; none is part of a proof). With a fourth moment only, the powers of n of the
proof are replaced by sequences that tend to zero without a rate: the truncation level is sigma iota_n sqrt(n/ln n),
the remainder of the density expansion is C(l_n/n + n^(-3/2)) with l_n = E[zeta^4 min(1, |zeta|/sqrt n)], and a
family of cycles that is not of the leading kinds is small either by a power of n or by a power of
g_n = 3 iota_n/sqrt(ln n). The script checks:

 (A) the edge weights of the vertex count at order four. Exact: for every pair (m', q) with m' + 2q <= 40 the weight
     varpi = (m + o)/2 - (m + o - 4)_+/2 equals min{(m + o)/2, 2}; it is 1 exactly for (1, 0) and (2, 0), 3/2 exactly
     for (3, 0) and 2 otherwise, and the excess (m + o - 4)_+ is positive exactly when m >= 5. Brute force: for every
     family of at most three labelled cycles of length at most three on three rows and three members, and for random
     larger families, the number of vertices v of the graph of the family is at most the sum of the weights; the
     difference is 0 or at least 1/2; and a component has equality exactly when it is one edge that carries q >= 1
     cycles of length one, or a cycle graph that is the slot set of one or of two cycles of length at least two. A
     component with equality and a positive excess is one edge with q >= 3. A wrong weight or a missed kind of
     equality would show as a failed family.
 (B) the elementary inequalities behind the remainder. Exact: 1/8 + 1/48 + 1/384 + 1/192 = 59/384 < 1/5 and
     1/2 + 1/12 + 1/96 + 1/48 < 1. Computed on a grid with mpmath: |e^(ix) - sum_{k<=4} (ix)^k/k!| <=
     (x^4/12) min{1, |x|} and |e^(ix) - sum_{k<=o} (ix)^k/k!| <= (2|x|^o/o!) min{1, |x|} for o = 0, 1, 2.
 (C) the ledger of the sequences for laws with the tail Pr(|eps| > x) = s (e^2/x)^4 (2/ln x)^(q+1), x >= e^2, for
     which tau_4(x) = E[eps^4; |eps| > x] is of order (ln x)^(-q): the truncation count
     n^2 sqrt(ln n) Pr(|eps| > sigma iota sqrt(n/ln n)) and the remainder sums l_n (ln n)^(3/2) and l_n (ln n)^(5/2), at
     n = 10^k, k up to 1024, with their local slopes in ln ln n against the predicted exponents 3/2 - q, 3/2 - q and
     5/2 - q. The slopes approach the exponents slowly (corrections of relative order ln ln n/ln n), so the test is
     on the last pair of sizes, within 0.1. A wrong power of ln n in the proof would show as a slope away from its
     prediction by a half or more.
 (D) the two laws for which the truncation by one level fails. N1, the tail s (e^2/x)^4 (2/ln x)^(5/2): the count at
     the level sigma sqrt(n/ln n) against its limit s e^8 2^5/sigma^4. N2, mass k exp(-4 2^k) 2^(-5k/2) near
     exp(2^k): the partial sums of sum_k p_k x_k^4 (ln x_k)^q = sum_k k 2^(k(q - 5/2)) for q = 2, 2.4 (convergent,
     against the closed form r/(1 - r)^2, r = 2^(q - 5/2)) and 2.5 (divergent), and the count along the sizes n_k,
     which grows like k.
 (E) the remainder of the density expansion at the centre under four moments and no more: for the scale mixture of
     normal laws with Pr(S = 2^j) proportional to 2^(-4j) j^(-gamma), j = 1, ..., 200, the density q_n(0) of the
     standardized sum of n noises by Fourier inversion with mpmath (floating point, no rigorous error control),
     R_n = q_n(0) - phi(0)(1 + k4/(8n)), against l_n = E[zeta^4 min(1, |zeta|/sqrt n)] and against the leading
     term -phi(0) n E[H(zeta/sqrt n)], H(a) = 1 - a^2/2 + a^4/8 - e^(-a^2/2), which the remainder of the logarithm of
     the characteristic function predicts for a symmetric law and which is at most phi(0) l_n/(8 n) in absolute
     value. The lemma says n |R_n| <= C (l_n + n^(-1/2)). A remainder of a larger order than l_n/n would show as
     a ratio n |R_n|/l_n that rises above phi(0)/8, and an error in the inversion as a quotient of R_n and its
     leading term away from one.
 (F) the split of the lemma on a normalized combination of noises far out (Monte Carlo, scale mixture with
     gamma = 2, coefficients +-1/sqrt n): the pointwise inequality
     |Y| 1{|Y| > y} <= |Y<| 1{|Y<| > y/2} + |Y<| 1{W > y/2} + W 1{W > y/2} + W 1{|Y<| > y/2} on every draw, and the
     estimated second and third terms against the bounds of the proof evaluated with the exact tail of the law.

Run: python anyshape_log_moment.py [--out DIR]. Reads nothing. Writes DIR/anyshape_log_moment.json (default
paper1a/results/anyshape-log-moment/). Master seed 20261207: the random families of part (A) use
numpy.random.default_rng([20261207, 1, p]) for families of p cycles, and the draws of part (F) for size n use
numpy.random.default_rng([20261207, 2, n]). Runtime about one minute.
"""
import argparse
import itertools
import json
import math
import os
import platform
import time
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
import scipy
from scipy.special import ndtr

VERSION = "1.0"
MASTER = 20261207


def order_of(m1, q):
    if (m1, q) == (1, 0):
        return 1
    if (m1, q) == (0, 1):
        return 2
    if (m1, q) == (1, 1):
        return 1
    return 0


def weight2(m1, q):
    """Twice the weight varpi and the excess of an edge with indices (m', q)."""
    m = m1 + 2 * q
    o = order_of(m1, q)
    ex = max(m + o - 4, 0)
    return m + o - ex, ex


def weights_table(rmax=40):
    ok = True
    ones, three_halves, positive_excess_below_5 = [], [], []
    n_pairs = 0
    for m1 in range(0, rmax + 1):
        for q in range(0, rmax // 2 + 1):
            m = m1 + 2 * q
            if m == 0 or m > rmax:
                continue
            n_pairs += 1
            w2, ex = weight2(m1, q)
            o = order_of(m1, q)
            ok &= Fr(w2, 2) == min(Fr(m + o, 2), Fr(2))
            if w2 == 2:
                ones.append([m1, q])
            if w2 == 3:
                three_halves.append([m1, q])
            ok &= w2 in (2, 3, 4)
            ok &= (ex > 0) == (m >= 5)
            if q >= 1:
                ok &= w2 == 4
            if ex > 0 and m < 5:
                positive_excess_below_5.append([m1, q])
    ok &= sorted(ones) == [[1, 0], [2, 0]] and three_halves == [[3, 0]]
    return dict(pairs=n_pairs, rmax=rmax, weight_one=sorted(ones), weight_three_halves=three_halves, all_ok=bool(ok))


def labelled_cycles(rows, members, kmax):
    """Slot sets of the labelled cycles of length 1..kmax: a cycle of length one is the slot (t, i); a cycle of
    length k >= 2 with rows t_1..t_k and members i_1..i_k (distinct) has the slots (t_j, i_j) and (t_j, i_(j+1))."""
    out = []
    for t in rows:
        for i in members:
            out.append((1, ((t, i),)))
    for k in range(2, kmax + 1):
        for ts in itertools.permutations(rows, k):
            for iis in itertools.permutations(members, k):
                slots = []
                for j in range(k):
                    slots.append((ts[j], iis[j]))
                    slots.append((ts[j], iis[(j + 1) % k]))
                out.append((k, tuple(slots)))
    return out


def analyse_family(fam):
    """Returns (2 * (sum of weights - v), list of components) for a family of cycles given as (length, slots)."""
    m1, q = {}, {}
    for k, slots in fam:
        if k == 1:
            q[slots[0]] = q.get(slots[0], 0) + 1
        else:
            for e in slots:
                m1[e] = m1.get(e, 0) + 1
    edges = sorted(set(m1) | set(q))
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (t, i) in edges:
        for vtx in (("r", t), ("m", i)):
            parent.setdefault(vtx, vtx)
        a, b = find(("r", t)), find(("m", i))
        if a != b:
            parent[a] = b
    comps = {}
    for e in edges:
        comps.setdefault(find(("r", e[0])), []).append(e)
    verts = {}
    for vtx in parent:
        verts[find(vtx)] = verts.get(find(vtx), 0) + 1
    total2 = 0
    info = []
    for root, es in comps.items():
        v_c = verts[root]
        w2 = 0
        ex = 0
        for e in es:
            a, b = weight2(m1.get(e, 0), q.get(e, 0))
            w2 += a
            ex += b
        diff2 = w2 - 2 * v_c
        total2 += diff2
        one_edge = len(es) == 1
        e0 = es[0]
        kind = None
        if one_edge and m1.get(e0, 0) == 0 and q.get(e0, 0) >= 1:
            kind = "one edge, q=%d" % q[e0] if q[e0] <= 2 else "one edge, q>=3"
        else:
            deg = {}
            for (t, i) in es:
                deg[("r", t)] = deg.get(("r", t), 0) + 1
                deg[("m", i)] = deg.get(("m", i), 0) + 1
            is_cycle_graph = len(es) == v_c and all(d == 2 for d in deg.values())
            mvals = {m1.get(e, 0) for e in es}
            if is_cycle_graph and all(q.get(e, 0) == 0 for e in es) and mvals in ({1}, {2}):
                kind = "cycle graph, %d cycle(s)" % mvals.pop()
        info.append((diff2, ex, kind))
    return total2, info


def graph_bruteforce():
    rows, members = (0, 1, 2), (0, 1, 2)
    cyc = labelled_cycles(rows, members, 3)
    stats = dict(cycles=len(cyc), families_exhaustive=0, families_random=0, violations=0, bad_gap=0,
                 equality_components_not_of_a_listed_kind=0, listed_kind_without_equality=0,
                 equality_with_positive_excess_not_one_edge_q3=0, equality_kinds={})

    def record(fam):
        total2, info = analyse_family(fam)
        if total2 < 0:
            stats["violations"] += 1
        if total2 == 0:
            pass
        elif total2 < 1:
            stats["bad_gap"] += 1
        for diff2, ex, kind in info:
            if diff2 < 0:
                stats["violations"] += 1
            if diff2 == 0:
                if kind is None:
                    stats["equality_components_not_of_a_listed_kind"] += 1
                else:
                    stats["equality_kinds"][kind] = stats["equality_kinds"].get(kind, 0) + 1
                if ex > 0 and kind != "one edge, q>=3":
                    stats["equality_with_positive_excess_not_one_edge_q3"] += 1
            elif kind is not None:
                stats["listed_kind_without_equality"] += 1

    for p in (1, 2, 3):
        for fam in itertools.product(cyc, repeat=p):
            record(fam)
            stats["families_exhaustive"] += 1
    seeds = []
    for p in (4, 5, 6, 8):
        rng = np.random.default_rng([MASTER, 1, p])
        seeds.append([MASTER, 1, p])
        ones = [c for c in cyc if c[0] == 1]
        for rep in range(40000):
            if rep % 4 == 0:
                idx = rng.integers(0, 3, size=p)
                fam = tuple(ones[j] for j in idx)
            else:
                idx = rng.integers(0, len(cyc), size=p)
                fam = tuple(cyc[j] for j in idx)
            record(fam)
            stats["families_random"] += 1
    stats["seeds_random"] = seeds
    stats["all_ok"] = bool(stats["violations"] == 0 and stats["bad_gap"] == 0
                           and stats["equality_components_not_of_a_listed_kind"] == 0
                           and stats["listed_kind_without_equality"] == 0
                           and stats["equality_with_positive_excess_not_one_edge_q3"] == 0)
    return stats


def elementary():
    mp.mp.dps = 30
    exact = dict(z_bound=str(Fr(1, 8) + Fr(1, 48) + Fr(1, 384) + Fr(1, 192)),
                 z_bound_below_one_fifth=bool(Fr(1, 8) + Fr(1, 48) + Fr(1, 384) + Fr(1, 192) < Fr(1, 5)),
                 z_over_x2=str(Fr(1, 2) + Fr(1, 12) + Fr(1, 96) + Fr(1, 48)),
                 z_over_x2_below_one=bool(Fr(1, 2) + Fr(1, 12) + Fr(1, 96) + Fr(1, 48) < 1))
    grid = [mp.mpf(j) / 40 for j in range(1, 1201)]
    worst = {}
    for o in (0, 1, 2, 4):
        w = mp.mpf(0)
        for x in grid:
            rem = abs(mp.e ** (1j * x) - sum((1j * x) ** k / mp.factorial(k) for k in range(o + 1)))
            if o == 4:
                bound = x ** 4 / 12 * min(1, x)
            else:
                bound = 2 * x ** o / mp.factorial(o) * min(1, x)
            w = max(w, rem / bound)
        worst["order_%d" % o] = float(w)
    return dict(exact=exact, grid_points=len(grid), grid_max=30.0, largest_ratio_remainder_over_bound=worst,
                all_ok=bool(exact["z_bound_below_one_fifth"] and exact["z_over_x2_below_one"]
                            and max(worst.values()) <= 1.0))


class RegularTail:
    """Symmetric law with Pr(|eps| > x) = s (e^2/x)^4 (2/ln x)^a for x >= e^2 and a uniform density on [-e^2, e^2]."""

    def __init__(self, a, s=mp.mpf(1) / 2):
        self.a = mp.mpf(a)
        self.s = mp.mpf(s)
        self.x0 = mp.e ** 2
        self.c = self.s * self.x0 ** 4 * mp.mpf(2) ** self.a
        inner2 = (1 - self.s) * self.x0 ** 2 / 3
        tail2 = self.s * self.x0 ** 2 + mp.quad(lambda t: 2 * self.c * mp.e ** (-2 * t) * t ** (-self.a), [2, 10, 100, mp.inf])
        self.sigma = mp.sqrt(inner2 + tail2)

    def ln_tail(self, lnx):
        """Ln Pr(|eps| > x) for ln x >= 2."""
        return mp.log(self.c) - 4 * lnx - self.a * mp.log(lnx)

    def tau4(self, lnx):
        """E[eps^4; |eps| > x] = c ((ln x)^(-a) + 4 (ln x)^(1-a)/(a-1)) for ln x >= 2 (needs a > 1)."""
        return self.c * (lnx ** (-self.a) + 4 * lnx ** (1 - self.a) / (self.a - 1))

    def lind(self, ln_n):
        """l = E[zeta^4 min(1, |zeta|/sqrt n)] for zeta = eps/sigma: (E[|eps|^5; |eps| <= B]/B + tau4(B))/sigma^4,
        B = sigma sqrt n."""
        lnB = mp.log(self.sigma) + ln_n / 2
        inner = (self.x0 ** 5 - (1 - self.s) * self.x0 ** 5 * 5 / 6) / mp.e ** lnB
        cuts = [2] + [lnB - d for d in (200, 100, 50, 25, 12, 6, 3, 1) if lnB - d > 2] + [lnB]
        mid = mp.quad(lambda t: 5 * self.c * mp.e ** (t - lnB) * t ** (-self.a), cuts)
        last = self.c * lnB ** (-self.a)
        return (inner + mid - last + self.tau4(lnB)) / self.sigma ** 4


def ledger():
    mp.mp.dps = 40
    iota = mp.mpf(1) / 20
    out = []
    ks = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
    for q in (1.0, 2.0, 2.5, 3.0, 4.0):
        law = RegularTail(q + 1)
        rows = []
        for k in ks:
            ln_n = k * mp.log(10)
            lnM = mp.log(law.sigma * iota) + (ln_n - mp.log(ln_n)) / 2
            ln_count = 2 * ln_n + mp.log(ln_n) / 2 + law.ln_tail(lnM)
            l = law.lind(ln_n)
            rows.append(dict(log10_n=k, ln_truncation_count=float(ln_count), l_n=float(l),
                             ln_remainder_sum_d1=float(mp.log(l) + 1.5 * mp.log(ln_n)),
                             ln_remainder_sum_d2=float(mp.log(l) + 2.5 * mp.log(ln_n))))
        all_slopes = []
        for a, b in zip(rows[:-1], rows[1:]):
            dll = math.log(b["log10_n"] * math.log(10)) - math.log(a["log10_n"] * math.log(10))
            all_slopes.append(dict(
                between_log10_n=[a["log10_n"], b["log10_n"]],
                truncation_count=(b["ln_truncation_count"] - a["ln_truncation_count"]) / dll,
                remainder_sum_d1=(b["ln_remainder_sum_d1"] - a["ln_remainder_sum_d1"]) / dll,
                remainder_sum_d2=(b["ln_remainder_sum_d2"] - a["ln_remainder_sum_d2"]) / dll))
        slopes = {key: all_slopes[-1][key] for key in ("truncation_count", "remainder_sum_d1", "remainder_sum_d2")}
        predicted = dict(truncation_count=1.5 - q, remainder_sum_d1=1.5 - q, remainder_sum_d2=2.5 - q)
        out.append(dict(q=q, tail_exponent_of_ln=q + 1, sigma=float(law.sigma), iota=float(iota), rows=rows,
                        local_slopes=all_slopes, local_slope_last_two=slopes, predicted_exponent=predicted,
                        within_0p1=bool(all(abs(slopes[key] - predicted[key]) <= 0.1 for key in slopes))))
    return out


def law_n1():
    mp.mp.dps = 40
    law = RegularTail(mp.mpf(5) / 2)
    limit = law.s * mp.e ** 8 * 2 ** 5 / law.sigma ** 4
    rows = []
    for k in (4, 8, 16, 32, 64, 128, 256, 512):
        ln_n = k * mp.log(10)
        lnx = mp.log(law.sigma) + (ln_n - mp.log(ln_n)) / 2
        count = mp.e ** (2 * ln_n + mp.log(ln_n) / 2 + law.ln_tail(lnx))
        rows.append(dict(log10_n=k, count=float(count), count_over_limit=float(count / limit)))
    return dict(s=float(law.s), sigma=float(law.sigma), limit=float(limit), rows=rows,
                tends_to_limit=bool(abs(rows[-1]["count_over_limit"] - 1) < 0.05))


def law_n2():
    mp.mp.dps = 40
    k0, kmax = 1, 60
    ln_p = {k: mp.log(k) - 4 * mp.mpf(2) ** k - mp.mpf(5) / 2 * k * mp.log(2) for k in range(k0, kmax + 1)}
    total_mass = sum(mp.e ** v for v in ln_p.values())
    var = (1 - total_mass) / 3 + sum(mp.e ** (ln_p[k]) * (mp.e ** (2 * mp.mpf(2) ** k) + mp.e ** (mp.mpf(2) ** k) + mp.mpf(1) / 3)
                                     for k in ln_p)
    sigma = mp.sqrt(var)
    sums = {}
    for q in (2.0, 2.4, 2.5):
        partial = []
        acc = mp.mpf(0)
        for k in range(k0, 401):
            acc += k * mp.mpf(2) ** (k * (mp.mpf(q) - mp.mpf(5) / 2))
            if k in (50, 100, 200, 400):
                partial.append(dict(k=k, partial_sum=float(acc)))
        r = 2.0 ** (q - 2.5)
        sums["q_%g" % q] = dict(partial=partial, closed_form_limit=(r / (1 - r) ** 2 if r < 1 else None))
    rows = []
    for k in (3, 5, 8, 12, 16, 20):
        target = 2 * (mp.mpf(2) ** k - mp.log(sigma))
        ln_n = mp.findroot(lambda y: y - mp.log(y) - target, target + mp.log(target))
        ln_count = 2 * ln_n + mp.log(ln_n) / 2 + ln_p[k]
        rows.append(dict(k=k, ln_n_k=float(ln_n), count=float(mp.e ** ln_count), count_over_k=float(mp.e ** ln_count / k)))
    return dict(k0=k0, total_mass_of_bumps=float(total_mass), sigma=float(sigma), partial_sums=sums, counts=rows,
                count_grows_like_k=bool(rows[-1]["count"] > rows[0]["count"]
                                        and abs(rows[-1]["count_over_k"] / rows[-2]["count_over_k"] - 1) < 0.05),
                q25_diverges=bool(abs(sums["q_2.5"]["partial"][-1]["partial_sum"] - 400 * 401 / 2) < 1e-6),
                q2_and_q24_converge=bool(all(
                    abs(sums[key]["partial"][-1]["partial_sum"] / sums[key]["closed_form_limit"] - 1) < 1e-6
                    for key in ("q_2", "q_2.4"))))


def mixture(gamma, jmax=200):
    js = range(1, jmax + 1)
    w = [mp.mpf(2) ** (-4 * j) * mp.mpf(j) ** (-gamma) for j in js]
    tot = sum(w)
    p = [x / tot for x in w]
    s2 = [mp.mpf(4) ** j for j in js]
    var = sum(pi * si for pi, si in zip(p, s2))
    m4 = 3 * sum(pi * si ** 2 for pi, si in zip(p, s2))
    return p, s2, var, m4


def expansion_remainder(gamma, ns):
    mp.mp.dps = 40
    p, s2, var, m4 = mixture(gamma)
    k4 = m4 / var ** 2 - 3
    phi0 = 1 / mp.sqrt(2 * mp.pi)
    rows = []
    for n in ns:
        nn = mp.mpf(n)

        def integrand(v, nn=nn):
            u2 = v * v / (var * nn)
            val = mp.mpf(0)
            for pj, sj in zip(p, s2):
                x = sj * u2 / 2
                if x > 200:
                    break
                val += pj * mp.e ** (-x)
            return val ** nn

        qn0 = mp.quad(integrand, [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 40]) / mp.pi
        r = qn0 - phi0 * (1 + k4 / (8 * nn))
        l = mp.mpf(0)
        for pj, sj in zip(p, s2):
            a = mp.sqrt(sj / (var * nn))
            c = 1 / a
            low5 = 2 ** mp.mpf(2.5) / mp.sqrt(mp.pi) * mp.gammainc(3, 0, c * c / 2)
            high4 = 4 / mp.sqrt(mp.pi) * mp.gammainc(mp.mpf(5) / 2, c * c / 2, mp.inf)
            l += pj * (sj / var) ** 2 * (a * low5 + high4)
        lead = mp.mpf(0)
        for pj, sj in zip(p, s2):
            b2 = sj / (var * nn)
            lead += pj * (1 - b2 / 2 + 3 * b2 * b2 / 8 - 1 / mp.sqrt(1 + b2))
        lead = -phi0 * nn * lead
        rows.append(dict(n=n, n_times_R=float(nn * r), n_times_leading_term=float(nn * lead), l_n=float(l),
                         R_over_leading_term=float(r / lead),
                         ratio_n_absR_over_l_n=float(abs(nn * r) / l)))
    ratios = [r["ratio_n_absR_over_l_n"] for r in rows]
    return dict(gamma=gamma, tau4_order="(ln x)^(-%g)" % (gamma - 1), k4=float(k4), rows=rows,
                phi0_over_8=float(phi0 / 8), largest_ratio=max(ratios), smallest_ratio=min(ratios),
                ratio_below_phi0_over_8=bool(max(ratios) <= float(phi0 / 8)),
                leading_term_within_10_percent_from_1e4=bool(all(abs(r["R_over_leading_term"] - 1) <= 0.1
                                                                 for r in rows if r["n"] >= 10 ** 4)))


def far_split_mc():
    gamma, jmax = 2.0, 40
    js = np.arange(1, jmax + 1)
    w = 2.0 ** (-4.0 * js) * js ** (-gamma)
    p = w / w.sum()
    scales = 2.0 ** js
    sigma = math.sqrt(float((p * scales ** 2).sum()))

    def tail_prob(x):
        return float((p * 2 * ndtr(-x / scales)).sum())

    def tail_mean(x):
        return float((p * scales * 2 * np.exp(-0.5 * (x / scales) ** 2) / math.sqrt(2 * math.pi)).sum())

    out = []
    for n, draws in ((400, 200000), (1600, 50000)):
        rng = np.random.default_rng([MASTER, 2, n])
        c = np.ones(n) / math.sqrt(n)
        c[n // 2:] *= -1
        tau = sigma * math.sqrt(n) / (4 * math.sqrt(math.log(n)))
        ptau = tail_prob(tau)
        acc = {y: dict(viol=0, t2=[], t3=[], lhs=[], rhs=[]) for y in (2.0, 3.0, 4.0)}
        batch = 10000
        for _ in range(draws // batch):
            j = rng.choice(jmax, size=(batch, n), p=p)
            eps = scales[j] * rng.standard_normal((batch, n))
            small = np.abs(eps) <= tau
            y_all = eps @ c
            y_small = (eps * small) @ c
            wsum = (np.abs(eps) * (~small)) @ np.abs(c)
            for ymult, a in acc.items():
                y = ymult * sigma
                lhs = np.abs(y_all) * (np.abs(y_all) > y)
                t1 = np.abs(y_small) * (np.abs(y_small) > y / 2)
                t2 = np.abs(y_small) * (wsum > y / 2)
                t3 = wsum * (wsum > y / 2)
                t4 = wsum * (np.abs(y_small) > y / 2)
                a["viol"] += int((lhs > t1 + t2 + t3 + t4 + 1e-9 * (1 + lhs)).sum())
                a["t2"].append(t2)
                a["t3"].append(t3)
                a["lhs"].append(lhs)
                a["rhs"].append(t1 + t2 + t3 + t4)
        for ymult, a in acc.items():
            y = ymult * sigma
            t2 = np.concatenate(a["t2"])
            t3 = np.concatenate(a["t3"])
            lhs = np.concatenate(a["lhs"])
            se = lambda v: float(v.std(ddof=1) / math.sqrt(v.size))
            xbig = y * math.sqrt(n) / 2
            bound2 = 2 * sigma * n * tail_prob(xbig) + 2 * sigma * (n * n / 2) * ptau ** 2
            bound3 = n * (1 / math.sqrt(n)) * tail_mean(xbig) + n * (1 / math.sqrt(n)) * tail_mean(tau) * n * ptau
            out.append(dict(n=n, draws=int(t2.size), seed=[MASTER, 2, n], y_over_sigma=ymult, tau_over_sigma=tau / sigma,
                            pointwise_violations=a["viol"],
                            mean_lhs=float(lhs.mean()), se_lhs=se(lhs),
                            mean_term2=float(t2.mean()), se_term2=se(t2), bound_term2=bound2,
                            mean_term3=float(t3.mean()), se_term3=se(t3), bound_term3=bound3,
                            within_bounds=bool(t2.mean() <= bound2 + 3 * se(t2) and t3.mean() <= bound3 + 3 * se(t3))))
    return dict(gamma=gamma, sigma=sigma, cells=out,
                all_ok=bool(all(r["pointwise_violations"] == 0 and r["within_bounds"] for r in out)))


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "anyshape-log-moment"))
    args = ap.parse_args()
    t0 = time.time()
    res = {}
    res["A_edge_weights"] = dict(table=weights_table(), brute_force=graph_bruteforce())
    print("A table ok:", res["A_edge_weights"]["table"]["all_ok"], "brute force ok:",
          res["A_edge_weights"]["brute_force"]["all_ok"], res["A_edge_weights"]["brute_force"]["equality_kinds"], flush=True)
    res["B_elementary"] = elementary()
    print("B ok:", res["B_elementary"]["all_ok"], res["B_elementary"]["largest_ratio_remainder_over_bound"], flush=True)
    res["C_ledger"] = ledger()
    for e in res["C_ledger"]:
        print("C q", e["q"], {k: round(v, 3) for k, v in e["local_slope_last_two"].items()}, e["within_0p1"], flush=True)
    res["D_law_N1"] = law_n1()
    print("D N1 limit", res["D_law_N1"]["limit"], [round(r["count_over_limit"], 4) for r in res["D_law_N1"]["rows"]], flush=True)
    res["D_law_N2"] = law_n2()
    print("D N2", [(r["k"], round(r["count"], 3)) for r in res["D_law_N2"]["counts"]], res["D_law_N2"]["q25_diverges"],
          res["D_law_N2"]["q2_and_q24_converge"], flush=True)
    ns = [10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7]
    res["E_expansion_remainder"] = [expansion_remainder(g, ns) for g in (2.0, 3.5)]
    for e in res["E_expansion_remainder"]:
        print("E gamma", e["gamma"], [(r["n"], round(r["n_times_R"], 5), round(r["l_n"], 5),
                                        round(r["ratio_n_absR_over_l_n"], 4), round(r["R_over_leading_term"], 4))
                                       for r in e["rows"]], e["ratio_below_phi0_over_8"],
              e["leading_term_within_10_percent_from_1e4"], flush=True)
    res["F_far_split_mc"] = far_split_mc()
    for r in res["F_far_split_mc"]["cells"]:
        print("F", r["n"], r["y_over_sigma"], "viol", r["pointwise_violations"], round(r["mean_term2"], 5),
              round(r["bound_term2"], 5), round(r["mean_term3"], 5), round(r["bound_term3"], 5), r["within_bounds"], flush=True)
    res["run"] = dict(script="paper1a/code/checks/anyshape_log_moment.py", version=VERSION, master_seed=MASTER,
                      seeds="part (A), random families of p cycles: numpy.random.default_rng([master_seed, 1, p]); "
                            "part (F), size n: numpy.random.default_rng([master_seed, 2, n])",
                      python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      mpmath=mp.__version__, seconds=round(time.time() - t0, 1))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "anyshape_log_moment.json")
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    print("wrote", os.path.normpath(path), "in", res["run"]["seconds"], "s")


if __name__ == "__main__":
    main()
