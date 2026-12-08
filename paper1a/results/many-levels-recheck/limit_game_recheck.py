"""Independent computation of the limit game for the independent check of many-levels.

Deterministic: no random numbers, so no seed. Written by the independent checker without reading the note's scripts.

The limit game gives each group S the value h(|S|), h(s) = (s B - sqrt(s^2 + s tau))/sqrt(2 pi), B = sqrt(1+tau).
Weights take levels w_j with class counts n_j. Target p_i = h(n) w_i/W.

Core of the symmetric convex game: x is in the core iff for each s the s smallest coordinates sum to at least h(s)
and x(N) = h(n). For a vector constant on groups g (counts c_g, values x_g) the constraint "sum of the s smallest
>= h(s)" is written with the exact lifting  s*lam_s - sum_g c_g mu_{s,g} >= h(s),  mu_{s,g} >= lam_s - x_g,
mu >= 0  (sum of s smallest = max_lam [s lam - sum_i (lam - x_i)^+]). This is a different method from the lazy
rows of the note's scripts.

Budget F: closed form of Proposition 58(a) (prop:gnw(a)). Best anchors: r in the core with m = (1-F) r + F p in the core, at
F_used = F (1 - FREL).

a_min = n x smallest share over best anchors = share from the best anchor of largest welfare. By symmetry within
classes it is attained at a class-constant anchor. The maximum of the concave Phi over the class-constant best
anchors, and Phi(x_hat) over the class-constant core, are found by Kelley's cutting planes (tangent cuts), which
give a certified upper bound z and a feasible lower value; the share is bracketed accordingly.

a_max bracket: lower end = share at the class-constant best anchor that minimizes the linear functional
sum_i w_i r_i / v_bar (a feasible best anchor, so its share is <= the largest share); upper end = chord bound: for
each class the least and largest payoff of one member over all best anchors (LP with that member as its own group,
exact by symmetry of the rest), ln above its chord on that interval, then minimize the resulting class-symmetric
linear lower bound on Phi over best anchors (LP).

Usage: python limit_game_recheck.py OUT.jsonl  spec spec ...   with spec = name:tau:n
"""
import json
import math
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

FREL = 1e-9
PROFILES = {
    "A3": ([3.0, 2.4, 1.0], [1, 2, 3]),
    "B3": ([5.0, 1.2, 1.0], [1, 2, 2]),
    "C4": ([3.0, 2.2, 1.4, 1.0], [2, 1, 1, 2]),
    "D5": ([5.0, 4.0, 3.0, 2.0, 1.0], [1, 1, 1, 1, 1]),
}


def hfun(s, tau):
    s = np.asarray(s, dtype=float)
    B = math.sqrt(1 + tau)
    out = np.where(s > 0, s * (B - np.sqrt(1 + tau / np.maximum(s, 1e-300))), 0.0) / math.sqrt(2 * math.pi)
    return out


def budget(levels, counts, tau):
    n = sum(counts)
    w = np.repeat(levels, counts)
    w = np.sort(w)[::-1]
    W = w.sum()
    hn = float(hfun(n, tau))
    best, tbest = 1.0, None
    for t in range(1, n):
        Pt = hn * w[:t].sum() / W
        lhs = hn - float(hfun(n - t, tau))
        if Pt > lhs:
            r = (hn - float(hfun(n - t, tau)) - float(hfun(t, tau))) / (Pt - float(hfun(t, tau)))
            if r < best:
                best, tbest = r, t
    return best, tbest


class Poly:
    """Polytope in group values x_g (and slack vars) for core, or best-anchor set."""

    def __init__(self, counts, tau, F=None, pvals=None):
        self.counts = np.asarray(counts, dtype=float)
        G = len(counts)
        n = int(self.counts.sum())
        self.G, self.n = G, n
        hs = hfun(np.arange(1, n), tau)
        blocks = [None] if F is None else [None, (F, pvals)]
        rows, cols, vals, rhs = [], [], [], []
        nvar = G
        r = 0
        for blk in blocks:
            if blk is None:
                a, b = 1.0, np.zeros(G)
            else:
                Fb, pv = blk
                a, b = 1.0 - Fb, Fb * np.asarray(pv)
            lam0 = nvar
            mu0 = nvar + (n - 1)
            nvar += (n - 1) * (1 + G)
            for s in range(1, n):
                li = lam0 + s - 1
                rows += [r]; cols += [li]; vals += [-float(s)]
                for g in range(G):
                    rows += [r]; cols += [mu0 + (s - 1) * G + g]; vals += [self.counts[g]]
                rhs.append(-hs[s - 1]); r += 1
                for g in range(G):
                    rows += [r, r, r]; cols += [li, g, mu0 + (s - 1) * G + g]; vals += [1.0, -a, -1.0]
                    rhs.append(b[g]); r += 1
        self.nvar = nvar
        self.A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
        self.b = np.array(rhs)
        hn = float(hfun(n, tau))
        Aeq = np.zeros((1, nvar)); Aeq[0, :G] = self.counts
        self.Aeq, self.beq = Aeq, np.array([hn])
        self.bounds = [(None, None)] * G + [(None, None) if (k - G) % (n - 1 + (n - 1) * G) < (n - 1) else (0, None)
                                            for k in range(G, nvar)]
        bnds = [(None, None)] * G
        for blk in blocks:
            bnds += [(None, None)] * (n - 1) + [(0, None)] * ((n - 1) * G)
        self.bounds = bnds

    def lp(self, cvec, extra_A=None, extra_b=None, nz=0):
        c = np.zeros(self.nvar + nz)
        c[:len(cvec)] = cvec[:self.G] if nz == 0 else 0
        if nz:
            c[:self.G] = cvec[:self.G]
            c[self.nvar:] = cvec[self.G:]
        A = self.A
        if nz:
            from scipy.sparse import hstack, vstack, csr_matrix
            A = hstack([A, csr_matrix((A.shape[0], nz))]).tocsr()
        b = self.b
        if extra_A is not None:
            from scipy.sparse import vstack, csr_matrix
            A = vstack([A, csr_matrix(extra_A)]).tocsr()
            b = np.concatenate([b, extra_b])
        Aeq = np.hstack([self.Aeq, np.zeros((1, nz))]) if nz else self.Aeq
        bounds = self.bounds + [(None, None)] * nz
        res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=self.beq, bounds=bounds, method="highs")
        return res


def phi_groups(x, counts, wg):
    return float(np.sum(np.asarray(counts) * np.asarray(wg) * np.log(np.asarray(x) / np.asarray(wg))))


def kelley_max(poly, counts, wg, tol=1e-11, maxit=400):
    """Maximize Phi(x) = sum_g c_g w_g ln(x_g/w_g) over the polytope (x = first G vars). Returns (best_x, lower, upper)."""
    G = poly.G
    cw = np.asarray(counts) * np.asarray(wg)
    res = poly.lp(np.zeros(G))
    if res.status != 0:
        raise RuntimeError("infeasible polytope: " + res.message)
    x = res.x[:G]
    cuts_A, cuts_b = [], []
    best_x, lower = x.copy(), phi_groups(x, counts, wg)
    upper = math.inf
    for it in range(maxit):
        grad = cw / x
        row = np.zeros(poly.nvar + 1)
        row[:G] = -grad
        row[-1] = 1.0
        cuts_A.append(row)
        cuts_b.append(phi_groups(x, counts, wg) - grad @ x)
        cvec = np.zeros(G + 1); cvec[-1] = -1.0
        r = poly.lp(cvec, extra_A=np.array(cuts_A), extra_b=np.array(cuts_b), nz=1)
        if r.status != 0:
            raise RuntimeError("kelley LP failed: " + r.message)
        upper = min(upper, r.x[-1])
        x = r.x[:G]
        val = phi_groups(x, counts, wg)
        if val > lower:
            lower, best_x = val, x.copy()
        if upper - lower <= tol * max(1.0, abs(lower)):
            break
    return best_x, lower, upper, it + 1


def wtilde(levels, counts):
    w = np.asarray(levels); c = np.asarray(counts, dtype=float)
    wb = (w * c).sum() / c.sum()
    hi = w > wb
    ex = (w - wb)
    wt = (c[hi] * w[hi] * ex[hi]).sum() / (c[hi] * ex[hi]).sum()
    upmean = (c[hi] * w[hi]).sum() / c[hi].sum()
    K = (c * (w / wb) * np.log(w / wb)).sum() / c.sum()
    mad = (c * np.abs(w / wb - 1)).sum() / c.sum()
    return wb, wt, upmean, K, mad, int(c[hi].sum())


def run_cell(name, tau, n, chord=True):
    levels, parts = PROFILES[name]
    unit = sum(parts)
    assert n % unit == 0
    counts = [p * n // unit for p in parts]
    t0 = time.time()
    B = math.sqrt(1 + tau); beta = B - 1
    c0 = tau / (2 * math.sqrt(2 * math.pi))
    hn = float(hfun(n, tau)); vbar = hn / n
    W = sum(l * c for l, c in zip(levels, counts))
    pv = [hn * l / W for l in levels]
    F, tmin = budget(levels, counts, tau)
    wb, wt, upm, K, mad, thi = wtilde(levels, counts)
    Fu = F * (1 - FREL)
    core = Poly(counts, tau)
    anch = Poly(counts, tau, F=Fu, pvals=pv)
    xh, xh_lo, xh_up, it1 = kelley_max(core, counts, levels)
    ra, ra_lo, ra_up, it2 = kelley_max(anch, counts, levels)
    Phip = W * math.log(hn / W)
    Phibar = phi_groups([vbar] * len(levels), counts, levels)

    def share(phix, phir):
        return (phix - phir) / (Phip - phir)

    amin_lo = n * share(xh_lo, ra_up)
    amin_hi = n * share(xh_up, ra_lo)
    rec = dict(profile=name, tau=tau, n=n, counts=counts, F=F, nF=n * F, t_min=tmin, t_hi=thi,
               Phi_xhat=[xh_lo, xh_up], Phi_rbest=[ra_lo, ra_up], kelley_iters=[it1, it2],
               a_min=[amin_lo, amin_hi], Phi_xbar_minus_Phi_rbest=Phibar - ra_lo,
               n_share_market=n * share(xh_lo, Phibar))
    formula = tau / (2 * beta) * (wt - levels[-1]) / (wb * K)
    rec.update(formula=formula, rival_upper_mean=tau / (2 * beta) * (upm - levels[-1]) / (wb * K),
               formula_wmax=tau / (2 * beta) * (levels[0] - levels[-1]) / (wb * K),
               formula_finite_c0v=(c0 / vbar) * (wt - levels[-1]) / (wb * K),
               market_limit=tau / (2 * beta) * (wb - levels[-1]) / (wb * K),
               limit_first_order_gap=(c0 / vbar) * (wt - wb), w_tilde=wt, w_upper_mean=upm, w_bar=wb, K=K)
    G = len(levels)
    lin = anch.lp(np.asarray(levels, dtype=float) * np.asarray(counts))
    rl = lin.x[:G]
    rec["a_max_lower"] = n * share(xh_up, phi_groups(rl, counts, levels))
    if chord:
        lo, hi = [], []
        for g in range(G):
            c2 = list(counts); c2[g] -= 1; c2.append(1)
            pv2 = list(pv) + [pv[g]]
            P2 = Poly(c2, tau, F=Fu, pvals=pv2)
            e = np.zeros(G + 1); e[-1] = 1.0
            if c2[g] == 0:
                c2[g] = 0
            r1 = P2.lp(e); r2 = P2.lp(-e)
            lo.append(r1.x[G]); hi.append(r2.x[G])
        lo, hi = np.array(lo), np.array(hi)
        slope = np.where(hi - lo > 1e-14, (np.log(hi) - np.log(lo)) / np.maximum(hi - lo, 1e-300), 1 / lo)
        cw = np.asarray(levels) * np.asarray(counts)
        rc = anch.lp(cw * slope)
        xs = rc.x[:G]
        lowerPhi = float(np.sum(cw * (np.log(lo) + slope * (xs - lo) - np.log(levels))))
        rec["a_max_upper"] = n * share(xh_up, lowerPhi)
        rec["member_intervals"] = [lo.tolist(), hi.tolist()]
    rec["seconds"] = time.time() - t0
    return rec


if __name__ == "__main__":
    out = sys.argv[1]
    with open(out, "a") as f:
        for spec in sys.argv[2:]:
            name, tau, n = spec.split(":")
            tau = eval(tau)
            chord = int(n) <= 960
            rec = run_cell(name, float(tau), int(n), chord=chord)
            f.write(json.dumps(rec) + "\n"); f.flush()
            am = rec["a_min"]
            print(f"{name} tau={tau} n={n} t={rec['t_min']}/{rec['t_hi']} amin=[{am[0]:.6f},{am[1]:.6f}] "
                  f"formula={rec['formula']:.6f} ratio={am[0]/rec['formula']:.5f} rival={rec['rival_upper_mean']:.5f} "
                  f"amax_up={rec.get('a_max_upper', float('nan')):.6f} {rec['seconds']:.1f}s", flush=True)
