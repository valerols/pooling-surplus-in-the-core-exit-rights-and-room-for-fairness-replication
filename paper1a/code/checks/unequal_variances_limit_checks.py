"""unequal_variances_limit_checks.py: the limit of the tightness ratio of the limit game of two-sided games with a
common normal shock and member-specific normal noise variances, as the number of members grows.

Run from paper1a:   python code/checks/unequal_variances_limit_checks.py
Reads nothing. Writes results/unequal-variances-limit/checks.json. Master seed 20261207; every random draw uses
numpy.random.default_rng([20261207, check, instance]), and the seeds are written into the record. Takes about four
minutes.

Model. Positions z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau_i), all independent, price gap one, no storage.
The limit game gives coalition S the expected value per market
    u(S) = c0 [ sum_{i in S} sqrt(1 + tau_i) - sqrt(|S|^2 + tau(S)) ],      c0 = (2 pi)^(-1/2),
and the expected market split is xbar_i = c0 [ sqrt(1 + tau_i) - (n + tau_i)/sqrt(n^2 + tau(N)) ]. The isolation cost
of S is iota(S) = xbar(S) - u(S). The target is the needs-based split pbar = u(N) w/W, F is the claims budget of
(u, pbar), Pi the pivotal surplus, L = sum_i |pbar_i - xbar_i| and r = F L/(2 Pi).

A class design has K classes of members with shares q_c, variances tau_c and needs weights w_c. Write
beta_c = sqrt(1 + tau_c) - 1, delta_c = (q.beta) w_c/(q.w) - beta_c, taubar = q.tau, Lambda = sum_c q_c |delta_c|, and
for a vector 0 <= nu <= q with sigma = sum_c nu_c > 0,
    Phi(nu) = tau(nu)/sigma - 2 tau(nu) + sigma taubar,       tau(nu) = sum_c nu_c tau_c.
The fluid program is
    a* = max a  subject to  g.q = 0,  g(nu) + Phi(nu) >= 0  and  g(nu) + 2 a delta(nu) + Phi(nu) >= 0
         for every 0 <= nu <= q with 0 < sigma < 1,
and rho* = a* Lambda/taubar. Multiplied by sigma, each constraint is, for fixed sigma, linear in nu, so it holds on the
box if and only if the quadratic sigma (h.nu) + tau(nu) (h = g - 2 tau + taubar, plus 2 a delta for the second row) is
nonnegative on every edge of the box.

What is computed, and how.
  L1  The closed form iota(S) = c0 N(S)/((n^2 + tau(N))(A + B)), N(S) = (n - s)^2 tau(S) + s^2 tau(N - S)
      + tau(S) tau(N - S), against xbar(S) - u(S) in 50-digit arithmetic, for random profiles and coalitions; the factor
      kappa(S) = 2 iota(S)/(c0 Phi) against its two bounds; delta at size n against its limit; n times a member's
      headroom against tau_i/2.
  L2  The fluid program by linear programming with exact separation on the edges of the box (HiGHS, floating point)
      for the named designs, with the one-coalition bound and the pivotal value taubar/Lambda.
  L3  The budget of the limit game at finite n by the class program (HiGHS), against the fluid value: K = 2 up to
      n = 960 and K = 3 up to n = 240, the four-class designs up to n = 1024 with the reduction to variance groups
      (checked against the unreduced class program at n = 32, 64).
  L4  Certificates in exact arithmetic over Q(sqrt A, sqrt B) (rational coordinates, signs decided by an exact zero
      test and ball arithmetic): a feasible g for the fluid program whose value equals an explicit upper bound, for
      the designs with noise standard deviations 0.2/0.4 and 0.1/0.5, for two two-class designs, and for the design
      with deviations +1/-1 and two variance levels at ratios 2 and 5; and a certified strict gap between the fluid
      value and the one-coalition bound in the last design at ratio 2.
  L5  Random designs (K = 2 to 5): the fluid value against the one-coalition and two-coalition bounds, the bound
      1 - max_c q_c^2 (tau_c - taubar)^+/((1 - q_c) taubar), the floor taumin/taubar, the symmetry delta -> -delta,
      the two-class closed form, and equal variances.
  L6  Monte Carlo, three independent runs of one finite game (n = 64, T = 400,000 markets, design 0.2/0.4): the
      statistics of the upper bound of the joint limit (isolation cost of the coalition, sum of headrooms, pivotal
      surplus, class sums of p - x*) against their limit-game means, with standard errors over 40 blocks of markets,
      and the bound itself.
  L7  Two profiles that differ by at most eps member by member (n = 8, all 254 coalitions): |F'/F - 1|/eps.
  L8  A product law (variance uniform on [0.02, 0.30], needs weight uniform on [1, 2]) discretized on m x m cells:
      the fluid value for m = 2 to 12 (one linear program with the constraints of a grid of sizes in dual form).
The checks look for errors in the proofs; the proofs do not rest on them, except that the values printed as
certified in L4 are certified here.
"""
from __future__ import annotations

import itertools
import json
import math
import platform
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import flint
import mpmath
import numpy as np
import scipy
from scipy.optimize import linprog

SEED = 20261207
OUT = Path(__file__).resolve().parents[2] / "results" / "unequal-variances-limit" / "checks.json"
C0 = 1.0 / math.sqrt(2 * math.pi)


def make_field(A, B):
    """The field Q(sqrt A, sqrt B) for integers A, B with A, B and AB not squares (the basis is then independent
    over Q). Elements have exact rational coordinates; zero is tested exactly and the sign of a nonzero element is
    read from a ball that excludes zero."""
    for m in (A, B, A * B):
        assert math.isqrt(m) ** 2 != m

    class E:
        __slots__ = ("c",)

        def __init__(self, c0=0, c1=0, c2=0, c3=0):
            self.c = (Fr(c0), Fr(c1), Fr(c2), Fr(c3))

        @staticmethod
        def of(x):
            return x if isinstance(x, E) else E(x)

        def __add__(self, o):
            o = E.of(o)
            return E(*(a + b for a, b in zip(self.c, o.c)))

        __radd__ = __add__

        def __neg__(self):
            return E(*(-a for a in self.c))

        def __sub__(self, o):
            return self + (-E.of(o))

        def __rsub__(self, o):
            return E.of(o) + (-self)

        def __mul__(self, o):
            o = E.of(o)
            a0, a1, a2, a3 = self.c
            b0, b1, b2, b3 = o.c
            return E(a0 * b0 + A * a1 * b1 + B * a2 * b2 + A * B * a3 * b3,
                     a0 * b1 + a1 * b0 + B * (a2 * b3 + a3 * b2),
                     a0 * b2 + a2 * b0 + A * (a1 * b3 + a3 * b1),
                     a0 * b3 + a3 * b0 + a1 * b2 + a2 * b1)

        __rmul__ = __mul__

        def inv(self):
            a0, a1, a2, a3 = self.c
            conj = E(a0, a1, -a2, -a3)
            nrm = self * conj
            n0, n1, n2, n3 = nrm.c
            assert n2 == 0 and n3 == 0
            d = n0 * n0 - A * n1 * n1
            if d == 0:
                raise ZeroDivisionError
            return conj * E(n0 / d, -n1 / d)

        def __truediv__(self, o):
            return self * E.of(o).inv()

        def __rtruediv__(self, o):
            return E.of(o) * self.inv()

        def is_zero(self):
            return all(a == 0 for a in self.c)

        def ball(self, prec=256):
            old = flint.ctx.prec
            flint.ctx.prec = prec
            try:
                rA, rB = flint.arb(A).sqrt(), flint.arb(B).sqrt()
                basis = (flint.arb(1), rA, rB, rA * rB)
                tot = flint.arb(0)
                for a, b in zip(self.c, basis):
                    tot += flint.arb(flint.fmpq(a.numerator, a.denominator)) * b
                return tot
            finally:
                flint.ctx.prec = old

        def sign(self):
            if self.is_zero():
                return 0
            prec = 128
            while True:
                x = self.ball(prec)
                if x > 0:
                    return 1
                if x < 0:
                    return -1
                prec *= 2
                assert prec <= 1 << 16

        def __float__(self):
            return float(self.ball(128).mid())

        def text(self, digits=20):
            return self.ball(256).str(digits, radius=False)

    E.sqrtA = E(0, 1, 0, 0)
    E.sqrtB = E(0, 0, 1, 0)
    return E


def edge_quadratics(q, tau, h, E):
    """For the function nu -> sigma (h.nu) + tau(nu) on the box 0 <= nu <= q: decide exactly whether it is nonnegative
    on every edge (one free class c with nu_c = t in [0, q_c], the others at 0 or at q). Returns (ok, the number of
    edges, the number of edges on which the quadratic has an exact zero, the edges that fail)."""
    K = len(q)
    bad, zeros, edges = [], 0, 0
    for c in range(K):
        others = [j for j in range(K) if j != c]
        for bits in itertools.product((0, 1), repeat=K - 1):
            J = [j for j, b in zip(others, bits) if b]
            sJ = sum((q[j] for j in J), Fr(0))
            hJ = sum((E.of(h[j]) * q[j] for j in J), E(0))
            tJ = sum((tau[j] * q[j] for j in J), Fr(0))
            a2 = E.of(h[c])
            a1 = hJ + a2 * sJ + tau[c]
            a0 = hJ * sJ + tJ
            end = a2 * q[c] * q[c] + a1 * q[c] + a0
            ok = a0.sign() >= 0 and end.sign() >= 0
            zero = a0.is_zero() or end.is_zero()
            if ok and a2.sign() > 0:
                tv = -a1 / (a2 * 2)
                if tv.sign() > 0 and (tv - q[c]).sign() < 0:
                    disc = a2 * a0 * 4 - a1 * a1
                    ok = disc.sign() >= 0
                    zero = zero or disc.is_zero()
            edges += 1
            zeros += int(zero)
            if not ok:
                bad.append((c, J))
    return (not bad), edges, zeros, bad


def fluid_certificate(q, tau, delta, g, a, E):
    """Exact check that (g, a) is feasible for the fluid program: g.q = 0 and both rows nonnegative on every edge."""
    K = len(q)
    taubar = sum((tau[c] * q[c] for c in range(K)), Fr(0))
    mean = sum((E.of(g[c]) * q[c] for c in range(K)), E(0))
    hA = [E.of(g[c]) - 2 * tau[c] + taubar for c in range(K)]
    hM = [hA[c] + E.of(a) * 2 * E.of(delta[c]) for c in range(K)]
    okA, nA, zA, badA = edge_quadratics(q, tau, hA, E)
    okM, nM, zM, badM = edge_quadratics(q, tau, hM, E)
    return dict(mean_zero=mean.is_zero(), anchor_rows_ok=okA, mix_rows_ok=okM, edges_per_row=nA,
                edges_with_exact_zero=[zA, zM], feasible=bool(mean.is_zero() and okA and okM),
                failing_edges=[str(badA), str(badM)] if (badA or badM) else [])


def phi_exact(nu, q, tau, E):
    """Phi(nu) in exact arithmetic, with Phi(q) = 0."""
    K = len(q)
    taubar = sum((tau[c] * q[c] for c in range(K)), Fr(0))
    sig = sum((E.of(nu[c]) for c in range(K)), E(0))
    tn = sum((E.of(nu[c]) * tau[c] for c in range(K)), E(0))
    if (sig - 1).is_zero():
        return E(0)
    return tn / sig - tn * 2 + sig * taubar


def two_coalition_bound_exact(q, tau, delta, nu1, nu2, E):
    """[tau(omega) + Phi(nu1) + Phi(nu2)] / (2 (delta^+(omega) - delta(nu2))), omega = nu1 + nu2 - q >= 0."""
    K = len(q)
    om = [E.of(nu1[c]) + E.of(nu2[c]) - q[c] for c in range(K)]
    assert all(o.sign() >= 0 for o in om)
    assert all(E.of(v).sign() >= 0 and (E.of(v) - q[c]).sign() <= 0 for nu in (nu1, nu2) for c, v in enumerate(nu))
    num = sum((om[c] * tau[c] for c in range(K)), E(0)) + phi_exact(nu1, q, tau, E) + phi_exact(nu2, q, tau, E)
    dplus = sum((om[c] * E.of(delta[c]) for c in range(K) if E.of(delta[c]).sign() > 0), E(0))
    d2 = sum((E.of(nu2[c]) * E.of(delta[c]) for c in range(K)), E(0))
    den = (dplus - d2) * 2
    assert den.sign() > 0
    return num / den


def fluid_data(q, tau, w):
    q, tau, w = (np.array(x, float) for x in (q, tau, w))
    beta = np.sqrt(1 + tau) - 1
    delta = (q @ beta) * w / (q @ w) - beta
    return q, tau, delta


def box_edges(q):
    K = len(q)
    out = []
    for c in range(K):
        others = [j for j in range(K) if j != c]
        for bits in itertools.product((0, 1), repeat=K - 1):
            base = np.zeros(K)
            for j, b in zip(others, bits):
                base[j] = q[j] * b
            out.append((c, base))
    return out


def phi(P, tau, taubar):
    s = P.sum(axis=1)
    tn = P @ tau
    return tn / s - 2 * tn + s * taubar


LP_OPTS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)


def fluid_value(q, tau, delta, tol=1e-8, max_rounds=200):
    """The fluid program by cutting planes. Start from the caps g_c <= tau_c and g_c + 2 a delta_c <= tau_c and the
    unions of classes; then add, for each row and each edge of the box, the minimizer of the edge's quadratic whenever
    it is violated. Returns a*, g, the rows with positive multipliers."""
    q, tau, delta = (np.array(x, float) for x in (q, tau, delta))
    K = len(q)
    taubar = float(q @ tau)
    edges = box_edges(q)
    pts = [np.array(b, float) * q for b in itertools.product((0, 1), repeat=K) if 0 < sum(b) < K]
    rows = [("anchor", p) for p in pts] + [("mix", p) for p in pts]
    caps_A = np.vstack([np.hstack([np.eye(K), np.zeros((K, 1))]), np.hstack([np.eye(K), 2 * delta[:, None]])])
    caps_b = np.concatenate([tau, tau])
    for _ in range(max_rounds):
        P = np.array([p for _, p in rows])
        ph = phi(P, tau, taubar)
        mixcol = np.array([2 * (p @ delta) if kind == "mix" else 0.0 for kind, p in rows])
        A = np.vstack([np.hstack([-P, -mixcol[:, None]]), caps_A])
        b = np.concatenate([ph, caps_b])
        res = linprog(np.r_[np.zeros(K), -1.0], A_ub=A, b_ub=b, A_eq=[np.r_[q, 0.0]], b_eq=[0.0],
                      bounds=[(None, None)] * K + [(0, None)], method="highs", options=LP_OPTS)
        assert res.status == 0
        g, a = res.x[:K], float(res.x[K])
        new = []
        for kind in ("anchor", "mix"):
            h = g - 2 * tau + taubar + (2 * a * delta if kind == "mix" else 0.0)
            for c, base in edges:
                sJ, hJ, tJ = base.sum(), base @ h, base @ tau
                a2, a1, a0 = h[c], hJ + sJ * h[c] + tau[c], sJ * hJ + tJ
                cand = [0.0, q[c]]
                if a2 > 0:
                    tv = -a1 / (2 * a2)
                    if 0 < tv < q[c]:
                        cand.append(tv)
                for t in cand:
                    s = sJ + t
                    if s < 1e-9 or s > 1 - 1e-9:
                        continue
                    if a2 * t * t + a1 * t + a0 < -tol * s * (1 - s):
                        nu = base.copy()
                        nu[c] = t
                        new.append((kind, nu))
        seen = {(kind, tuple(np.round(p, 12))) for kind, p in rows}
        new = [(kind, p) for kind, p in new if (kind, tuple(np.round(p, 12))) not in seen]
        if not new:
            break
        rows += new
    mu = -res.ineqlin.marginals
    act = []
    for j in np.flatnonzero(mu > 1e-7 * mu.max()):
        if j < len(rows):
            act.append(dict(row=rows[j][0], shares_of_classes=np.round(rows[j][1] / q, 6).tolist()))
        else:
            act.append(dict(row="cap-anchor" if j - len(rows) < K else "cap-mix", cls=int((j - len(rows)) % K)))
    return a, g, act


def fluid_value_sizes(q, tau, delta, M=300):
    """The fluid program for many classes, as one linear program. For each size sigma = j/M and each row, the
    constraint min over {0 <= nu <= q, sum nu = sigma} of sum_c nu_c (sigma h_c + tau_c) >= 0 is written through
    its dual: there are lam and mu_c >= 0 with sigma lam - sum_c q_c mu_c >= 0 and lam - mu_c <= sigma h_c + tau_c.
    Only the sizes on the grid are imposed, so the value is at least a* (a relaxation in sigma alone)."""
    from scipy.sparse import lil_matrix
    q, tau, delta = (np.array(x, float) for x in (q, tau, delta))
    K = len(q)
    taubar = float(q @ tau)
    sig = np.arange(1, M) / M
    nb = 2 * len(sig)
    nvar = K + 1 + nb * (1 + K)
    A = lil_matrix((nb * (K + 1) + 2 * K, nvar))
    b = np.zeros(nb * (K + 1) + 2 * K)
    r = 0
    for kind in range(2):
        for j, sg in enumerate(sig):
            base = K + 1 + (kind * len(sig) + j) * (1 + K)
            A[r, base] = -sg
            A[r, base + 1: base + 1 + K] = q
            r += 1
            for c in range(K):
                A[r, base] = 1.0
                A[r, base + 1 + c] = -1.0
                A[r, c] = -sg
                if kind == 1:
                    A[r, K] = -2 * sg * delta[c]
                b[r] = sg * (taubar - 2 * tau[c]) + tau[c]
                r += 1
    for c in range(K):
        A[r, c] = 1.0
        b[r] = tau[c]
        r += 1
        A[r, c] = 1.0
        A[r, K] = 2 * delta[c]
        b[r] = tau[c]
        r += 1
    cost = np.zeros(nvar)
    cost[K] = -1.0
    Aeq = lil_matrix((1, nvar))
    Aeq[0, :K] = q
    bounds = [(None, None)] * K + [(0, None)]
    for _ in range(nb):
        bounds += [(None, None)] + [(0, None)] * K
    res = linprog(cost, A_ub=A.tocsr(), b_ub=b, A_eq=Aeq.tocsr(), b_eq=[0.0], bounds=bounds, method="highs")
    assert res.status == 0
    return float(res.x[K]), res.x[:K]


def one_coalition_bound(q, tau, delta, m=400):
    """Min over the edges of the box (m points each) of R(nu) = [(1 - sigma) tau(nu)/sigma + sigma taubar]
    / (2 max(delta^+(nu), delta^-(nu)))."""
    q, tau, delta = (np.array(x, float) for x in (q, tau, delta))
    taubar = float(q @ tau)
    dp, dm = np.maximum(delta, 0), np.maximum(-delta, 0)
    best, arg = np.inf, None
    ts = np.linspace(0, 1, m + 1)
    for c, base in box_edges(q):
        P = np.repeat(base[None, :], m + 1, axis=0)
        P[:, c] = q[c] * ts
        s = P.sum(axis=1)
        keep = s > 1e-9
        P, s = P[keep], s[keep]
        num = (1 - s) * (P @ tau) / s + s * taubar
        den = 2 * np.maximum(P @ dp, P @ dm)
        val = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.inf)
        j = int(val.argmin())
        if val[j] < best:
            best, arg = float(val[j]), np.round(P[j] / q, 4).tolist()
    return best, arg


def two_coalition_bound_grid(q, tau, delta, levels):
    """Min over nu1, nu2 on a grid (each class at the given fractions of its share) with nu1 + nu2 >= q of
    [tau(omega) + Phi(nu1) + Phi(nu2)]/(2 (delta^+(omega) - delta(nu2))), Phi(q) = 0."""
    q, tau, delta = (np.array(x, float) for x in (q, tau, delta))
    K = len(q)
    taubar = float(q @ tau)
    grid = np.array(list(itertools.product(levels, repeat=K))) * q
    s = grid.sum(axis=1)
    tn = grid @ tau
    ph = np.full(len(grid), np.inf)
    pos = s > 1e-12
    ph[pos] = tn[pos] / s[pos] - 2 * tn[pos] + s[pos] * taubar
    ph[np.abs(s - 1) < 1e-12] = 0.0
    dl = grid @ delta
    dp = np.maximum(delta, 0)
    best = np.inf
    for i in np.flatnonzero(np.isfinite(ph)):
        om = grid[i][None, :] + grid - q[None, :]
        ok = (om >= -1e-12).all(axis=1) & np.isfinite(ph)
        den = 2 * (om @ dp - dl)
        good = ok & (den > 1e-12)
        if good.any():
            val = (om[good] @ tau + ph[i] + ph[good]) / den[good]
            best = min(best, float(val.min()))
    return best


class Design:
    def __init__(self, cnt, tau, w):
        self.cnt = np.array(cnt, dtype=np.int64)
        self.tau = np.array(tau, float)
        self.w = np.array(w, float)
        self.s = np.sqrt(1 + self.tau)
        self.n = n = int(self.cnt.sum())
        self.V = float(self.u_many(self.cnt[None, :])[0])
        self.W = float((self.cnt * self.w).sum())
        self.p = self.V * self.w / self.W
        Sig = math.sqrt(n * n + float((self.cnt * self.tau).sum()))
        self.x = C0 * (self.s - (n + self.tau) / Sig)
        K = len(self.cnt)
        self.M = self.V - self.u_many(self.cnt[None, :] - np.eye(K, dtype=np.int64))
        self.Pi = float((self.cnt * self.M).sum() - self.V)
        self.L = float((self.cnt * np.abs(self.p - self.x)).sum())

    def u_many(self, Kc):
        m = Kc.sum(axis=1).astype(float)
        return C0 * (Kc @ self.s - np.sqrt(m * m + Kc @ self.tau))


def count_vectors(d, reduce_groups):
    """All proper vectors of class counts; with reduce_groups, classes of equal variance in groups of two are kept
    only at the two extreme splits of each group count (the constraints are affine in the split)."""
    K = len(d.cnt)
    if not reduce_groups:
        grids = np.meshgrid(*[np.arange(c + 1) for c in d.cnt], indexing="ij")
        Kc = np.stack([g.ravel() for g in grids], axis=1)
    else:
        groups = {}
        for c in range(K):
            groups.setdefault(float(d.tau[c]), []).append(c)
        assert all(len(v) <= 2 for v in groups.values())
        per_group = []
        for cls in groups.values():
            opts = []
            if len(cls) == 1:
                for m in range(d.cnt[cls[0]] + 1):
                    opts.append({cls[0]: m})
            else:
                c1, c2 = cls
                for m in range(d.cnt[c1] + d.cnt[c2] + 1):
                    for k1 in {max(0, m - int(d.cnt[c2])), min(int(d.cnt[c1]), m)}:
                        opts.append({c1: k1, c2: m - k1})
            per_group.append(opts)
        rows = []
        for combo in itertools.product(*per_group):
            v = [0] * K
            for part in combo:
                for c, k in part.items():
                    v[c] = k
            rows.append(v)
        Kc = np.array(rows, dtype=np.int64)
    keep = (Kc.sum(axis=1) > 0) & ~(Kc == d.cnt).all(axis=1)
    return Kc[keep]


def class_program(d, reduce_groups=False):
    """The budget of the limit game over anchors constant on classes. Returns F and the binding count vectors."""
    K = len(d.cnt)
    Kc = count_vectors(d, reduce_groups)
    uk = d.u_many(Kc)
    pk = Kc @ d.p
    A = np.vstack([np.hstack([-Kc, -uk[:, None]]), np.hstack([-Kc, -pk[:, None]])]).astype(float)
    b = np.concatenate([-uk, -uk])
    res = linprog(np.r_[np.zeros(K), -1.0], A_ub=A, b_ub=b, A_eq=[np.r_[d.cnt, d.V]], b_eq=[d.V],
                  bounds=[(None, None)] * K + [(0.0, 1.0)], method="highs")
    assert res.status == 0
    F = float(res.x[K])
    mu = -res.ineqlin.marginals
    m = len(Kc)
    act = [dict(counts=Kc[j % m].tolist(), row="anchor" if j < m else "mix")
           for j in np.flatnonzero(mu > 1e-7 * mu.max())]
    return F, act


def full_program(tau, w):
    """The budget of the limit game over all 2^n - 2 coalitions (small n, any profile)."""
    tau, w = np.array(tau, float), np.array(w, float)
    n = len(tau)
    s = np.sqrt(1 + tau)
    masks = np.array(list(itertools.product((0, 1), repeat=n)), dtype=float)
    masks = masks[(masks.sum(axis=1) > 0) & (masks.sum(axis=1) < n)]
    m = masks.sum(axis=1)
    u = C0 * (masks @ s - np.sqrt(m * m + masks @ tau))
    V = C0 * (s.sum() - math.sqrt(n * n + tau.sum()))
    p = V * w / w.sum()
    A = np.vstack([np.hstack([-masks, -u[:, None]]), np.hstack([-masks, -(masks @ p)[:, None]])])
    b = np.concatenate([-u, -u])
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=A, b_ub=b, A_eq=[np.r_[np.ones(n), V]], b_eq=[V],
                  bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs")
    assert res.status == 0
    return float(res.x[n])


def check_L1():
    mpmath.mp.dps = 50
    out = dict(seeds=[], instances=0, max_identity_error=0.0, min_kappa_minus_lower=None, min_upper_minus_kappa=None,
               max_n_times_delta_error_over_bound=0.0, max_n_times_headroom_error=0.0)
    lo_gap, up_gap = [], []
    for j in range(40):
        seed = [SEED, 1, j]
        rng = np.random.default_rng(seed)
        out["seeds"].append(seed)
        n = int(rng.integers(3, 200))
        tmin, tmax = 0.01, float(rng.uniform(0.05, 2.0))
        tau = rng.uniform(tmin, tmax, n)
        w = rng.uniform(1.0, 3.0, n)
        T = mpmath.fsum(mpmath.mpf(float(t)) for t in tau)
        Sig = mpmath.sqrt(n * n + T)
        taubar = T / n
        for _ in range(25):
            s = int(rng.integers(1, n))
            S = rng.choice(n, size=s, replace=False)
            t = mpmath.fsum(mpmath.mpf(float(tau[i])) for i in S)
            Aa = mpmath.sqrt(s * s + t)
            Bb = (s * n + t) / Sig
            direct = Aa - Bb
            N = (n - s) ** 2 * t + s * s * (T - t) + t * (T - t)
            closed = N / ((n * n + T) * (Aa + Bb))
            out["max_identity_error"] = max(out["max_identity_error"], float(abs(direct - closed)))
            sg = mpmath.mpf(s) / n
            Phi = (t / n) / sg - 2 * (t / n) + sg * taubar
            kappa = 2 * direct / Phi
            lower = 1 / ((1 + taubar / n) * mpmath.sqrt(1 + mpmath.mpf(tmax) / s))
            upper = 1 + mpmath.mpf(tmax) ** 2 / (n * tmin)
            lo_gap.append(float(kappa - lower))
            up_gap.append(float(upper - kappa))
            out["instances"] += 1
        beta = np.sqrt(1 + tau) - 1
        y = w / w.mean()
        delta_lim = beta.mean() * y - beta
        d = Design(np.ones(n, dtype=np.int64), tau, w)
        delta_n = (d.p - d.x) / C0
        bound = tau.max() * (1 + y.max() / 2) / n
        out["max_n_times_delta_error_over_bound"] = max(out["max_n_times_delta_error_over_bound"],
                                                        float(np.abs(delta_n - delta_lim).max() / bound))
        head = (d.M - d.x) * 2 * n / C0
        out["max_n_times_headroom_error"] = max(out["max_n_times_headroom_error"],
                                                float(n * np.abs(head - tau).max()))
    out["min_kappa_minus_lower"] = min(lo_gap)
    out["min_upper_minus_kappa"] = min(up_gap)
    out["passed"] = bool(out["max_identity_error"] < 1e-40 and min(lo_gap) >= 0 and min(up_gap) >= 0
                         and out["max_n_times_delta_error_over_bound"] <= 1.0)
    return out


NAMED = {
    "four classes, sd 0.2/0.4, needs 1,2,1,2": ([.25] * 4, [.04, .04, .16, .16], [1, 2, 1, 2]),
    "four classes, sd 0.1/0.5, needs 1,2,1,2": ([.25] * 4, [.01, .01, .25, .25], [1, 2, 1, 2]),
    "four classes, sd 0.25/0.25, needs 1,2,1,2": ([.25] * 4, [.0625] * 4, [1, 2, 1, 2]),
    "four classes, sd 0.25/0.30, needs 1,2,1,2": ([.25] * 4, [.0625, .0625, .09, .09], [1, 2, 1, 2]),
    "two classes, variances 0.04/0.16, needs 1,2": ([.5, .5], [.04, .16], [1, 2]),
    "two classes, variances 0.04/0.16, needs 2,1": ([.5, .5], [.04, .16], [2, 1]),
    "two classes, shares 1/4,3/4, variances 0.5/0.1, equal needs": ([.25, .75], [.5, .1], [1, 1]),
    "two classes, variances 0.0625/0.07, needs 1,2": ([.5, .5], [.0625, .07], [1, 2]),
    "three classes, variances 0.05/0.1/0.3, needs 1,1,2": ([1 / 3] * 3, [.05, .1, .3], [1, 1, 2]),
}


def check_L2():
    out = {}
    for name, (q, tau, w) in NAMED.items():
        qq, tt, delta = fluid_data(q, tau, w)
        a, g, act = fluid_value(qq, tt, delta)
        taubar, Lam = float(qq @ tt), float(qq @ np.abs(delta))
        a1, arg = one_coalition_bound(qq, tt, delta, m=2000)
        out[name] = dict(shares=list(map(float, q)), variances=list(map(float, tau)), needs=list(map(float, w)),
                         delta=delta.tolist(), taubar=taubar, Lambda=Lam, a_star=a, rho_star=a * Lam / taubar,
                         pivotal_a=taubar / Lam, g=g.tolist(), binding_rows=act,
                         one_coalition_bound=a1, one_coalition_rho=a1 * Lam / taubar, one_coalition_argmin_shares=arg)
    rows = []
    for ratio in (1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 8.0, 10.0, 30.0):
        tL, tH = 1.0, ratio
        q, tau, delta = np.array([.25] * 4), np.array([tL, tH, tL, tH]), np.array([1., 1., -1., -1.])
        a, g, act = fluid_value(q, tau, delta)
        taubar = (tL + tH) / 2
        a1, arg = one_coalition_bound(q, tau, delta, m=2000)
        rows.append(dict(ratio=ratio, rho_star=a / taubar, one_coalition_rho=a1 / taubar,
                         two_coalition_formula=1 - (3 - 2 * math.sqrt(2)) * (tH - tL) / (2 * taubar),
                         collection_of_low_class=0.5 + 1.5 * tL / taubar,
                         min_of_the_two=min(1 - (3 - 2 * math.sqrt(2)) * (tH - tL) / (2 * taubar),
                                            0.5 + 1.5 * tL / taubar)))
    out["deviations +1/-1, variances L,H,L,H"] = rows
    return out


def check_L3():
    out = {}
    plan = {
        "two classes, variances 0.04/0.16, needs 1,2": [60, 120, 240, 480, 960],
        "two classes, variances 0.04/0.16, needs 2,1": [60, 120, 240, 480, 960],
        "two classes, shares 1/4,3/4, variances 0.5/0.1, equal needs": [60, 120, 240, 480],
        "two classes, variances 0.0625/0.07, needs 1,2": [60, 120, 240, 480],
        "three classes, variances 0.05/0.1/0.3, needs 1,1,2": [30, 60, 120, 240],
        "four classes, sd 0.2/0.4, needs 1,2,1,2": [16, 32, 64, 128, 256, 512, 1024],
        "four classes, sd 0.1/0.5, needs 1,2,1,2": [16, 32, 64, 128, 256, 512, 1024],
        "four classes, sd 0.25/0.30, needs 1,2,1,2": [64, 256, 1024],
    }
    for name, sizes in plan.items():
        q, tau, w = NAMED[name]
        qq, tt, delta = fluid_data(q, tau, w)
        a, _, _ = fluid_value(qq, tt, delta)
        taubar, Lam = float(qq @ tt), float(qq @ np.abs(delta))
        four = len(q) == 4
        rows = []
        for n in sizes:
            cnt = [int(round(n * x)) for x in q]
            assert sum(cnt) == n
            d = Design(cnt, tau, w)
            F, act = class_program(d, reduce_groups=four)
            rows.append(dict(n=n, nF=n * F, r=F * d.L / (2 * d.Pi), n_times_nF_minus_a_star=n * (n * F - a),
                             two_n_Pi_over_L=2 * n * d.Pi / d.L, binding=act))
        out[name] = dict(a_star=a, rho_star=a * Lam / taubar, taubar_over_Lambda=taubar / Lam, sizes=rows)
    red = []
    for name in ("four classes, sd 0.2/0.4, needs 1,2,1,2", "four classes, sd 0.1/0.5, needs 1,2,1,2"):
        q, tau, w = NAMED[name]
        for n in (32, 64):
            d = Design([n // 4] * 4, tau, w)
            red.append(abs(class_program(d, True)[0] - class_program(d, False)[0]))
    out["reduction_to_variance_groups_max_difference"] = max(red)
    return out


def check_L4():
    out = {}
    E = make_field(26, 29)
    q = [Fr(1, 4)] * 4
    tau = [Fr(1, 25), Fr(1, 25), Fr(4, 25), Fr(4, 25)]
    wts = [Fr(1), Fr(2), Fr(1), Fr(2)]
    beta = [E.sqrtA / 5 - 1, E.sqrtA / 5 - 1, E.sqrtB / 5 - 1, E.sqrtB / 5 - 1]

    def deltas(q, beta, wts, E):
        bb = sum((beta[c] * q[c] for c in range(len(q))), E(0))
        wb = sum((wts[c] * q[c] for c in range(len(q))), Fr(0))
        return [bb * (wts[c] / wb) - beta[c] for c in range(len(q))]

    def summary(q, tau, delta, g, a, bound, E, extra=None):
        K = len(q)
        taubar = sum((tau[c] * q[c] for c in range(K)), Fr(0))
        Lam = sum(((delta[c] if delta[c].sign() > 0 else -delta[c]) * q[c] for c in range(K)), E(0))
        cert = fluid_certificate(q, tau, delta, g, a, E)
        rho = E.of(a) * Lam / taubar
        res = dict(certificate=cert, value_equals_upper_bound=(E.of(a) - bound).is_zero(),
                   a_star=E.of(a).text(), rho_star=rho.text(), taubar=str(taubar), Lambda=Lam.text(),
                   delta=[x.text() for x in delta], g=[E.of(x).text() for x in g],
                   certified=bool(cert["feasible"] and (E.of(a) - bound).is_zero()))
        if extra:
            res.update(extra)
        return res, rho

    delta = deltas(q, beta, wts, E)
    nu_hat = [q[0], q[1], Fr(0), Fr(0)]
    bound = two_coalition_bound_exact(q, tau, delta, nu_hat, q, E)
    a = bound
    g = [tau[0] - a * 2 * delta[0], tau[1] - a * 2 * delta[1], Fr(3, 50), Fr(7, 50)]
    res, rho = summary(q, tau, delta, g, a, bound, E,
                       dict(upper_bound="one coalition: the two low-variance classes, with their caps"))
    res["rho_star_equals_7_over_10"] = (rho - Fr(7, 10)).is_zero()
    kA = two_coalition_bound_exact(q, tau, delta, [Fr(0), q[1], Fr(0), Fr(0)], q, E)
    Lam = sum(((d if d.sign() > 0 else -d) * q[c] for c, d in enumerate(delta)), E(0))
    res["bound_of_the_low_variance_high_need_class_alone_rho"] = (kA * Lam / Fr(1, 10)).text()
    res["strictly_above_rho_star"] = (kA - a).sign() > 0
    out["sd 0.2/0.4"] = res

    E = make_field(101, 5)
    tau = [Fr(1, 100), Fr(1, 100), Fr(1, 4), Fr(1, 4)]
    beta = [E.sqrtA / 10 - 1, E.sqrtA / 10 - 1, E.sqrtB / 2 - 1, E.sqrtB / 2 - 1]
    delta = deltas(q, beta, wts, E)
    bound = two_coalition_bound_exact(q, tau, delta, [Fr(0), q[1], Fr(0), Fr(0)], q, E)
    a = bound
    g = [Fr(-9, 100), tau[1] - a * 2 * delta[1], Fr(21, 100), Fr(3, 100)]
    res, rho = summary(q, tau, delta, g, a, bound, E,
                       dict(upper_bound="one coalition: the class of low variance and high need, with its caps"))
    out["sd 0.1/0.5"] = res

    E = make_field(2, 3)
    two = []
    for (p, tL, tH, dL) in ((Fr(1, 2), Fr(1, 25), Fr(4, 25), Fr(1)), (Fr(1, 4), Fr(1, 10), Fr(1, 2), Fr(-3)),
                            (Fr(2, 3), Fr(1, 5), Fr(1, 4), Fr(1, 7))):
        q2 = [p, 1 - p]
        tau2 = [tL, tH]
        delta2 = [E(dL), E(-dL * p / (1 - p))]
        taubar = p * tL + (1 - p) * tH
        Lam = 2 * p * abs(dL)
        a = E((p * taubar + (1 - p) * tL) / Lam)
        D = tH - tL
        gL, gH = tL - taubar - tL * (1 - p) / p, p * D + tL
        if dL < 0:
            gL, gH = gL + 2 * float_fr(a) * abs(dL), gH - 2 * float_fr(a) * abs(dL) * p / (1 - p)
        cert = fluid_certificate(q2, tau2, delta2, [gL, gH], a, E)
        bound = two_coalition_bound_exact(q2, tau2, delta2, [p, Fr(0)], q2, E) if dL > 0 else \
            two_coalition_bound_exact(q2, tau2, delta2, q2, [p, Fr(0)], E)
        rho = a * Lam / taubar
        two.append(dict(share_low=str(p), tau_low=str(tL), tau_high=str(tH), delta_low=str(dL), certificate=cert,
                        value_equals_upper_bound=(a - bound).is_zero(), rho_star=str(rho.c[0]),
                        closed_form=str(1 - (1 - p) ** 2 * D / taubar),
                        certified=bool(cert["feasible"] and (a - bound).is_zero()
                                       and rho.c[0] == 1 - (1 - p) ** 2 * D / taubar)))
    out["two classes"] = two

    s2 = E.sqrtA
    dev = []
    for tL, tH in ((Fr(1), Fr(2)), (Fr(1), Fr(5))):
        q4 = [Fr(1, 4)] * 4
        tau4 = [tL, tH, tL, tH]
        delta4 = [E(1), E(1), E(-1), E(-1)]
        D = tH - tL
        taubar = (tL + tH) / 2
        a = tL + (s2 - 1) * D
        c = (s2 - 1) * 2
        g = [-(tL + c * D), E(-tL), E(tL), tL + c * D]
        x = s2 * 2 - 2
        nu1 = [q4[0], q4[1], x * q4[2], Fr(0)]
        nu2 = [x * q4[0], Fr(0), q4[2], q4[3]]
        bound = two_coalition_bound_exact(q4, tau4, delta4, nu1, nu2, E)
        cert = fluid_certificate(q4, tau4, delta4, g, a, E)
        rho = a / taubar
        formula = 1 - (3 - s2 * 2) * D / (2 * taubar)
        item = dict(tau_low=str(tL), tau_high=str(tH), certificate=cert,
                    value_equals_two_coalition_bound=(a - bound).is_zero(), rho_star=rho.text(),
                    rho_equals_formula=(rho - formula).is_zero(),
                    certified=bool(cert["feasible"] and (a - bound).is_zero() and (rho - formula).is_zero()))
        if tH == 2:
            ap = Fr(29, 20)
            okp, _, _, _ = edge_quadratics(q4, tau4, [E(taubar - tau4[c2]) - E(ap) * 2 * (1 if c2 < 2 else 0)
                                                    for c2 in range(4)], E)
            okm, _, _, _ = edge_quadratics(q4, tau4, [E(taubar - tau4[c2]) - E(ap) * 2 * (0 if c2 < 2 else 1)
                                                    for c2 in range(4)], E)
            item["one_coalition_bound_at_least"] = str(ap)
            item["one_coalition_bound_certified_above_a_star"] = bool(okp and okm and (E(ap) - a).sign() > 0)
            item["a_star"] = a.text()
        dev.append(item)
    out["deviations +1/-1"] = dev

    ctrl = []
    for tau4 in ([Fr(1, 16)] * 4, [Fr(1, 16), Fr(1, 16), Fr(9, 100), Fr(9, 100)], [Fr(1), Fr(2), Fr(1), Fr(2)]):
        q4 = [Fr(1, 4)] * 4
        delta4 = [E(1), E(3), E(-3), E(-1)]
        taubar = sum(tau4) / 4
        a = E(taubar / 2)
        g = [tau4[c] - a * 2 * (delta4[c] if delta4[c].sign() > 0 else E(0)) for c in range(4)]
        cert = fluid_certificate(q4, tau4, delta4, g, a, E)
        ctrl.append(dict(variances=[str(t) for t in tau4], pivotal_candidate_feasible=cert["feasible"],
                         expected=bool(len(set(tau4)) == 1)))
    out["controls"] = ctrl
    out["passed"] = bool(out["sd 0.2/0.4"]["certified"] and out["sd 0.2/0.4"]["rho_star_equals_7_over_10"]
                         and out["sd 0.2/0.4"]["strictly_above_rho_star"] and out["sd 0.1/0.5"]["certified"]
                         and all(t["certified"] for t in two) and all(t["certified"] for t in dev)
                         and dev[0]["one_coalition_bound_certified_above_a_star"]
                         and all(c["pivotal_candidate_feasible"] == c["expected"] for c in ctrl))
    return out


def float_fr(e):
    """The rational value of a field element with no irrational part."""
    assert e.c[1] == 0 and e.c[2] == 0 and e.c[3] == 0
    return e.c[0]


def check_L5():
    out = dict(seeds=[], designs=0, max_a_star_over_one_coalition_minus_1=-np.inf,
               share_with_one_coalition_bound_tight=0.0, max_two_coalition_grid_over_a_star_minus_1=-np.inf,
               min_two_coalition_grid_over_a_star_minus_1=np.inf, min_gap_minus_explicit_gap=np.inf,
               min_rho_minus_floor=np.inf, max_symmetry_error=0.0, max_two_class_error=0.0,
               max_equal_variance_error=0.0)
    tight = 0
    for j in range(60):
        seed = [SEED, 5, j]
        rng = np.random.default_rng(seed)
        out["seeds"].append(seed)
        K = int(rng.integers(2, 6))
        q = rng.dirichlet(np.ones(K) * 2)
        q = np.maximum(q, 0.03)
        q /= q.sum()
        tau = rng.uniform(0.02, 1.0, K) ** int(rng.choice([1, 2]))
        w = rng.uniform(1.0, 3.0, K)
        qq, tt, delta = fluid_data(q, tau, w)
        taubar, Lam = float(qq @ tt), float(qq @ np.abs(delta))
        a, _, _ = fluid_value(qq, tt, delta)
        rho = a * Lam / taubar
        a1, _ = one_coalition_bound(qq, tt, delta, m=400)
        out["max_a_star_over_one_coalition_minus_1"] = max(out["max_a_star_over_one_coalition_minus_1"], a / a1 - 1)
        tight += int(a1 / a - 1 < 1e-4)
        gap_explicit = max(max(qq[c] ** 2 * (tt[c] - taubar) / ((1 - qq[c]) * taubar) for c in range(K)), 0.0)
        out["min_gap_minus_explicit_gap"] = min(out["min_gap_minus_explicit_gap"], (1 - rho) - gap_explicit)
        out["min_rho_minus_floor"] = min(out["min_rho_minus_floor"], rho - tt.min() / taubar)
        am, _, _ = fluid_value(qq, tt, -delta)
        out["max_symmetry_error"] = max(out["max_symmetry_error"], abs(am - a) / a)
        if K == 2:
            lo, hi = int(np.argmin(tt)), int(np.argmax(tt))
            closed = 1 - qq[hi] ** 2 * (tt[hi] - tt[lo]) / taubar
            out["max_two_class_error"] = max(out["max_two_class_error"], abs(rho - closed))
        if K <= 4 and j < 30:
            a2 = two_coalition_bound_grid(qq, tt, delta, np.linspace(0, 1, 9 if K <= 3 else 7))
            out["max_two_coalition_grid_over_a_star_minus_1"] = max(out["max_two_coalition_grid_over_a_star_minus_1"],
                                                                    a2 / a - 1)
            out["min_two_coalition_grid_over_a_star_minus_1"] = min(out["min_two_coalition_grid_over_a_star_minus_1"],
                                                                    a2 / a - 1)
        te = np.full(K, float(tt.mean()))
        qe, tte, de = fluid_data(q, te, w)
        ae, _, _ = fluid_value(qe, tte, de)
        out["max_equal_variance_error"] = max(out["max_equal_variance_error"],
                                              abs(ae * float(qe @ np.abs(de)) / float(qe @ tte) - 1))
        out["designs"] += 1
    out["share_with_one_coalition_bound_tight"] = tight / out["designs"]
    out["passed"] = bool(out["max_a_star_over_one_coalition_minus_1"] < 1e-7
                         and out["min_two_coalition_grid_over_a_star_minus_1"] > -1e-7
                         and out["min_gap_minus_explicit_gap"] > -1e-7 and out["min_rho_minus_floor"] > -1e-7
                         and out["max_symmetry_error"] < 1e-6 and out["max_two_class_error"] < 1e-6
                         and out["max_equal_variance_error"] < 1e-6)
    return out


def check_L6():
    n, T, blocks = 64, 400000, 40
    q, tau_c, w_c = NAMED["four classes, sd 0.2/0.4, needs 1,2,1,2"]
    cnt = [n // 4] * 4
    d = Design(cnt, tau_c, w_c)
    cls = np.repeat(np.arange(4), n // 4)
    tau = np.array(tau_c)[cls]
    w = np.array(w_c)[cls]
    Bset = cls <= 1
    k = int(Bset.sum())
    per = T // blocks
    kB = np.array([cnt[0], cnt[1], 0, 0])
    iotaB_bar = float(kB @ d.x - d.u_many(kB[None, :])[0])
    piv_bar = float((kB * (d.M - d.x)).sum())
    dbar = (d.p - d.x)
    names = ["iota(B)/T", "sum of headrooms over B / T", "Pi/T", "d(class 1)/(nT)", "d(class 2)/(nT)",
             "d(class 3)/(nT)", "d(class 4)/(nT)"]
    target = [iotaB_bar, piv_bar, d.Pi] + [float(cnt[c] * dbar[c] / n) for c in range(4)]
    second_moment_bound = (2 / (3 * math.pi)) * max(tau_c) ** 1.5 * math.sqrt(k)
    runs = []
    for rep in range(3):
        seed = [SEED, 6, rep]
        rng = np.random.default_rng(seed)
        stats = []
        sq_iota_B = 0.0
        xi_all, V_all = np.zeros(n), 0.0
        for _ in range(blocks):
            a = rng.standard_normal(per)
            z = a[:, None] + rng.standard_normal((per, n)) * np.sqrt(tau)[None, :]
            zp, zm = np.maximum(z, 0), np.maximum(-z, 0)
            Zp, Zm = zp.sum(axis=1), zm.sum(axis=1)
            short = Zp < Zm
            xs = np.where(short[:, None], zp, zm)
            V = np.minimum(Zp, Zm)
            vB = np.minimum(zp[:, Bset].sum(axis=1), zm[:, Bset].sum(axis=1))
            iotaB = xs[:, Bset].sum(axis=1) - vB
            vminus = np.minimum(Zp[:, None] - zp, Zm[:, None] - zm)
            head = (V[:, None] - xs) - vminus
            sq_iota_B += float((iotaB ** 2).sum())
            xi = xs.sum(axis=0)
            Vtot = V.sum()
            dvec = Vtot * w / w.sum() - xi
            stats.append([iotaB.mean(), head[:, Bset].sum(axis=1).mean(), head.sum(axis=1).mean()]
                         + [dvec[cls == c].sum() / (n * per) for c in range(4)])
            xi_all += xi
            V_all += Vtot
        S = np.array(stats)
        mean, se = S.mean(axis=0), S.std(axis=0, ddof=1) / math.sqrt(blocks)
        rows = [dict(statistic=nm, simulated_mean=float(m), standard_error=float(e), limit_game=t,
                     z=float((m - t) / e)) for nm, m, e, t in zip(names, mean, se, target)]
        dtot = V_all * w / w.sum() - xi_all
        Q = max(sum(max(dtot[cls == c][Bset[cls == c]].sum(), 0.0) for c in range(4)),
                sum(max(-dtot[cls == c][Bset[cls == c]].sum(), 0.0) for c in range(4)))
        num = (mean[0] + mean[1]) * T
        L_all = float(np.abs(dtot).sum())
        bound = num * L_all / (2 * mean[2] * T * Q)
        runs.append(dict(seed=seed, rows=rows, mean_square_of_iota_B=sq_iota_B / T,
                         L_over_nT_all_markets=L_all / (n * T), upper_bound_statistic=float(bound),
                         max_abs_z=float(max(abs(r["z"]) for r in rows))))
    bound_bar = (iotaB_bar + piv_bar) * d.L / (2 * d.Pi * float((kB * np.maximum(dbar, 0)).sum()))
    return dict(n=n, markets_per_run=T, blocks=blocks, runs=runs, second_moment_bound=second_moment_bound,
                L_over_nT_limit_game=d.L / n, upper_bound_statistic_in_the_limit_game=bound_bar,
                rho_star_certified_in_L4=0.7, max_abs_z=max(r["max_abs_z"] for r in runs),
                note="the four class sums of p - x* add up to zero and share the common shock, so their z values "
                     "are strongly dependent",
                passed=bool(max(r["max_abs_z"] for r in runs) < 4.0
                            and all(r["mean_square_of_iota_B"] <= second_moment_bound for r in runs)))


def check_L7():
    out = dict(seeds=[], rows=[])
    for j in range(6):
        seed = [SEED, 7, j]
        rng = np.random.default_rng(seed)
        out["seeds"].append(seed)
        n = 8
        tau = rng.uniform(0.05, 0.5, n)
        w = rng.uniform(1.0, 2.0, n)
        F = full_program(tau, w)
        for eps in (0.002, 0.01):
            tau2 = np.clip(tau + rng.uniform(-eps, eps, n), 0.05, 0.5)
            w2 = np.clip(w + rng.uniform(-eps, eps, n), 1.0, 2.0)
            F2 = full_program(tau2, w2)
            out["rows"].append(dict(instance=j, eps=eps, F=F, F_perturbed=F2,
                                    relative_change_over_eps=abs(F2 / F - 1) / eps))
    out["max_relative_change_over_eps"] = max(r["relative_change_over_eps"] for r in out["rows"])
    return out


def check_L8():
    rows = []
    sizes = {2: 600, 3: 600, 4: 600, 6: 300, 8: 240, 12: 120}
    for m in (2, 3, 4, 6, 8, 12):
        tv = 0.02 + (np.arange(m) + 0.5) * 0.28 / m
        wv = 1.0 + (np.arange(m) + 0.5) / m
        tau = np.repeat(tv, m)
        w = np.tile(wv, m)
        q = np.full(m * m, 1.0 / (m * m))
        qq, tt, delta = fluid_data(q, tau, w)
        a, _ = fluid_value_sizes(qq, tt, delta, M=sizes[m])
        taubar, Lam = float(qq @ tt), float(qq @ np.abs(delta))
        row = dict(cells_per_side=m, classes=m * m, sizes_on_the_grid=sizes[m] - 1, a=a, rho=a * Lam / taubar,
                   taubar=taubar, Lambda=Lam)
        if m == 2:
            a_exact, _, _ = fluid_value(qq, tt, delta)
            row["edge_method_a"] = a_exact
        rows.append(row)
    return dict(law="variance uniform on [0.02, 0.30], needs weight uniform on [1, 2], independent; cell midpoints",
                rows=rows)


def main():
    t0 = time.time()
    rec = dict(script="code/checks/unequal_variances_limit_checks.py", master_seed=SEED,
               seed_rule="numpy.random.default_rng([20261207, check, instance])",
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               mpmath=mpmath.__version__, python_flint=flint.__version__,
               settings=dict(lp="scipy linprog (HiGHS); feasibility tolerances 1e-10 in the fluid programs, "
                             "defaults in the class programs; a cut is added when a row is violated by more than "
                             "1e-8 sigma (1 - sigma)", exact="rational coordinates in "
                             "Q(sqrt A, sqrt B); signs by exact zero test and arb balls at 128 bits and above"))
    for name, fn in (("L1_closed_form_and_bounds", check_L1), ("L2_fluid_program", check_L2),
                     ("L3_finite_n_against_fluid", check_L3), ("L4_exact_certificates", check_L4),
                     ("L5_random_designs", check_L5), ("L6_joint_limit_statistics", check_L6),
                     ("L7_perturbation", check_L7), ("L8_discretized_law", check_L8)):
        t1 = time.time()
        rec[name] = fn()
        rec[name]["seconds"] = round(time.time() - t1, 1)
        print(name, "done in", rec[name]["seconds"], "s", "" if "passed" not in rec[name] else
              ("passed" if rec[name]["passed"] else "FAILED"), flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="\n") as f:
        json.dump(rec, f, indent=1, default=float)
        f.write("\n")
    print("written", OUT.relative_to(OUT.parents[2]), "in", rec["seconds"], "s")
    return 0 if all(v.get("passed", True) for v in rec.values() if isinstance(v, dict)) else 1


if __name__ == "__main__":
    sys.exit(main())
