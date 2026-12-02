"""Replica: exact tools for the budget of production replicas.

Used by replica_search.py and replica_examples.py. Everything here is exact rational arithmetic (fractions.Fraction and
Python or NumPy integers). No floating-point number decides anything.

Objects
-------
A *production game* is a list of blocks (the paper's markets). Block b has a resource matrix A_b (one row per
member, integer entries >= 0) and price vectors psi_{b,1..K_b} (integer entries >= 0). A bundle a of resources of
block b is worth min_k psi_{b,k} . a, the form of Eq. (Equation 5 (eq:minpsi)) of Paper 1A, and a coalition earns the sum over
blocks of the worth of its pooled resources. A two-sided game without storage has one block per market t, with
the two resources (supply, demand) and the two price vectors (g_t, 0) and (0, g_t), so that the block is worth
g_t min(supply, demand).

The k-fold production replica has k copies of every member. A coalition T of copies with profile n (n_i copies of
member i) earns h(n) = sum_b min_k psi_{b,k} . (A_b^T n). The target pays every copy of i the amount p_i.

Program 1 (prog:budget) of the paper for the replica, written on member types (one variable y_i per member, which is the
restriction of the program to splits that pay all copies of a member alike):

    min beta   s.t.  n.y >= beta h(n),   n.y + (1 - beta) n.p >= h(n)   for every profile 0 <= n <= k, n not 0, not k1,
                     y(N) = beta V,  0 <= beta <= 1.

`replica_budget` solves it exactly and returns a primal solution and a dual solution. `literal_certificate` then
checks both against every coalition of the replica, one bitmask at a time, with the coalition's worth computed from
the pooled resources of its members and with no use of the type reduction: the primal solution is lifted by paying
every copy alike, the dual solution by spreading the weight of a profile evenly over the coalitions with that
profile. A feasible primal and a feasible dual solution of the full program with the same objective certify the
budget of the replica by weak duality.
"""
from __future__ import annotations

from fractions import Fraction as Fr
from itertools import product
from math import lcm

import numpy as np



class LPError(RuntimeError):
    pass


def _dot(u, v):
    s = Fr(0)
    for a, b in zip(u, v):
        if a and b:
            s += a * b
    return s


def _pivot(Binv, xB, u, r):
    m = len(Binv)
    piv = u[r]
    row = [e / piv for e in Binv[r]]
    Binv[r] = row
    xr = xB[r] / piv
    xB[r] = xr
    for i in range(m):
        if i != r and u[i]:
            f = u[i]
            Bi = Binv[i]
            Binv[i] = [e - f * g for e, g in zip(Bi, row)]
            xB[i] -= f * xr


def _run(cols, cost, basis, Binv, xB, allowed):
    """Simplex iterations with Bland's rule from a basic feasible solution. `allowed` is the number of leading
    columns that may enter the basis. Returns the multipliers pi = c_B B^{-1}."""
    m = len(Binv)
    while True:
        cB = [cost[j] for j in basis]
        pi = [_dot(cB, [Binv[i][r] for i in range(m)]) for r in range(m)]
        inb = set(basis)
        enter = -1
        for j in range(allowed):
            if j in inb:
                continue
            if cost[j] - _dot(pi, cols[j]) < 0:
                enter = j
                break
        if enter < 0:
            return pi
        u = [_dot(Binv[i], cols[enter]) for i in range(m)]
        best, r_out = None, -1
        for i in range(m):
            if u[i] > 0:
                ratio = xB[i] / u[i]
                if best is None or ratio < best or (ratio == best and basis[i] < basis[r_out]):
                    best, r_out = ratio, i
        if r_out < 0:
            raise LPError("unbounded")
        _pivot(Binv, xB, u, r_out)
        basis[r_out] = enter


def solve_standard(cols, b, cost, basis=None):
    """Exact solution of min cost.x s.t. sum_j cols[j] x_j = b, x >= 0.

    `basis`, if given, lists the columns of a feasible starting basis. Otherwise a phase 1 with artificial columns
    finds one. Returns (value, x, pi): the optimal value, an optimal x as a list, and the multipliers pi with
    cost_j - pi.cols[j] >= 0 for every j and pi.b = value. The result is checked exactly before it is returned.
    """
    m = len(b)
    N = len(cols)
    cols = [list(map(Fr, col)) for col in cols]
    b = list(map(Fr, b))
    cost = list(map(Fr, cost))
    if basis is not None:
        basis = list(basis)
        M = [[cols[basis[c]][r] for c in range(m)] + [Fr(int(r == q)) for q in range(m)] for r in range(m)]
        for c in range(m):
            p = next((r for r in range(c, m) if M[r][c] != 0), None)
            if p is None:
                raise LPError("singular starting basis")
            M[c], M[p] = M[p], M[c]
            pv = M[c][c]
            M[c] = [e / pv for e in M[c]]
            for r in range(m):
                if r != c and M[r][c]:
                    f = M[r][c]
                    M[r] = [e - f * g for e, g in zip(M[r], M[c])]
        Binv = [row[m:] for row in M]
        xB = [_dot(Binv[i], b) for i in range(m)]
        if min(xB) < 0:
            raise LPError("starting basis is not feasible")
        pi = _run(cols, cost, basis, Binv, xB, N)
    else:
        sign = [1 if bi >= 0 else -1 for bi in b]
        art = [[Fr(sign[r]) if q == r else Fr(0) for q in range(m)] for r in range(m)]
        cols1 = cols + art
        cost1 = [Fr(0)] * N + [Fr(1)] * m
        basis = [N + r for r in range(m)]
        Binv = [[Fr(sign[r]) if q == r else Fr(0) for q in range(m)] for r in range(m)]
        xB = [abs(bi) for bi in b]
        _run(cols1, cost1, basis, Binv, xB, N + m)
        if sum(xB[i] for i in range(m) if basis[i] >= N) != 0:
            raise LPError("infeasible")
        for i in range(m):
            if basis[i] >= N:
                inb = set(basis)
                for j in range(N):
                    if j in inb:
                        continue
                    u = [_dot(Binv[q], cols1[j]) for q in range(m)]
                    if u[i] != 0:
                        _pivot(Binv, xB, u, i)
                        basis[i] = j
                        break
        cost2 = cost + [Fr(0)] * m
        pi = _run(cols1, cost2, basis, Binv, xB, N)
    x = [Fr(0)] * N
    for i, j in enumerate(basis):
        if j < N:
            x[j] = xB[i]
        elif xB[i] != 0:
            raise LPError("artificial column at a nonzero level")
    value = _dot(cost, x)
    for r in range(m):
        if sum(cols[j][r] * x[j] for j in range(N) if x[j]) != b[r]:
            raise LPError("primal equality fails")
    if min(x) < 0:
        raise LPError("primal sign fails")
    for j in range(N):
        if cost[j] - _dot(pi, cols[j]) < 0:
            raise LPError("dual feasibility fails")
    if _dot(pi, b) != value:
        raise LPError("objectives differ")
    return value, x, pi




class Game:
    """Blocks: list of (A, Psi) with A an n x R integer array (resources of the members) and Psi a K x R integer
    array (price vectors). p: the target, a list of n Fractions with p(N) = V."""

    def __init__(self, blocks, p=None, weights=None, meta=None):
        self.blocks = [(np.array(A, dtype=np.int64), np.array(Psi, dtype=np.int64)) for A, Psi in blocks]
        self.n = self.blocks[0][0].shape[0]
        self.V = self.h((1,) * self.n)
        self.weights = None if weights is None else [int(w) for w in weights]
        if p is None and weights is not None:
            W = sum(self.weights)
            p = [Fr(self.V * w, W) for w in self.weights]
        self.p = None if p is None else [Fr(q) for q in p]
        self.meta = meta or {}
        self._h = {}

    def h(self, prof):
        """Worth of a coalition of copies with profile prof (a Python integer)."""
        tot = 0
        for A, Psi in self.blocks:
            a = [sum(int(prof[i]) * int(A[i, r]) for i in range(len(prof))) for r in range(A.shape[1])]
            tot += min(sum(int(Psi[q, r]) * a[r] for r in range(len(a))) for q in range(Psi.shape[0]))
        return tot

    def hc(self, prof):
        v = self._h.get(prof)
        if v is None:
            v = self._h[prof] = self.h(prof)
        return v

    def describe(self):
        return {
            "blocks": [{"A": A.tolist(), "Psi": Psi.tolist()} for A, Psi in self.blocks],
            "V": self.V,
            "weights": self.weights,
            "p": [str(q) for q in self.p],
            **self.meta,
        }

    def dual_price_splits(self):
        """Generators of the set D of dual-price splits: every sum over blocks of A_b psi for a price vector psi
        of block b that is optimal for the grand coalition. D is their convex hull."""
        per_block = []
        for A, Psi in self.blocks:
            tot = A.sum(axis=0)
            vals = [int(Psi[q] @ tot) for q in range(Psi.shape[0])]
            best = min(vals)
            pts = {tuple(int(x) for x in A @ Psi[q]) for q in range(Psi.shape[0]) if vals[q] == best}
            per_block.append(sorted(pts))
        gens = {tuple(sum(c[i] for c in combo) for i in range(self.n)) for combo in product(*per_block)}
        return sorted(gens)


def profiles(n, k):
    """All profiles 0 <= prof <= k except the empty coalition and the grand coalition."""
    full = (k,) * n
    zero = (0,) * n
    return [q for q in product(range(k + 1), repeat=n) if q != zero and q != full]




def replica_budget(game, k):
    """Solves the dual of Program 1 (prog:budget) for the k-fold replica, written on member types, exactly.

    Returns a dict with F = 1 - beta, the primal solution (beta, y) and the dual solution (ma, mm, muN, tau), where
    ma and mm map profiles to the weights of the anchor and the mix constraints. Both are checked exactly against
    every profile here.
    """
    n, V, p = game.n, game.V, game.p
    profs = profiles(n, k)
    P = len(profs)
    cols, cost = [], []
    for q in profs:
        cols.append([Fr(x) for x in q] + [Fr(-game.hc(q))])
        cost.append(Fr(0))
    for q in profs:
        qp = sum(x * pi for x, pi in zip(q, p))
        cols.append([Fr(x) for x in q] + [-qp])
        cost.append(-(game.hc(q) - qp))
    cols.append([Fr(-1)] * n + [Fr(V)])
    cost.append(Fr(0))
    cols.append([Fr(1)] * n + [Fr(-V)])
    cost.append(Fr(0))
    cols.append([Fr(0)] * n + [Fr(-1)])
    cost.append(Fr(1))
    cols.append([Fr(0)] * n + [Fr(1)])
    cost.append(Fr(0))
    b = [Fr(0)] * n + [Fr(1)]
    unit = [profs.index(tuple(int(i == j) for i in range(n))) for j in range(n)]
    value, x, pi = solve_standard(cols, b, cost, basis=unit + [2 * P + 3])
    beta = -value
    y = [-pi[i] for i in range(n)]
    if -pi[n] != beta:
        raise LPError("multiplier of the beta column differs from the value")
    ma = {profs[j]: x[j] for j in range(P) if x[j]}
    mm = {profs[j]: x[P + j] for j in range(P) if x[P + j]}
    muN = x[2 * P] - x[2 * P + 1]
    tau = x[2 * P + 2]
    out = {"k": k, "F": 1 - beta, "beta": beta, "y": y, "ma": ma, "mm": mm, "muN": muN, "tau": tau}
    check_on_profiles(game, out)
    return out


def check_on_profiles(game, sol):
    """Exact check of the primal and the dual solution of the program on types, in the terms of the game."""
    n, V, p, k = game.n, game.V, game.p, sol["k"]
    beta, y = sol["beta"], sol["y"]
    assert 0 <= beta <= 1
    assert sum(y) == beta * V
    for q in profiles(n, k):
        qy = sum(a * c for a, c in zip(q, y))
        qp = sum(a * c for a, c in zip(q, p))
        assert qy >= beta * game.hc(q), ("anchor", q)
        assert qy + (1 - beta) * qp >= game.hc(q), ("mix", q)
    ma, mm, muN, tau = sol["ma"], sol["mm"], sol["muN"], sol["tau"]
    assert all(w > 0 for w in ma.values()) and all(w > 0 for w in mm.values()) and tau >= 0
    for i in range(n):
        assert sum(w * q[i] for q, w in ma.items()) + sum(w * q[i] for q, w in mm.items()) == muN
    lhs = muN * V - sum(w * game.hc(q) for q, w in ma.items())
    lhs -= sum(w * sum(a * c for a, c in zip(q, p)) for q, w in mm.items()) + tau
    assert lhs <= 1
    obj = sum(w * (game.hc(q) - sum(a * c for a, c in zip(q, p))) for q, w in mm.items()) - tau
    assert obj == beta
    return True


def balanced_collection(game, sol):
    """The balanced collection of Proposition 15(b) (prop:lp(b)) on profiles, lambda = (mu^a + mu^m)/mu_N, with E and D of
    Theorem 2 (thm:duality) for the replica divided by k. Returns None when mu_N = 0. The weights of the coalitions of a
    profile add up to lambda[profile]/k after the lift, so E and D are computed here per copy."""
    muN = sol["muN"]
    if muN <= 0:
        return None
    k, p = sol["k"], game.p
    lam = {}
    for q, w in list(sol["ma"].items()) + list(sol["mm"].items()):
        lam[q] = lam.get(q, Fr(0)) + w / muN
    for i in range(game.n):
        assert sum(w * q[i] for q, w in lam.items()) == 1
    E = game.V - sum(w * game.hc(q) for q, w in lam.items())
    D = sum(w * max(Fr(0), sum(a * c for a, c in zip(q, p)) - game.hc(q)) for q, w in lam.items())
    return {"lam": lam, "E": E, "D": D}




def literal_certificate(game, sol):
    """Checks the lifted primal and dual solutions against every coalition of the k-fold replica.

    The members of the replica are listed one by one (copy c of member i), every coalition is a bitmask, and its
    worth is computed from the sum of its members' resource vectors. Returns the number of proper nonempty
    coalitions checked. Raises AssertionError on any failure.
    """
    n, k, V = game.n, sol["k"], game.V
    nk = n * k
    owner = np.repeat(np.arange(n), k)
    M = 1 << nk
    masks = np.arange(1, M - 1, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(nk, dtype=np.int64)[None, :]) & 1).astype(np.int64)
    worth = np.zeros(masks.shape[0], dtype=np.int64)
    for A, Psi in game.blocks:
        res = bits @ A[owner]
        worth += (res @ Psi.T).min(axis=1)
    grand = 0
    for A, Psi in game.blocks:
        grand += int((A[owner].sum(axis=0) @ Psi.T).min())
    assert grand == k * V, "v^k(N^k) = kV fails"
    beta, y, p = sol["beta"], sol["y"], game.p
    Q = lcm(beta.denominator, *[t.denominator for t in y], *[t.denominator for t in p])
    Bn = int(beta * Q)
    yi = np.array([int(t * Q) for t in y], dtype=object)
    pi_ = np.array([int(t * Q) for t in p], dtype=object)
    big = max(abs(int(t)) for t in list(yi) + list(pi_) + [Q, Bn, 1]) * max(int(worth.max()), 1) * nk * max(Q, 1)
    dtype = np.int64 if big < 2**60 else object
    Yc = bits.astype(dtype) @ yi[owner].astype(dtype)
    Pc = bits.astype(dtype) @ pi_[owner].astype(dtype)
    w_ = worth.astype(dtype)
    assert int(yi[owner].sum()) == Bn * k * V, "Y(N^k) = beta kV fails"
    assert 0 <= Bn <= Q
    assert bool(np.all(Yc >= Bn * w_)), "anchor constraint fails on a coalition"
    assert bool(np.all(Q * Yc + (Q - Bn) * Pc >= Q * Q * w_)), "mix constraint fails on a coalition"
    prof = np.stack([bits[:, owner == i].sum(axis=1) for i in range(n)], axis=1)
    muN_full = sol["muN"] / k
    col = [Fr(0)] * nk
    sum_a_v = Fr(0)
    sum_m_p = Fr(0)
    obj = -sol["tau"]
    for kind, table in (("a", sol["ma"]), ("m", sol["mm"])):
        for q, w in table.items():
            sel = np.all(prof == np.array(q)[None, :], axis=1)
            cnt = int(sel.sum())
            assert cnt > 0
            each = w / cnt
            inc = bits[sel].sum(axis=0)
            for j in range(nk):
                col[j] += each * int(inc[j])
            vsum = int(worth[sel].sum())
            psum = Fr(int(Pc[sel].sum()), Q)
            if kind == "a":
                sum_a_v += each * vsum
            else:
                sum_m_p += each * psum
                obj += each * (vsum - psum)
    assert all(c == muN_full for c in col), "dual equality fails for a member of the replica"
    assert muN_full * (k * V) - sum_a_v - sum_m_p - sol["tau"] <= 1, "dual inequality of the beta column fails"
    assert obj == beta, "dual objective differs from beta"
    return int(masks.shape[0])


def full_budget(game, k):
    """Program 1 (prog:budget) of the k-fold replica solved exactly on all members and all coalitions, with no use of
    symmetry. Only for small n k. Returns F."""
    n, V = game.n, game.V
    nk = n * k
    owner = [i for i in range(n) for _ in range(k)]
    cols_a, cols_m, cost_m = [], [], []
    for mask in range(1, (1 << nk) - 1):
        ind = [(mask >> j) & 1 for j in range(nk)]
        q = [0] * n
        for j in range(nk):
            q[owner[j]] += ind[j]
        worth = game.h(tuple(q))
        pc = sum(game.p[owner[j]] for j in range(nk) if ind[j])
        cols_a.append([Fr(e) for e in ind] + [Fr(-worth)])
        cols_m.append([Fr(e) for e in ind] + [-pc])
        cost_m.append(-(worth - pc))
    P = len(cols_a)
    cols = cols_a + cols_m
    cost = [Fr(0)] * P + cost_m
    cols.append([Fr(-1)] * nk + [Fr(k * V)])
    cols.append([Fr(1)] * nk + [Fr(-k * V)])
    cols.append([Fr(0)] * nk + [Fr(-1)])
    cols.append([Fr(0)] * nk + [Fr(1)])
    cost += [Fr(0), Fr(0), Fr(1), Fr(0)]
    b = [Fr(0)] * nk + [Fr(1)]
    unit = [(1 << j) - 1 for j in range(nk)]
    value, _, _ = solve_standard(cols, b, cost, basis=unit + [2 * P + 3])
    return 1 + value




def polytope_budget(gens, p):
    """F(D, p) for D the convex hull of the points gens: the largest alpha with r and (1 - alpha) r + alpha p in D.
    Exact program: min beta s.t. sum_j l_j d_j + (1 - beta) p = sum_j m_j d_j, sum l = beta, sum m = 1."""
    n = len(p)
    J = len(gens)
    cols, cost = [], []
    for d in gens:
        cols.append([Fr(x) for x in d] + [Fr(1), Fr(0)])
        cost.append(Fr(0))
    for d in gens:
        cols.append([Fr(-x) for x in d] + [Fr(0), Fr(1)])
        cost.append(Fr(0))
    cols.append([-Fr(x) for x in p] + [Fr(-1), Fr(0)])
    cost.append(Fr(1))
    b = [-Fr(x) for x in p] + [Fr(0), Fr(1)]
    value, x, _ = solve_standard(cols, b, cost)
    assert len(x) == 2 * J + 1
    return 1 - value


def rank(rows):
    rows = [[Fr(x) for x in r] for r in rows]
    rk = 0
    ncol = len(rows[0]) if rows else 0
    for c in range(ncol):
        pr = next((r for r in range(rk, len(rows)) if rows[r][c] != 0), None)
        if pr is None:
            continue
        rows[rk], rows[pr] = rows[pr], rows[rk]
        for r in range(len(rows)):
            if r != rk and rows[r][c] != 0:
                f = rows[r][c] / rows[rk][c]
                rows[r] = [a - f * b_ for a, b_ in zip(rows[r], rows[rk])]
        rk += 1
    return rk


def positivity_criterion(gens, p):
    """Returns (dim D, p in aff D). The criterion of the note: F(D, p) > 0 exactly when p is in D, or dim D >= 1 and
    p is in the affine hull of D."""
    d0 = gens[0]
    diffs = [[Fr(x - y) for x, y in zip(d, d0)] for d in gens[1:]]
    dim = rank(diffs) if diffs else 0
    pd = [Fr(x) - Fr(y) for x, y in zip(p, d0)]
    in_aff = (rank(diffs + [pd]) == dim) if diffs else all(x == 0 for x in pd)
    return dim, in_aff
