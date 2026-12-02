r"""check_copure_independent.py: an independent, exact check of the refutation of co-pure (need-sign-pure seams).

Written from the definitions of Paper 1A (the main branch at 796c0c1), not from r56_*, check_seam.py, run_copure_*.py or
nbcore.py. 

Objects (labels of Paper 1A):
  * two-sided game without storage and price gap one (Assumption 1 (ass:primitives), Definition 2 (def:value), Lemma 1 (lem:value)):
    v(S) = sum_t min(Z+_t(S), Z-_t(S));
  * market split x* (Equation 7 (eq:market)): the short side of each market keeps the whole gap; markets that are exactly
    balanced are excluded (there x* is not unique);
  * needs-based split p = V w / W, need deviation d = p - x*;
  * the claims budget F = 1 - beta*, beta* the optimum of Program 1 (prog:budget) (Proposition 15 (prop:lp)), and the restricted budgets
    F_fam for a family of coalitions (sign-pure: all d_i >= 0 or all d_i <= 0 in S; co-pure: the same for N \ S):
    Program 1 (prog:budget) with the anchor and the mix constraints kept only for S in the family.

Exact arithmetic throughout (Python integers and fractions.Fraction). Each linear program is solved by an exact
revised simplex on its dual (Phase I and II, Dantzig pricing with Bland's rule after degenerate steps). Its output is
never trusted: certify() checks, in rationals,
  (i)   primal feasibility of (beta, y) against every constraint of the family (for the full family: every proper
        coalition), i.e. the anchor r = y / beta and the mix m = y + (1 - beta) p are stable;
  (ii)  dual feasibility of the multipliers (nonnegative, the equality constraints hold exactly);
  (iii) equal primal and dual objective values (so beta is optimal: an exact dual bound);
  (iv)  the balanced collection lambda_S = (mu^a_S + mu^m_S) / mu_N of Proposition 15(b) (prop:lp(b)): balanced exactly, supported on the
        family, and E(lambda) / D(lambda) = 1 - beta exactly (Equation 9 (eq:E), Equation 10 (eq:D)).
By weak duality (the sum of the stable-mix inequalities over a balanced collection, as in Theorem 2 (thm:duality)), (i) alone gives
(1 - beta) D(lambda) <= E(lambda) for every balanced collection supported on the family, and (iv) exhibits one with
equality. So F_fam = 1 - beta is certified from both sides.

Modes (run from paper1a/code/checks):
    python check_copure_independent.py --example      the counterexamples of the note, with full certificates
                                                    -> results/check_copure_independent_examples.json, .txt
    python check_copure_independent.py --search       exhaustive search over small games (budget in the docstring of
                                                    search()) -> results/check_copure_independent_search.json, .txt
    python check_copure_independent.py --reproduce    two n = 10 instances of seam_sim_copure.jsonl rebuilt from their
                                                    seeds, all 1022 coalitions, exact
                                                    -> results/check_copure_independent_reproduce.json, .txt
Deterministic except --reproduce, whose instances come from the stored seeds [20261012, 13, n, theta, 0, rep].
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "results"


def members(mask, n):
    return [i for i in range(n) if mask >> i & 1]


def fmt(x):
    x = Fr(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


class Game:
    """Two-sided game without storage, price gap one. Z[i][t] exact (int or Fraction), w exact positive."""

    def __init__(self, Z, w):
        self.n = len(Z)
        self.T = len(Z[0])
        self.Z = [[Fr(z) for z in row] for row in Z]
        self.w = [Fr(x) for x in w]
        n, T = self.n, self.T
        self.full = (1 << n) - 1
        Q = 1
        for row in self.Z:
            for z in row:
                Q = Q * z.denominator // __import__("math").gcd(Q, z.denominator)
        Zi = [[int(z * Q) for z in row] for row in self.Z]
        vint = [0] * (1 << n)
        net = []
        for t in range(T):
            sup = [0] * (1 << n)
            dem = [0] * (1 << n)
            for mask in range(1, 1 << n):
                i = (mask & -mask).bit_length() - 1
                rest = mask & (mask - 1)
                z = Zi[i][t]
                sup[mask] = sup[rest] + (z if z > 0 else 0)
                dem[mask] = dem[rest] + (-z if z < 0 else 0)
                vint[mask] += sup[mask] if sup[mask] < dem[mask] else dem[mask]
            net.append(sup[self.full] - dem[self.full])
        self.v = [Fr(x, Q) for x in vint]
        self.V = self.v[self.full]
        self.balanced_markets = sum(1 for e in net if e == 0)
        xs = [0] * n
        for t in range(T):
            for i in range(n):
                z = Zi[i][t]
                if net[t] < 0 and z > 0:
                    xs[i] += z
                elif net[t] > 0 and z < 0:
                    xs[i] += -z
        self.xs = [Fr(x, Q) for x in xs]
        W = sum(self.w)
        self.p = [self.V * wi / W for wi in self.w]
        self.d = [self.p[i] - self.xs[i] for i in range(n)]

    def sumvec(self, x, mask):
        return sum((x[i] for i in range(self.n) if mask >> i & 1), Fr(0))

    def pure(self, mask):
        ds = [self.d[i] for i in range(self.n) if mask >> i & 1]
        return all(x >= 0 for x in ds) or all(x <= 0 for x in ds)

    def copure(self, mask):
        return self.pure(self.full & ~mask)

    def family(self, kind):
        props = range(1, self.full)
        if kind == "all":
            return list(props)
        if kind == "pure":
            return [m for m in props if self.pure(m)]
        if kind == "copure":
            return [m for m in props if self.copure(m)]
        raise ValueError(kind)

    def in_core(self, x):
        if self.sumvec(x, self.full) != self.V:
            return False
        return all(self.sumvec(x, m) >= self.v[m] for m in range(1, self.full))


def solve_rows(M, b):
    """Solve M x = b exactly (M square, list of rows). Returns x or None if singular."""
    k = len(M)
    A = [list(map(Fr, M[r])) + [Fr(b[r])] for r in range(k)]
    for col in range(k):
        piv = next((r for r in range(col, k) if A[r][col] != 0), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [x / pv for x in A[col]]
        for r in range(k):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    return [A[r][k] for r in range(k)]


def invert(B):
    k = len(B)
    A = [list(map(Fr, B[r])) + [Fr(int(r == c)) for c in range(k)] for r in range(k)]
    for col in range(k):
        piv = next((r for r in range(col, k) if A[r][col] != 0), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [x / pv for x in A[col]]
        for r in range(k):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    return [row[k:] for row in A]


def simplex_max(cols, costs, c, max_iter=100000):
    """Exact two-phase revised simplex. cols: list of column vectors (length m), costs: list, c: rhs (>= 0).
    Returns (basis indices, values of basic variables, multipliers pi with pi^T A_j >= cost_j for all j)."""
    m = len(c)
    assert all(ci >= 0 for ci in c)
    N = len(cols)
    allcols = cols + [[Fr(int(r == k)) for r in range(m)] for k in range(m)]

    def run(basis, obj, allowed):
        Binv = [[Fr(int(r == k)) for k in range(m)] for r in range(m)]
        Bmat = [[allcols[j][r] for j in basis] for r in range(m)]
        Binv = invert(Bmat)
        xB = [sum(Binv[r][k] * c[k] for k in range(m)) for r in range(m)]
        stall = 0
        for _ in range(max_iter):
            cB = [obj(j) for j in basis]
            pi = [sum(cB[r] * Binv[r][k] for r in range(m)) for k in range(m)]
            enter, best = None, Fr(0)
            inb = set(basis)
            for j in allowed:
                if j in inb:
                    continue
                col = allcols[j]
                rc = obj(j) - sum(pi[k] * col[k] for k in range(m) if col[k] != 0)
                if rc > 0:
                    if stall > 20:
                        enter = j
                        break
                    if rc > best:
                        enter, best = j, rc
            if enter is None:
                return basis, xB, pi
            col = allcols[enter]
            dcol = [sum(Binv[r][k] * col[k] for k in range(m) if col[k] != 0) for r in range(m)]
            ratios = [(xB[r] / dcol[r], basis[r], r) for r in range(m) if dcol[r] > 0]
            if not ratios:
                raise RuntimeError("unbounded")
            tmin = min(t for t, _, _ in ratios)
            leave = min((b, r) for t, b, r in ratios if t == tmin)[1]
            stall = stall + 1 if tmin == 0 else 0
            pv = dcol[leave]
            Binv[leave] = [x / pv for x in Binv[leave]]
            xB[leave] = xB[leave] / pv
            for r in range(m):
                if r != leave and dcol[r] != 0:
                    f = dcol[r]
                    Binv[r] = [x - f * y for x, y in zip(Binv[r], Binv[leave])]
                    xB[r] = xB[r] - f * xB[leave]
            basis[leave] = enter
        raise RuntimeError("iteration limit")

    basis = list(range(N, N + m))
    basis, xB, _ = run(basis, lambda j: Fr(-1) if j >= N else Fr(0), range(N + m))
    if any(xB[r] != 0 for r in range(m) if basis[r] >= N):
        raise RuntimeError("infeasible dual")
    for r in range(m):
        if basis[r] >= N:
            Bmat = [[allcols[j][k] for j in basis] for k in range(m)]
            Binv = invert(Bmat)
            for j in range(N):
                if j in basis:
                    continue
                col = allcols[j]
                if sum(Binv[r][k] * col[k] for k in range(m)) != 0:
                    basis[r] = j
                    break
            else:
                raise RuntimeError("redundant row")
    basis, xB, pi = run(basis, lambda j: costs[j] if j < N else Fr(-10**30), range(N))
    return basis, xB, pi


def budget(game, kind):
    """Solve and certify Program 1 (prog:budget) with the anchor and mix constraints for S in the family `kind`."""
    n, V, v, p = game.n, game.V, game.v, game.p
    fam = game.family(kind)
    rows = []
    for S in fam:
        ind = [Fr(int(S >> i & 1)) for i in range(n)]
        pS = game.sumvec(p, S)
        rows.append((("a", S), [-v[S]] + ind, Fr(0)))
        rows.append((("m", S), [-pS] + ind, v[S] - pS))
    rows.append((("b0", 0), [Fr(1)] + [Fr(0)] * n, Fr(0)))
    rows.append((("b1", 0), [Fr(-1)] + [Fr(0)] * n, Fr(-1)))
    E = [-V] + [Fr(1)] * n
    cols = [g for _, g, _ in rows] + [E, [-x for x in E]]
    costs = [h for _, _, h in rows] + [Fr(0), Fr(0)]
    c = [Fr(1)] + [Fr(0)] * n
    basis, xB, pi = simplex_max(cols, costs, c)
    beta, y = pi[0], pi[1:]
    mu = {}
    for j, val in zip(basis, xB):
        if val != 0:
            mu[j] = mu.get(j, Fr(0)) + val
    return certify(game, kind, fam, rows, beta, y, mu, len(rows))


def certify(game, kind, fam, rows, beta, y, mu, nrows):
    n, V, v, p = game.n, game.V, game.v, game.p
    out = {"family": kind, "family_size": len(fam)}
    ok_primal = 0 <= beta <= 1 and sum(y) == beta * V
    for _, g, h in rows:
        if sum(a * b for a, b in zip(g, [beta] + y)) < h:
            ok_primal = False
            break
    nu = mu.get(nrows, Fr(0)) - mu.get(nrows + 1, Fr(0))
    ok_dual = all(val >= 0 for val in mu.values())
    acc = [Fr(0)] * (n + 1)
    for j, val in mu.items():
        col = rows[j][1] if j < nrows else ([-V] + [Fr(1)] * n if j == nrows else [V] + [Fr(-1)] * n)
        for k in range(n + 1):
            acc[k] += val * col[k]
    ok_dual = ok_dual and acc == [Fr(1)] + [Fr(0)] * n
    dual_obj = sum(val * rows[j][2] for j, val in mu.items() if j < nrows)
    ok_gap = dual_obj == beta
    out.update(beta=beta, F=1 - beta, primal_feasible=ok_primal, dual_feasible=ok_dual, zero_gap=ok_gap)
    muN = -nu
    lam = {}
    if beta > 0:
        if muN <= 0:
            out["collection_ok"] = False
        else:
            for j, val in mu.items():
                if j < nrows and rows[j][0][0] in ("a", "m"):
                    S = rows[j][0][1]
                    lam[S] = lam.get(S, Fr(0)) + val / muN
            bal = all(sum((l for S, l in lam.items() if S >> i & 1), Fr(0)) == 1 for i in range(n))
            Ev = V - sum(l * v[S] for S, l in lam.items())
            Dv = sum(l * max(game.sumvec(p, S) - v[S], Fr(0)) for S, l in lam.items())
            ratio = Ev / Dv if Dv > 0 else None
            out.update(collection=lam, E=Ev, D=Dv, ratio=ratio,
                       collection_ok=bal and all(S in set(fam) for S in lam) and ratio == 1 - beta)
    else:
        out["collection_ok"] = True
    if beta > 0:
        r = [yi / beta for yi in y]
        m = [y[i] + (1 - beta) * p[i] for i in range(n)]
        out.update(anchor=r, mix=m)
        if kind == "all":
            out["anchor_in_core"] = game.in_core(r)
            out["mix_in_core"] = game.in_core(m)
    out["certified"] = ok_primal and ok_dual and ok_gap and out["collection_ok"]
    return out


def partitions(lst):
    if not lst:
        yield []
        return
    first, rest = lst[0], lst[1:]
    for part in partitions(rest):
        for k in range(len(part)):
            yield part[:k] + [[first] + part[k]] + part[k + 1:]
        yield [[first]] + part


def best_partition_ratio(game):
    """Min E/D over all partitions of N into proper coalitions with D > 0 (exact enumeration)."""
    best = None
    for part in partitions(list(range(game.n))):
        if len(part) < 2:
            continue
        masks = [sum(1 << i for i in blk) for blk in part]
        Ev = game.V - sum(game.v[S] for S in masks)
        Dv = sum(max(game.sumvec(game.p, S) - game.v[S], Fr(0)) for S in masks)
        if Dv > 0 and (best is None or Ev / Dv < best[0]):
            best = (Ev / Dv, masks)
    return best


def leave_one_out(game):
    """The leave-one-out collection {N \\ {i}} with weights 1/(n-1), evaluated directly from v and p, and the
    identities of the note (section 4): E = Pi/(n-1), D = sum_i (M_i - p_i)^+/(n-1), E/D <= 2 Pi / L."""
    n, V = game.n, game.V
    lam = {game.full & ~(1 << i): Fr(1, n - 1) for i in range(n)}
    bal = all(sum((l for S, l in lam.items() if S >> i & 1), Fr(0)) == 1 for i in range(n))
    E = V - sum(l * game.v[S] for S, l in lam.items())
    D = sum(l * max(game.sumvec(game.p, S) - game.v[S], Fr(0)) for S, l in lam.items())
    M = [V - game.v[game.full & ~(1 << i)] for i in range(n)]
    Pi = sum(M) - V
    L = sum(abs(x) for x in game.d)
    ok = (bal and E == Pi / (n - 1) and D == sum(max(M[i] - game.p[i], Fr(0)) for i in range(n)) / (n - 1)
          and D >= L / (2 * (n - 1)) and (L == 0 or E / D <= 2 * Pi / L))
    return {"E": E, "D": D, "ratio": E / D if D > 0 else None, "Pi": Pi, "L": L, "identities_hold": ok}


def analyse(game):
    res = {k: budget(game, k) for k in ("all", "pure", "copure")}
    bp = best_partition_ratio(game)
    return res, bp


def setname(S, n):
    return "{" + ",".join(str(i + 1) for i in members(S, n)) + "}"


def describe(game, res, bp):
    n = game.n
    L = []
    L.append(f"n = {n}, T = {game.T}; positions z_it (rows = members): "
             + "; ".join("(" + ", ".join(fmt(z) for z in row) + ")" for row in game.Z))
    L.append(f"needs weights w = ({', '.join(fmt(x) for x in game.w)}); V = {fmt(game.V)}")
    L.append("v(S): " + ", ".join(f"{setname(S, n)} {fmt(game.v[S])}" for S in range(1, game.full)))
    L.append(f"market split x* = ({', '.join(fmt(x) for x in game.xs)}); p = ({', '.join(fmt(x) for x in game.p)}); "
             f"d = p - x* = ({', '.join(fmt(x) for x in game.d)})")
    for k in ("all", "pure", "copure"):
        r = res[k]
        L.append(f"  [{k}] family size {r['family_size']}: F_{k} = {fmt(r['F'])}  "
                 f"(certified: {r['certified']}; primal feasible {r['primal_feasible']}, dual feasible "
                 f"{r['dual_feasible']}, zero gap {r['zero_gap']}, collection {r['collection_ok']})")
        if "collection" in r:
            L.append("      collection: " + ", ".join(f"{setname(S, n)} x {fmt(l)}" for S, l in
                                                     sorted(r["collection"].items()))
                     + f";  E = {fmt(r['E'])}, D = {fmt(r['D'])}, E/D = {fmt(r['ratio'])}")
            L.append(f"      anchor r = ({', '.join(fmt(x) for x in r['anchor'])}); "
                     f"mix m = ({', '.join(fmt(x) for x in r['mix'])})"
                     + (f"; r in core {r['anchor_in_core']}, m in core {r['mix_in_core']}" if k == "all" else ""))
            L.append("      groups: " + ", ".join(f"{setname(S, n)} pure={game.pure(S)} copure={game.copure(S)}"
                                                  for S in sorted(r["collection"])))
    if bp:
        L.append(f"  best partition ratio = {fmt(bp[0])} at " + " | ".join(setname(S, n) for S in bp[1]))
    return L


def jsonable(game, res, bp):
    def conv(x):
        if isinstance(x, Fr):
            return fmt(x)
        if isinstance(x, dict):
            return {(setname(k, game.n) if isinstance(k, int) else k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return x
    return {"n": game.n, "T": game.T, "Z": conv(game.Z), "w": conv(game.w), "V": conv(game.V),
            "market_split": conv(game.xs), "p": conv(game.p), "d": conv(game.d),
            "v": {setname(S, game.n): fmt(game.v[S]) for S in range(1, game.full)},
            "budgets": {k: conv({kk: vv for kk, vv in r.items()}) for k, r in res.items()},
            "best_partition": None if bp is None else [fmt(bp[0]), [setname(S, game.n) for S in bp[1]]]}


def env():
    return {"python": platform.python_version(), "arithmetic": "exact (fractions.Fraction, Python int)",
            "date": time.strftime("%Y-%m-%d"), "script": "paper1a/code/checks/check_copure_independent.py"}


BUDGETS = [
    ("S1", 3, 1, range(-3, 4), (1, 2, 3)),
    ("S2", 3, 2, range(-2, 3), (1, 2)),
    ("S3", 4, 1, range(-2, 3), (1, 2)),
    ("S4", 4, 2, range(-1, 2), (1, 2)),
]
CATS = {
    "p1_fail": "F < F_pure (no need-sign-pure balanced collection attains F)",
    "p1_fail_F_positive": "0 < F < F_pure (the same, outside the degenerate case F = 0)",
    "no_partition_attains": "F < min E/D over all partitions (every minimizing collection overlaps)",
    "p1_fail_copure_attains": "F < F_pure and F_copure = F (co-pure finite form fails, co-pure' finite form holds)",
    "mechanism": "F < F_pure, F_copure = F and no partition attains F",
    "copure_fail": "F < F_copure (co-pure' finite form fails)",
}


def size_key(Z, w):
    return (max(abs(z) for row in Z for z in row), sum(abs(z) for row in Z for z in row), sum(w))


def search(names=None):
    """Exhaustive search. Every game of each budget with no exactly balanced market and V > 0 is solved exactly
    (F, F_pure, F_copure certified, partitions enumerated). Budgets: BUDGETS above."""
    out = {"env": env(), "categories": CATS, "budgets": {}}
    for name, n, T, zvals, wvals in BUDGETS:
        if names and name not in names:
            continue
        t0 = time.time()
        cnt = {k: 0 for k in CATS}
        cnt.update(games=0, skipped_balanced_or_zero=0, F_is_1=0, certified=0, not_certified=0)
        best = {}
        for zz in itertools.product(zvals, repeat=n * T):
            Z = [list(zz[i * T:(i + 1) * T]) for i in range(n)]
            if any(sum(Z[i][t] for i in range(n)) == 0 for t in range(T)):
                cnt["skipped_balanced_or_zero"] += len(wvals) ** n
                continue
            for w in itertools.product(wvals, repeat=n):
                g = Game(Z, w)
                if g.V == 0:
                    cnt["skipped_balanced_or_zero"] += 1
                    continue
                cnt["games"] += 1
                res, bp = analyse(g)
                if not all(r["certified"] for r in res.values()):
                    cnt["not_certified"] += 1
                    continue
                cnt["certified"] += 1
                F, Fp, Fc = res["all"]["F"], res["pure"]["F"], res["copure"]["F"]
                if F == 1:
                    cnt["F_is_1"] += 1
                flags = {"p1_fail": F < Fp, "no_partition_attains": bp is not None and F < bp[0],
                         "copure_fail": F < Fc}
                flags["p1_fail_F_positive"] = flags["p1_fail"] and F > 0
                flags["p1_fail_copure_attains"] = flags["p1_fail"] and Fc == F
                flags["mechanism"] = flags["p1_fail_copure_attains"] and flags["no_partition_attains"]
                key = size_key(Z, w)
                for k, f in flags.items():
                    if f:
                        cnt[k] += 1
                        if k not in best or key < best[k][0]:
                            best[k] = (key, Z, list(w), fmt(F), fmt(Fp), fmt(Fc), None if bp is None else fmt(bp[0]))
        out["budgets"][name] = {
            "n": n, "T": T, "positions": [min(zvals), max(zvals)], "weights": list(wvals), "counts": cnt,
            "smallest": {k: {"Z": b[1], "w": b[2], "F": b[3], "F_pure": b[4], "F_copure": b[5],
                             "best_partition": b[6]} for k, b in best.items()},
            "seconds": round(time.time() - t0, 1)}
        print(name, cnt, round(time.time() - t0, 1), flush=True)
    return out


def search_text(out):
    L = ["Exhaustive search over small two-sided games (price gap one, no storage, needs-based target), exact.",
         "Each game: F, F_pure (sign-pure coalitions only), F_copure (co-pure coalitions only) solved by an exact",
         "simplex and certified in rationals (primal feasibility on every constraint, dual feasibility, zero gap,",
         "the balanced collection with E/D recomputed); all partitions of N enumerated. Games with an exactly",
         "balanced market (market split not unique) or V = 0 are skipped and counted.", ""]
    for k, d in CATS.items():
        L.append(f"  {k}: {d}")
    for name, b in out["budgets"].items():
        L.append("")
        L.append(f"{name}: n = {b['n']}, T = {b['T']}, positions in [{b['positions'][0]}, {b['positions'][1]}], "
                 f"weights in {b['weights']}; {b['seconds']} s")
        L.append("  counts: " + ", ".join(f"{k} {v}" for k, v in b["counts"].items()))
        for k, e in b["smallest"].items():
            L.append(f"  smallest {k}: Z = {e['Z']}, w = {e['w']}; F = {e['F']}, F_pure = {e['F_pure']}, "
                     f"F_copure = {e['F_copure']}, best partition {e['best_partition']}")
    return L


EXAMPLES = [
    ("0 (smallest failure found by the search; degenerate: F = 0, the core is a point)", [[-1], [-1], [1]], [1, 1, 1]),
    ("A (one market, 0 < F < 1; a single member against the rest binds)", [[3], [-1], [-1]], [1, 3, 1]),
    ("B (smallest failure found with an overlapping binding collection; co-pure attains F)",
     [[-2, -1], [-1, 1], [2, -1]], [2, 2, 1]),
]


def example():
    out = {"env": env(), "examples": []}
    L = ["Counterexamples to the finite form of co-pure (some need-sign-pure balanced collection attains F), exact.",
         "F, F_pure and F_copure each certified: an exact optimal primal solution checked against every constraint",
         "(anchor r and mix m stable for F), exact dual multipliers with zero gap, and the balanced collection",
         "lambda = (mu^a + mu^m)/mu_N with E/D recomputed. F_pure = 1 needs no collection (cap at one).", ""]
    for name, Z, w in EXAMPLES:
        g = Game(Z, w)
        res, bp = analyse(g)
        L.append(f"Example {name}")
        L += describe(g, res, bp)
        M = [g.V - g.v[g.full & ~(1 << i)] for i in range(g.n)]
        Pi = sum(M) - g.V
        den = sum(max(M[i] - g.p[i], Fr(0)) for i in range(g.n))
        lo = leave_one_out(g)
        L.append(f"  leave-one-out collection evaluated directly: E = {fmt(lo['E'])}, D = {fmt(lo['D'])}, E/D = "
                 f"{fmt(lo['ratio'])}; identities E = Pi/(n-1), D = sum (M_i - p_i)^+/(n-1), E/D <= 2 Pi/L hold: "
                 f"{lo['identities_hold']}")
        L.append(f"  M = ({', '.join(fmt(x) for x in M)}), Pi = {fmt(Pi)}, leave-one-out ratio Pi / sum (M_i - p_i)^+ = "
                 f"{fmt(Pi / den) if den else 'undefined'}; L = {fmt(sum(abs(x) for x in g.d))}, "
                 f"2 Pi / L = {fmt(2 * Pi / sum(abs(x) for x in g.d))}")
        L.append("")
        rec = jsonable(g, res, bp)
        rec.update(name=name, M=[fmt(x) for x in M], Pi=fmt(Pi), all_certified=all(r["certified"] for r in res.values()))
        out["examples"].append(rec)
    return out, L


REPRODUCE = [(10, 100, 0), (10, 100, 12)]


def draw(n, theta, rep):
    """The documented generator of the tightness runs (docstring of code/sims/verify_tightness.py): seed
    [20261012, 13, n, theta, 0, rep]; T = round(theta n^1.5); shocks a_t ~ N(0, 1); noises N(0, 0.25^2);
    weights uniform on {1, 2}. Re-implemented from that description; checked against the stored V and x*."""
    import numpy as np
    rng = np.random.default_rng([20261012, 13, n, theta, 0, rep])
    T = int(round(theta * n ** 1.5))
    a = rng.normal(0.0, 1.0, T)
    Z = a[None, :] + rng.normal(0.0, 0.25, (n, T))
    w = rng.choice([1.0, 2.0], n)
    return Z, w, T


def reproduce():
    stored = {}
    for fname in ("seam_sim_copure.jsonl", "verify_tightness_extended.jsonl"):
        for line in open(RES / fname):
            r = json.loads(line)
            if r.get("seed", [0] * 6)[4] == 0:
                stored.setdefault((r["n"], r["theta"], r["rep"]), {}).update(
                    {fname: {k: r[k] for k in ("F", "F_pure", "F_copure", "V", "market") if k in r}})
    out = {"env": env(), "instances": []}
    L = ["Reproduction of instances of results/seam_sim_copure.jsonl from their seeds, exact (all 2^n - 2 coalitions;",
         "positions are the float64 draws, taken as exact dyadic rationals). Budgets certified as in --example.", ""]
    for n, th, rep in REPRODUCE:
        t0 = time.time()
        Z, w, T = draw(n, th, rep)
        g = Game([[Fr(float(z)) for z in row] for row in Z], [Fr(float(x)) for x in w])
        st = stored[(n, th, rep)]
        sv = st["verify_tightness_extended.jsonl"]
        sc = st["seam_sim_copure.jsonl"]
        dV = abs(float(g.V) - sv["V"]) / sv["V"]
        dx = max(abs(float(a) - b) for a, b in zip(g.xs, sv["market"])) / sv["V"]
        res = {}
        for k in ("all", "pure", "copure"):
            t1 = time.time()
            res[k] = budget(g, k)
            res[k]["seconds"] = round(time.time() - t1, 1)
        F, Fp, Fc = (res[k]["F"] for k in ("all", "pure", "copure"))
        rec = {"n": n, "theta": th, "rep": rep, "seed": [20261012, 13, n, th, 0, rep], "T": T,
               "balanced_markets": g.balanced_markets, "V_rel_diff_vs_stored": dV, "xs_max_rel_diff_vs_stored": dx,
               "side_up": sum(1 for x in g.d if x > 0), "side_down": sum(1 for x in g.d if x < 0),
               "seconds_total": None}
        for k, name in (("all", "F"), ("pure", "F_pure"), ("copure", "F_copure")):
            r = res[k]
            rec[name] = float(r["F"])
            rec[name + "_exact"] = fmt(r["F"])
            rec[name + "_certified"] = r["certified"]
            rec[name + "_stored"] = sc[name]
            rec[name + "_rel_diff_vs_stored"] = abs(float(r["F"]) - sc[name]) / sc[name]
            rec[name + "_family_size"] = r["family_size"]
            rec[name + "_seconds"] = r["seconds"]
            if "collection" in r:
                coll = r["collection"]
                rec[name + "_collection"] = [[setname(S, n), float(l), g.pure(S), g.copure(S)]
                                             for S, l in sorted(coll.items())]
                rec[name + "_weight_on_pure"] = float(sum(l for S, l in coll.items() if g.pure(S)) /
                                                      sum(coll.values()))
        M = [g.V - g.v[g.full & ~(1 << i)] for i in range(n)]
        Pi = sum(M) - g.V
        Ld = sum(abs(x) for x in g.d)
        lo = Pi / sum(max(M[i] - g.p[i], Fr(0)) for i in range(n))
        A = sum(1 << i for i in range(n) if g.d[i] > 0)
        EA = g.V - g.v[A] - g.v[g.full & ~A]
        DA = max(g.sumvec(g.p, A) - g.v[A], Fr(0)) + max(g.sumvec(g.p, g.full & ~A) - g.v[g.full & ~A], Fr(0))
        rec["leave_one_out_identities_hold"] = leave_one_out(g)["identities_hold"]
        rec.update(Pi=float(Pi), L=float(Ld), pivotal_bound=float(2 * Pi / Ld), r_tight=float(F * Ld / (2 * Pi)),
                   ratio_leave_one_out=float(lo), ratio_divide=float(EA / DA), E_divide_over_Pi=float(EA / Pi))
        rec["copure_gap"] = float(Fc / F - 1)
        rec["seconds_total"] = round(time.time() - t0, 1)
        out["instances"].append(rec)
        L.append(f"n = {n}, theta = {th}, rep = {rep}, T = {T}: rebuilt V and x* vs stored: rel. diff {dV:.1e}, "
                 f"{dx:.1e}; balanced markets {g.balanced_markets}; sides +{rec['side_up']} / -{rec['side_down']}")
        for name in ("F", "F_pure", "F_copure"):
            L.append(f"  {name:9s} = {rec[name]:.15f}  certified {rec[name + '_certified']}  stored "
                     f"{rec[name + '_stored']:.15f}  rel. diff {rec[name + '_rel_diff_vs_stored']:.1e}  "
                     f"(family {rec[name + '_family_size']}, {rec[name + '_seconds']} s)")
        L.append(f"  sign-pure gap F_pure/F - 1 = {float(Fp / F - 1):.6f}; co-pure gap F_copure/F - 1 = "
                 f"{float(Fc / F - 1):.3e}")
        L.append(f"  Pi = {rec['Pi']:.6f}, L = {rec['L']:.6f}, 2 Pi / L = {rec['pivotal_bound']:.6f}, F L / (2 Pi) = "
                 f"{rec['r_tight']:.6f}; leave-one-out E/D = {rec['ratio_leave_one_out']:.6f} (co-pure); divide "
                 f"{{A, N \\ A}} E/D = {rec['ratio_divide']:.6f} (sign-pure), E(divide) / Pi = {rec['E_divide_over_Pi']:.6f}; "
                 f"leave-one-out identities hold: {rec['leave_one_out_identities_hold']}")
        if "F_collection" in rec:
            L.append("  binding collection of F (certificate): " + "; ".join(
                f"{s} x {l:.4f} (pure {p}, co-pure {c})" for s, l, p, c in rec["F_collection"]))
            L.append(f"  share of its weight on sign-pure coalitions: {rec['F_weight_on_pure']:.4f}")
        L.append("")
        print("\n".join(L[-8:]), flush=True)
    return out, L


def write(stem, out, L):
    (RES / f"{stem}.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (RES / f"{stem}.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if "--example" in sys.argv:
        o, L = example()
        print("\n".join(L))
        write("check_copure_independent_examples", o, L)
    if "--search" in sys.argv:
        names = [a for a in sys.argv[1:] if a.startswith("S")]
        o = search(names or None)
        L = search_text(o)
        print("\n".join(L))
        write("check_copure_independent_search", o, L)
    if "--reproduce" in sys.argv:
        o, L = reproduce()
        write("check_copure_independent_reproduce", o, L)
