r"""test_caps_exact.py (independent check of a working note): Proposition S1 and Corollary S2 tested in exact
rational arithmetic on small games, with an exact fairness budget.

Written for the independent check, without the note's code. The budget F(v, p) of Definition 1 (def:budget) is the value of the
linear program

    max t  s.t.  y(S) >= v(S),  y(S) - t (p(S) - v(S)) >= v(S)  for every proper nonempty S,  y(N) = v(N),  0 <= t <= 1,

(with y = (1 - t) r + t p this is "r and y stable"). The program is solved by HiGHS in floating point; then the
optimal basis is rebuilt in exact rationals: the primal vertex (all rows checked exactly) gives a lower bound t_lo,
and the dual multipliers of the same basis (signs checked exactly) give an upper bound t_up by weak duality. In every
instance below t_lo = t_up, so F is exact. A claim "F >= c" is tested exactly: it holds if c <= t_lo and is
violated if c > t_up.

Families (n = 3 to 6; master seed 20261122, seed of an instance [MASTER, family, n, rep]):
  caps     any game with a stable x* and caps c^r, c^y of both signs, iota made to satisfy (A) and (M), half of the
           rows tight; Proposition S1 at the largest F0 with Sigma(F0) >= 0 (exact, from the concave piecewise linear
           function (1 - F0) Sigma(F0)).
  pivot    games with iota(N minus C) = gamma pi(C) + extra for 2 <= |C| <= n - 1 (extra = 0 in half of the rows),
           gamma random in (0, 1] or 1; edge cases: g_i = gamma pi_i for some i, all g_i <= gamma pi_i, Pi = 0;
           Corollary S2 (a), (b), the identity D* = N* + E*, (c) for every K with g(K) > 0, and remark (ii) at
           theta in {0, 1/4, 1/2, 3/4, 1} whenever g_i >= theta gamma pi_i on K.
  market   two-sided ventures of the model of Proposition 43 (prop:tight) with T = 2 to 40 markets, positions rounded to 1/1000
           (tau = 1/16 or 1), v(S) = sum_t min(P_t(S), Q_t(S)); gamma = the realised largest gamma <= 1 with (c);
           needs-based targets with weights in {1, 2}, and also targets x* + g with g depending on the positions;
           Corollary S2 (a), (b), (c), and Proposition S1 with caps other than gamma pi (a random direction scaled
           to satisfy (A) and (M)).
Usage: python test_caps_exact.py [reps]   (writes test_caps_exact.txt and test_caps_exact.jsonl)
"""
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

MASTER = 20261122
HERE = Path(__file__).resolve().parent


def subsets(n):
    return [S for S in range(1, 2 ** n - 1)]


def members(S, n):
    return [i for i in range(n) if S >> i & 1]


def ssum(vec, S, n):
    return sum((vec[i] for i in range(n) if S >> i & 1), Fr(0))


def solve_exact(M, rhs):
    """Gaussian elimination in rationals; M square list of lists. Returns None if singular."""
    m = len(M)
    A = [list(row) + [rhs[i]] for i, row in enumerate(M)]
    for c in range(m):
        piv = next((r for r in range(c, m) if A[r][c] != 0), None)
        if piv is None:
            return None
        A[c], A[piv] = A[piv], A[c]
        for r in range(m):
            if r != c and A[r][c] != 0:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [A[i][m] / A[i][i] for i in range(m)]


def rank_exact(rows):
    A = [list(r) for r in rows]
    rk, cols = 0, len(A[0]) if A else 0
    for c in range(cols):
        piv = next((r for r in range(rk, len(A)) if A[r][c] != 0), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        for r in range(rk + 1, len(A)):
            if A[r][c] != 0:
                f = A[r][c] / A[rk][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[rk])]
        rk += 1
    return rk


def budget(n, v, p):
    """Exact F(v, p): returns (t_lo, t_up) in rationals. HiGHS finds an optimal basis in floating point; its
    nonbasic rows are solved in exact rationals for the primal vertex (every row then checked exactly: t_lo) and
    for the dual multipliers (signs checked exactly: t_up by weak duality)."""
    import highspy
    rows, b, iseq = [], [], []
    for S in subsets(n):
        e = [Fr(1 if S >> i & 1 else 0) for i in range(n)]
        rows.append(e + [Fr(0)]); b.append(v[S]); iseq.append(False)
        pS = ssum(p, S, n)
        rows.append(e + [-(pS - v[S])]); b.append(v[S]); iseq.append(False)
    rows.append([Fr(0)] * n + [Fr(1)]); b.append(Fr(0)); iseq.append(False)
    rows.append([Fr(0)] * n + [Fr(-1)]); b.append(Fr(-1)); iseq.append(False)
    rows.append([Fr(1)] * n + [Fr(0)]); b.append(v[2 ** n - 1]); iseq.append(True)
    m = len(rows)
    h = highspy.Highs()
    h.silent()
    inf = highspy.kHighsInf
    h.addVars(n + 1, np.full(n + 1, -inf), np.full(n + 1, inf))
    h.changeColCost(n, -1.0)
    starts, idx, val = [], [], []
    for r in rows:
        starts.append(len(idx))
        for c, a in enumerate(r):
            if a != 0:
                idx.append(c); val.append(float(a))
    lo = np.array([float(x) for x in b])
    up = np.array([float(x) if e else inf for x, e in zip(b, iseq)])
    h.addRows(m, lo, up, len(idx), np.array(starts), np.array(idx), np.array(val))
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    bs = h.getBasis()
    if any(s != highspy.HighsBasisStatus.kBasic for s in bs.col_status):
        return (None, None)
    B = [i for i, s in enumerate(bs.row_status) if s != highspy.HighsBasisStatus.kBasic]
    if len(B) != n + 1:
        return (None, None)
    MB = [rows[i] for i in B]
    sol = solve_exact(MB, [b[i] for i in B])
    if sol is None:
        return (None, None)
    feas = all((sum(a * x for a, x in zip(r, sol)) == bb) if e else (sum(a * x for a, x in zip(r, sol)) >= bb)
               for r, bb, e in zip(rows, b, iseq))
    t_lo = sol[n] if feas else None
    BT = [[MB[r][c] for r in range(n + 1)] for c in range(n + 1)]
    uu = solve_exact(BT, [Fr(0)] * n + [Fr(-1)])
    t_up = None
    if uu is not None and all(u >= 0 or iseq[i] for u, i in zip(uu, B)):
        t_up = -sum(u * b[i] for u, i in zip(uu, B))
    return t_lo, t_up


def rand_frac(rng, lo, hi, den=1000):
    return Fr(int(rng.integers(int(lo * den), int(hi * den) + 1)), den)


def rand_g(rng, n, scale):
    g = [rand_frac(rng, -scale, scale) for _ in range(n)]
    s = sum(g)
    g[int(rng.integers(n))] -= s
    return g


def sigma_max(cr, cy, g):
    """The largest F0 in [0, 1) with Sigma(F0) >= 0, exactly; 'one' if Sigma >= 0 on all of [0, 1); None if Sigma(0) < 0."""
    n = len(g)
    phi = lambda F: sum(min((1 - F) * cr[i], cy[i] - F * g[i]) for i in range(n))
    if phi(Fr(0)) < 0:
        return None
    br = {Fr(0), Fr(1)}
    for i in range(n):
        den = g[i] - cr[i]
        if den != 0:
            F = (cy[i] - cr[i]) / den
            if 0 < F < 1:
                br.add(F)
    br = sorted(br)
    for a, c in zip(br[:-1], br[1:]):
        pa, pc = phi(a), phi(c)
        if pc >= 0:
            continue
        return a + pa * (c - a) / (pa - pc)
    return "one"


def check(claim, c, F, stats, name, rec):
    lo, up = F
    if lo is not None and c <= lo:
        stats[name][0] += 1
        if lo == up and c == lo:
            stats[name][3] += 1
    elif up is not None and c > up:
        stats[name][1] += 1
        rec.append(dict(violation=name, cert=str(c), F=[str(lo), str(up)]))
    else:
        stats[name][2] += 1


def s2_checks(n, v, x, p, gam, stats, rec, tag):
    g = [p[i] - x[i] for i in range(n)]
    N_ = 2 ** n - 1
    pi = [x[N_ ^ (1 << i)] if False else None for i in range(n)]
    iota = {S: ssum(x, S, n) - v[S] for S in subsets(n)}
    pi = [iota[N_ ^ (1 << i)] for i in range(n)]
    Pi = sum(pi)
    assert all(iota[N_ ^ C] >= gam * ssum(pi, C, n) for C in subsets(n) if len(members(C, n)) >= 2)
    F = budget(n, v, p)
    stats["(budget exact: yes in col 1, no in col 2)"][0 if F[0] is not None and F[0] == F[1] else 1] += 1
    Dst = sum(max(g[i], gam * pi[i]) for i in range(n))
    Nst = sum(max(gi, 0) for gi in g)
    Est = sum(max(gam * pi[i] - max(g[i], 0), 0) for i in range(n))
    assert Dst == Nst + Est
    stats["D=N+E"][0] += 1
    ca = Fr(1) if Dst == 0 else min(Fr(1), gam * Pi / Dst)
    check("a", ca, F, stats, f"S2a/{tag}", rec)
    if Pi > 0:
        L2 = Nst
        conv = lambda c: c * Pi / L2 if L2 > 0 else Fr(0)
        if L2 > 0:
            check("b", conv(gam * Nst / Dst), F, stats, f"S2b/{tag}", rec)
        for K in subsets(n) + [N_]:
            G = ssum(g, K, n)
            if G <= 0 or K == N_:
                continue
            Kc = [j for j in range(n) if not K >> j & 1]
            piKc = sum(pi[j] for j in Kc)
            cc = gam * G / (G + gam * piKc + sum(max(gam * pi[i] - max(g[i], 0), 0) for i in members(K, n)))
            check("c", conv(cc), F, stats, f"S2c/{tag}", rec)
            for th in (Fr(0), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1)):
                if th == 0 or all(g[i] >= th * gam * pi[i] for i in members(K, n)):
                    cr = gam * G / (G + gam * piKc + (1 - th) * gam * ssum(pi, K, n))
                    check("rem", conv(cr), F, stats, f"S2rem(ii)/{tag}", rec)
    return F


def main(reps):
    stats = {}
    rec = []
    from collections import defaultdict
    stats = defaultdict(lambda: [0, 0, 0, 0])
    cnt = defaultdict(int)
    for n in range(3, 7):
        N_ = 2 ** n - 1
        for rep in range(reps):
            rng = np.random.default_rng([MASTER, 1, n, rep])
            x = [rand_frac(rng, 0, 3) for _ in range(n)]
            cr = [rand_frac(rng, -0.4, 2) for _ in range(n)]
            cy = [rand_frac(rng, -0.4, 2) for _ in range(n)] if rng.random() < 0.7 else list(cr)
            iota = {}
            for S in subsets(n):
                C = N_ ^ S
                base = max(ssum(cr, C, n), ssum(cy, C, n), Fr(0))
                iota[S] = base + (0 if rng.random() < 0.5 else rand_frac(rng, 0, 1))
            v = {S: ssum(x, S, n) - iota[S] for S in subsets(n)}
            v[N_] = sum(x)
            g = rand_g(rng, n, float(rng.choice([0.3, 1.0, 3.0])))
            p = [x[i] + g[i] for i in range(n)]
            F0 = sigma_max(cr, cy, g)
            if F0 is None:
                cnt["S1: Sigma(0) < 0, claim empty"] += 1
                continue
            F = budget(n, v, p)
            stats["(budget exact: yes in col 1, no in col 2)"][0 if F[0] is not None and F[0] == F[1] else 1] += 1
            if F0 == "one":
                check("S1", Fr(1), F, stats, "S1 (Sigma >= 0 on [0,1), so F = 1)", rec)
            else:
                check("S1", F0, F, stats, "S1 at the largest F0", rec)
        for rep in range(reps):
            rng = np.random.default_rng([MASTER, 2, n, rep])
            x = [rand_frac(rng, 0, 3) for _ in range(n)]
            case = rep % 5
            pi = [Fr(0) if (case == 4 or rng.random() < 0.15) else rand_frac(rng, 0, 2) for _ in range(n)]
            gam = Fr(1) if rng.random() < 0.25 else rand_frac(rng, 0.001, 1)
            iota = {}
            for S in subsets(n):
                C = N_ ^ S
                if len(members(C, n)) == 1:
                    iota[S] = pi[members(C, n)[0]]
                else:
                    iota[S] = gam * ssum(pi, C, n) + (0 if rng.random() < 0.5 else rand_frac(rng, 0, 1))
            v = {S: ssum(x, S, n) - iota[S] for S in subsets(n)}
            v[N_] = sum(x)
            if case == 0:
                g = rand_g(rng, n, 1.0)
            elif case == 1:
                g = rand_g(rng, n, 1.0)
                i0 = int(rng.integers(n - 1))
                d = gam * pi[i0] - g[i0]
                g[i0] += d
                g[n - 1] -= d
            elif case == 2:
                g = [gam * pi[i] - rand_frac(rng, 0, 1) for i in range(n)]
                s = sum(g)
                if s > 0:
                    g = [gi - s / n for gi in g]
                else:
                    g = rand_g(rng, n, 0.2)
                    g = [min(gi, gam * pi[i]) for i, gi in enumerate(g)]
                    s = sum(g)
                    j = max(range(n), key=lambda i: gam * pi[i] - g[i])
                    g[j] -= s
            elif case == 3:
                g = rand_g(rng, n, 4.0)
            else:
                g = rand_g(rng, n, 1.0)
            p = [x[i] + g[i] for i in range(n)]
            s2_checks(n, v, x, p, gam, stats, rec, f"pivot case {case}")
        for rep in range(reps):
            rng = np.random.default_rng([MASTER, 3, n, rep])
            T = int(rng.integers(2, 41))
            tau = [1 / 16, 1.0][rep % 2]
            z = [[Fr(round((a + e) * 1000), 1000) for e in rng.normal(0, np.sqrt(tau), n)] for a in rng.normal(0, 1, T)]
            v = {}
            for S in subsets(n) + [N_]:
                tot = Fr(0)
                for t in range(T):
                    P = sum((max(z[t][i], 0) for i in members(S, n)), Fr(0))
                    Q = sum((max(-z[t][i], 0) for i in members(S, n)), Fr(0))
                    tot += min(P, Q)
                v[S] = tot
            x = [Fr(0)] * n
            for t in range(T):
                ZN = sum(z[t])
                for i in range(n):
                    x[i] += max(z[t][i], 0) if ZN < 0 else max(-z[t][i], 0)
            assert sum(x) == v[N_] and all(ssum(x, S, n) >= v[S] for S in subsets(n))
            iota = {S: ssum(x, S, n) - v[S] for S in subsets(n)}
            pi = [iota[N_ ^ (1 << i)] for i in range(n)]
            ratios = [iota[N_ ^ C] / ssum(pi, C, n) for C in subsets(n) if len(members(C, n)) >= 2 and ssum(pi, C, n) > 0]
            gam = min([Fr(1)] + ratios)
            if gam <= 0:
                cnt["market: realised gamma = 0, Corollary S2 not applicable"] += 1
                continue
            V = v[N_]
            if rep % 3 == 2:
                g = rand_g(rng, n, float(V) / n + 0.01)
                p = [x[i] + g[i] for i in range(n)]
                tag = "market, target from positions"
            else:
                w = [Fr(int(rng.integers(1, 3))) for _ in range(n)]
                p = [V * w[i] / sum(w) for i in range(n)]
                tag = "market, needs-based"
            F = s2_checks(n, v, x, p, gam, stats, rec, tag)
            for _ in range(2):
                dr = [rand_frac(rng, -1, 1) for _ in range(n)]
                dy = [rand_frac(rng, -1, 1) for _ in range(n)]
                def scale(d):
                    rs = [iota[N_ ^ C] / ssum(d, C, n) for C in subsets(n) if ssum(d, C, n) > 0]
                    return min(rs) if rs else Fr(1)
                cr = [scale(dr) * di for di in dr]
                cy = [scale(dy) * di for di in dy]
                assert all(iota[N_ ^ C] >= ssum(cr, C, n) and iota[N_ ^ C] >= ssum(cy, C, n) for C in subsets(n))
                gg = [p[i] - x[i] for i in range(n)]
                F0 = sigma_max(cr, cy, gg)
                if F0 is None:
                    cnt["market S1 other caps: Sigma(0) < 0"] += 1
                    continue
                check("S1", Fr(1) if F0 == "one" else F0, F, stats, "S1 market, other caps", rec)
    L = [f"Proposition S1 and Corollary S2 in exact rationals; master seed {MASTER}; {reps} instances per family and n = 3..6.",
         "Columns: claim, instances where it holds (exactly), violated (exactly), undecided, holds with equality.", ""]
    for k in sorted(stats):
        h, vio, und, eq = stats[k]
        L.append(f"  {k:45s} holds {h:6d}  violated {vio:3d}  undecided {und:3d}  equality {eq:5d}")
    L.append("")
    for k, c in sorted(cnt.items()):
        L.append(f"  skipped: {k}: {c}")
    L.append(f"  violations recorded: {len(rec)}")
    (HERE / "test_caps_exact.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    with open(HERE / "test_caps_exact.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in rec[:200]:
            fh.write(json.dumps(r) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
