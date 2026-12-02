"""Independent check of a working note: falsification test of Proposition 1 and Corollary 2 on small games.

Master seed 20261117 (+ 1 for this script): every instance uses default_rng([MASTER, family, index]).

Families
  general : x* rational, iota(S) >= 0 random rational for every proper S, v(S) = x*(S) - iota(S), v(N) = x*(N) (every
            game with a nonempty core arises in this way); n = 3..6.
  twosided: the one-type Gaussian model of the note with price gap one and no storage, positions rounded to rationals
            (multiples of 1/1000), v(S) = sum_t min{Z_t^+(S), Z_t^-(S)}, x* the market split; n = 4..6, T = 1..30.
For each instance: needs weights in {1, 2} (and, in 'general', also arbitrary positive rationals), p = V w/W, a set
K (random with G > 0, or K = H), and gamma either random in (0, 1] or the largest value on a grid of 1/256 for which
(A) and (M) hold. When F_gamma < 1 and (A), (M) hold for every nonempty proper group, in EXACT rational arithmetic:
  - the anchor x* + d^r and the mix x* + d^y are checked to be in the core (all groups), and the identity
    (1 - F) r0 + F p = x* + d^y is checked;
  - the budget F(v, p) is computed by the linear program max alpha s.t. q(S) >= v(S), q(S) - alpha (p(S) - v(S)) >=
    v(S), q(N) = V, 0 <= alpha <= 1 (HiGHS through scipy.optimize.linprog, feasibility tolerance 1e-9), and
    F_LP >= F_gamma - 1e-9 is checked, and then r_LP >= gamma/(1 + gamma pi(K')/G) - 1e-9.
Corollary 2: whenever (a), (b), (c) hold (exact), it is checked that F_gamma < 1, (A) and (M) hold.
What it would detect: a sign error in d^r or d^y, a wrong slack formula, a wrong identity for the mix, or a wrong
direction in the step L/2 >= G would show as a core violation or as F_LP < F_gamma.
"""
import itertools
import json
import sys
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import linprog

MASTER = 20261118


def groups(n):
    for r in range(1, n):
        for S in itertools.combinations(range(n), r):
            yield S


def game_general(n, rng):
    xs = [Fr(int(rng.integers(0, 50)), 7) for _ in range(n)]
    v = {}
    for S in groups(n):
        io = Fr(int(rng.integers(0, 40)), 11) * (len(S) if rng.random() < 0.5 else 1)
        v[S] = max(Fr(0), sum(xs[i] for i in S) - io)
    V = sum(xs)
    v[tuple(range(n))] = V
    return v, xs, V


def game_twosided(n, T, tau, rng):
    a = rng.standard_normal(T)
    z = a[:, None] + np.sqrt(tau) * rng.standard_normal((T, n))
    zr = [[Fr(int(round(z[t, i] * 1000)), 1000) for i in range(n)] for t in range(T)]
    def val(S):
        tot = Fr(0)
        for t in range(T):
            pos = sum(max(zr[t][i], 0) for i in S)
            neg = sum(max(-zr[t][i], 0) for i in S)
            tot += min(pos, neg)
        return tot
    v = {S: val(S) for S in groups(n)}
    N = tuple(range(n))
    v[N] = val(N)
    xs = [Fr(0)] * n
    for t in range(T):
        ZN = sum(zr[t])
        for i in range(n):
            xs[i] += max(zr[t][i], 0) if ZN < 0 else max(-zr[t][i], 0)
    return v, xs, v[N]


def core_ok(v, x, n):
    return all(sum(x[i] for i in S) >= v[S] for S in groups(n)) and sum(x) == v[tuple(range(n))]


def lp_budget(v, p, n, V):
    S_all = list(groups(n))
    A, b = [], []
    for S in S_all:
        row = [0.0] * (n + 1)
        for i in S:
            row[i] = -1.0
        A.append(row); b.append(-float(v[S]))
        row2 = [0.0] * (n + 1)
        for i in S:
            row2[i] = -1.0
        row2[n] = float(sum(p[i] for i in S) - v[S])
        A.append(row2); b.append(-float(v[S]))
    Aeq = [[1.0] * n + [0.0]]
    res = linprog(c=[0.0] * n + [-1.0], A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[float(V)],
                  bounds=[(None, None)] * n + [(0, 1)], method='highs',
                  options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
    return -res.fun if res.status == 0 else None


def analyse(v, xs, V, n, w, K, gamma):
    N = tuple(range(n))
    iota = {S: sum(xs[i] for i in S) - v[S] for S in groups(n)}
    comp = lambda S: tuple(i for i in N if i not in S)
    pi = [iota[comp((i,))] for i in N]
    Pi = sum(pi)
    W = sum(w)
    p = [V * wi / W for wi in w]
    g = [p[i] - xs[i] for i in N]
    Kp = [i for i in N if i not in K]
    G = sum(g[i] for i in K)
    if Pi <= 0 or G <= 0:
        return None
    Fg = gamma * Pi / (G + gamma * sum(pi[j] for j in Kp))
    out = dict(Fg=float(Fg))
    if Fg >= 1:
        out['status'] = 'Fg>=1'
        return out
    dr = [(gamma * pi[i] - Fg * g[i]) / (1 - Fg) if i in K else gamma * pi[i] for i in N]
    dy = [gamma * pi[i] if i in K else (1 - Fg) * gamma * pi[i] + Fg * g[i] for i in N]
    A_ok = all(iota[S] >= sum(dr[i] for i in comp(S)) for S in groups(n))
    M_ok = all(iota[S] >= sum(dy[i] for i in comp(S)) for S in groups(n))
    ca = all(g[i] >= gamma * pi[i] for i in K) and gamma * sum(pi[i] for i in K) < G
    cb = all(g[j] <= gamma * pi[j] for j in Kp)
    cc = all(iota[comp(C)] >= gamma * sum(pi[i] for i in C) for C in groups(n) if len(C) >= 2)
    out.update(A=A_ok, M=M_ok, cor2=bool(ca and cb and cc))
    if ca and cb and cc and not (A_ok and M_ok):
        out['status'] = 'COROLLARY2 FAILS'
        return out
    if not (A_ok and M_ok):
        out['status'] = 'conditions fail'
        return out
    r0 = [xs[i] + dr[i] for i in N]
    mix = [xs[i] + dy[i] for i in N]
    ident = all((1 - Fg) * r0[i] + Fg * p[i] == mix[i] for i in N)
    cert = core_ok(v, r0, n) and core_ok(v, mix, n) and ident
    F = lp_budget(v, p, n, V)
    L = sum(abs(gi) for gi in g)
    bound_r = gamma / (1 + gamma * sum(pi[j] for j in Kp) / G)
    r_lp = F * float(L) / (2 * float(Pi)) if F is not None else None
    ok = cert and F is not None and F >= float(Fg) - 1e-9 and r_lp >= float(bound_r) - 1e-9
    out.update(status='ok' if ok else 'PROPOSITION 1 FAILS', cert=cert, F_lp=F, r_lp=r_lp, r_bound=float(bound_r),
               margin=None if F is None else F - float(Fg))
    return out


def main(path, reps):
    counts = {}
    worst = {}
    with open(path, 'w') as fh:
        for fam in ('general', 'twosided'):
            for idx in range(reps):
                rng = np.random.default_rng([MASTER, 0 if fam == 'general' else 1, idx])
                n = int(rng.integers(3, 7)) if fam == 'general' else int(rng.integers(4, 7))
                if fam == 'general':
                    v, xs, V = game_general(n, rng)
                    if any(sum(xs[i] for i in S) < v[S] for S in groups(n)) or V <= 0:
                        continue
                else:
                    T = int(rng.choice([1, 2, 3, 5, 10, 30]))
                    tau = float(rng.choice([1 / 16, 1.0]))
                    v, xs, V = game_twosided(n, T, tau, rng)
                    if V <= 0:
                        continue
                if fam == 'general' and rng.random() < 0.3:
                    w = [Fr(int(rng.integers(1, 20)), 3) for _ in range(n)]
                else:
                    w = [Fr(int(rng.integers(1, 3))) for _ in range(n)]
                N = range(n)
                W = sum(w)
                g = [V * w[i] / W - xs[i] for i in N]
                Ks = [tuple(i for i in N if g[i] > 0)]
                for _ in range(3):
                    k = int(rng.integers(1, n))
                    Ks.append(tuple(sorted(rng.choice(n, size=k, replace=False).tolist())))
                for K in Ks:
                    if not K or len(K) == n:
                        continue
                    gammas = [Fr(int(rng.integers(1, 257)), 256)]
                    best = None
                    for m in range(256, 0, -8):
                        res = analyse(v, xs, V, n, w, K, Fr(m, 256))
                        if res and res.get('A') and res.get('M'):
                            best = Fr(m, 256)
                            break
                    if best is not None:
                        gammas.append(best)
                    for gm in gammas:
                        res = analyse(v, xs, V, n, w, K, gm)
                        if res is None:
                            continue
                        st = res['status']
                        counts[(fam, st)] = counts.get((fam, st), 0) + 1
                        if st == 'ok':
                            key = fam
                            if key not in worst or res['margin'] < worst[key]:
                                worst[key] = res['margin']
                        rec = dict(family=fam, idx=idx, seed=[MASTER, 0 if fam == 'general' else 1, idx], n=n,
                                   K=list(K), gamma=str(gm), **res)
                        fh.write(json.dumps(rec) + '\n')
    for k_, c in sorted(counts.items()):
        print(k_, c)
    print('smallest F_LP - F_gamma among instances where (A) and (M) hold:', worst)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
