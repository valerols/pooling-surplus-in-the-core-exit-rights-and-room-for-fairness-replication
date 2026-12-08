"""Independent check: attempts to break Theorem 2 and Proposition 4 of tightness-usable-constants on small games.
F is the exact budget from the linear program over all groups (variables u = (1 - alpha) r and alpha; HiGHS through
scipy, tolerances 1e-9), and the anchor and mix of each proof are rebuilt in exact rational arithmetic (Fractions)
and checked against every group. Games: (G) general games with a random stable split x* and random slacks (some
zero), targets with negative entries allowed; (M) two-sided market games v(S) = sum_t min(P_t(S), D_t(S)) from
random positions with few markets (n = 3 to 8), targets random or needs-based. Master seed 20261117, seed of
instance k: [20261117, 77, k]. Output: a_thm2_prop4.txt and a_thm2_prop4.jsonl."""
import itertools, json, math, sys
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog

def groups(n):
    return [S for k in range(1, n) for S in itertools.combinations(range(n), k)]

def budget(n, v, p):
    G = groups(n); N = tuple(range(n))
    A, b = [], []
    for S in G:
        row = np.zeros(n+1); row[list(S)] = -1; row[n] = -v[S]; A.append(row); b.append(-v[S])
        row = np.zeros(n+1); row[list(S)] = -1; row[n] = -sum(p[i] for i in S); A.append(row); b.append(-v[S])
    Aeq = [np.r_[np.ones(n), v[N]]]; beq = [v[N]]
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(A), b_ub=np.array(b), A_eq=np.array(Aeq), b_eq=beq,
                  bounds=[(None, None)]*n + [(0, 1)], method='highs',
                  options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    assert res.status == 0, res.message
    return -res.fun

def stable(n, vq, x):
    """Exact check: x(N) = v(N) and x(S) >= v(S) for all proper S; returns least slack"""
    N = tuple(range(n))
    assert sum(x) == vq[N]
    return min(sum(x[i] for i in S) - vq[S] for S in groups(n))

def to_fr(a): return Fr(a).limit_denominator(10**9)

rng_master = 20261117
records = []; worst = {'thm2': 1.0, 'thm2_k': 1.0, 'prop4': 1.0}
viol = {'thm2': 0, 'thm2_lp': 0, 'prop4': 0, 'prop4_lp': 0}
counts = {'thm2': 0, 'thm2_k': 0, 'prop4': 0}
K = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
for k in range(K):
    rng = np.random.default_rng([rng_master, 77, k])
    n = int(rng.integers(3, 9)); kind = 'G' if k % 2 == 0 else 'M'
    G = groups(n); N = tuple(range(n))
    if kind == 'G':
        xs = [to_fr(t) for t in rng.normal(0, 1, n).round(3)]
        vq = {N: sum(xs)}
        mode = int(rng.integers(0, 3)); r0 = to_fr(round(float(rng.exponential(0.3)), 4))
        for S in G:
            if mode == 0:
                sl = Fr(0) if rng.random() < 0.02 else to_fr(round(float(rng.exponential(0.5 if rng.random() < .5 else 0.05)), 4))
            elif mode == 1:
                sl = (n-len(S))*r0 + (Fr(0) if rng.random() < 0.5 else to_fr(round(float(rng.exponential(0.1)), 4)))
            else:
                sl = to_fr(round(float(rng.exponential(0.2))*(n-len(S))**2, 4)) + Fr(1, 1000)
            vq[S] = sum(xs[i] for i in S) - sl
    else:
        T = int(rng.integers(3, 80))
        z = rng.normal(0, 1, (T, 1)) + rng.normal(0, 0.25 if rng.random() < .5 else 1.0, (T, n))
        z = [[to_fr(round(float(a), 3)) for a in row] for row in z]
        for row in z:
            if sum(row) == 0: row[0] += Fr(1, 1000)
        vq = {}
        for S in G + [N]:
            vq[S] = sum(min(sum(max(row[i], 0) for i in S), sum(max(-row[i], 0) for i in S)) for row in z)
        xs = [Fr(0)]*n
        for row in z:
            Z = sum(row)
            for i in range(n):
                if row[i]*Z < 0: xs[i] += abs(row[i])
    assert stable(n, vq, xs) >= 0
    V = vq[N]
    if kind == 'M' and rng.random() < 0.5:
        w = [Fr(int(a)) for a in rng.integers(1, 3, n)]
        p = [V*wi/sum(w) for wi in w]
    else:
        e = [to_fr(round(float(a), 3)) for a in rng.normal(0, 1.0, n)]
        m = sum(e)/n; p = [xs[i] + e[i] - m for i in range(n)]
    g = [p[i]-xs[i] for i in range(n)]
    L = sum(abs(a) for a in g)
    if L == 0: continue
    iota = {S: sum(xs[i] for i in S) - vq[S] for S in G}
    rho1 = min(iota[S]/(n-len(S)) for S in G)
    Pi = sum(iota[tuple(j for j in N if j != i)] for i in N)
    vf = {S: float(vq[S]) for S in vq}; pf = [float(a) for a in p]
    F = budget(n, vf, pf)
    rec = {'k': k, 'seed': [rng_master, 77, k], 'kind': kind, 'n': n, 'F': F, 'rho1': float(rho1), 'Pi': float(Pi), 'L': float(L)}
    if rho1 > 0:
        assert rho1 <= min(iota[tuple(j for j in N if j != i)] for i in N)
        for frac in [Fr(1), Fr(1, 2), Fr(1, 10)]:
            b = rho1*frac
            Gb = sum(max(gi-b, 0) for gi in g)
            Fb = Fr(1) if Gb == 0 else n*b/(n*b+Gb)
            counts['thm2'] += 1
            if Gb > 0:
                H = [i for i in N if g[i] >= b]
                dr = [(b - Fb*g[i])/(1-Fb) if i in H else b for i in N]
                r = [xs[i]+dr[i] for i in N]; y = [r[i] + Fb*(p[i]-r[i]) for i in N]
                if stable(n, vq, r) < 0 or stable(n, vq, y) < 0: viol['thm2'] += 1
            if F < float(Fb) - 1e-7: viol['thm2_lp'] += 1
            worst['thm2'] = min(worst['thm2'], F - float(Fb))
            if Pi > 0:
                lhs = F*float(L)/(2*float(Pi)); rhs = float((n*b/Pi)/(1+2*n*b/L))
                if lhs < rhs - 1e-7: viol['thm2_lp'] += 1
                pos = [i for i in N if g[i] > 0]
                if all(g[i] >= b for i in pos):
                    counts['thm2_k'] += 1
                    rk = float((n*b/Pi)/(1+2*(n-len(pos))*b/L))
                    worst['thm2_k'] = min(worst['thm2_k'], lhs - rk)
                    if lhs < rk - 1e-7: viol['thm2_lp'] += 1
            rec[f'Fb_{frac}'] = float(Fb)
    if Pi > 0:
        piv = [iota[tuple(j for j in N if j != i)] for i in N]
        H = [i for i in N if g[i] > 0]; Lo = [i for i in N if g[i] <= 0]
        for gam in [Fr(j, 20) for j in range(1, 21)]:
            Fg = gam*Pi/(L/2 + gam*sum(piv[j] for j in Lo))
            if Fg >= 1: continue
            ok = True
            for S in G:
                C = [i for i in N if i not in S]
                M_ = gam*sum(piv[i] for i in C if i in H) + sum((1-Fg)*gam*piv[j] - Fg*abs(g[j]) for j in C if j in Lo)
                A_ = gam*sum(piv[j] for j in C if j in Lo) + sum((gam*piv[i] - Fg*g[i])/(1-Fg) for i in C if i in H)
                if iota[S] < M_ or iota[S] < A_: ok = False; break
            if not ok: continue
            counts['prop4'] += 1
            dr = [(gam*piv[i] - Fg*g[i])/(1-Fg) if i in H else gam*piv[i] for i in N]
            r = [xs[i]+dr[i] for i in N]; y = [r[i] + Fg*(p[i]-r[i]) for i in N]
            if stable(n, vq, r) < 0 or stable(n, vq, y) < 0: viol['prop4'] += 1
            if F < float(Fg) - 1e-7: viol['prop4_lp'] += 1
            worst['prop4'] = min(worst['prop4'], F - float(Fg))
            rec['prop4_best'] = float(Fg)
    records.append(rec)
summary = (f"instances {len(records)} (general {sum(r['kind']=='G' for r in records)}, market {sum(r['kind']=='M' for r in records)}); "
           f"Theorem 2 cases {counts['thm2']}, of which with the k-hypothesis {counts['thm2_k']}; Proposition 4 cases (gamma on grid 1/20) {counts['prop4']}\n"
           f"exact-rational stability failures of the constructed anchor or mix: Theorem 2 {viol['thm2']}, Proposition 4 {viol['prop4']}\n"
           f"LP violations (F below the certificate by more than 1e-7): Theorem 2 {viol['thm2_lp']}, Proposition 4 {viol['prop4_lp']}\n"
           f"least F - F_b {worst['thm2']:.3e}; least r - bound(k form) {worst['thm2_k']:.3e}; least F - F_gamma {worst['prop4']:.3e}\n"
           f"instances with rho1 = 0: {sum(r['rho1']==0 for r in records)}; with F = 1: {sum(r['F']>1-1e-9 for r in records)}")
print(summary)
base = __file__.replace('.py', '')
open(base+'.txt', 'w').write(summary+"\n")
with open(base+'.jsonl', 'w') as f:
    for r in records: f.write(json.dumps(r)+"\n")
