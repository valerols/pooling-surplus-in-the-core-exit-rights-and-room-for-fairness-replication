"""Recheck recheck (independent code) of Claims 1, 2 and 4 of a working note on
small games, by brute force over all coalitions and all partitions, with HiGHS linear programs.

Two families: (G) general TU games with a nonempty core (random v below a random split, then
some coalitions pushed up to their core maximum, so that the core is thin), n = 4, 5;
(M) two-sided games of the one-type Gaussian model, n = 6, 7, T = 5 to 30 markets, r = x*.
Seeds: numpy.random.default_rng([20261203, part, n, k]). Floating point LPs: computed, not certified.
Output: claims_games.json next to this file.
"""
import itertools, json, math, sys
import numpy as np
from scipy.optimize import linprog

MASTER = 20261203
TOL = 1e-7

def coalitions(n):
    return [S for k in range(1, n) for S in itertools.combinations(range(n), k)]

def set_partitions(items):
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]

def lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    return r

class Game:
    def __init__(self, n, v):
        self.n = n; self.v = v; self.C = coalitions(n); self.V = v[tuple(range(n))]
        self.Ind = np.array([[1.0 if i in S else 0.0 for i in range(n)] for S in self.C])
        self.vv = np.array([v[S] for S in self.C])

    def core_opt(self, obj, extra_ub=None, sense=1):
        """Min (sense=1) or max (sense=-1) obj.y over the core."""
        A = -self.Ind; b = -self.vv
        r = lp(sense * np.asarray(obj), A_ub=A, b_ub=b, A_eq=np.ones((1, self.n)), b_eq=[self.V],
               bounds=[(None, None)] * self.n)
        return r.x, sense * r.fun

    def budget(self, p):
        """F = max alpha s.t. r stable and (1-alpha) r + alpha p stable; variables (q = (1-a) r, a)."""
        n = self.n
        A1 = np.hstack([-self.Ind, -self.vv[:, None]]); b1 = -self.vv
        A2 = np.hstack([-self.Ind, -(self.Ind @ p)[:, None]]); b2 = -self.vv
        Aeq = np.hstack([np.ones((1, n)), [[self.V]]])
        r = lp(np.r_[np.zeros(n), -1.0], A_ub=np.vstack([A1, A2]), b_ub=np.r_[b1, b2], A_eq=Aeq, b_eq=[self.V],
               bounds=[(None, None)] * n + [(0, 1)])
        return -r.fun

    def best_anchor_opt(self, p, alpha, obj, sense):
        """Optimise obj.r over {r in C(v): (1-alpha) r + alpha p in C(v)}."""
        A = np.vstack([-self.Ind, -(1 - alpha) * self.Ind])
        b = np.r_[-self.vv, -(self.vv - alpha * (self.Ind @ p))]
        r = lp(sense * np.asarray(obj), A_ub=A, b_ub=b, A_eq=np.ones((1, self.n)), b_eq=[self.V],
               bounds=[(None, None)] * self.n)
        return r.x, sense * r.fun

    def dual_collection(self, p):
        """Min E(lam)/D(lam) over balanced lam (Charnes-Cooper): min sum mu_S iota... returns value, support."""
        n = self.n; m = len(self.C)
        D = np.maximum(self.Ind @ p - self.vv, 0)
        c = np.r_[-self.vv, self.V]
        Aeq = np.vstack([np.hstack([self.Ind.T, -np.ones((n, 1))]), np.r_[D, 0.0][None, :]])
        beq = np.r_[np.zeros(n), 1.0]
        r = lp(c, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * m + [(0, None)])
        supp = [self.C[j] for j in range(m) if r.x[j] > 1e-9]
        return r.fun, supp

    def claim4_rhs(self, p, alpha, r_split, Nplus):
        """Min sum_S mu_S g(S) over mu >= 0, mu_{N+} = 1, sum_{S ni i} mu_S = kappa for all i."""
        n = self.n; m = len(self.C)
        iota = self.Ind @ r_split - self.vv
        g = iota - alpha * np.maximum(self.Ind @ p - self.vv, 0)
        jN = self.C.index(tuple(sorted(Nplus)))
        Aeq = np.hstack([self.Ind.T, -np.ones((n, 1))])
        e = np.zeros(m + 1); e[jN] = 1
        r = lp(np.r_[g, 0.0], A_eq=np.vstack([Aeq, e]), b_eq=np.r_[np.zeros(n), 1.0],
               bounds=[(0, None)] * m + [(0, None)])
        return r.fun

def analyse(G, p, r_split, rng):
    n, v, V = G.n, G.v, G.V
    full = tuple(range(n))
    vfun = lambda S: 0.0 if len(S) == 0 else v[tuple(sorted(S))]
    M = lambda Q: V - vfun(set(full) - set(Q))
    iota = lambda S: sum(r_split[i] for i in S) - vfun(S)
    d = p - r_split
    Np = [i for i in range(n) if d[i] > 1e-12]; Nm = [i for i in range(n) if i not in Np]
    out = {}
    if not Np or not Nm:
        return None
    def Gamma(X):
        best, bestP = -math.inf, None
        comp = [i for i in full if i not in X]
        for P in set_partitions(X):
            val = iota(comp) - sum(iota([i for i in full if i not in Q]) for Q in P)
            if val > best: best, bestP = val, P
        return best, bestP
    Gm, Pbest = Gamma(Nm)
    ind = np.zeros(n); ind[Nm] = 1
    _, ymax = G.core_opt(ind, sense=-1)
    core_min_head = M(Nm) - ymax
    out["claim1_violation_core"] = Gm - core_min_head
    X = list(rng.choice(n, size=rng.integers(1, n), replace=False))
    GX, _ = Gamma(sorted(X))
    indX = np.zeros(n); indX[X] = 1
    _, ymaxX = G.core_opt(indX, sense=-1)
    out["claim1_violation_random_coalition"] = GX - (M(X) - ymaxX)
    out["Gamma_equals_core_min_headroom"] = abs(Gm - core_min_head) < 1e-6 * max(1, V)
    F = G.budget(p)
    out["F"] = F
    if F >= 1 - 1e-9:
        return out
    alpha = F * (1 - 1e-9)
    _, minr = G.best_anchor_opt(p, alpha, ind, sense=1)
    _, maxr = G.best_anchor_opt(p, alpha, ind, sense=-1)
    Hmax, Hmin = M(Nm) - minr, M(Nm) - maxr
    out["claim1_violation_best"] = Gm - Hmin
    lhs = (1 - alpha) * Hmax
    rhs = G.claim4_rhs(p, alpha, r_split, Np)
    out["claim4_resid"] = lhs - rhs
    rstar, _ = G.best_anchor_opt(p, alpha, rng.standard_normal(n), sense=1)
    mix = (1 - alpha) * rstar + alpha * p
    lhs3 = (1 - alpha) * (rstar[Np].sum() - vfun(Np)) + (mix[Nm].sum() - vfun(Nm))
    rhs3 = V - vfun(Np) - vfun(Nm) - alpha * (p[Np].sum() - vfun(Np))
    out["claim3_resid"] = lhs3 - rhs3
    val, supp = G.dual_collection(p)
    out["dual_value_minus_F"] = val - F
    Qs = [tuple(i for i in full if i not in S) for S in supp]
    Qs = [Q for Q in Qs if set(Q) <= set(Nm)]
    star = None
    for k in range(1, len(Qs) + 1):
        for fam in itertools.combinations(Qs, k):
            if sorted(sum(map(list, fam), [])) == sorted(Nm):
                star = fam; break
        if star: break
    out["claim2_applies"] = star is not None
    if star is not None:
        GP = iota([i for i in full if i not in Nm]) - sum(iota([i for i in full if i not in Q]) for Q in star)
        out["claim2_resid_min"] = Hmin - GP
        out["claim2_resid_max"] = Hmax - GP
        out["claim2_GammaP_minus_Gamma"] = GP - Gm
    return out

def general_game(n, rng):
    y = rng.gamma(2.0, 1.0, n)
    v = {}
    for S in coalitions(n):
        v[S] = y[list(S)].sum() * rng.uniform(0.2, 1.0) if len(S) > 1 else y[S[0]] * rng.uniform(0, 0.6)
    v[tuple(range(n))] = y.sum()
    G = Game(n, v)
    for S in rng.permutation(len(G.C))[: n]:
        S = G.C[S]
        ind = np.zeros(n); ind[list(S)] = 1
        _, m = G.core_opt(ind, sense=1)
        v[S] = m
        G = Game(n, v)
    r_split, _ = G.core_opt(rng.standard_normal(n), sense=1)
    p = rng.dirichlet(np.ones(n)) * G.V
    return G, p, r_split

def model_game(n, T, tau, rng):
    a = rng.standard_normal(T); z = a[None, :] + math.sqrt(tau) * rng.standard_normal((n, T))
    v = {}
    for S in coalitions(n) + [tuple(range(n))]:
        Z = z[list(S)]
        v[S] = np.minimum(np.maximum(Z, 0).sum(0), np.maximum(-Z, 0).sum(0)).sum()
    u = z.sum(0)
    x = np.where(u[None, :] < 0, np.maximum(z, 0), np.maximum(-z, 0)).sum(1)
    w = np.where(np.arange(n) < n // 2, 2.0, 1.0)
    G = Game(n, v)
    p = G.V * w / w.sum()
    return G, p, x

res = {"script": "recheck_claims_games.py", "master_seed": MASTER, "python": sys.version.split()[0],
       "seed_rule": "default_rng([MASTER, part, n, k]); part 1 general games, part 2 model games"}
rows = []
for n in (4, 5):
    for k in range(150):
        rng = np.random.default_rng([MASTER, 1, n, k])
        G, p, r = general_game(n, rng)
        o = analyse(G, p, r, rng)
        if o: o.update(family="general", n=n, k=k); rows.append(o)
for n, T in ((6, 8), (6, 30), (7, 10)):
    for k in range(60):
        rng = np.random.default_rng([MASTER, 2, n * 100 + T, k])
        G, p, r = model_game(n, T, 1.0, rng)
        o = analyse(G, p, r, rng)
        if o: o.update(family="model", n=n, T=T, k=k); rows.append(o)

def mx(key, fam=None):
    vals = [o[key] for o in rows if key in o and (fam is None or o["family"] == fam)]
    return (max(vals) if vals else None, len(vals))
summ = {}
for fam in ("general", "model"):
    s = {"instances": sum(o["family"] == fam for o in rows)}
    for key in ("claim1_violation_core", "claim1_violation_random_coalition", "claim1_violation_best"):
        s[key + "_max"], s[key + "_count"] = mx(key, fam)
    for key in ("claim3_resid", "claim4_resid", "dual_value_minus_F", "claim2_resid_min", "claim2_resid_max",
                "claim2_GammaP_minus_Gamma"):
        vals = [abs(o[key]) for o in rows if key in o and o["family"] == fam]
        s[key + "_absmax"], s[key + "_count"] = (max(vals) if vals else None), len(vals)
    s["F_lt_1"] = sum(1 for o in rows if o["family"] == fam and o["F"] < 1 - 1e-9)
    s["claim2_applies"] = sum(1 for o in rows if o["family"] == fam and o.get("claim2_applies"))
    s["Gamma_equals_core_min_headroom"] = sum(1 for o in rows if o["family"] == fam and o["Gamma_equals_core_min_headroom"])
    summ[fam] = s
res["summary"] = summ; res["instances"] = rows
json.dump(res, open(__file__.replace("recheck_claims_games.py", "claims_games.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(summ, indent=1))
