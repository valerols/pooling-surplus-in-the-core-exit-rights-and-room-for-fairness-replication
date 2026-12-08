"""Independent check of a working note: exact budgets of small ventures, floored and unfloored.

Written by the independent checker from scratch; none of the note's scripts is used.
Truth source: linear programs (HiGHS through scipy) over all groups, with a primal check of every
optimum against every group constraint.

The budget LP. For a game u on N with nonempty core and a target p with p(N) = u(N), put z = (1 - a) r.
Then a is feasible iff some z has z(N) = (1 - a) u(N), z(S) >= (1 - a) u(S) and z(S) + a p(S) >= u(S) for every
proper S. This is linear in (z, a). The extra requirement r >= 0 is z >= 0.

Master seed 20261117; instance seeds are [MASTER, family, index] and are written to the output.
"""
import itertools, json, sys
import numpy as np
from scipy.optimize import linprog

MASTER = 20261117
TOL = 1e-7


def groups(n):
    return [frozenset(c) for s in range(1, n) for c in itertools.combinations(range(n), s)]


def budget(u, p, n, nonneg=False):
    """u: dict over proper groups and N (frozenset(range(n))). Returns (alpha, r) with primal check."""
    G = groups(n)
    N = frozenset(range(n))
    A, b = [], []
    for S in G:
        row = np.zeros(n + 1)
        for i in S:
            row[i] = -1.0
        r1 = row.copy(); r1[n] = -u[S]; A.append(r1); b.append(-u[S])
        pS = sum(p[i] for i in S)
        r2 = row.copy(); r2[n] = -pS; A.append(r2); b.append(-u[S])
    Aeq = np.zeros((1, n + 1)); Aeq[0, :n] = 1.0; Aeq[0, n] = u[N]
    bnds = [(0, None) if nonneg else (None, None)] * n + [(0, 1)]
    c = np.zeros(n + 1); c[n] = -1.0
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=Aeq, b_eq=[u[N]], bounds=bnds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    a = res.x[n]; z = res.x[:n]
    tol = 1e-7 * max(1.0, abs(u[N]))
    m = z + a * np.array(p)
    for S in G:
        assert sum(z[i] for i in S) >= (1 - a) * u[S] - tol, "anchor"
        assert sum(m[i] for i in S) >= u[S] - tol, "mix"
    assert abs(z.sum() - (1 - a) * u[N]) <= tol
    if nonneg:
        assert (z >= -tol).all()
    return a


def market_game(pos):
    """Pos: n x T integer positions; value of S = sum over markets of min(supply, demand) (price gap one)."""
    n, T = pos.shape
    v = {}
    for S in groups(n) + [frozenset(range(n))]:
        tot = 0.0
        for t in range(T):
            sup = sum(pos[i, t] for i in S if pos[i, t] > 0)
            dem = -sum(pos[i, t] for i in S if pos[i, t] < 0)
            tot += min(sup, dem)
        v[S] = float(tot)
    return v


def capped_game(x, rng):
    """General venture with x in its core: v(S) = min(x(S), random), v(N) = x(N)."""
    n = len(x)
    v = {}
    for S in groups(n):
        v[S] = float(min(sum(x[i] for i in S), rng.uniform(0, 1.3) * sum(x[i] for i in S) + rng.uniform(0, 1)))
    v[frozenset(range(n))] = float(sum(x))
    return v


def floored(v, c, n):
    N = frozenset(range(n))
    u = {S: max(v[S] - c[S], 0.0) for S in groups(n)}
    u[N] = v[N]
    return u


def unfloored(v, c, n):
    N = frozenset(range(n))
    u = {S: v[S] - c[S] for S in groups(n)}
    u[N] = v[N]
    return u


def Zbound(v, c, p, n):
    N = frozenset(range(n))
    best = np.inf
    for Q in groups(n):
        pQ = sum(p[i] for i in Q)
        if pQ > 1e-12:
            R = N - Q
            best = min(best, (v[N] - max(v[R] - c[R], 0.0)) / pQ)
    return best


def cost_levels(v, p, n):
    """Costs at, just below and just above group values, at and beyond the cap of form G."""
    N = frozenset(range(n))
    vals = sorted(set(round(v[S], 9) for S in groups(n) if v[S] > 0))
    cap = max(v[S] - sum(p[i] for i in S) for S in groups(n))
    ks = {0.0, max(cap, 0.0), max(cap, 0.0) * 1.5 + 0.1}
    for a in vals:
        ks.update({a, a * 0.97, a * 1.03})
    ks.update(np.linspace(0, max(vals[-1] if vals else 1, cap, 0) * 1.1, 7).tolist())
    return sorted(k for k in ks if k >= 0)


def run():
    out = []
    stats = dict(instances=0, prop1d_fail=0, sandwich_fail=0, cap_fail=0, prop2_fail=0, thm4a_fail=0,
                 thm4a_ext_fail=0, prop1c_fail=0, mono_fail=0, identity_fail=0, thm4a_eq=0, M_thm4a_fail=0,
                 min_thm4a_slack=np.inf, max_gap_G=0.0, n_G=0, n_M=0, n_R=0, n_R_ext=0,
                 identity_fail_G=0, identity_fail_M=0, identity_fail_R=0, max_gap_G_where=None)
    fam = 0
    for n in (2, 3, 4, 5):
        for idx in range(40 if n < 5 else 25):
            seed = [MASTER, n, idx]
            rng = np.random.default_rng(seed)
            kind = ["market", "market", "capped", "market_needy"][idx % 4]
            if kind.startswith("market"):
                while True:
                    T = int(rng.integers(1, 4))
                    pos = rng.integers(-3, 4, size=(n, T))
                    v = market_game(pos)
                    if v[frozenset(range(n))] > 0:
                        break
                two_sided = True
            else:
                x = rng.uniform(0, 2, size=n)
                v = capped_game(x, rng)
                two_sided = False
            V = v[frozenset(range(n))]
            if kind == "market_needy":
                w = np.ones(n); w[0] = rng.uniform(3, 30)
            elif idx % 5 == 0:
                w = np.ones(n); w[0] = 0.0
            else:
                w = rng.uniform(0.2, 3, size=n)
            p = list(V * w / w.sum())
            F0 = budget(v, p, n)
            prevG = -1
            for form in ("G", "M", "R"):
                ks = cost_levels(v, p, n)
                if form == "R":
                    ks = ks[:6]
                for k in ks:
                    if form == "G":
                        c = {S: k for S in groups(n)}
                    elif form == "M":
                        c = {S: k * len(S) / max(1, n - 1) for S in groups(n)}
                    else:
                        c = {S: k * rng.uniform(0, 2) for S in groups(n)}
                    Ff = budget(floored(v, c, n), p, n)
                    Fu = budget(unfloored(v, c, n), p, n)
                    Fun = budget(unfloored(v, c, n), p, n, nonneg=True)
                    Z = Zbound(v, c, p, n)
                    stats["instances"] += 1
                    stats["n_" + form] += 1
                    if abs(Ff - Fun) > TOL: stats["prop1d_fail"] += 1
                    if not (F0 - TOL <= Ff <= Fu + TOL): stats["sandwich_fail"] += 1
                    capc = all(sum(p[i] for i in S) >= v[S] - c[S] - 1e-9 for S in groups(n))
                    if (Ff > 1 - TOL) != (Fu > 1 - TOL) or (Fu > 1 - TOL) != capc: stats["cap_fail"] += 1
                    if Ff > Z + TOL: stats["prop2_fail"] += 1
                    if abs(Ff - min(Fu, Z)) > 1e-6:
                        stats["identity_fail"] += 1; stats["identity_fail_" + form] += 1
                    lb = Fu / (2 - Fu)
                    if form == "G":
                        stats["min_thm4a_slack"] = min(stats["min_thm4a_slack"], Ff - lb)
                        if Fu - Ff > stats["max_gap_G"]:
                            stats["max_gap_G"] = Fu - Ff; stats["max_gap_G_where"] = dict(seed=seed, n=n, k=k, F=Fu, Ffl=Ff, kind=kind, w=list(map(float, w)))
                        if Ff < lb - TOL: stats["thm4a_fail"] += 1
                        if abs(Ff - lb) <= 1e-6 and Fu < 1 - 1e-6 and Fu - Ff > 1e-4:
                            stats["thm4a_eq"] += 1
                            if stats["thm4a_eq"] <= 3:
                                out.append(dict(event="thm4a_equality", seed=seed, n=n, k=k, F=Fu, Ffl=Ff, kind=kind))
                        if Ff < prevG - TOL: stats["mono_fail"] += 1
                        prevG = Ff
                    else:
                        cmax = max(c.values())
                        ext = all(c[S] >= v[S] / V * cmax - 1e-12 for S in groups(n))
                        if ext and form == "R": stats["n_R_ext"] += 1
                        if ext and Ff < lb - TOL: stats["thm4a_ext_fail"] += 1
                        if form == "M" and Ff < lb - TOL: stats["M_thm4a_fail"] += 1
                    if two_sided:
                        c0 = dict(c)
                        for i in range(n):
                            c0[frozenset([i])] = 0.0
                        if abs(budget(unfloored(v, c0, n), p, n) - Ff) > TOL: stats["prop1c_fail"] += 1
    return stats, out


def prop7():
    rows = []
    for m in range(2, 11):
        for k in (0.5, 1.0, 2.5):
            n = m + 2
            pos = np.zeros((n, 1)); pos[0, 0] = 10; pos[1, 0] = -10
            v = market_game(pos)
            p = [0.5, 0.5] + [9.0 / m] * m
            c = {S: k * len(S) for S in groups(n)}
            Ff = budget(floored(v, c, n), p, n)
            Fu = budget(unfloored(v, c, n), p, n)
            rows.append(dict(m=m, k=k, Ffl=Ff, Ffl_claim=2 * k / 9, F=Fu, F_claim=(2 * k + k * m) / (9 + k * m)))
    return rows


if __name__ == "__main__":
    stats, events = run()
    p7 = prop7()
    print(json.dumps(stats, default=float, indent=1))
    for e in events:
        print(json.dumps(e, default=float))
    worst = max(max(abs(r["Ffl"] - r["Ffl_claim"]), abs(r["F"] - r["F_claim"])) for r in p7)
    print("prop7 max |LP - claimed| =", worst)
    for r in p7[:3] + p7[-3:]:
        print(json.dumps(r))
    with open(sys.argv[1] if len(sys.argv) > 1 else "recheck_small_out.json", "w") as f:
        json.dump(dict(master=MASTER, stats=stats, events=events, prop7=p7), f, default=float, indent=1)
