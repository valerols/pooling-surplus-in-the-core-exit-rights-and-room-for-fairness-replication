"""Exit-cost falsification check: exit costs and the fairness budget, including costs above v(S) (negative v^c).

  python checks/check_exitcost.py            # 4,000 random two-sided ventures, n = 3 to 6, seed 20261027

For each venture v (two-sided, so the core is nonempty and the dual-price split x* is stable), random costs c_S >= 0 on
proper groups (often c_S > v(S)), and a random target p >= 0 with p(N) = V, the script computes exactly, by linear
programming over all groups,
  F(v, p) and F(v^c, p), with v^c(S) = v(S) - c_S for proper S and v^c(N) = V,
straight from the definition (largest alpha with an anchor r in the core and (1 - alpha) r + alpha p in the core).
It checks:
  (1) F(v^c) >= F(v)                                     [Proposition 7 (prop:exit-cost-bound), lower comparison]
  (2) F(v^c) * sum_i |p_i - r_i| <= 2 (Pi + C), r = x*   [Proposition 7 (prop:exit-cost-bound), pivotal part], C = sum_i c_{N-i}
  (3) F(v^c) <= (Pi + C) / sum_i (M_i - p_i + c_{N-i})^+  [new bound, collection {N - i}, weights 1/(n-1)]
  (4) uniform c_S = k: F_k <= 2 (Pi + n k) / (L + 2 k n_+) and F_k L / (2 (Pi + n k)) <= B / (B + k),
      L = sum_i |x*_i - p_i|, n_+ = #{i : x*_i >= p_i}, B = max_i |x*_i - p_i|.
A tolerance of 1e-7 (relative to 1) absorbs solver error. A failure prints the instance.
This is a test, not a proof: it can break a claim, never establish one.
"""
import itertools
import sys
import numpy as np
from scipy.optimize import linprog

SEED = 20261027
TOL = 1e-7


def groups(n):
    return [S for r in range(1, n) for S in itertools.combinations(range(n), r)]


def budget(n, val, V, p):
    """F = max alpha s.t. y = (1 - alpha) r, y(S) >= (1 - alpha) v(S), y(S) + alpha p(S) >= v(S), y(N) = (1 - alpha) V."""
    G = groups(n)
    A, b = [], []
    for S in G:
        row = np.zeros(n + 1); row[list(S)] = -1.0; row[n] = -val[S]
        A.append(row); b.append(-val[S])
        row = np.zeros(n + 1); row[list(S)] = -1.0; row[n] = -sum(p[i] for i in S)
        A.append(row); b.append(-val[S])
    Aeq = np.zeros((1, n + 1)); Aeq[0, :n] = 1.0; Aeq[0, n] = V
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.array(A), b_ub=b, A_eq=Aeq, b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP status {res.status}: {res.message}")
    return res.x[n]


def two_sided(rng, n, T):
    """Two-sided venture without storage, price gap 1: v(S) = sum_t min(supply_t(S), demand_t(S))."""
    z = rng.normal(size=(n, T)) + rng.normal(size=(1, T)) * 0.5
    sup, dem = np.maximum(z, 0), np.maximum(-z, 0)
    val = {S: float(np.minimum(sup[list(S)].sum(0), dem[list(S)].sum(0)).sum()) for S in groups(n)}
    V = float(np.minimum(sup.sum(0), dem.sum(0)).sum())
    short = sup.sum(0) < dem.sum(0)
    xstar = np.where(short[None, :], sup, dem).sum(1)
    return val, V, xstar


def main():
    rng = np.random.default_rng(SEED)
    worst = {k: -np.inf for k in ("lower", "pivotal", "new", "uniform", "ratio")}
    count = neg = 0
    for trial in range(4000):
        n = int(rng.integers(3, 7)); T = int(rng.integers(2, 9))
        val, V, xstar = two_sided(rng, n, T)
        if V <= 1e-9:
            continue
        G = groups(n)
        assert all(xstar[list(S)].sum() >= val[S] - 1e-9 for S in G), "x* not stable"
        w = rng.uniform(0.2, 2.0, n); p = V * w / w.sum()
        if trial % 4 == 0:
            p = np.zeros(n); p[rng.integers(n)] = V
        M = np.array([V - val[tuple(j for j in range(n) if j != i)] for i in range(n)])
        Pi = M.sum() - V
        F = budget(n, val, V, p)
        vmax = max(val.values()) + 1e-3
        c = {S: float(rng.choice([0.0, rng.uniform(0, 2 * vmax)])) for S in G}
        vc = {S: val[S] - c[S] for S in G}
        neg += any(vc[S] < 0 for S in G)
        Fc = budget(n, vc, V, p)
        C = sum(c[tuple(j for j in range(n) if j != i)] for i in range(n))
        cN = np.array([c[tuple(j for j in range(n) if j != i)] for i in range(n)])
        L = np.abs(p - xstar).sum()
        worst["lower"] = max(worst["lower"], F - Fc)
        worst["pivotal"] = max(worst["pivotal"], Fc * L - 2 * (Pi + C))
        den = np.maximum(M - p + cN, 0).sum()
        if den > 1e-12:
            worst["new"] = max(worst["new"], Fc - (Pi + C) / den)
        k = float(rng.uniform(0.01, 1.0) * vmax)
        vk = {S: val[S] - k for S in G}
        Fk = budget(n, vk, V, p)
        npos = int((xstar >= p - 1e-12).sum()); B = np.abs(xstar - p).max()
        if L + 2 * k * npos > 1e-12:
            worst["uniform"] = max(worst["uniform"], Fk - 2 * (Pi + n * k) / (L + 2 * k * npos))
        if L > 1e-9 and Pi + n * k > 1e-12:
            worst["ratio"] = max(worst["ratio"], Fk * L / (2 * (Pi + n * k)) - B / (B + k))
        count += 1
    print(f"{count} ventures (n = 3 to 6), {neg} with some v^c(S) < 0; seed {SEED}")
    names = {"lower": "(1) F(v) - F(v^c)", "pivotal": "(2) F(v^c) L - 2(Pi + C)", "new": "(3) F(v^c) - new bound",
             "uniform": "(4a) F_k - 2(Pi+nk)/(L+2kn_+)", "ratio": "(4b) F_k L/(2(Pi+nk)) - B/(B+k)"}
    ok = True
    for key, label in names.items():
        flag = worst[key] <= TOL
        ok &= flag
        print(f"  {label:34s} max = {worst[key]:+.3e}  {'ok' if flag else 'VIOLATED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
