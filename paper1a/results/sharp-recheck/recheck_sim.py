"""Independent simulation for the independent check of sharp. The independent checker's own code; the author's
script sharp_checks.py was not read.

Master seed 922311 (numpy SeedSequence); every block derives its seed from it by SeedSequence(922311).spawn and
writes the spawn key into the output.

S1. Lemma M at finite n: means and variances of C_1, C_2, C_3 under the null law P and under one planted law P_V,
    against the exact finite-n constants sigma_{k,n}^2, mu_{k,n}(V) of Step 5 and the limits s_k^2(x), d s_k^2(x).
    (a) d = 1, a halving of n = 60; (b) d = 2, three equal parts of n = 60, triangles with random signs.
    A = 60 active rows with margins uniform on [0, 2.5]; 4000 draws per law.
S2. The mechanism, by enumeration of all cuts: standard normal shocks and noise, zero types, n = 20 (all halvings)
    and n = 21 (the count N' of Proposition 26 (prop:odd)), theta = 0.2 and 0.3, T = ceil(theta n^1.5), 200 games per cell.
    X = N/E[N | F_R]; W = exp(sum_{k<=3} (C_k - s_k^2(x_n)/2)) on the rows with kappa'_t <= 3, with the array h of
    Lemma A0 (fresh eta_t). Reported: share with N > 0, mean (X - W)^2 and mean (X - 1)^2 with standard errors, over
    all games and over the games with ln E[N | F_R] >= 5 (the subset the note uses, kept for comparability).
"""
import itertools
import json
import math
import sys
import time

import numpy as np
from scipy import integrate, special, stats

MASTER = 922311


def phi(x):
    return np.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def P1(k):
    return special.erf(k / math.sqrt(2))


def w1(k):
    return -2 * k * phi(k) / P1(k)


def p3(k):
    if k == 0:
        return 0.0
    return integrate.quad(lambda s: 3 * phi(s) * special.erf(math.sqrt(1.5) * s), 0, math.sqrt(2) * k,
                          epsabs=1e-14, epsrel=1e-12)[0]


def alpha3(k):
    return -(3 / math.sqrt(2)) * k * phi(math.sqrt(2) * k) * special.erf(math.sqrt(3) * k)


def w3(k):
    return alpha3(k) / p3(k)


def cycle_stats(G, w):
    """C_1, C_2, C_3 of Section 2.1 for an array G (rows x n) and weights w (rows)."""
    A, n = G.shape
    G2 = G * G
    S = G2.sum(axis=1)
    c1 = (w * (S - n)).sum() / (2 * n)
    Y = (G.T * w) @ G - np.diag((w[:, None] * G2).sum(axis=0))
    tr2 = (w ** 2 * (S ** 2 - (G2 ** 2).sum(axis=1))).sum()
    c2 = (np.trace(Y @ Y) - tr2) / (4 * n ** 2)
    Z = np.zeros((n, n))
    for a in range(A):
        g = G[a]
        g2 = G2[a]
        M = np.outer(g, g) * (S[a] - g2[:, None] - g2[None, :])
        np.fill_diagonal(M, g2 * (S[a] - g2))
        Z += w[a] ** 2 * M
    p1, p2, p3_ = S, (G2 ** 2).sum(axis=1), (G2 ** 3).sum(axis=1)
    D = (w ** 3 * (p1 ** 3 - 3 * p1 * p2 + 2 * p3_)).sum()
    c3 = (np.trace(Y @ Y @ Y) - 3 * np.trace(Z @ Y) + 2 * D) / (6 * n ** 3)
    return np.array([c1, c2, c3])


def esym_ordered(vals, k):
    """Sum over ordered k-tuples of distinct indices of prod vals = k! e_k(vals)."""
    e = np.zeros(k + 1)
    e[0] = 1.0
    for v in vals:
        for j in range(k, 0, -1):
            e[j] += e[j - 1] * v
    return math.factorial(k) * e[k]


def t_k(Pi, k):
    d = np.diag(Pi)
    if k == 1:
        return np.trace(Pi)
    if k == 2:
        return np.trace(Pi @ Pi) - (d ** 2).sum()
    P2 = Pi @ Pi
    return np.trace(P2 @ Pi) - 3 * (d * np.diag(P2)).sum() + 2 * (d ** 3).sum()


def falling(n, k):
    return math.prod(range(n - k + 1, n + 1))


def triangle_vertices(kap):
    Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)],
                  [0.0, -2 / math.sqrt(6)]])
    h = 2 * kap / math.sqrt(3)
    verts = []
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        verts.append(np.linalg.solve(np.array([Q[a], Q[b]]), np.array([h, h])))
    return Q, np.array(verts)


def sample_window(rng, d, kap, sign, size):
    """Size draws of a standard normal vector of R^d conditioned on the window."""
    if d == 1:
        return stats.truncnorm.rvs(-kap, kap, size=(size, 1), random_state=rng)
    Q, V = triangle_vertices(kap)
    out = np.empty((0, 2))
    while len(out) < size:
        m = 4 * (size - len(out)) + 16
        if kap < 0.8:
            u = rng.random((m, 2))
            flip = u.sum(axis=1) > 1
            u[flip] = 1 - u[flip]
            x = V[0] + u[:, :1] * (V[1] - V[0]) + u[:, 1:] * (V[2] - V[0])
            keep = rng.random(m) < np.exp(-(x * x).sum(axis=1) / 2)
        else:
            x = rng.standard_normal((m, 2))
            keep = np.all(x @ Q.T <= 2 * kap / math.sqrt(3) + 0 * x[:, :1], axis=1)
        out = np.vstack([out, x[keep]])
    return sign * out[:size]


def block_S1(seed_seq, d, n, A, draws):
    rng = np.random.default_rng(seed_seq)
    kap = rng.uniform(0, 2.5, A)
    signs = rng.choice([-1.0, 1.0], A)
    if d == 1:
        u = np.array([1.0] * (n // 2) + [-1.0] * (n // 2))
        rng.shuffle(u)
        V = (u / math.sqrt(n))[:, None]
        w = w1(kap)
    else:
        lab = np.repeat(np.arange(3), n // 3)
        rng.shuffle(lab)
        M = np.eye(3)[lab] - 1 / 3
        Q, _ = triangle_vertices(1.0)
        V = math.sqrt(3 / n) * M @ Q
        w = np.array([w3(k) for k in kap])
    assert np.allclose(V.T @ V, np.eye(d))
    Pi = V @ V.T
    x = (w ** 2).sum() / n
    null = np.empty((draws, 3))
    plant = np.empty((draws, 3))
    for r in range(draws):
        null[r] = cycle_stats(rng.standard_normal((A, n)), w)
        G = np.empty((A, n))
        for a in range(A):
            s = sample_window(rng, d, kap[a], signs[a], 1)[0]
            z = rng.standard_normal(n)
            G[a] = V @ s + z - V @ (V.T @ z)
        plant[r] = cycle_stats(G, w)
    res = {"d": d, "n": n, "A": A, "draws": draws, "x": x}
    for k in (1, 2, 3):
        ek = esym_ordered(w ** 2, k)
        sig2 = falling(n, k) * ek / (2 * k * n ** (2 * k))
        mu = ek * t_k(Pi, k) / (2 * k * n ** k)
        sk2 = x ** k / (2 * k)
        nm, nv = null[:, k - 1].mean(), null[:, k - 1].var(ddof=1)
        pm = plant[:, k - 1].mean()
        c = null[:, k - 1] - nm
        se_var = math.sqrt(max(((c ** 2 - nv) ** 2).mean(), 0) / draws)
        res[f"C{k}"] = {
            "sigma2_kn": sig2, "s_k2": sk2, "mu_kn": mu, "d_sk2": d * sk2,
            "null_mean": nm, "z_null_mean": nm / math.sqrt(nv / draws),
            "null_var": nv, "z_null_var": (nv - sig2) / se_var,
            "planted_mean": pm, "z_planted_mean": (pm - mu) / math.sqrt(plant[:, k - 1].var(ddof=1) / draws),
            "planted_var": plant[:, k - 1].var(ddof=1)}
    res["corr_null_12_13_23"] = [float(np.corrcoef(null[:, i], null[:, j])[0, 1]) for i, j in [(0, 1), (0, 2), (1, 2)]]
    return res


def cuts(n):
    s = 0 if n % 2 == 0 else 1
    m = (n + s) // 2
    out = []
    for c in itertools.combinations(range(n), m):
        u = -np.ones(n)
        u[list(c)] = 1.0
        out.append(u)
    return np.array(out)


def block_S2(seed_seq, n, theta, games):
    rng = np.random.default_rng(seed_seq)
    U = cuts(n)
    T = math.ceil(theta * n ** 1.5)
    odd = n % 2 == 1
    cn = math.sqrt((n - 1) / (n + 1)) if odd else 1.0
    rows = []
    for g in range(games):
        a = rng.standard_normal(T)
        eps = rng.standard_normal((n, T))
        eta = rng.standard_normal(T)
        R = n * a + eps.sum(axis=0)
        kap = np.abs(R) / math.sqrt(n)
        kp = cn * kap
        if odd:
            Wc = (U - 1 / n) @ eps / math.sqrt(n - 1 / n)
            ok = np.abs(Wc) <= kp[None, :]
        else:
            Y = U @ eps
            ok = np.abs(Y) <= np.abs(R)[None, :]
        N = int(ok.all(axis=1).sum())
        lnE = math.log(len(U)) + np.log(P1(kp)).sum()
        X = N / math.exp(lnE)
        h = (eps - eps.mean(axis=0)).T + eta[:, None] / math.sqrt(n)
        act = kp <= 3
        w = w1(kp[act])
        x = (w ** 2).sum() / n
        C = cycle_stats(h[act], w)
        sk2 = np.array([x ** k / (2 * k) for k in (1, 2, 3)])
        W = math.exp((C - sk2 / 2).sum())
        rows.append((N, lnE, X, W))
    arr = np.array(rows)
    out = {"n": n, "theta": theta, "T": T, "games": games, "cuts": len(U)}
    for name, sel in [("all", np.ones(games, bool)), ("lnE>=5", arr[:, 1] >= 5)]:
        Xs, Ws = arr[sel, 2], arr[sel, 3]
        m = int(sel.sum())
        dW, d1 = (Xs - Ws) ** 2, (Xs - 1) ** 2
        out[name] = {"games": m, "share_N_pos": float((arr[sel, 0] > 0).mean()),
                     "mean_(X-W)^2": float(dW.mean()), "se_(X-W)^2": float(dW.std(ddof=1) / math.sqrt(m)),
                     "mean_(X-1)^2": float(d1.mean()), "se_(X-1)^2": float(d1.std(ddof=1) / math.sqrt(m)),
                     "corr_X_W": float(np.corrcoef(Xs, Ws)[0, 1])}
    out["median_lnE"] = float(np.median(arr[:, 1]))
    return out


def main():
    t0 = time.time()
    root = np.random.SeedSequence(MASTER)
    kids = root.spawn(8)
    out = {"master_seed": MASTER, "S1": [], "S2": []}
    out["S1"].append(dict(block_S1(kids[0], 1, 60, 60, 4000), spawn_key=list(kids[0].spawn_key)))
    print("S1a done", round(time.time() - t0), file=sys.stderr, flush=True)
    out["S1"].append(dict(block_S1(kids[1], 2, 60, 60, 4000), spawn_key=list(kids[1].spawn_key)))
    print("S1b done", round(time.time() - t0), file=sys.stderr, flush=True)
    i = 2
    for n in (20, 21):
        for theta in (0.2, 0.3):
            out["S2"].append(dict(block_S2(kids[i], n, theta, 200), spawn_key=list(kids[i].spawn_key)))
            print("S2", n, theta, round(time.time() - t0), file=sys.stderr, flush=True)
            i += 1
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
