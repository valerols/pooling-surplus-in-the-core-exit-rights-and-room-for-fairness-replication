r"""diagnose.py: why copartition_constants.py and kway_bounds (make_threshold_tex.py) disagree for k >= 6.

Uses the deterministic ln p_k of code/checks/kway_independent.py ("exact" below) to take each script apart:
  A. copartition_constants.py as it was in earlier versions (J_old, quoted verbatim below, with the same seed and
     grid), then (A2) the same procedure fed the exact p_k everywhere but keeping its power-law tail, and (A3) its Monte
     Carlo p_k with the exact tail below y0. If A2 reproduces the bias and A3 removes it, the tail is the cause.
  B. kway_bounds of make_threshold_tex.py (read from that file), then the same with its Monte Carlo cells replaced by
     the exact p_k: the simplex bounds alone, and the exact value on the same grid.
  C. copartition_unequal.py's objective theta(x) at equal shares and at its best shares (k = 5..8, the 4,000,000 fresh
     draws of seed [20261106, 500 + k]), with its power-law tail and with the tail replaced by the simplex
     representation p = vol(region) phi(0) E_U exp(-|z|^2/2) (200,000 Dirichlet draws, seed [20261107, 950 + k]).
Run (from this folder): python diagnose.py    (a few minutes)   Out: diagnosis.json
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER / "code" / "checks"))
import kway_independent as KI
S0 = 1 / np.sqrt(2 * np.pi)


def lnp_grid(k, cs, n=3000):
    """Exact ln p_k on n log-spaced nodes, cubic spline in ln c (max error 1e-12 on spot checks)."""
    nodes = np.geomspace(max(cs.min(), 1e-9) * 0.99, max(cs.max(), 1e-3) * 1.01, n)
    sp = CubicSpline(np.log(nodes), np.array([KI.ln_p(k, c) for c in nodes]))
    return sp(np.log(np.maximum(cs, 1e-12)))


def J_old(k, exact_p=False, exact_tail=False):
    """copartition_constants.J in earlier versions (script sha256 29bd3ed3...), verbatim apart from the two hooks."""
    N = 4_000_000; CHUNKS = 10
    rng = np.random.default_rng([20261106, 300 + k])
    M = np.concatenate([(lambda G: (G - G.mean(1, keepdims=True)).max(1))(rng.standard_normal((N // CHUNKS, k))) for _ in range(CHUNKS)])
    M.sort(); ck = (k - 1) / np.sqrt(k)
    y = np.linspace(1e-4, 12, 120001)
    p = np.searchsorted(M, ck * y, side="right") / len(M)
    ex = np.exp(lnp_grid(k, ck * y)) if (exact_p or exact_tail) else None
    if exact_p:
        p = ex
    y0 = y[np.argmax(p > 2e-4)]
    m = (y >= y0) & (y <= 3 * y0); C = np.exp(np.mean(np.log(p[m]) - (k - 1) * np.log(y[m])))
    f = np.where(y >= y0, -np.log(np.clip(p, 1e-300, 1)), -(np.log(C) + (k - 1) * np.log(y)))
    tail0 = y[0] * (-(np.log(C) + (k - 1) * (np.log(y[0]) - 1)))
    if exact_tail:
        f = np.where(y >= y0, f, -np.log(ex)); tail0 = -y[0] * (KI.lnvolphi(k) + (k - 1) * (np.log(ck * y[0]) - 1))
    C0 = math.exp(KI.lnvolphi(k)) * ck ** (k - 1)
    return 2 * (np.trapezoid(f, y) + tail0), float(y0), float(C), C0


def kway_bounds_parts(k, M=4_000_000, hits=2000):
    src = (PAPER / "code" / "make_threshold_tex.py").read_text()
    ns = {}; exec("import math\nimport numpy as np\nfrom scipy import special\nPHI0 = 1 / math.sqrt(2 * math.pi)\n"
                  + src[src.index("def kway_bounds"):src.index("def coords")], ns)
    lo, hi = ns["kway_bounds"](k, M, hits)
    ys = np.concatenate([np.logspace(-7, -1, 600), np.linspace(0.1, 14, 2800)[1:]]); c = ys * (k - 1) / math.sqrt(k)
    rng = np.random.default_rng([20261018, 4, k]); gmax = np.empty(M, dtype=np.float32)
    for a in range(0, M, 200_000):
        W = rng.standard_normal((200_000, k)).astype(np.float32); gmax[a:a + 200_000] = (W - W.mean(1, keepdims=True)).max(1)
    gmax.sort(); use = np.searchsorted(gmax, c) >= hits; lnex = lnp_grid(k, c)
    lnvol = KI.lnvolphi(k)
    ub = np.minimum((k - 1) * np.log(c) + lnvol, 0); lb = (k - 1) * np.log(c) + lnvol - c * c * k * (k - 1) / (2 * (k + 1))
    th = lambda Jv: math.log(k) * math.sqrt(2 * math.pi) / Jv
    return dict(kway_lo=lo, kway_hi=hi, bounds_only_lo=th(2 * np.trapezoid(-np.where(use, lnex, lb), ys)),
                bounds_only_hi=th(2 * np.trapezoid(-np.where(use, lnex, ub), ys)), exact_same_grid=th(2 * np.trapezoid(-lnex, ys)),
                bounds_hold=bool(np.all(lb <= lnex + 1e-12) and np.all(lnex <= ub + 1e-12)), c_switch=float(c[np.argmax(use)]))


Y = np.linspace(1e-4, 14, 70001)


def theta_x(x, G, fixed):
    x = np.asarray(x); k = len(x); S = G @ np.sqrt(x)
    W = ((np.sqrt(x)[None, :] * G - x[None, :] * S[:, None]) / (1 - x)[None, :]).max(1); W.sort()
    p = np.searchsorted(W, Y, side="right") / len(W); y0 = Y[np.argmax(p > 2e-4)]
    if not fixed:
        m = (Y >= y0) & (Y <= 3 * y0); C = np.exp(np.mean(np.log(p[m]) - (k - 1) * np.log(Y[m])))
        f = np.where(Y >= y0, -np.log(np.clip(p, 1e-300, 1)), -(np.log(C) + (k - 1) * np.log(Y)))
        Jv = 2 * (np.trapezoid(f, Y) + Y[0] * (-(np.log(C) + (k - 1) * (np.log(Y[0]) - 1))))
    else:
        u = np.sqrt(x); Qm = np.linalg.qr(np.column_stack([u, np.eye(k)[:, :k - 1]]))[0][:, 1:]
        B = ((np.diag(np.sqrt(x)) - np.outer(x, np.sqrt(x))) / (1 - x)[:, None]) @ Qm
        V = []
        for j in range(k):
            w = np.ones(k); w[j] = -np.sum(np.delete(1 - x, j)) / (1 - x[j]); V.append(np.linalg.lstsq(B, w, rcond=None)[0])
        V = np.array(V)
        lnC0 = math.log(abs(np.linalg.det(V[1:] - V[0]))) - gammaln(k) - (k - 1) / 2 * math.log(2 * math.pi)
        L = np.random.default_rng([20261107, 950 + k]).dirichlet(np.ones(k), 200_000); Q = ((L @ V) ** 2).sum(1)
        t = Y < y0; lnE = np.array([np.log(np.mean(np.exp(-0.5 * yy * yy * Q))) for yy in Y[t]])
        f = -np.log(np.clip(p, 1e-300, 1)); f[t] = -(lnC0 + (k - 1) * np.log(Y[t]) + lnE)
        Jv = 2 * (np.trapezoid(f, Y) - Y[0] * (lnC0 + (k - 1) * (np.log(Y[0]) - 1)))
    return float(-np.sum(x * np.log(x)) / (S0 * Jv))


def main():
    ind = json.load(open(PAPER / "results" / "kway_independent.json"))["theta"]
    out = dict(A={}, B={}, C={})
    for k in (3, 4, 5, 6, 7, 8):
        th = lambda Jv: math.log(k) / (S0 * Jv)
        Ja, y0, C, C0 = J_old(k)
        out["A"][str(k)] = dict(independent=ind[str(k)]["theta_k"], old=th(Ja), old_with_exact_p=th(J_old(k, exact_p=True)[0]),
                                old_with_exact_tail=th(J_old(k, exact_tail=True)[0]), y0=y0, C_fitted=C, C_small_y_limit=C0)
        out["B"][str(k)] = dict(independent=ind[str(k)]["theta_k"], **kway_bounds_parts(k))
        print(k, "A", {a: round(b, 5) for a, b in out["A"][str(k)].items()}, flush=True)
        print(k, "B", {a: (round(b, 5) if isinstance(b, float) else b) for a, b in out["B"][str(k)].items()}, flush=True)
    un = json.load(open(PAPER / "results" / "copartition_unequal.json"))["results"]
    for r in un:
        k = r["k"]
        if k < 5:
            continue
        G2 = np.random.default_rng([20261106, 500 + k]).standard_normal((4_000_000, k)); eq = np.full(k, 1 / k)
        out["C"][str(k)] = dict(independent_equal=ind[str(k)]["theta_k"], equal_old=theta_x(eq, G2, False),
                                equal_fixed=theta_x(eq, G2, True), best_old=theta_x(r["shares"], G2, False),
                                best_fixed=theta_x(r["shares"], G2, True), best_shares=r["shares"])
        print(k, "C", {a: (round(b, 5) if isinstance(b, float) else "...") for a, b in out["C"][str(k)].items()}, flush=True)
    with open(HERE / "diagnosis.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")


if __name__ == "__main__":
    sys.exit(main())
