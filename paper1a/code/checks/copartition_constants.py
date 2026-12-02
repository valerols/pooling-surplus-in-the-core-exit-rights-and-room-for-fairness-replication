r"""copartition_constants.py: first-moment constants theta_k of k-way co-partitions (Paper 1A, Section 4.3; threshold, partition).

Model of Proposition 27 (prop:bracket): equal types, standard normal shocks and noise, s0 = 1/sqrt(2 pi). A k-way co-partition is a
partition of N into k equal parts P_1..P_k whose complements N \ P_j all have zero slack at the market split in every
market; it is a balanced collection with no gains, so F = 0. In a market at scaled distance y from balance, write the
part noise sums as Z(P_j) = Z(N)/k + sqrt(n/k) sigma (G_j - Gbar), G_j iid N(0, 1). All k complements agree with the
venture iff max_j (G_j - Gbar) <= c_k |y|, c_k = (k - 1)/sqrt(k); call this probability p_k(|y|).
First moment: about k^n partitions, so theta_k = ln k / (s0 J_k), J_k = int ln(1/p_k(|y|)) dy. This is the largest scale
up to which the expected number of k-way co-partitions grows; the second moment reached it for k = 2 (theta_low,
Proposition 27(a) (prop:bracket(a))) and k = 3 (theta_three, Proposition 36 (prop:threeway)) but is not checked here for k >= 4.
Checks: k = 2 must give 0.594 and k = 3 0.740 (certified 0.7397088, results/threeway-certificate/).
p_k by Monte Carlo (4,000,000 draws per k, seed numpy default_rng([20261106, 300 + k])) where it exceeds 2e-4 (y >= y0).
Below y0, p_k = vol(cS) phi_{k-1}(0) E_U exp(-|x|^2/2), c = c_k y, with x uniform on the simplex cS = {x : sum x = 0,
max x <= c} (vol(cS) = c^{k-1} k^{k-1/2}/(k-1)!, phi_{k-1}(0) = (2 pi)^{-(k-1)/2}); E_U by 200,000 Dirichlet draws over
the simplex's vertices (seed default_rng([20261106, 900 + k])), and on [0, 1e-4] by its limit 1. Monte Carlo error of
theta_k about +-0.001 (checks/kway_independent.py: within 0.001 of its deterministic values for k = 2..10).
Fix (results/kway-independent/): the tail was the power law C y^(k-1) fitted on [y0, 3 y0]. Since
p_k / y^(k-1) falls with y, the fitted C sat below the true small-y constant (by a factor 1.3 at k = 6 and 2.4 at
k = 8), so ln(1/p_k) was too large below y0 and theta_k too small, by 0.006 at k = 6 and 0.023 at k = 8.
  python checks/copartition_constants.py        # writes results/copartition_constants.json
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.special import gammaln
RES = Path(__file__).resolve().parents[2] / "results"
S0 = 1 / np.sqrt(2 * np.pi); N = 4_000_000; CHUNKS = 10


def J(k):
    rng = np.random.default_rng([20261106, 300 + k])
    M = np.concatenate([(lambda G: (G - G.mean(1, keepdims=True)).max(1))(rng.standard_normal((N // CHUNKS, k))) for _ in range(CHUNKS)])
    M.sort(); ck = (k - 1) / np.sqrt(k)
    y = np.linspace(1e-4, 12, 120001)
    p = np.searchsorted(M, ck * y, side="right") / len(M)
    y0 = y[np.argmax(p > 2e-4)]
    lnC0 = (k - 0.5) * np.log(k) - gammaln(k) - (k - 1) / 2 * np.log(2 * np.pi) + (k - 1) * np.log(ck)
    L = np.random.default_rng([20261106, 900 + k]).dirichlet(np.ones(k), 200_000)
    Q = ((L @ (np.ones((k, k)) - k * np.eye(k))) ** 2).sum(1)
    t = y < y0; lnE = np.empty(t.sum())
    for i in range(0, len(lnE), 50):
        c2 = (ck * y[t][i:i + 50]) ** 2
        lnE[i:i + 50] = np.log(np.mean(np.exp(-0.5 * np.outer(c2, Q)), axis=1))
    f = -np.log(np.clip(p, 1e-300, 1)); f[t] = -(lnC0 + (k - 1) * np.log(y[t]) + lnE)
    tail0 = -y[0] * (lnC0 + (k - 1) * (np.log(y[0]) - 1))
    return 2 * (np.trapezoid(f, y) + tail0)


def floor3(x):
    """A first-moment constant, as a lower end of the numerical bracket, rounded down to 3 decimals."""
    from decimal import Decimal, ROUND_FLOOR
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_FLOOR))


def main():
    t0 = time.time(); out = {}
    for k in range(2, 11):
        Jk = J(k); th = np.log(k) / (S0 * Jk)
        out[str(k)] = dict(J_k=Jk, theta_k=th)
        print(f"k = {k:2d}: J_k = {Jk:.4f}, theta_k = {floor3(th)}", flush=True)
    out["checks"] = dict(k2_expected="theta_low = 0.5938-0.5945 (prop:bracket)", k3_expected="theta_three = 0.74 (prop:threeway)")
    out["sup"] = max(((k, v["theta_k"]) for k, v in out.items() if k.isdigit()), key=lambda kv: kv[1])
    out["note"] = "First-moment constants for equal parts only; not proved; second moment not checked for k >= 4."
    out["seconds"] = time.time() - t0
    json.dump(out, open(RES / "copartition_constants.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
