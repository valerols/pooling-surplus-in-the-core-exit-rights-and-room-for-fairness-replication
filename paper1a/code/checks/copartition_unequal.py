r"""copartition_unequal.py: first-moment constants of k-way co-partitions with UNEQUAL parts (Paper 1A, Section 4.3;
Threshold, partition). Extends copartition_constants.py (equal parts). Numerical first-moment constants, not proved.

Model of Proposition 27 (prop:bracket): equal types, standard normal shocks and noise, s0 = 1/sqrt(2 pi). Parts P_1..P_k with shares
x_1..x_k (sum 1). With E_j = sqrt(n x_j) sigma G_j the part noise sums (G_j iid N(0, 1)) and S = sum_i sqrt(x_i) G_i, all
k complements N \ P_j have zero slack in a market at scaled distance y from balance iff
    W_j = (sqrt(x_j) G_j - x_j S) / (1 - x_j) <= |y|   for every j,
with probability p_x(|y|) = P(max_j W_j <= |y|). There are exp(n H(x)) such partitions (H the entropy of x), so
    theta(x) = H(x) / (s0 J(x)),   J(x) = int ln(1/p_x(|y|)) dy,
and theta_k(unequal) = max over x of theta(x). k = 2 is the family of cuts, whose maximum is theta_mir (0.5938-0.5945,
Proposition 27(b) (prop:bracket(b))): the check. Equal shares give copartition_constants.py.
p_x(y) and J(x) come from checks/kway_independent.py (ln_p_shares, theta_shares): a deterministic one-dimensional
integral, no Monte Carlo. Until then p_x was estimated by Monte Carlo with a power law C y^(k-1) below
the 2e-4 quantile, fitted on [y0, 3 y0]; that tail biased theta low by up to 0.024 at k = 8 (results/kway-independent/).
The maximum over x uses Nelder-Mead on softmax coordinates from several starts (equal shares and one or two small
parts). Equal shares are checked for local optimality by the eigenvalues of a finite-difference Hessian of theta in the
k - 1 directions that keep the sum at one (step 1e-3).
  python checks/copartition_unequal.py          # writes results/copartition_unequal.json
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kway_independent import theta_shares
RES = Path(__file__).resolve().parents[2] / "results"


def shares(u):
    e = np.exp(u - u.max()); return e / e.sum()


def hessian_equal(k, h=1e-3):
    """Eigenvalues of the Hessian of theta at equal shares, in an orthonormal basis of {d : sum d = 0}."""
    if k < 2:
        return []
    Q = np.linalg.qr(np.column_stack([np.ones(k), np.eye(k)[:, :k - 1]]))[0][:, 1:]
    x0 = np.full(k, 1 / k); f0 = theta_shares(x0); m = k - 1; H = np.empty((m, m))
    f = lambda d: theta_shares(x0 + d)
    for i in range(m):
        for j in range(i, m):
            if i == j:
                H[i, i] = (f(h * Q[:, i]) - 2 * f0 + f(-h * Q[:, i])) / h ** 2
            else:
                H[i, j] = H[j, i] = (f(h * (Q[:, i] + Q[:, j])) - f(h * (Q[:, i] - Q[:, j])) - f(h * (Q[:, j] - Q[:, i]))
                                     + f(-h * (Q[:, i] + Q[:, j]))) / (4 * h * h)
    return sorted(np.linalg.eigvalsh(H).tolist())


def best(k):
    starts = [np.zeros(k)]
    for small in (0.3, 0.1):
        u = np.zeros(k); u[-1] = np.log(small * (k - 1) / (1 - small)) if k > 1 else 0; starts.append(u)
        if k >= 3:
            v = np.zeros(k); v[-2:] = np.log(small * (k - 2) / (2 * (1 - small))); starts.append(v)
    res = []
    for u0 in starts:
        r = minimize(lambda u: -theta_shares(shares(u)), u0, method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-11, "maxiter": 400 * k})
        res.append((-r.fun, np.sort(shares(r.x))[::-1], int(r.nit)))
    th_eq = theta_shares(np.full(k, 1 / k))
    th, x, _ = max(res, key=lambda t: t[0])
    return dict(k=k, theta_equal=th_eq, theta_unequal=th, shares=x.tolist(), gain_over_equal=th - th_eq,
                hessian_eigenvalues_at_equal=hessian_equal(k),
                starts=[dict(theta=t, shares=s.tolist(), iterations=it) for t, s, it in res])


def floor3(x):
    """A first-moment constant, as a lower end of the numerical bracket, rounded down to 3 decimals."""
    from decimal import Decimal, ROUND_FLOOR
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_FLOOR))


def main():
    t0 = time.time(); out = []
    for k in range(2, 9):
        r = best(k); out.append(r)
        ev = r["hessian_eigenvalues_at_equal"]
        print(f"k = {k}: equal {r['theta_equal']:.6f} | best {r['theta_unequal']:.6f} (gain {r['gain_over_equal']:.1e}) "
              f"shares {np.round(r['shares'], 4).tolist()} | Hessian eigenvalues at equal: "
              f"{min(ev):.3g} to {max(ev):.3g}", flush=True)
    with open(RES / "copartition_unequal.json", "w", newline="\n") as fh:
        json.dump(dict(results=out, seconds=time.time() - t0,
                       note="First-moment constants, not proved; deterministic (checks/kway_independent.py). "
                            "k = 2 must reproduce theta_mir = 0.5938."), fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    sys.exit(main())
