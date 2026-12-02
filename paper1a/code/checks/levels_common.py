"""Many needs levels: the share of the welfare gap closed from a best anchor, in the limit game.

Reuses welfare_common.py by import and changes nothing there.
Truth sources: closed forms (h, the limit formula) and linear programs (HiGHS through scipy.optimize.linprog). The two
concave maximizations are solved by Kelley's cutting planes, a sequence of linear programs that returns a feasible
point and a certified upper bound on the maximum, because the conic solver used in welfare_common.py loses accuracy
on these thin sets at large sizes. No random numbers.

For one cell (levels in decreasing order, class sizes, tau) the function cell() returns
  * F and the minimizing cut (Proposition 42(a) (prop:gnw(a)));
  * x_hat, the maximizer of Phi over the core (constant on classes, exact by symmetry and concavity);
  * the SMALLEST share over the set of best anchors: the share is decreasing in Phi(r), and the maximum of the
    concave Phi over the convex symmetric set of best anchors is attained at an anchor constant on classes, so a
    convex program in one variable per class is exact;
  * a certified UPPER BOUND on the LARGEST share over the set of best anchors: for each class the least and largest
    payoff a_c <= r_i <= b_c of a member over all best anchors (linear programs), then ln r_i >= the chord of ln on
    [a_c, b_c], and the minimum over the best anchors of the resulting linear function, which is symmetric within
    classes, is attained at an anchor constant on classes (a linear program). Every best anchor, symmetric or not,
    has Phi(r) at least this minimum;
  * the limit formula of the note.
Best anchors are computed at F (1 - SHRINK), as in welfare_common.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import welfare_common as C  # noqa: E402


def formula(levels, sizes, tau):
    """The limit constants, evaluated at the realised shares n_j/n. Returns a dict.

    anchor: (tau/(2 beta)) (w_tilde - w_min)/(w_bar K), with w_tilde the mean weight of the members above the mean,
    each weighted by its excess w - w_bar.  market: (tau/(2 beta)) (w_bar - w_min)/(w_bar K) (Proposition 4).
    budget: tau/(beta MAD) (Corollary 11 (cor:joint))."""
    w = np.asarray(levels, float)
    rho = np.asarray(sizes, float) / float(np.sum(sizes))
    wbar = float(rho @ w)
    K = float(rho @ ((w / wbar) * np.log(w / wbar)))
    ex = np.clip(w - wbar, 0.0, None)
    wtilde = float((rho * ex) @ w / (rho @ ex))
    beta = np.sqrt(1.0 + tau) - 1.0
    u = tau / (2.0 * beta)
    madv = float(rho @ np.abs(w / wbar - 1.0))
    return dict(wbar=wbar, K=K, wtilde=wtilde, anchor=u * (wtilde - w.min()) / (wbar * K),
                market=u * (wbar - w.min()) / (wbar * K), budget=2.0 * u / madv, unit=u)


def _anchor_rows(levels, sizes, tau, F):
    n = int(sum(sizes))
    hv = C.h(np.arange(n + 1), tau)
    sc = hv[n] / n
    w = np.asarray(levels, float)
    pc = (hv[n] * w / float(np.dot(levels, sizes))) / sc
    G, tot = C.class_rows(sizes)
    Fm = F * (1.0 - C.SHRINK)
    A = np.vstack([G, (1.0 - Fm) * G])
    b = np.concatenate([hv[tot] / sc, hv[tot] / sc - Fm * (G @ pc)])
    return n, hv, sc, pc, A, b


def _lp_lazy(c, A, b, Aeq, beq, act, extra_A=None, extra_b=None, viol_tol=1e-9, add=400):
    """Min c.x s.t. A x >= b (rows generated lazily, `act` is the boolean active set, updated in place),
    extra_A x <= extra_b, Aeq x = beq. Returns x. The final x satisfies every row of A to viol_tol."""
    K = A.shape[1]
    while True:
        Aub = -A[act]
        bub = -b[act]
        if extra_A is not None and len(extra_A):
            Aub = np.vstack([Aub, extra_A])
            bub = np.concatenate([bub, extra_b])
        res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(None, None)] * K, method="highs")
        assert res.status == 0, res.message
        viol = b - A @ res.x
        worst = np.argsort(-viol)[:add]
        worst = worst[viol[worst] > viol_tol]
        if len(worst) == 0:
            return res.x
        act[worst] = True


def kelley_max(wt, n, A, b, szf, tol=2e-7, itmax=300):
    """Maximize sum_c wt_c ln(1 + d_c/n) over {d : A (1 + d/n) >= b, szf.d = 0} by cutting planes.

    Returns (d, value at d, certified upper bound on the maximum, iterations). The variables are the deviations d of
    the payoffs from the equal split, in units of v_bar/n, so that all data are of order one. The rows of A enter
    the linear programs lazily, and every returned point satisfies all of them to 1e-9."""
    K = len(wt)
    Ad = np.hstack([A / n, np.zeros((len(A), 1))])
    bd = b - A.sum(axis=1)
    act = np.zeros(len(A), bool)
    act[:: max(1, len(A) // 2000)] = True
    Aeq = np.concatenate([szf, [0.0]])[None, :]
    box_A = np.concatenate([np.zeros(K), [1.0]])[None, :]
    f = lambda d: float(wt @ np.log1p(d / n))
    g = lambda d: wt / (n + d)
    d = _lp_lazy(np.zeros(K + 1), Ad, bd, Aeq, [0.0], act, box_A, np.array([0.0]))[:K]
    best_d, best_f = d, f(d)
    cuts_A, cuts_b = [], []
    for it in range(itmax):
        gd = g(d)
        cuts_A.append(np.concatenate([-gd, [1.0]]))
        cuts_b.append(f(d) - float(gd @ d))
        x = _lp_lazy(np.concatenate([np.zeros(K), [-1.0]]), Ad, bd, Aeq, [0.0], act, np.array(cuts_A),
                     np.array(cuts_b))
        d, ub = x[:K], float(x[K])
        if f(d) > best_f:
            best_d, best_f = d, f(d)
        if ub - best_f < tol:
            return best_d, best_f, ub, it + 1
    raise RuntimeError(("no convergence", ub - best_f))


def cell(levels, sizes, tau, with_bounds=True):
    levels = [float(a) for a in levels]
    sizes = [int(s) for s in sizes]
    assert all(levels[j] > levels[j + 1] for j in range(len(levels) - 1))
    n = sum(sizes)
    w = C.weights_vector(levels, sizes)
    F, targ = C.gnw_budget(w, tau)
    out = dict(levels=levels, sizes=sizes, n=n, tau=tau, F=F, nF=n * F, t_min=targ)
    out["formula"] = formula(levels, sizes, tau)
    if not F < 1 - 1e-9:
        out["status"] = "F=1"
        return out
    n, hv, sc, pc, A, b = _anchor_rows(levels, sizes, tau, F)
    wt = np.array(levels) * np.array(sizes)
    szf = np.array(sizes, float)
    K = len(levels)
    half = len(A) // 2
    dh, phi_hat, ub_hat, it_hat = kelley_max(wt, n, A[:half], b[:half], szf)
    phi_p = float(wt @ np.log(pc))
    out.update(xhat_dev=[float(v) for v in dh], gain_market=phi_hat, kelley_gap_xhat=ub_hat - phi_hat, kelley_its=[it_hat],
               gap_market=phi_p, n_share_market=n * phi_hat / phi_p)
    dr, phi_r_max, ub_r, it_r = kelley_max(wt, n, A, b, szf)
    out.update(anchor_sym_dev=[float(v) for v in dr], phi_r_max=phi_r_max, kelley_gap_anchor=ub_r - phi_r_max,
               n_share_min=n * (phi_hat - phi_r_max) / (phi_p - phi_r_max), num_min=phi_hat - phi_r_max,
               den_min=phi_p - phi_r_max, lin_term_sym=float(wt @ (-dr / n)))
    if with_bounds:
        lo = np.array([C.limit_anchor_lp(levels, sizes, tau, F, c, +1) for c in range(K)]) / sc
        hi = np.array([C.limit_anchor_lp(levels, sizes, tau, F, c, -1) for c in range(K)]) / sc
        assert np.all(lo > 0), lo
        wide = hi - lo > 1e-12
        slope = np.where(wide, (np.log(hi) - np.log(lo)) / np.where(wide, hi - lo, 1.0), 1.0 / lo)
        const = float(wt @ (np.log(lo) - slope * lo))
        act = np.zeros(len(A), bool)
        act[:: max(1, len(A) // 2000)] = True
        xr = _lp_lazy(wt * slope, A, b, szf[None, :], [n], act)
        phi_r_lb = float((wt * slope) @ xr + const)
        out.update(anchor_lo=[float(v) for v in lo], anchor_hi=[float(v) for v in hi], phi_r_lower_bound=phi_r_lb,
                   n_share_max_upper=n * (phi_hat - phi_r_lb) / (phi_p - phi_r_lb))
    out["status"] = "ok"
    return out
