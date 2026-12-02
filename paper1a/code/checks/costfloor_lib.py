"""costfloor_lib.py: shared functions for the study of the budget with exit costs in the floored game.

Record: paper1a/results/floored-exit-costs/.
Written from scratch for this rerun. It imports nothing from the scripts r20rerun_*.py of the earlier rerun.

Games are arrays over bitmasks: val[mask] is the value of the group whose members are the set bits of mask,
val[0] = 0 and val[2**n - 1] = V.

The two cost games of a venture v with costs c >= 0 on proper groups:
  unfloored  v(S) - c_S          (the game of Proposition 7 (prop:exit-cost-bound) and of a working note)
  floored    max(v(S) - c_S, 0)  (the game of the paper's paragraph "Is leaving free?")

Truth sources. Group values of a two-sided venture: enumeration of all 2**n groups in floating point. The budget:
one linear program over all groups (HiGHS through scipy.optimize.linprog), in the variables (s, alpha) with
s = (1 - alpha) r:
    maximise alpha  subject to  s(S) >= (1 - alpha) u(S),  s(S) + alpha p(S) >= u(S)  for every proper group S,
                                s(N) = (1 - alpha) u(N),  0 <= alpha <= 1.
Every budget comes with two certificates. Primal: the anchor r = s / (1 - alpha) and the mix, with their largest
violation over all groups. The anchor's violation is reported twice: as it is (viol_anchor) and in the scale of the
program, times (1 - alpha) (viol_anchor_scaled). The second is the one the solver controls. Near the cap the first
is the second divided by a small number, so the checks use the second. Dual: the balanced collection lambda read from the multipliers, with E(lambda) and
D(lambda) recomputed from the group values, so that E / D is an upper bound on the budget by the duality formula.

The limit game of the one-type Gaussian model: h(s) = (s sqrt(1 + tau) - sqrt(s^2 + s tau)) / sqrt(2 pi).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog

SQ2PI = math.sqrt(2.0 * math.pi)
MASTER_SEED = 20261117


def subset_sums(x) -> np.ndarray:
    """out[mask] = sum of x_i over the members of mask."""
    out = np.zeros(1)
    for xi in np.asarray(x, dtype=float):
        out = np.concatenate([out, out + xi])
    return out


def sizes(n: int) -> np.ndarray:
    return np.rint(subset_sums(np.ones(n))).astype(np.int64)


def member_list(mask: int, n: int) -> list:
    return [i for i in range(n) if (mask >> i) & 1]


def venture_values(Z, block: int = 32) -> np.ndarray:
    """v(S) = sum over markets of min(supply of S, demand of S), for all groups, from positions Z (n x T)."""
    Z = np.asarray(Z, dtype=float)
    n, T = Z.shape
    gross = subset_sums(np.abs(Z).sum(axis=1))
    absnet = np.zeros(1 << n)
    for a in range(0, T, block):
        blk = Z[:, a:a + block]
        net = np.zeros((1, blk.shape[1]))
        for i in range(n):
            net = np.concatenate([net, net + blk[i][None, :]], axis=0)
        absnet += np.abs(net).sum(axis=1)
    val = 0.5 * (gross - absnet)
    val[0] = 0.0
    return np.maximum(val, 0.0)


def market_split(Z) -> np.ndarray:
    """x*: in every market the short side keeps the price gap on each unit it trades."""
    Z = np.asarray(Z, dtype=float)
    sup, dem = np.maximum(Z, 0.0), np.maximum(-Z, 0.0)
    S, D = sup.sum(axis=0), dem.sum(axis=0)
    share_sup = np.where(S < D, 1.0, np.where(S > D, 0.0, 0.5))
    return (sup * share_sup).sum(axis=1) + (dem * (1.0 - share_sup)).sum(axis=1)


def gaussian_positions(rng, n: int, T: int, tau: float) -> np.ndarray:
    """z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau): the model of Proposition 43 (prop:tight)."""
    return rng.normal(size=(1, T)) + math.sqrt(tau) * rng.normal(size=(n, T))


def cost_array(n: int, form: str, k: float) -> np.ndarray:
    """c[mask]: form 'G' is k on every proper group, form 'M' is k |S|. Zero at the empty group and at N."""
    full = (1 << n) - 1
    c = np.zeros(1 << n)
    if form == "G":
        c[1:full] = k
    elif form == "M":
        c[:] = k * sizes(n)
        c[full] = 0.0
    else:
        raise ValueError(form)
    return c


def cost_game(val, c, floored: bool) -> np.ndarray:
    """The unfloored game v - c or the floored game max(v - c, 0); the whole venture keeps V."""
    out = val - c
    if floored:
        out = np.maximum(out, 0.0)
    out[0] = 0.0
    out[-1] = val[-1]
    return out


def budget_lp(n: int, u, p) -> dict:
    """Budget F(u, p) with certificates. u: game values (any sign), p: target with p(N) = u(N)."""
    full = (1 << n) - 1
    u = np.asarray(u, dtype=float)
    p = np.asarray(p, dtype=float)
    V = float(u[full])
    scale = max(abs(V), 1e-300)
    masks = np.arange(1, full)
    ind = ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    uS = u[masks] / scale
    pS = (ind @ p) / scale
    m = len(masks)
    A1 = np.hstack([-ind, -uS[:, None]])
    b1 = -uS
    A2 = np.hstack([-ind, -pS[:, None]])
    b2 = -uS
    Aeq = np.hstack([np.ones((1, n)), np.array([[V / scale]])])
    beq = np.array([V / scale])
    cobj = np.zeros(n + 1)
    cobj[-1] = -1.0
    res = linprog(cobj, A_ub=np.vstack([A1, A2]), b_ub=np.concatenate([b1, b2]), A_eq=Aeq, b_eq=beq,
                  bounds=[(None, None)] * n + [(0.0, 1.0)], method="highs")
    if res.status != 0:
        return {"status": int(res.status), "F": float("nan")}
    s = res.x[:n] * scale
    alpha = float(res.x[-1])
    if alpha < 1.0 - 1e-12:
        r = s / (1.0 - alpha)
    else:
        r = p.copy()
    mix = (1.0 - alpha) * r + alpha * p
    rS, mS = subset_sums(r), subset_sums(mix)
    viol_anchor = float(np.max(u[1:full] - rS[1:full])) / scale
    viol_mix = float(np.max(u[1:full] - mS[1:full])) / scale
    eff = float(abs(rS[full] - V)) / scale
    mu = -np.asarray(res.ineqlin.marginals)
    lam_a, lam_m = np.maximum(mu[:m], 0.0), np.maximum(mu[m:], 0.0)
    lam = lam_a + lam_m
    cover = ind.T @ lam
    out = {"status": 0, "F": alpha, "anchor": r, "viol_anchor": viol_anchor, "viol_mix": viol_mix, "eff": eff,
           "viol_anchor_scaled": viol_anchor * (1.0 - alpha)}
    if cover.mean() > 1e-12:
        lam = lam / cover.mean()
        cover = ind.T @ lam
        E = (V - float(lam @ u[masks])) / scale
        D = float(lam @ np.maximum((ind @ p) - u[masks], 0.0)) / scale
        supp = [(int(masks[j]), float(lam[j])) for j in np.nonzero(lam > 1e-7)[0]]
        out.update({"E": E, "D": D, "dual_ratio": (E / D if D > 1e-14 else float("inf")),
                    "balance_defect": float(np.abs(cover - 1.0).max()), "support": supp})
    else:
        out.update({"E": float("nan"), "D": float("nan"), "dual_ratio": float("inf"), "balance_defect": 0.0,
                    "support": []})
    return out


def classify_support(n: int, support) -> str:
    """'cap' (empty), 'cut' (two complementary blocs), 'minus-one' (only groups N minus one member), 'other'."""
    full = (1 << n) - 1
    ms = [m for m, _ in support]
    if not ms:
        return "cap"
    if len(ms) == 2 and ms[0] ^ ms[1] == full:
        return "cut"
    if all(bin(m).count("1") == n - 1 for m in ms):
        return "minus-one"
    if all(bin(m).count("1") == 1 for m in ms):
        return "singles"
    return "other"


def best_cut(n: int, u, p):
    """The single-group bound U of the game u: the smallest ratio of a cut {Q, N - Q}, with the cut."""
    full = (1 << n) - 1
    pS = subset_sums(p)
    masks = np.arange(1, full)
    comp = full ^ masks
    num = u[full] - u[masks] - u[comp]
    den = pS[masks] - u[masks]
    ok = den > num + 1e-15 * max(abs(u[full]), 1.0)
    if not ok.any():
        return 1.0, None
    ratio = np.where(ok, num / np.where(ok, den, 1.0), np.inf)
    j = int(np.argmin(ratio))
    return float(min(1.0, ratio[j])), int(masks[j])


def h(s, tau: float):
    s = np.asarray(s, dtype=float)
    return (s * math.sqrt(1.0 + tau) - np.sqrt(s * s + s * tau)) / SQ2PI


def c0(tau: float) -> float:
    return tau / (2.0 * SQ2PI)


def gamma_schedule(n: int, form: str, kappa: float) -> np.ndarray:
    """gamma(s) for s = 0..n: 'G' is kappa, 'M' is kappa s, on 1 <= s <= n - 1; zero at 0 and n."""
    g = np.zeros(n + 1)
    s = np.arange(1, n)
    g[1:n] = kappa if form == "G" else kappa * s
    return g


def limit_game(n: int, tau: float, gamma=None, floored: bool = False) -> np.ndarray:
    """Values over bitmasks of the limit game, of its cost game h - gamma, or of the floored (h - gamma)^+."""
    f = h(np.arange(n + 1), tau)
    if gamma is not None:
        g = f - gamma
        if floored:
            g = np.maximum(g, 0.0)
        g[0], g[n] = 0.0, f[n]
        f = g
    return f[sizes(n)]


def limit_formula(n: int, w, tau: float, gamma, floored: bool) -> dict:
    """Theorem 5(a) of the earlier note with the schedule gamma (unfloored) or min(gamma, h) (floored).

    Returns the budget min{1, min_t R(t)}, the minimising size t (None at the cap), and whether the two blocs of the
    minimising cut are worth less than the cost (h(t) < gamma(t), h(n - t) < gamma(n - t)).
    """
    w = np.sort(np.asarray(w, dtype=float))[::-1]
    hs = h(np.arange(n + 1), tau)
    g = np.asarray(gamma, dtype=float)
    ge = np.minimum(g, hs) if floored else g
    pbar = hs[n] * w / w.sum()
    P = np.concatenate([[0.0], np.cumsum(pbar)])
    best, arg = 1.0, None
    for t in range(1, n):
        E = hs[n] - hs[t] - hs[n - t]
        D = P[t] - hs[t]
        num = E + ge[t] + ge[n - t]
        den = D + ge[t]
        if den > num and num / den < best:
            best, arg = num / den, t
    info = {"F": float(best), "t": arg}
    if arg is not None:
        info["top_floored"] = bool(hs[arg] < g[arg])
        info["bottom_floored"] = bool(hs[n - arg] < g[n - arg])
    return info


def limit_quantities(n: int, w, tau: float) -> dict:
    """xbar, pbar, d, Lbar, Pibar, the cap thresholds and omega' = max_i w_i / mean w of the limit game."""
    w = np.asarray(w, dtype=float)
    hs = h(np.arange(n + 1), tau)
    xbar = hs[n] / n
    pbar = hs[n] * w / w.sum()
    d = pbar - xbar
    ps = np.sort(pbar)
    Pbot = np.concatenate([[0.0], np.cumsum(ps)])
    s = np.arange(1, n)
    capG = float(np.max(hs[1:n] - Pbot[1:n]))
    capM = float(np.max((hs[1:n] - Pbot[1:n]) / s))
    return {"xbar": float(xbar), "Lbar": float(np.abs(d).sum()), "Pibar": float((n - 1) * hs[n] - n * hs[n - 1]),
            "capG": capG, "capM": capM, "omega_prime": float(w.max() / w.mean()), "c0": c0(tau),
            "pmin": float(pbar.min()), "pmax": float(pbar.max()),
            "MAD": float(np.abs(w / w.mean() - 1.0).mean())}


def weights(profile: str, n: int, rng=None) -> np.ndarray:
    """Needs profiles. 'halfK': n/2 members of weight K. 'qK': about n/4 of weight K. 'oneK': one member of weight K.
    'lowK': one member of weight 1/K. 'unifK': independent uniform on [1, K] (needs rng). Others have weight one."""
    w = np.ones(n)
    if profile.startswith("half"):
        w[: n // 2] = float(profile[4:])
    elif profile.startswith("q"):
        w[: max(1, n // 4)] = float(profile[1:])
    elif profile.startswith("one"):
        w[0] = float(profile[3:])
    elif profile.startswith("low"):
        w[0] = 1.0 / float(profile[3:])
    elif profile.startswith("unif"):
        w = rng.uniform(1.0, float(profile[4:]), size=n)
    else:
        raise ValueError(profile)
    return w


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
