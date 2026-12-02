"""Exact needs budget of an energy community without batteries.

Game: v(S) = sum_t g_t * min(sigma_t(S), delta_t(S)) for proper groups S, where sigma_t(S) is the
group's spare power and delta_t(S) its unmet use in hour t; v(N) = V0 + bonus, where `bonus` is the
value of an asset that only the whole community can use (Theorem 7 of the problem statement).

Needs budget (problem statement, Definition 2 and Theorem 2):
    F = 1 - beta*,  beta* = min beta
        s.t. y(S) >= beta v(S)                  (core family: y = beta r with r in the core)
             y(S) + (1 - beta) p(S) >= v(S)     (mix family: the mix is stable)
             y(N) = beta V,  0 <= beta <= 1.
Solved by constraint generation: a local-search separation heuristic proposes violated groups and
an exact mixed-integer program (HiGHS) certifies that no group is violated by more than `tol`
(relative to V). The dual of the final master problem gives a balanced collection lambda with
E(lambda)/D(lambda) = F, recomputed from exact group values (the certificate).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import highspy
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, identity


class Game:
    """Hourly positions Z (n x T, kWh, + = spare power), hour weights g (lei/kWh, scalar or T)."""

    def __init__(self, Z, g=1.0, bonus: float = 0.0):
        Z = np.asarray(Z, dtype=float)
        n, T = Z.shape
        gv = np.broadcast_to(np.asarray(g, dtype=float), (T,)).copy()
        pos, neg = np.maximum(Z, 0.0), np.maximum(-Z, 0.0)
        keep = (pos.sum(0) > 0) & (neg.sum(0) > 0) & (gv > 0)
        self.pos, self.neg, self.g = pos[:, keep], neg[:, keep], gv[keep]
        self.n, self.T = self.pos.shape
        self.T_all = T
        self.V0 = self.value(np.ones(self.n, dtype=bool))
        self.bonus = float(bonus)
        self.V = self.V0 + self.bonus

    def value(self, mask) -> float:
        """Value of a group given as a boolean mask (no community asset)."""
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return 0.0
        return float(self.g @ np.minimum(self.pos[m].sum(0), self.neg[m].sum(0)))

    def values(self, M) -> np.ndarray:
        """Values of many groups, M is k x n (0/1)."""
        M = np.asarray(M, dtype=float)
        return np.minimum(M @ self.pos, M @ self.neg) @ self.g

    def grand_value(self) -> float:
        return self.V

    def marginal_contributions(self) -> np.ndarray:
        """M_i = V0 - v(N minus i) (asset excluded)."""
        M = np.ones((self.n, self.n)) - np.eye(self.n)
        return self.V0 - self.values(M)

    def pivotal_surplus(self) -> float:
        s, d = self.pos.sum(0), self.neg.sum(0)
        e = np.abs(s - d)
        pi_t = np.where(s > d, np.maximum(self.pos - e, 0).sum(0),
                        np.where(d > s, np.maximum(self.neg - e, 0).sum(0), s))
        return float(self.g @ pi_t)

    def market_split(self) -> np.ndarray:
        """Short side keeps the whole price gap; balanced hours split at the midpoint."""
        s, d = self.pos.sum(0), self.neg.sum(0)
        q = np.where(s > d, 0.0, np.where(d > s, 1.0, 0.5))
        return (self.pos * (q * self.g)).sum(1) + (self.neg * ((1 - q) * self.g)).sum(1)


def all_masks(n: int) -> np.ndarray:
    """All 2^n - 2 proper nonempty groups as a k x n 0/1 array (bit i = member i)."""
    ks = np.arange(1, 2 ** n - 1, dtype=np.int64)
    return ((ks[:, None] >> np.arange(n)) & 1).astype(np.float32)


def all_values(game: Game, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    M = all_masks(game.n)
    out = np.empty(len(M))
    for a in range(0, len(M), chunk):
        out[a:a + chunk] = game.values(M[a:a + chunk])
    return M, out


class ExactOracle:
    """Mixed-integer program: b_i in {0,1}, u_t >= 0, u_t <= sum_i pos_it b_i, u_t <= sum_i neg_it b_i,
    1 <= sum_i b_i <= n - 1. Built once per game; only the objective changes between calls."""

    def __init__(self, game: Game, time_limit: float = 600.0):
        self.game = game
        n, T = game.n, game.T
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", 1e-10)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("threads", 1)
        inf = highspy.kHighsInf
        h.addVars(n + T, np.zeros(n + T), np.r_[np.ones(n), np.full(T, inf)])
        h.changeColsIntegrality(n, np.arange(n, dtype=np.int32),
                                np.full(n, highspy.HighsVarType.kInteger))
        Bp = csr_matrix(-game.pos.T)
        Bn = csr_matrix(-game.neg.T)
        I = identity(T, format="csr")
        A = vstack([hstack([Bp, I]), hstack([Bn, I]),
                    csr_matrix(np.r_[np.ones(n), np.zeros(T)][None, :])], format="csr")
        lo = np.r_[np.full(2 * T, -inf), 1.0]
        up = np.r_[np.zeros(2 * T), n - 1.0]
        h.addRows(len(lo), lo, up, A.nnz, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        self.h, self.n, self.T = h, n, T
        self.calls, self.seconds = 0, 0.0

    def maximize(self, gamma, c, start_mask=None):
        n, T, h = self.n, self.T, self.h
        cost = np.r_[-np.asarray(c, float), np.asarray(gamma, float) * np.ones(T)]
        h.changeColsCost(n + T, np.arange(n + T, dtype=np.int32), cost)
        if start_mask is not None:
            m = np.asarray(start_mask, bool)
            u = np.minimum(self.game.pos[m].sum(0), self.game.neg[m].sum(0))
            sol = highspy.HighsSolution()
            sol.col_value = list(np.r_[m.astype(float), u])
            sol.value_valid = True
            h.setSolution(sol)
        t0 = time.perf_counter()
        h.run()
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        st = h.getModelStatus()
        if st != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"separation MIP not optimal: {h.modelStatusToString(st)}")
        x = np.asarray(h.getSolution().col_value)
        mask = x[:n] > 0.5
        info = h.getInfo()
        return mask, float(info.objective_function_value), float(info.mip_dual_bound)


def objective(game: Game, gamma, c, mask) -> float:
    m = np.asarray(mask, bool)
    return float((np.asarray(gamma) * np.ones(game.T)) @ np.minimum(game.pos[m].sum(0), game.neg[m].sum(0))
                 - np.asarray(c)[m].sum())


def local_search(game: Game, gamma, c, starts, max_steps: int = 200, swaps: bool = True):
    """Best-improvement local search (single flips, then swaps) from each start.
    Returns a list of (value, mask) of local optima, best first."""
    gam = np.asarray(gamma, float) * np.ones(game.T)
    c = np.asarray(c, float)
    n = game.n
    found = {}
    for m0 in starts:
        m = np.asarray(m0, bool).copy()
        if m.sum() == 0 or m.sum() == n:
            continue
        s, d = game.pos[m].sum(0), game.neg[m].sum(0)
        cur = float(gam @ np.minimum(s, d) - c[m].sum())
        for _ in range(max_steps):
            sg = np.where(m, -1.0, 1.0)
            S2 = s[None, :] + sg[:, None] * game.pos
            D2 = d[None, :] + sg[:, None] * game.neg
            vals = np.minimum(S2, D2) @ gam - (c[m].sum() + sg * c)
            size = m.sum() + sg
            vals[(size < 1) | (size > n - 1)] = -np.inf
            i = int(np.argmax(vals))
            if vals[i] > cur + 1e-12 * (abs(cur) + 1):
                m[i] = ~m[i]
                s, d, cur = S2[i], D2[i], float(vals[i])
                continue
            if not swaps:
                break
            ins, outs = np.flatnonzero(m), np.flatnonzero(~m)
            A = s[None, :] - game.pos[ins]
            B = d[None, :] - game.neg[ins]
            best, arg = cur, None
            base = c[m].sum()
            for j in outs:
                vv = np.minimum(A + game.pos[j], B + game.neg[j]) @ gam - (base - c[ins] + c[j])
                k = int(np.argmax(vv))
                if vv[k] > best + 1e-12 * (abs(best) + 1):
                    best, arg = float(vv[k]), (ins[k], j)
            if arg is None:
                break
            i, j = arg
            m[i], m[j] = False, True
            s = s - game.pos[i] + game.pos[j]
            d = d - game.neg[i] + game.neg[j]
            cur = best
        found[m.tobytes()] = (cur, m.copy())
    return sorted(found.values(), key=lambda z: -z[0])


@dataclass
class BudgetResult:
    F: float
    beta: float
    anchor: np.ndarray
    mix: np.ndarray
    p: np.ndarray
    V: float
    rounds: int
    cuts: int
    exact_calls: int
    exact_seconds: float
    seconds: float
    certificate: dict = field(default_factory=dict)
    cut_masks: list = field(default_factory=list)


def needs_budget(game: Game, w, tol: float = 1e-7, oracle: ExactOracle | None = None,
                 max_rounds: int = 2000, verbose: bool = False, p=None, warm=None,
                 seed: int = 0) -> BudgetResult:
    """Exact needs budget F. `tol` is relative to V. `p` overrides the needs split V w / W."""
    t_start = time.perf_counter()
    n, V = game.n, game.V
    w = np.asarray(w, float)
    p = V * w / w.sum() if p is None else np.asarray(p, float)
    scale = V
    if oracle is None:
        oracle = ExactOracle(game)
    vcache: dict[bytes, float] = {}

    def v_of(mask):
        k = mask.tobytes()
        if k not in vcache:
            vcache[k] = game.value(mask)
        return vcache[k]

    core, mix = {}, {}
    eye = np.eye(n, dtype=bool)
    rng = np.random.default_rng(seed)
    for i in range(n):
        for m in (eye[i], ~eye[i]):
            if 0 < m.sum() < n:
                core[m.tobytes()] = m.copy()
                mix[m.tobytes()] = m.copy()
    for m in (warm or []):
        m = np.asarray(m, bool)
        if 0 < m.sum() < n:
            core[m.tobytes()] = m.copy(); mix[m.tobytes()] = m.copy()

    def solve_master():
        keys_c, keys_m = list(core), list(mix)
        rows, rhs = [], []
        for k in keys_c:
            m = core[k]
            r = np.zeros(n + 1); r[0] = v_of(m); r[1:][m] = -1.0
            rows.append(r); rhs.append(0.0)
        for k in keys_m:
            m = mix[k]
            pS = p[m].sum()
            r = np.zeros(n + 1); r[0] = pS; r[1:][m] = -1.0
            rows.append(r); rhs.append(pS - v_of(m))
        A = np.array(rows) / scale
        b = np.array(rhs) / scale
        Aeq = np.r_[-V, np.ones(n)][None, :] / scale
        res = linprog(np.r_[1.0, np.zeros(n)], A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[0.0],
                      bounds=[(0.0, 1.0)] + [(None, None)] * n, method="highs",
                      options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
        if res.status != 0:
            raise RuntimeError("master LP failed: " + res.message)
        return res, keys_c, keys_m

    rounds = 0
    pool_masks: list[np.ndarray] = []
    while True:
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError("too many rounds")
        res, keys_c, keys_m = solve_master()
        beta, y = float(res.x[0]), res.x[1:]
        added = 0
        fam = [("core", beta * game.g, y, core), ("mix", game.g, y + (1 - beta) * p, mix)]
        starts = ([~eye[i] for i in range(n)] + [eye[i] for i in range(n)] + pool_masks[-3 * n:]
                  + [rng.random(n) < rng.uniform(0.3, 0.95) for _ in range(6)])
        need_exact = []
        for name, gam, c, store in fam:
            cand = local_search(game, gam, c, starts)
            new = 0
            for val, m in cand[: max(4, n // 2)]:
                if val > tol * scale and m.tobytes() not in store:
                    store[m.tobytes()] = m.copy(); pool_masks.append(m.copy()); new += 1
            added += new
            if new == 0:
                need_exact.append((name, gam, c, store, cand[0][1] if cand else None))
        if added == 0:
            for name, gam, c, store, start in need_exact:
                m, val, bound = oracle.maximize(gam, c, start_mask=start)
                val = objective(game, gam, c, m)
                if val > tol * scale and m.tobytes() not in store:
                    store[m.tobytes()] = m.copy(); pool_masks.append(m.copy()); added += 1
                elif bound > tol * scale * 10:
                    raise RuntimeError(f"separation bound {bound} > tol with incumbent {val}")
            if added == 0:
                break
        if verbose:
            print(f"round {rounds}: beta={beta:.9f} cuts={len(core)}+{len(mix)} added={added}")
    F = float(min(1.0, max(0.0, 1.0 - beta)))
    anchor = y / beta if beta > 1e-12 else np.full(n, np.nan)
    mix_split = y + (1 - beta) * p
    cert = certificate_from_duals(game, res, keys_c, keys_m, core, mix, v_of, p, V, scale)
    return BudgetResult(F=F, beta=beta, anchor=anchor, mix=mix_split, p=p, V=V, rounds=rounds,
                        cuts=len(core) + len(mix), exact_calls=oracle.calls,
                        exact_seconds=oracle.seconds, seconds=time.perf_counter() - t_start,
                        certificate=cert, cut_masks=list(core.values()) + list(mix.values()))


def certificate_from_duals(game, res, keys_c, keys_m, core, mix, v_of, p, V, scale):
    """Balanced collection from the master dual: lambda_S = (mu_S + nu_S) / kappa."""
    marg = -np.asarray(res.ineqlin.marginals)
    mu = marg[: len(keys_c)]
    nu = marg[len(keys_c):]
    lam: dict[bytes, float] = {}
    masks: dict[bytes, np.ndarray] = {}
    for k, val in zip(keys_c, mu):
        if val > 1e-12:
            lam[k] = lam.get(k, 0.0) + val; masks[k] = core[k]
    for k, val in zip(keys_m, nu):
        if val > 1e-12:
            lam[k] = lam.get(k, 0.0) + val; masks[k] = mix[k]
    if not lam:
        return {"type": "none (needs-based split stable)", "E": None, "D": None, "ratio": 1.0, "groups": []}
    n = game.n
    cover = np.zeros(n)
    for k, val in lam.items():
        cover += val * masks[k]
    kappa = cover.mean()
    lam = {k: val / kappa for k, val in lam.items()}
    cover = cover / kappa
    E = V - sum(val * v_of(masks[k]) for k, val in lam.items())
    D = sum(val * max(0.0, p[masks[k]].sum() - v_of(masks[k])) for k, val in lam.items())
    groups = [(np.flatnonzero(masks[k]).tolist(), float(val)) for k, val in lam.items()]
    sizes = sorted(len(g) for g, _ in groups)
    partition = abs(sum(val for _, val in lam.items()) - round(sum(val for _, val in lam.items()))) < 1e-6 and \
        all(abs(val - 1) < 1e-6 for val in lam.values())
    kind = ("partition " + "+".join(map(str, sizes))) if partition else "overlapping"
    return {"type": kind, "E": E / scale, "D": D / scale, "ratio": (E / D) if D > 1e-15 else np.inf,
            "balance_error": float(np.abs(cover - 1).max()), "groups": groups}


def delta_star(game: Game, w, oracle: ExactOracle | None = None, tol: float = 1e-9):
    """Max over proper S of (W / w(S)) (v(S) - p(S)), p = V0 w / W, by Dinkelbach iterations."""
    if oracle is None:
        oracle = ExactOracle(game)
    w = np.asarray(w, float)
    W, V0, n = w.sum(), game.V0, game.n
    p = V0 * w / W
    lam = 0.0
    eye = np.eye(n, dtype=bool)
    starts = [~eye[i] for i in range(n)] + [eye[i] for i in range(n)]
    best_mask = None
    for it in range(200):
        c = p + lam * w / W
        cand = local_search(game, game.g, c, starts)
        val, m = cand[0]
        if val <= tol * V0:
            m, val_milp, bound = oracle.maximize(game.g, c, start_mask=m)
            val = objective(game, game.g, c, m)
            if val <= tol * V0:
                return max(lam, 0.0), best_mask, it + 1
        a = game.value(m) - p[m].sum()
        new = W * a / w[m].sum()
        if new <= lam + 1e-12 * V0:
            return max(lam, 0.0), best_mask, it + 1
        lam, best_mask = new, m.copy()
        starts = [m] + starts
    raise RuntimeError("Dinkelbach did not converge")


def needs_budget_bruteforce(game: Game, w, p=None) -> float:
    n, V = game.n, game.V
    w = np.asarray(w, float)
    p = V * w / w.sum() if p is None else np.asarray(p, float)
    M, vals = all_values(game)
    pS = M @ p
    A1 = np.hstack([vals[:, None], -M])
    A2 = np.hstack([pS[:, None], -M])
    A = np.vstack([A1, A2]) / V
    b = np.r_[np.zeros(len(M)), pS - vals] / V
    res = linprog(np.r_[1.0, np.zeros(n)], A_ub=A, b_ub=b, A_eq=(np.r_[-V, np.ones(n)][None, :] / V),
                  b_eq=[0.0], bounds=[(0, 1)] + [(None, None)] * n, method="highs")
    return float(1 - res.x[0])


def delta_star_bruteforce(game: Game, w) -> float:
    w = np.asarray(w, float)
    W, V0 = w.sum(), game.V0
    p = V0 * w / W
    M, vals = all_values(game)
    return float(max(0.0, np.max(W * (vals - M @ p) / (M @ w))))
