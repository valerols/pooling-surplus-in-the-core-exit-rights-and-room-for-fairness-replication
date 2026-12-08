r"""nbbb.py: exact separation by branch and bound on the LP relaxation (warm-started dual simplex), for n > 25 where the 2^n table is too large.
Same interface as nbcore.ExactOracle. Prunes a node when its LP bound is at most the incumbent plus 1e-9 V, stops as soon as a group with value above 1e-7 V
(the threshold of needs_budget) is found. Not a certificate unless it finishes: a node or time limit raises RuntimeError, never a wrong answer."""
import time, numpy as np, highspy
from scipy.sparse import csr_matrix, hstack, vstack, identity
class LPBBOracle:
    """Exact separation by LP-relaxation branch and bound (warm-started dual simplex). Interface of ExactOracle."""
    def __init__(self, game, stop_rel=1e-7, prune_rel=1e-9, node_limit=10**7, time_limit=1e9):
        self.game, self.n, self.T = game, game.n, game.T
        n, T = self.n, self.T
        h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
        h.setOptionValue("solver", "simplex"); h.setOptionValue("presolve", "off")
        h.setOptionValue("primal_feasibility_tolerance", 1e-9); h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        inf = highspy.kHighsInf
        h.addVars(n + T, np.r_[np.zeros(n), np.zeros(T)], np.r_[np.ones(n), np.full(T, inf)])
        I = identity(T, format="csr")
        A = vstack([hstack([csr_matrix(-game.pos.T), I]), hstack([csr_matrix(-game.neg.T), I]),
                    csr_matrix(np.r_[np.ones(n), np.zeros(T)][None, :])], format="csr")
        lo = np.r_[np.full(2 * T, -inf), 1.0]; up = np.r_[np.zeros(2 * T), n - 1.0]
        h.addRows(len(lo), lo, up, A.nnz, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        self.h, self.stop_rel, self.prune_rel, self.node_limit, self.time_limit = h, stop_rel, prune_rel, node_limit, time_limit
        self.calls, self.seconds, self.nodes, self.last_nodes = 0, 0.0, 0, 0; self.verbose = False; self.heartbeat = 60.0; self._last_beat = time.perf_counter(); self.deadline = None
    def maximize(self, gamma, c, start_mask=None):
        t0 = time.perf_counter(); h, n, T, game = self.h, self.n, self.T, self.game
        a_g = np.asarray(gamma, float) * np.ones(T); c = np.asarray(c, float)
        h.changeColsCost(n + T, np.arange(n + T, dtype=np.int32), np.r_[-c, a_g])
        V = game.V; prune = self.prune_rel * V; stop = self.stop_rel * V
        def val(m): return float(a_g @ np.minimum(game.pos[m].sum(0), game.neg[m].sum(0)) - c[m].sum())
        best_m, best_v = None, -np.inf
        def consider(m):
            nonlocal best_m, best_v
            if 0 < m.sum() < n:
                v = val(m)
                if v > best_v: best_m, best_v = m.copy(), v
        if start_mask is not None: consider(np.asarray(start_mask, bool))
        lo_b = np.zeros(n); hi_b = np.ones(n); nodes = 0
        stack = [()]
        cur = {}
        idx = np.arange(n, dtype=np.int32)
        while stack:
            fx = stack.pop(); nodes += 1
            now = time.perf_counter()
            if self.heartbeat and now - self._last_beat >= self.heartbeat:
                self._last_beat = now
                print(f"    [bb heartbeat {time.strftime('%H:%M:%S')}] call {self.calls + 1}, {nodes} nodes, stack {len(stack)}, depth {len(fx)}, best {best_v:.3g}, {now - t0:.0f}s in this call", flush=True)
            if self.deadline is not None and now > self.deadline:
                raise RuntimeError("instance time limit reached")
            if nodes > self.node_limit or time.perf_counter() - t0 > self.time_limit:
                raise RuntimeError("separation B&B limit reached")
            lo_b[:] = 0; hi_b[:] = 1
            for i, v in fx: lo_b[i] = hi_b[i] = v
            h.changeColsBounds(n, idx, lo_b, hi_b)
            h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal: continue
            ub = h.getInfo().objective_function_value
            if ub <= best_v + prune: continue
            b = np.asarray(h.getSolution().col_value)[:n]
            consider(b > 0.5); consider(b > 0.999)
            if best_v > stop: break
            frac = np.minimum(b, 1 - b); frac[lo_b == hi_b] = -1
            i = int(np.argmax(frac))
            if frac[i] < 1e-7:
                consider(b > 0.5); continue
            first = 1 if b[i] >= 0.5 else 0
            stack.append(fx + ((i, 1 - first),)); stack.append(fx + ((i, first),))
        self.calls += 1; self.seconds += time.perf_counter() - t0; self.nodes += nodes; self.last_nodes = nodes
        return best_m, best_v, best_v
