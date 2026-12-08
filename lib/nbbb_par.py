r"""nbbb_par.py: the branch and bound of nbbb.py spread over several processes, for ONE hard case at a time.

Same interface and same exactness as nbbb.LPBBOracle (it is a subclass). What changes is only who explores which part of the tree:
  1. The first `warm_nodes` nodes (at most `warm_seconds`) of every separation call run in the calling process, exactly as in nbbb.py.
     Most calls end there and never touch the pool.
  2. If the tree is not finished, the open nodes (subtrees, given by their variable fixings) go to a pool of `workers` processes.
     A worker explores a subtree for `slice_seconds`, then hands back the nodes it did not reach, which are queued again, so that
     the load stays balanced even when one subtree is far larger than the others.
  3. The best group found so far is shared (a multiprocessing value). A node is pruned when its LP bound is at most that value
     plus prune_rel V, which is valid because the value belongs to a real group. The search stops as soon as a group above
     stop_rel V is found, as in nbbb.py.
The result of a call is exact in the same sense as in nbbb.py: if no group above the stop level exists, every subtree has been closed
by a valid bound, so the returned maximum is the true maximum. WHICH violating group is returned when several exist can differ from
run to run (the workers race), so the sequence of rounds, the node counts and the seconds are not reproducible, but the final F is
fixed by the exact separation up to the tolerance of the run. Limits raise RuntimeError, never a wrong answer.
Memory: each worker holds its own copy of the game and of the LP."""
from __future__ import annotations
import itertools
import multiprocessing as mp
import os
import queue
import time

import numpy as np
import highspy
try:
    from .nbbb import LPBBOracle
except ImportError:
    from nbbb import LPBBOracle

_W: dict = {}


def _group_value(game, a_g, c, m):
    return float(a_g @ np.minimum(game.pos[m].sum(0), game.neg[m].sum(0)) - c[m].sum())


def _dfs(o, a_g, c, stack, best_m, best_v, prune, stop, until=None, node_cap=None, shared=None):
    """Depth first search from the open nodes in `stack` (list of fixing tuples, last = next).
    Returns (leftover stack, best mask, best value, nodes, stopped). `shared` = (best value, stop flag) or None."""
    h, n, game = o.h, o.n, o.game
    idx = np.arange(n, dtype=np.int32)
    lo_b, hi_b = np.zeros(n), np.ones(n)
    nodes, stopped = 0, False

    def consider(m):
        nonlocal best_m, best_v
        if 0 < m.sum() < n:
            v = _group_value(game, a_g, c, m)
            if v > best_v:
                best_m, best_v = m.copy(), v
                if shared is not None:
                    with shared[0].get_lock():
                        if v > shared[0].value:
                            shared[0].value = v

    while stack:
        if until is not None and time.perf_counter() > until:
            break
        if node_cap is not None and nodes >= node_cap:
            break
        if shared is not None and shared[1].value:
            stopped = True
            break
        fx = stack.pop()
        nodes += 1
        lo_b[:] = 0
        hi_b[:] = 1
        for i, v in fx:
            lo_b[i] = hi_b[i] = v
        h.changeColsBounds(n, idx, lo_b, hi_b)
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            continue
        ub = h.getInfo().objective_function_value
        floor = best_v if shared is None else max(best_v, shared[0].value)
        if ub <= floor + prune:
            continue
        b = np.asarray(h.getSolution().col_value)[:n]
        consider(b > 0.5)
        consider(b > 0.999)
        if best_v > stop:
            stopped = True
            break
        frac = np.minimum(b, 1 - b)
        frac[lo_b == hi_b] = -1
        i = int(np.argmax(frac))
        if frac[i] < 1e-7:
            consider(b > 0.5)
            continue
        first = 1 if b[i] >= 0.5 else 0
        stack.append(fx + ((i, 1 - first),))
        stack.append(fx + ((i, first),))
    return stack, best_m, best_v, nodes, stopped


def _winit(game, shared_best, stop_flag):
    _W.update(o=LPBBOracle(game), shared=(shared_best, stop_flag), call=None)


def _ptask(call_id, gamma, c, fixings, slice_s, prune, stop):
    o = _W["o"]
    if _W["call"] != call_id:
        n, T = o.n, o.T
        a_g = np.asarray(gamma, float) * np.ones(T)
        c = np.asarray(c, float)
        o.h.changeColsCost(n + T, np.arange(n + T, dtype=np.int32), np.r_[-c, a_g])
        _W.update(call=call_id, a_g=a_g, c=c)
    stack, bm, bv, nodes, stopped = _dfs(o, _W["a_g"], _W["c"], list(fixings), None, -np.inf, prune, stop,
                                         until=time.perf_counter() + slice_s, shared=_W["shared"])
    return stack, bm, bv, nodes, stopped


class ParLPBBOracle(LPBBOracle):
    """LPBBOracle whose hard calls are spread over `workers` processes (see the module docstring). Call close() when done."""

    def __init__(self, game, workers=None, slice_seconds=30.0, warm_nodes=300, warm_seconds=20.0, hb_path=None, label="", hb_every=600.0, **kw):
        super().__init__(game, **kw)
        self.heartbeat = 0.0
        self.workers = int(workers or os.cpu_count() or 2)
        self.slice_seconds, self.warm_nodes, self.warm_seconds = slice_seconds, warm_nodes, warm_seconds
        self.hb_path, self.label, self.hb_every = hb_path, label, hb_every
        self._pool, self._ids, self._t_case = None, itertools.count(1), time.time()
        self.parallel_calls = 0

    def _get_pool(self):
        if self._pool is None:
            self._best = mp.Value("d", -1e300)
            self._stop = mp.Value("i", 0)
            self._pool = mp.Pool(self.workers, initializer=_winit, initargs=(self.game, self._best, self._stop))
        return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _beat(self, msg):
        line = f"[heartbeat {time.strftime('%d %b %H:%M')}] {self.label}, {(time.time() - self._t_case) / 60:.0f} min in this case, {msg}"
        print(line, flush=True)
        if self.hb_path:
            with open(self.hb_path, "a") as hf:
                hf.write(line + "\n")

    def maximize(self, gamma, c, start_mask=None):
        t0 = time.perf_counter()
        n, T, game = self.n, self.T, self.game
        a_g = np.asarray(gamma, float) * np.ones(T)
        c = np.asarray(c, float)
        self.h.changeColsCost(n + T, np.arange(n + T, dtype=np.int32), np.r_[-c, a_g])
        prune, stop = self.prune_rel * game.V, self.stop_rel * game.V
        best_m, best_v = None, -np.inf
        if start_mask is not None:
            m = np.asarray(start_mask, bool)
            if 0 < m.sum() < n:
                best_m, best_v = m.copy(), _group_value(game, a_g, c, m)
        stack, best_m, best_v, nodes, stopped = _dfs(self, a_g, c, [()], best_m, best_v, prune, stop,
                                                     until=time.perf_counter() + self.warm_seconds, node_cap=self.warm_nodes)
        if stack and not stopped:
            self.parallel_calls += 1
            pool = self._get_pool()
            cid = next(self._ids)
            self._stop.value = 0
            self._best.value = best_v if best_v > -np.inf else -1e300
            q: queue.Queue = queue.Queue()
            pending, inflight, last_beat = list(stack), 0, time.time()

            def drain():
                self._stop.value = 1
                while inflight_box[0]:
                    try:
                        q.get(timeout=120)
                    except queue.Empty:
                        break
                    inflight_box[0] -= 1
                self._stop.value = 0

            inflight_box = [0]
            try:
                while pending or inflight_box[0]:
                    while pending and inflight_box[0] < self.workers and not stopped:
                        pool.apply_async(_ptask, (cid, gamma, c, [pending.pop()], self.slice_seconds, prune, stop),
                                         callback=q.put, error_callback=q.put)
                        inflight_box[0] += 1
                    try:
                        res = q.get(timeout=5.0)
                    except queue.Empty:
                        res = None
                    now = time.perf_counter()
                    if res is not None:
                        inflight_box[0] -= 1
                        if isinstance(res, BaseException):
                            raise RuntimeError(f"worker error: {res!r}")
                        left, bm, bv, nd, st = res
                        nodes += nd
                        if bm is not None and bv > best_v:
                            best_m, best_v = bm, bv
                        if stopped or st or best_v > stop:
                            stopped = True
                            self._stop.value = 1
                            pending.clear()
                        else:
                            pending.extend(left)
                    if time.time() - last_beat >= self.hb_every:
                        last_beat = time.time()
                        self._beat(f"call {self.calls + 1}, {nodes} nodes, {len(pending)} open subtrees, {inflight_box[0]} busy workers, best {best_v:.3g}, {now - t0:.0f}s in this call")
                    if not stopped and (nodes > self.node_limit or now - t0 > self.time_limit):
                        raise RuntimeError("separation B&B limit reached")
                    if self.deadline is not None and time.perf_counter() > self.deadline:
                        raise RuntimeError("instance time limit reached")
            except BaseException:
                drain()
                raise
            self._stop.value = 0
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        self.nodes += nodes
        self.last_nodes = nodes
        return best_m, best_v, best_v
