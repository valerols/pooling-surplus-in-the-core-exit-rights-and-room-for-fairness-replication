r"""nbfast.py: exact separation by full enumeration of the 2^n group values (replaces the separation MIP for n <= 25).

In needs_budget the separation weights are always a * g with a = beta (core family) or a = 1 (mix family), so
v(S) = sum_t g_t min(pos_S,t, neg_S,t) is the same in every round of one instance. TableOracle builds the table of all
2^n values once and each separation is an argmax of a v(S) - c(S) over the table. Same interface as nbcore.ExactOracle.
Accuracy: for n > 22 the table is float32 (error about 3e-7 relative); the near-ties of the float32 maximum are re-ranked in
float64, so the returned group and value are the float64 ones. Single threaded (numpy BLAS threads must be 1 in a worker).
Memory: about 1 GB per worker at n = 25.
"""
import time

import numpy as np


def value_table(game, dtype, lo_bits=10):
    n = game.n
    P, N, g = game.pos.astype(dtype), game.neg.astype(dtype), game.g.astype(dtype)
    L = min(lo_bits, n)
    H = n - L
    lo = ((np.arange(1 << L)[:, None] >> np.arange(L)) & 1).astype(dtype)
    LP, LN = lo @ P[:L], lo @ N[:L]
    out = np.empty(1 << n, dtype=dtype)
    for h in range(1 << H):
        hb = ((h >> np.arange(H)) & 1).astype(dtype)
        out[h << L:(h + 1) << L] = np.minimum(LP + hb @ P[L:], LN + hb @ N[L:]) @ g
    return out


class TableOracle:
    def __init__(self, game, lo_bits=10, f32_above=22, max_ties=20000):
        self.game, self.n, self.T = game, game.n, game.T
        self.f32 = game.n > f32_above
        t = time.perf_counter()
        self.tab = value_table(game, np.float32 if self.f32 else np.float64, lo_bits)
        self.build = time.perf_counter() - t
        self.L = min(lo_bits, self.n)
        self.H = self.n - self.L
        self.lo = ((np.arange(1 << self.L)[:, None] >> np.arange(self.L)) & 1).astype(float)
        self.hi = ((np.arange(1 << self.H)[:, None] >> np.arange(self.H)) & 1).astype(float)
        self.max_ties = max_ties
        self.calls, self.seconds = 0, 0.0

    def maximize(self, gamma, c, start_mask=None):
        t0 = time.perf_counter()
        g, n = self.game.g, self.n
        gam = np.asarray(gamma, float) * np.ones(self.T)
        a = gam[0] / g[0]
        if not np.allclose(gam, a * g, rtol=1e-12, atol=0):
            raise ValueError("TableOracle needs separation weights proportional to g")
        c = np.asarray(c, float)
        cs = (self.hi @ c[self.L:])[:, None] + (self.lo @ c[:self.L])[None, :]
        obj = (a * self.tab.reshape(1 << self.H, 1 << self.L) - cs).ravel()
        obj[0] = obj[-1] = -np.inf
        k = int(np.argmax(obj))
        if self.f32:
            kk = min(self.max_ties, len(obj) - 1)
            cand = np.argpartition(obj, -kk)[-kk:]
            cand = cand[obj[cand] >= obj[k] - 1e-5 * (abs(obj[k]) + self.game.V)]
            best = -np.inf
            for q in cand:
                m = ((int(q) >> np.arange(n)) & 1).astype(bool)
                val = a * self.game.value(m) - c[m].sum()
                if val > best:
                    best, k = val, int(q)
        mask = ((k >> np.arange(n)) & 1).astype(bool)
        val = float(a * self.game.value(mask) - c[mask].sum())
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return mask, val, val
