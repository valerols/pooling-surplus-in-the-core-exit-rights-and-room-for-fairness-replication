"""Independent check of a working note, check 3: Corollary 2(e) and the values of b(n).

Written by the independent checker; imports only recheck_structure.h.

(1) Weights {1,2}, k heavy members.  The boundary case of Corollary 2(b) is p(H) = h(n) - h(n-k), that is,
        d(n,k,tau) := h(n-k)/(n-k) - h(n)/(n+k) = 0        (1 <= k <= n-1).
    d < 0 means that the light members get more than they are worth together (the target is inside that constraint,
    F_inf = 1 if no other cut binds); d > 0 means p(H) > h(n) - h(n-k), so F_inf < 1.
    The script prints, for tau = 1/16 and n = 2..40, the smallest |d|/h(n) over k (in double precision and again with
    50 digits by mpmath if it is installed), and scans tau over a grid of 2,001 values from 1e-4 to 1e4 for a change
    of sign of d in tau at fixed (n, k), n = 2..60.
    The independent checker's proof (in the independent check note) says d < 0 for k = n-1 and k = n-2 at every tau; the scan tests it.
(2) s_n = sd(xi_1 - m(N)/n) by Monte Carlo, 4e6 markets, seed default_rng([20261117, n, 625, 7]), tau = 1/16, and
    b(n) = -2^(1-n) n s_n/(sqrt(2 pi) Pibar_n) at n = 4, 5, 6, 10, 15, 20, 25, to compare with the note's Section 8.
"""
import math, json
import numpy as np
from recheck_structure import h
MASTER = 20261117

def d(n, k, tau): return h(n - k, tau) / (n - k) - h(n, tau) / (n + k)

lines = []; out = {}
tau = 1 / 16
try:
    import mpmath as mp
    mp.mp.dps = 50
    def hm(s, t): return (s * mp.sqrt(1 + t) - mp.sqrt(s * s + s * t)) / mp.sqrt(2 * mp.pi)
except ImportError:
    mp = None
worst = (1e9, None)
for n in range(2, 41):
    best = min((abs(d(n, k, tau)) / h(n, tau), k) for k in range(1, n))
    if mp:
        t = mp.mpf(1) / 16
        bm = min((abs(hm(n - k, t) / (n - k) - hm(n, t) / (n + k)) / hm(n, t), k) for k in range(1, n))
        assert abs(float(bm[0]) - best[0]) < 1e-9 * max(1, best[0]) + 1e-12
    if best[0] < worst[0]: worst = (best[0], (n, best[1]))
    if n in (2, 3, 4, 5, 6, 10, 15, 20, 25, 30, 40):
        lines.append(f"tau=1/16 n={n}: smallest |d|/h(n) = {best[0]:.3e} at k = {best[1]} (n-k = {n - best[1]})")
lines.append(f"tau=1/16, n=2..40: overall smallest |d|/h(n) = {worst[0]:.3e} at (n,k) = {worst[1]}; mpmath cross-check: {'yes' if mp else 'not installed'}")
out["min_margin_tau_1_16"] = worst[0]
taus = np.exp(np.linspace(math.log(1e-4), math.log(1e4), 2001))
changes = []; signs_ok = True
for n in range(2, 61):
    for k in range(1, n):
        s = np.sign([d(n, k, t) for t in taus])
        if k >= n - 2 and n - k >= 1 and not (n == 2):
            if k == n - 1 or (k == n - 2 and n >= 3):
                signs_ok &= bool(np.all(s < 0))
        if np.any(s[1:] != s[:-1]):
            i = int(np.argmax(s[1:] != s[:-1]))
            changes.append((n, k, float(taus[i]), float(taus[i + 1])))
lines.append(f"scan n=2..60, 2001 values of tau in [1e-4, 1e4]: d < 0 for every k = n-1 and k = n-2: {signs_ok}")
lines.append(f"pairs (n,k) where d changes sign in tau (a boundary profile exists at some tau): {len(changes)}")
for c in changes[:12]: lines.append(f"   n={c[0]} k={c[1]} between tau={c[2]:.5g} and {c[3]:.5g}")
out["sign_changes"] = changes
for n in (4, 5, 6, 10, 15, 20, 25):
    rng = np.random.default_rng([MASTER, n, 625, 7])
    M = 4_000_000
    z = rng.standard_normal((M, 1)) + 0.25 * rng.standard_normal((M, n))
    Zp = np.maximum(z, 0).sum(1); Zm = np.maximum(-z, 0).sum(1)
    xi1 = np.where(Zp < Zm, np.maximum(z[:, 0], 0), np.maximum(-z[:, 0], 0))
    s_n = float(np.std(xi1 - np.minimum(Zp, Zm) / n))
    Pibar = (n - 1) * h(n, tau) - n * h(n - 1, tau)
    eq = n * s_n / (math.sqrt(2 * math.pi) * Pibar)
    lines.append(f"tau=1/16 n={n}: s_n = {s_n:.4f}, Pibar = {Pibar:.5f}, equal-weight coefficient n s_n/(sqrt(2pi) Pibar) = {eq:.2f}, b(n) = {-2 ** (1 - n) * eq:.3e}")
    out[f"b_{n}"] = -2 ** (1 - n) * eq
open("boundary_recheck.txt", "w").write("\n".join(lines) + "\n"); open("boundary_recheck.json", "w").write(json.dumps(out, indent=1))
print("\n".join(lines))
