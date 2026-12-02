"""Independent check recheck of the one cell of a2_market.py with |z| > 3 (n = 10, tau = 1, A = B of 9 members), fresh seeds
default_rng([20261122, 95, chunk]), 16 x 10^6 markets. Output appended to a2b_recheck.txt."""
import math, numpy as np, mpmath as mp, os
mp.mp.dps = 25
n, tau, a = 10, 1.0, 9
v = 1 + mp.mpf(tau)/n; s2 = tau*a*(1 - mp.mpf(a)/n); u = n - a
R = lambda r: (s2 - r)*(s2 + r + 2*v*u*u)
ex = mp.quad(lambda r: (s2 - r)/mp.sqrt(R(r)), [-s2, s2])/(2*mp.pi)
h = lambda s: (s*math.sqrt(1 + tau) - math.sqrt(s*s + s*tau))/math.sqrt(2*math.pi)
ph = (n - a)*h(n)/n - h(n - a)
S = Q = F = FF = 0.0; M = 0
for ch in range(32):
    rng = np.random.default_rng([20261122, 95, ch]); m = 500000
    z = rng.standard_normal((m, 1)) + math.sqrt(tau)*rng.standard_normal((m, n))
    ZN = z.sum(1); f = np.maximum(np.sign(ZN)*z[:, :a].sum(1) - np.abs(ZN), 0)
    S += (f*f).sum(); Q += (f**4).sum(); F += f.sum(); FF += (f*f).sum(); M += m
m2 = S/M; se2 = math.sqrt((Q/M - m2*m2)/M); m1 = F/M; se1 = math.sqrt((FF/M - m1*m1)/M)
out = (f"n=10 tau=1 a=9, {M} markets: E f^2 Lemma 1 {float(ex):.5e}, simulated {m2:.5e} ({se2:.1e}), z={(m2-float(ex))/se2:.2f}; "
       f"phi {ph:.5e}, simulated {m1:.5e} ({se1:.1e}), z={(m1-ph)/se1:.2f}")
print(out); open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a2b_recheck.txt"), "w").write(out + "\n")
