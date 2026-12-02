"""Recheck spot checks (23 Nov 2026) for Proposition 5 (prop:welfare-cost), deterministic identities and inequalities.
Master seed 20261123; weight vectors drawn with numpy default_rng(20261123).
Checks on each vector: summation-by-parts weight sum (Step 2); Theil bounds of Equation 64 (eq:wc-gap) (Step 4);
stability of xbar^b in the limit game for every b and its sum-identity (Step 3); constants c, C (Step 5)
from the bracket bounds with all inequalities at equality."""
import math, numpy as np
rng = np.random.default_rng(20261123)
def h(s, tau):
    return 0.0 if s == 0 else (s*math.sqrt(1+tau) - math.sqrt(s*s+s*tau))/math.sqrt(2*math.pi)
worst = dict(sbp=0.0, th_lo=1e9, th_hi=1e9, stab=1e9, sumid=0.0)
for rep in range(400):
    n = int(rng.integers(3, 60)); tau = float(rng.choice([1/16, 1.0, 4.0]))
    w = np.sort(rng.uniform(1.0, float(rng.uniform(1.2, 5.0)), n)); om = w[-1]/w[0]
    wb = w.mean(); u = w/wb; MAD = np.abs(u-1).mean(); Th = np.mean(u*np.log(u))
    sbp = sum((1-k/n)*(w[k]-w[k-1]) for k in range(1, n))
    worst['sbp'] = max(worst['sbp'], abs(sbp-(wb-w[0])))
    worst['th_lo'] = min(worst['th_lo'], Th - MAD**2/(2*om)); worst['th_hi'] = min(worst['th_hi'], math.log(om)-Th)
    hn = h(n, tau); vb = hn/n
    for b in range(1, n):
        pay = [h(b, tau)/b]*b + [(hn-h(b, tau))/(n-b)]*(n-b)
        cs = np.cumsum(pay)
        worst['stab'] = min(worst['stab'], min(cs[s-1]-h(s, tau) for s in range(1, n+1)))
        phib = b*vb - h(b, tau); c0 = tau/(2*math.sqrt(2*math.pi))
        kap = 2/(math.sqrt(1+tau/b)+math.sqrt(1+tau/n))
        y = np.array([-phib/b]*b + [phib/(n-b)]*(n-b))
        worst['sumid'] = max(worst['sumid'], abs(float(w@y) - c0*kap*(wb-w[:b].mean())))
print(worst)
for tau, om, M in [(1/16, 2.0, 1/3), (1.0, 3.0, 0.5)]:
    beta = math.sqrt(1+tau)-1
    Cup = 1.5*(tau/beta)*(4/3)*(1-1/om)/(M**2/(4*om)); Cpr = 8*tau*(om-1)/(beta*M**2)
    clo = (tau/(2*beta))*M/4/(2*math.log(om)); cpr = tau*M/(16*beta*math.log(om))
    print(tau, om, M, 'C', Cup, Cpr, 'c', clo, cpr)
