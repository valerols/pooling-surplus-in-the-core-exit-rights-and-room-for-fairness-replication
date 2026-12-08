"""Recheck spot checks (23 Nov 2026) of Steps 1, 3, 6, 7, 10, 11 of the proof of Proposition 81 (prop:approach-plateau-order).
Master seed 20261123 (numpy default_rng). Step 1: closed form of E f1(A) f1(B) by quadrature against Monte Carlo
on the law of Lemma 172 (lem:pivot-market) (chi = |N(0, 1 + tau/n)|, eta centred normal with Var tau(1-1/n), Cov -tau/n).
Step 3: E f1(A)^2 <= s_star^2 a^{3/2} (1-a/n)^{1/2}/sigma_m, Cov(f1(A), f1(Q)) >= 0 (MC). Step 6(ii): N L/(1+L)^2 >= 2 pi
from N = 40, and mu_max_N bound (exact quadrature). Step 7(i): Sudakov-Fernique sanity (MC). Step 10: R(1) by
quadrature. Step 11: bracket 11.552, B(c_R, 4.9, 2), K_D, D, C_D."""
import math, numpy as np
from scipy import integrate, stats
rng = np.random.default_rng(20261123)

def closed(n, tau, a, b, c):
    sA2 = tau*a*(1-a/n); sB2 = tau*b*(1-b/n); sAB = tau*(c - a*b/n); sm2 = 1 + tau/n
    lo = -math.sqrt(sA2*sB2)
    R = lambda r: sA2*sB2 - r*r + sm2*((n-a)**2*sB2 - 2*r*(n-a)*(n-b) + (n-b)**2*sA2)
    val, err = integrate.quad(lambda r: (sAB - r)/math.sqrt(max(R(r), 1e-300)), lo, sAB, limit=200)
    return val/(2*math.pi)

def mc(n, tau, A, B, M=2_000_000):
    chi = np.abs(rng.normal(0, math.sqrt(1+tau/n), M))
    eps = rng.normal(0, math.sqrt(tau), (M, n)); eta = eps - eps.mean(1, keepdims=True)
    fA = np.maximum(eta[:, A].sum(1) - (n-len(A))*chi, 0); fB = np.maximum(eta[:, B].sum(1) - (n-len(B))*chi, 0)
    x = fA*fB
    return x.mean(), x.std()/math.sqrt(M), fA, fB

print('Step 1: closed form vs Monte Carlo (z = difference / MC standard error)')
for (n, tau, A, B) in [(6, 1.0, [0, 1], [1, 2, 3]), (8, 0.25, [0, 1, 2], [0, 1, 2]), (5, 4.0, [0], [1, 2]), (7, 1/16, [0, 1, 2], [3, 4, 5, 6])]:
    a, b, c = len(A), len(B), len(set(A) & set(B))
    cf = closed(n, tau, a, b, c); m, se, fA, fB = mc(n, tau, A, B)
    print(f'  n={n} tau={tau} a={a} b={b} c={c}: closed {cf:.6g} MC {m:.6g} se {se:.2g} z {(cf-m)/se:.2f}')
print('Step 3: E f^2 bound and Cov(f(A), f(Q)) >= 0')
for (n, tau, a, q) in [(6, 1.0, 2, 4), (10, 1/16, 3, 7), (9, 4.0, 1, 8)]:
    sstar2 = 2/(3*math.pi*n)*tau**1.5; sm = math.sqrt(1+tau/n)
    ef2 = closed(n, tau, a, a, a); bound = sstar2*a**1.5*(1-a/n)**0.5/sm
    _, _, fA, fQ = mc(n, tau, list(range(a)), list(range(q)), M=1_000_000)
    cov = np.cov(fA, fQ)[0, 1]; se = np.std((fA-fA.mean())*(fQ-fQ.mean()))/1000
    print(f'  n={n} tau={tau} a={a}: E f^2 {ef2:.5g} <= bound {bound:.5g}: {ef2 <= bound}; Cov(f(A),f(Q)) {cov:.4g} (se {se:.2g})')
print('Step 6(ii)')
L = math.log(40); print('  N=40: N L/(1+L)^2 =', 40*L/(1+L)**2, '>= 2 pi =', 2*math.pi)
for N in (40, 46, 100, 1000):
    mu = integrate.quad(lambda x: x*N*stats.norm.pdf(x)*stats.norm.cdf(x)**(N-1), -12, 12)[0]
    lb = (1-1/math.e)*math.sqrt(math.log(N)) - 1/math.sqrt(2*math.pi)
    print(f'  N={N}: mu_max {mu:.4f} >= {lb:.4f}: {mu >= lb}')
print('Step 7(i): Sudakov-Fernique, random covariances (E max X <= E max Y when increments dominate)')
viol = 0
for rep in range(50):
    N = 6; G = rng.normal(size=(N, N)); SY = G@G.T + np.eye(N)
    dY = np.array([[SY[i, i]+SY[j, j]-2*SY[i, j] for j in range(N)] for i in range(N)])
    dmin = min(dY[i, j] for i in range(N) for j in range(N) if i != j)
    Y = rng.multivariate_normal(np.zeros(N), SY, 400_000); X = rng.normal(0, math.sqrt(dmin/2), (400_000, N))
    d = Y.max(1).mean() - X.max(1).mean(); se = math.sqrt(Y.max(1).var()/4e5 + X.max(1).var()/4e5)
    viol += d < -3*se
print('  cases with E max Y - E max X below -3 se:', viol, 'of 50')
print('Step 10: R(1)')
gp3 = math.sqrt(2/math.pi)/1
num = integrate.quad(lambda x: (math.exp(x)-1-x-x*x/2)*stats.norm.pdf(x), 0, 40)[0]
print('  R(1) =', 6*num/gp3, '(paper 1.7912); E(g+)^3 =', integrate.quad(lambda x: x**3*stats.norm.pdf(x), 0, 40)[0], gp3)
print('Step 11')
R1 = 6*num/gp3; cR = (1+math.sqrt)**2; lam = 4.9; ce = 2/math.sqrt(math.e)
br = lam**2*(3*math.pi/2)/(R1*cR); mu = lam**2/(2*cR) - ce
B = lambda c, l, q: l + c/(l*math.sqrt(q))*math.exp(-(l*l/(2*c)-ce)*math.sqrt(q))*(1 + 2/((l*l/(2*c)-ce)*math.sqrt(q)))
print(f'  c_R {cR:.4f} (5.468) bracket {br:.4f} (11.552) mu {mu:.4f} (0.982) B(c_R,4.9,2) {B(cR, lam, 2):.4f} (5.3797)')
print(f'  decreasing in q: {all(B(cR, lam, q) >= B(cR, lam, q+1) for q in range(2, 2000))}')
KD = 5.39; print(f'  K_D (2/(3pi))^0.5 = {KD*math.sqrt(2/(3*math.pi)):.4f} < 2.49; K_D (4/3)^0.5 = {KD*math.sqrt(4/3):.4f} <= 6.23')
print(f'  threshold at tau=1/16: 11.6*4*sqrt(1+1/(16*3)) = {11.6*4*math.sqrt(1+1/48):.3f} (printed 47)')
print(f'  C_D(1/16) tau^-1/4 = {6.23/(0.5-1/64)*2:.3f} (macro plCDSixteen 25.8, not used in the text)')
