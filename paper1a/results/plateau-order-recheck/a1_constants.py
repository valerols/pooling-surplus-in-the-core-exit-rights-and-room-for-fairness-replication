"""Independent check of a working note: every explicit constant recomputed independently (mpmath, 40 digits).

No randomness. Written for the independent check; imports nothing from the note's scripts.
Output: a1_constants.txt next to this file.
"""
import math, sys, time, os
import mpmath as mp

mp.mp.dps = 40
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a1_constants.txt")
lines = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); lines.append(s)

t0 = time.time()
pi = mp.pi
Phi = lambda x: mp.ncdf(x)
phi0 = lambda x: mp.npdf(x)

def g(l):
    l = mp.mpf(l)
    return 1 - l**mp.mpf(1.5) - (1 - l)**mp.mpf(1.5)

sbar_unit = mp.sqrt(2/(3*pi))
gamma0 = 2/mp.sqrt(mp.e)
say("A1 gamma_0 = 2/sqrt(e) =", mp.nstr(gamma0, 8), "; 2 sqrt(gamma_0) =", mp.nstr(2*mp.sqrt(gamma0), 8),
    "; times sqrt(2/(3pi)) =", mp.nstr(2*mp.sqrt(gamma0)*sbar_unit, 8))

f = lambda r: mp.sqrt(r)*mp.log(mp.e/r)
rmax = mp.findroot(lambda r: mp.diff(f, r), 0.4)
say("A2 argmax of rho^(1/2) ln(e/rho):", mp.nstr(rmax, 10), "value", mp.nstr(f(rmax), 10))

worst = -1e9; arg = None
for q in range(2, 3001):
    for a in range(1, q):
        lhs = math.lgamma(q) - math.lgamma(a) - math.lgamma(q - a + 1)
        d = lhs - float(gamma0)*math.sqrt(q*a)
        if d > worst:
            worst, arg = d, (q, a)
say("A3 largest of log C(q-1,a-1) - gamma0 sqrt(qa), 2<=q<=3000:", round(worst, 4), "at", arg)

def K(c, lam0, q):
    c = mp.mpf(c); lam0 = mp.mpf(lam0); q = mp.mpf(q)
    mu = lam0**2/(2*c) - gamma0
    return lam0 + (c/(lam0*mp.sqrt(q)))*mp.exp(-mu*mp.sqrt(q))*(1 + 2/(mu*mp.sqrt(q)))

mu_A = mp.mpf(2.95)**2/4 - gamma0
say("A4 Theorem A: mu =", mp.nstr(mu_A, 8), "K(2,2.95,q) at q=2,3,4,10,100:",
    [mp.nstr(K(2, 2.95, q), 6) for q in (2, 3, 4, 10, 100)],
    "; 3.26 sqrt(2/(3pi)) =", mp.nstr(3.26*sbar_unit, 8))
mono = all(K(2, 2.95, q) >= K(2, 2.95, q+1) for q in range(2, 500))
say("   K(2,2.95,q) nonincreasing on 2..500:", mono)
worstLU = 0
for q in range(2, 400):
    mu = mu_A
    s = sum(mp.exp(-mu*mp.sqrt(q)*mp.sqrt(a))/mp.sqrt(a) for a in range(1, q))
    b = mp.exp(-mu*mp.sqrt(q))*(1 + 2/(mu*mp.sqrt(q)))
    worstLU = max(worstLU, float(s/b))
say("   largest ratio of the sum over a to its bound in Lemma U (q < 400):", round(worstLU, 6))

Eg3 = mp.sqrt(2/pi)
def Rnu(nu):
    nu = mp.mpf(nu)
    E = mp.mpf(1)/2 + mp.exp(nu**2/2)*Phi(nu) - 1 - nu/mp.sqrt(2*pi) - nu**2/4
    return 6*E/(nu**3*Eg3)
def Rnu_quad(nu):
    nu = mp.mpf(nu)
    I = mp.quad(lambda x: (mp.exp(nu*x) - 1 - nu*x - (nu*x)**2/2)*phi0(x), [0, mp.inf])
    return 6*I/(nu**3*Eg3)
R1 = Rnu(1)
say("A5 R(1) closed form", mp.nstr(R1, 10), "quadrature", mp.nstr(Rnu_quad(1), 10),
    "; R(0.01) =", mp.nstr(Rnu(0.01), 8), "R(2) =", mp.nstr(Rnu(2), 8))
cR = (1 + mp.sqrt)**2
mu_D = mp.mpf(4.9)**2/(2*cR) - gamma0
say("   c_R =", mp.nstr(cR, 8), "; mu_D =", mp.nstr(mu_D, 8), "; K(c_R,4.9,2) =", mp.nstr(K(cR, 4.9, 2), 8),
    "; 5.39 sqrt(2/(3pi)) =", mp.nstr(5.39*sbar_unit, 8))
thr = mp.mpf(4.9)**2*(3*pi/2)/(R1*cR)
say("   threshold bracket lambda0^2 (3pi/2)/(R c_R) =", mp.nstr(thr, 8))
monoD = all(K(cR, 4.9, q) >= K(cR, 4.9, q+1) for q in range(2, 500))
say("   K(c_R,4.9,q) nonincreasing on 2..500:", monoD)

def mN(N):
    N = mp.mpf(N)
    return mp.quad(lambda x: x*N*phi0(x)*Phi(x)**(N-1), [-mp.inf, -3, 0, 3, 6, mp.inf])
L40 = mp.log(40)
say("A6 Lemma 5(b): N L/(1+L)^2 at N=40:", mp.nstr(40*L40/(1+L40)**2, 8), "vs 2pi", mp.nstr(2*pi, 8))
rows = []
ok5 = True
for N in (40, 46, 50, 100, 1000, 10**4, 10**6):
    ex = mN(N)
    b = (1 - 1/mp.e)*mp.sqrt(mp.log(N)) - 1/mp.sqrt(2*pi)
    ok5 &= ex >= b
    rows.append(f"N={N}: m_N={mp.nstr(ex,6)} bound={mp.nstr(b,6)}")
say("   ", "; ".join(rows), "; all bounds below:", ok5)
okb = all(N*(1 - Phi(mp.sqrt(mp.log(N)))) >= 1 for N in range(40, 100001, 7))
say("   N(1 - Phi(sqrt(ln N))) >= 1 on 40..100000 (step 7):", okb)

c0 = 8/(3*pi*mp.sqrt(2))
say("A7 c0 =", mp.nstr(c0, 8), "g(1/3) =", mp.nstr(g(mp.mpf(1)/3), 8), "g(1/2-8^-1/2) =",
    mp.nstr(g(mp.mpf(1)/2 - 1/mp.sqrt(8)), 8))
cpair = mp.sqrt(c0*g(mp.mpf(1)/3))*2**(-mp.mpf(3)/4)/mp.sqrt(2*pi)
say("   pair constant =", mp.nstr(cpair, 8), "; /sqrt(34) =", mp.nstr(cpair/mp.sqrt(34), 8))
s8 = 1/mp.sqrt(8)
def code_const(q):
    q = mp.mpf(q)
    return mp.sqrt(c0*g(mp.mpf(1)/2 - s8)*2**(-mp.mpf(5)/2))*((1 - 1/mp.e)*mp.sqrt(q/8 - mp.log(2)) - 1/mp.sqrt(2*pi))/mp.sqrt(q)
say("   code constant at q=36:", mp.nstr(code_const(36), 8), "q=100:", mp.nstr(code_const(100), 6))
odd_small = cpair*mp.mpf(34)**0.75/mp.mpf(35)**1.25
say("   odd 5..35 constant:", mp.nstr(odd_small, 8), "; odd >=37:", mp.nstr(code_const(36)*(mp.mpf(36)/37)**1.25, 8))
def proof_bound(q):
    if q % 2 == 1:
        return proof_bound(q - 1)
    if q <= 34:
        return cpair*mp.mpf(q)**0.75
    return code_const(q)*mp.mpf(q)**1.25
mins = min((proof_bound(q)/mp.mpf(q)**1.25, q) for q in range(4, 3001))
say("   smallest proof_bound/q^(5/4) over 4..3000:", mp.nstr(mins[0], 8), "at q =", mins[1])
bad = 0
for q in range(36, 801, 2):
    a = q//2
    lo = math.ceil(a/2 - float(s8)*a); hi = math.floor(a/2 + float(s8)*a)
    p = sum(math.comb(a, j) for j in range(0, lo)) + sum(math.comb(a, j) for j in range(hi+1, a+1))
    p = mp.mpf(p)/mp.mpf(2)**a
    N = int(mp.ceil(mp.exp(mp.mpf(q)/8)/2))
    if not (lo >= 1 and hi <= a-1 and N >= 46 and N <= mp.ceil(1/p) and p <= 2*mp.exp(-mp.mpf(q)/8)):
        bad += 1
say("   even q in 36..800: violations of lo>=1, hi<=a-1, N>=46, N<=ceil(1/p), p<=2e^(-q/8):", bad)
h = lambda s: s*mp.sqrt(c0*2**(-mp.mpf(3)/2)*g(mp.mpf(1)/2 - s))
grid = [mp.mpf(i)/100000 for i in range(30000, 42000)]
smax = max(grid, key=h)
say("A8 sup_s s sqrt(c0 2^(-3/2) g(1/2-s)) =", mp.nstr(h(smax), 8), "at s =", mp.nstr(smax, 6))

say("A9 sqrt(2/(3pi)) sqrt(2pi) =", mp.nstr(sbar_unit*mp.sqrt(2*pi), 10), "sqrt(4/3) =", mp.nstr(mp.sqrt(mp.mpf(4)/3), 10))
say("   3.26 sqrt(4/3) =", mp.nstr(3.26*mp.sqrt(mp.mpf(4)/3), 8), "; 0.015 sqrt(2pi) =", mp.nstr(0.015*mp.sqrt(2*pi), 8),
    "; 0.01559 sqrt(2pi) =", mp.nstr(mp.mpf('0.01559')*mp.sqrt(2*pi), 8),
    "; 5.39 sqrt(4/3) =", mp.nstr(5.39*mp.sqrt(mp.mpf(4)/3), 8), "; 0.352 sqrt(2pi) =", mp.nstr(0.352*mp.sqrt(2*pi), 8))
tau = mp.mpf(1)/16
Cup = 3.26*mp.sqrt(mp.mpf(4)/3)/(mp.mpf(1)/2 - tau/4)
Clo = 0.015*mp.sqrt(2*pi)/(mp.mpf(1)/2 + tau/8)
CD = 5.39*mp.sqrt(mp.mpf(4)/3)/(mp.mpf(1)/2 - tau/4)
say("   at tau=1/16: C_up tau^-1/4 =", mp.nstr(Cup*tau**-0.25, 6), "; C_lo tau^-1/4 (1/2)^(9/4) =",
    mp.nstr(Clo*tau**-0.25*mp.mpf(0.5)**2.25, 6), "; C_D tau^-1/4 =", mp.nstr(CD*tau**-0.25, 6),
    "; theta_0 at n=3:", mp.nstr(11.6*mp.sqrt(1 + tau/3)/mp.sqrt(tau), 6))
say("   ratio closed-form bracket at k=n/2:", mp.nstr(Cup*tau**-0.25/(Clo*tau**-0.25*mp.mpf(0.5)**2.25), 6))
x = c0*(2**mp.mpf(1.5) - 2)
Eg5 = mp.quad(lambda t: t**5*phi0(t), [0, mp.inf])
e4 = 8*2**mp.mpf(2.5)/(5*pi)
y = 256*e4
say("A10 Prop F: x =", mp.nstr(x, 8), "E(g+)^5 =", mp.nstr(Eg5, 8), "4 sqrt(2/pi) =", mp.nstr(4*mp.sqrt(2/pi), 8),
    "8 2^(5/2)/(5pi) =", mp.nstr(e4, 8), "y/x^2 =", mp.nstr(y/x**2, 8), "sqrt(x)/2 =", mp.nstr(mp.sqrt(x)/2, 8))
say("   power mean: (y1+..+y4)^4 <= 4^3 (y1^4+..+y4^4): constant 64 (Holder)")

for q in (4, 5, 6, 20):
    A = 3.26*sbar_unit*mp.mpf(q)**1.25
    P6 = 2*sbar_unit*q*mp.sqrt(2*(q-1)*mp.log(2))
    say(f"A11 q={q}: Theorem A (3.26) {mp.nstr(A,5)}  Prop 6 {mp.nstr(P6,5)}")

say("Runtime", round(time.time() - t0, 1), "s; mpmath", mp.__version__, "; python", sys.version.split()[0])
open(OUT, "w").write("\n".join(lines) + "\n")
