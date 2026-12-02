"""Independent check of a working note: my own evaluation of the bounds that enter the note's tables (Sections 4, 6,
7.2, 7.4 Part 1, Part 4), written without the note's code. No randomness.

- Theorem A implicit: q * int_0^inf min{1, sum_a C(q-1, a-1) exp(-u^2/(2 sbar_a^2))} du (remark after Theorem A).
- Theorem B evaluated: max of B(a) and of B(b) over bands with the exact binomial p, N = ceil(1/p), and m_N replaced
  by the bound of Lemma 5(a) maximised over u (the note's description), and also with m_N by quadrature. Bands: all
  bands for a <= 40, symmetric bands [lo, a - lo] above (so my value can only be below the best over all bands).
- The plateau formula of Theorem C(a) for weights {1, 2}, k = floor(n/2), tau = 1/16, with W replaced by each bound.
- chi, psi, A_k(2 - F_inf), the drift coefficient, the fit of Part 4 redone from the printed means.
Output: a4_tables.txt.
"""
import math, os, sys, time
import numpy as np
from scipy import integrate, special, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)
t0 = time.time()

def eps(s, tau):
    return (tau*tau/4)/(s + tau/2 + math.sqrt(s*s + s*tau))
def phi(a, n, tau):
    return (a*tau/(2*n) + (n - a)*eps(n, tau)/n - eps(n - a, tau))/math.sqrt(2*math.pi)
def h(s, tau):
    return (s*math.sqrt(1 + tau) - math.sqrt(s*s + s*tau))/math.sqrt(2*math.pi)
def sbar(n, tau):
    return math.sqrt(2/(3*math.pi*n))*tau**0.75
def gfun(l):
    return 1 - l**1.5 - (1 - l)**1.5

def W_upper_implicit(q, n, tau):
    if q < 2:
        return 0.0
    s2 = sbar(n, tau)**2
    a = np.arange(1, q)
    var = s2*(a**-0.5*np.sqrt(1 - a/n) + q**-0.5*math.sqrt(1 - q/n))
    logC = special.gammaln(q) - special.gammaln(a) - special.gammaln(q - a + 1)
    def f(u):
        x = logC - u*u/(2*var)
        return min(1.0, float(np.exp(special.logsumexp(x))))
    lo, hi = 0.0, 1.0
    while f(hi) >= 1.0:
        hi *= 2
    L = lambda u: float(special.logsumexp(logC - u*u/(2*var)))
    u1 = optimize.brentq(L, 0.0, hi) if L(0.0) > 0 else 0.0
    tail = integrate.quad(f, u1, u1 + 50*math.sqrt(var.max()), limit=400)[0]
    return q*(u1 + tail)

def log_binom_tail(a, lo, hi):
    """Log of P(Bin(a, 1/2) outside [lo, hi])."""
    js = np.r_[np.arange(0, lo), np.arange(hi + 1, a + 1)]
    lc = special.gammaln(a + 1) - special.gammaln(js + 1) - special.gammaln(a - js + 1)
    return float(special.logsumexp(lc)) - a*math.log(2)

def mN_lemma5a(logN):
    def val(u):
        lQ = float(special.log_ndtr(-u))
        Q = math.exp(lQ)
        lm = lQ if Q < 1e-12 else math.log(-math.log1p(-Q))
        x = logN + lm
        return u*(-math.expm1(-math.exp(x))) if x < 700 else u
    us = np.linspace(0.0, math.sqrt(2*logN) + 3, 400)
    best = max(us, key=val)
    r = optimize.minimize_scalar(lambda u: -val(u), bounds=(max(0, best - 0.1), best + 0.1), method="bounded")
    return max(val(best), -r.fun) - 1/math.sqrt(2*math.pi)

def W_lower_eval(q, n, tau, all_bands_up_to=40):
    if q % 2 == 1:
        q -= 1
    a = q//2
    if a < 2:
        return 0.0
    den = math.sqrt(2*(n - a)*(n - a + tau))
    c1 = a//2; c2 = a - c1
    pair = math.sqrt((8/(3*math.pi))*tau**1.5*(a**1.5 - c1**1.5 - c2**1.5)/den)/math.sqrt(2*math.pi)
    best = pair
    bands = [(lo, hi) for lo in range(1, a) for hi in range(lo, a)] if a <= all_bands_up_to else \
            [(lo, a - lo) for lo in range(1, a//2 + 1)]
    for lo, hi in bands:
        lp = log_binom_tail(a, lo, hi)
        logN = math.log(math.ceil(math.exp(-lp) - 1e-9)) if -lp < 600 else -lp
        if logN < math.log(2) - 1e-12:
            continue
        d2 = (8/(3*math.pi))*tau**1.5*a**1.5*min(gfun(lo/a), gfun(hi/a))/den
        best = max(best, math.sqrt(d2/2)*mN_lemma5a(logN))
    return best

def profile(n, k, tau, wh=2.0, wl=1.0):
    l = n - k; Wsum = k*wh + l*wl
    dh = h(n, tau)*(wh/Wsum - 1/n)
    p1 = phi(1, n, tau); Pi = n*p1
    if not dh > p1:
        return None
    dH = k*dh; chi = phi(l, n, tau)/dH; psi = phi(k, n, tau)/dH
    Ak = 1/(Pi*(1 + chi)); omF = (1 - psi)/(1 + chi)
    Lbar = h(n, tau)*sum(abs(w/Wsum - 1/n) for w in [wh]*k + [wl]*l)
    Ak_direct = Lbar/(2*Pi*(dH + phi(l, n, tau)))
    Finf = (phi(l, n, tau) + phi(k, n, tau))/(dH + phi(l, n, tau))
    return dict(chi=chi, psi=psi, Ak=Ak, omF=omF, Pi=Pi, l=l, Ak_direct=Ak_direct, omF_direct=1 - Finf)

tau = 1/16
say("Section 7.2 columns, my evaluation (units tau^(3/4) n^(-1/2)): Theorem B evaluated (Lemma 5(a)) | with m_N by quadrature not done here | Theorem A implicit")
for (n, tt, q) in [(10, tau, 2), (10, tau, 3), (10, tau, 4), (10, tau, 5), (10, tau, 6), (10, tau, 8), (20, tau, 4), (20, tau, 6),
                   (20, tau, 8), (20, tau, 10), (20, tau, 12), (40, tau, 4), (40, tau, 8), (40, tau, 12), (12, 1.0, 4), (12, 1.0, 6), (12, 1.0, 10)]:
    u = tt**0.75/math.sqrt(n)
    say(f"  n={n} tau={tt:g} q={q}: B evaluated {W_lower_eval(q, n, tt)/u:.3f}; A implicit {W_upper_implicit(q, n, tt)/u:.2f}; "
        f"A explicit {3.26*sbar(n, tt)*q**1.25/u:.2f}")
vals = []
for q in (4, 6, 10, 20, 50, 100, 300, 1000):
    n = 2*q; u = tau**0.75/math.sqrt(n)
    vals.append((q, W_upper_implicit(q, n, tau)/u/q**1.25))
say("Theorem A implicit / q^(5/4) at n = 2q:", ", ".join(f"q={q}: {v:.3f}" for q, v in vals))
vals = []
for q in (20, 40, 100, 300, 1000):
    n = 2*q; u = tau**0.75/math.sqrt(n)
    vals.append((q, W_lower_eval(q, n, tau)/u/q**1.25))
say("Theorem B evaluated / q^(5/4) at n = 2q:", ", ".join(f"q={q}: {v:.4f}" for q, v in vals))

say("Section 7.4 Part 1 (weights {1, 2}, k = floor(n/2), tau = 1/16): C(c) closed | B eval in C(a) | A implicit in C(a) | A explicit in C(a) | C(b) closed | the study bound")
for n in (10, 15, 20, 25, 30, 40, 100, 400, 1000, 10000):
    k = n//2; P = profile(n, k, tau); l = n - k
    Clo = 0.015*math.sqrt(2*math.pi)/(0.5 + tau/8); Cup = 3.26*math.sqrt(4/3)/(0.5 - tau/4)
    cc = Clo*tau**-0.25*(k/n)**2.25*n**0.75; cb = Cup*tau**-0.25*n**0.75
    def m0(W):
        return P["Ak"]*(P["omF"]*W(l) + W(k))
    Bv = m0(lambda q: W_lower_eval(q, n, tau) if q >= 4 else 0.0)
    Ai = m0(lambda q: W_upper_implicit(q, n, tau))
    Ae = m0(lambda q: 3.26*sbar(n, tau)*q**1.25 if q >= 2 else 0.0)
    r5 = 5.61*tau**-0.25*n
    say(f"  n={n}: {cc:.2f} | {Bv:.2f} | {Ai:.1f} | {Ae:.1f} | {cb:.0f} | {r5:.0f}   (/n^(3/4): {cc/n**0.75:.3f} | {Bv/n**0.75:.2f} | {Ai/n**0.75:.2f} | {Ae/n**0.75:.2f} | {cb/n**0.75:.1f})")

mx = {}
worst_id = 0
for n in (10, 15, 20, 25, 30, 40):
    ks = []
    for k in range(1, n):
        P = profile(n, k, tau)
        if P is None:
            continue
        ks.append(k)
        worst_id = max(worst_id, abs(P["Ak"] - P["Ak_direct"])/P["Ak"], abs(P["omF"] - P["omF_direct"])/P["omF"])
        mx[n] = (max(mx.get(n, (0, 0))[0], P["chi"]), max(mx.get(n, (0, 0))[1], P["psi"]))
    say(f"  n={n}: (S) holds for k = {min(ks)} to {max(ks)} (of 1..{n-1}); largest chi {mx[n][0]:.3f}, largest psi {mx[n][1]:.3f}")
say(f"  identity of Theorem C(a) (A_k and 1 - F_inf) against the definitions: largest relative difference {worst_id:.1e}")
for n in (10, 40):
    k = n//2; P = profile(n, k, tau); l = n - k
    G = lambda q: q*phi(1, n, tau) - phi(q, n, tau)
    drift = P["Ak"]*(P["omF"]*G(l) + G(k))
    say(f"  n={n}, k={k}: chi {P['chi']:.3f}, psi {P['psi']:.3f}, A_k(2 - F_inf) = A_k(1 + (1 - F_inf)) {P['Ak']*(1 + P['omF']):.1f}, "
        f"drift A_k[(1-F)G_l + G_k] {drift:.3e}, bound tau(1/k+1/l)/(4-2tau) {tau*(1/k + 1/l)/(4 - 2*tau):.3e}")
    if n == 10:
        say(f"     T_1 with the plateau 4.10: {(4.10/drift)**2:.3e}")
say(f"  exponent of A_k(2 - F) between n = 10 and 40: "
    f"{math.log(profile(40,20,tau)['Ak']*(1+profile(40,20,tau)['omF'])/(profile(10,5,tau)['Ak']*(1+profile(10,5,tau)['omF'])))/math.log(4):.3f}")

q = np.array([4, 6, 8, 10, 12, 14, 16, 18, 20.]); w = np.array([0.84, 1.66, 2.53, 3.89, 4.89, 5.90, 7.47, 9.03, 10.34])
se = np.array([0.06, 0.08, 0.11, 0.14, 0.16, 0.23, 0.35, 0.40, 0.77])
X = np.c_[q**1.25, -q]; Wt = 1/se**2
A = X.T @ (X*Wt[:, None]); bvec = X.T @ (w*Wt); coef = np.linalg.solve(A, bvec); cov = np.linalg.inv(A)
chi2 = float((((w - X @ coef)/se)**2).sum())
say(f"Part 4 fit from the printed means: c = {coef[0]:.3f} ({math.sqrt(cov[0,0]):.3f}), b = {coef[1]:.3f} ({math.sqrt(cov[1,1]):.3f}), chi2 = {chi2:.2f} on 7 df")
le = lambda qq: (1.25*coef[0]*qq**0.25 - coef[1])/(coef[0]*qq**0.25 - coef[1])
say("  local exponents at q = 5, 10, 20, 50, 500:", ", ".join(f"{le(x):.2f}" for x in (5, 10, 20, 50, 500)))
say(f"Runtime {time.time()-t0:.0f} s; numpy {np.__version__}, python {sys.version.split()[0]}")
open(os.path.join(HERE, "a4_tables.txt"), "w").write("\n".join(lines) + "\n")
