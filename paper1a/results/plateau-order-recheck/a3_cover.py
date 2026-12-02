"""Independent check of a working note: the bounds against the exact cover deficit, computed independently.

Route N (normal limit): G^Q drawn from the covariance of Lemma 1, evaluated here by mpmath quadrature of the
note's integral (Lemma 1 itself is tested against simulated markets in a2_market.py), with E f = phi from (2.1).
Route M (markets): G_T^Q built from T simulated markets z_i = a + eps_i, with no use of Lemma 1; its mean cover
deficit is W_T(Q).
For every draw the cover minimum M_Q(g) = max{z(Q) : z(A) <= g(A) for all nonempty A in Q} is solved by HiGHS
(scipy.optimize.linprog) with all 2^q - 1 rows. Also per draw: the largest two-block gain (2.3) and the dual sum (2.4).
Bounds compared: Theorem A (3.26 sbar q^(5/4) and K(2, 2.95, q) sbar q^(5/4)), Theorem B(a), Theorem B(b) evaluated
by me (best band, exact binomial p, N = ceil(1/p), m_N by quadrature), Theorem B(d), Theorem D at the threshold T,
and the moment inequalities inside Proposition F.
Master seed 20261122; normal draws default_rng([20261122, 92, cell]); markets default_rng([20261122, 93, cell, v]).
Output: a3_cover.txt, a3_cover.json.
"""
import itertools, json, math, os, sys, time
import numpy as np
import mpmath as mp
from scipy.optimize import linprog
from scipy import integrate, special

MASTER = 20261122
HERE = os.path.dirname(os.path.abspath(__file__))
mp.mp.dps = 20
lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)

def h(s, tau):
    return (s*math.sqrt(1 + tau) - math.sqrt(s*s + s*tau))/math.sqrt(2*math.pi)
def phi(a, n, tau):
    eps = lambda s: (tau*tau/4)/(s + tau/2 + math.sqrt(s*s + s*tau))
    return (a*tau/(2*n) + (n - a)*eps(n)/n - eps(n - a))/math.sqrt(2*math.pi)

def lemma1(n, tau, a, b, c):
    tau = mp.mpf(tau); v = 1 + tau/n
    sa2 = tau*a*(1 - mp.mpf(a)/n); sb2 = tau*b*(1 - mp.mpf(b)/n)
    ua, ub = n - a, n - b; sAB = tau*(c - mp.mpf(a*b)/n); lo = -mp.sqrt(sa2*sb2)
    R = lambda r: sa2*sb2 - r*r + v*(ua*ua*sb2 - 2*r*ua*ub + ub*ub*sa2)
    if sAB - lo <= mp.mpf(10)**-15*tau*n:
        return 0.0
    return float(mp.re(mp.quad(lambda r: (sAB - r)/mp.sqrt(mp.re(R(r)) if mp.re(R(r)) > 0 else mp.mpf(10)**-40), [lo, sAB]))/(2*mp.pi))

def subsets(q):
    masks = list(range(1, 2**q))
    inc = np.array([[(m >> i) & 1 for i in range(q)] for m in masks], dtype=float)
    return masks, inc

def cov_matrix(n, tau, q):
    masks, inc = subsets(q)
    sizes = inc.sum(1).astype(int)
    table = {}
    m = len(masks); C = np.empty((m, m))
    for i in range(m):
        for j in range(i, m):
            a, b = sizes[i], sizes[j]; c = bin(masks[i] & masks[j]).count("1")
            key = (min(a, b), max(a, b), c)
            if key not in table:
                table[key] = lemma1(n, tau, key[0], key[1], c) - phi(key[0], n, tau)*phi(key[1], n, tau)
            C[i, j] = C[j, i] = table[key]
    return C, masks, inc, sizes

def cover_min(g, inc):
    q = inc.shape[1]
    r = linprog(-np.ones(q), A_ub=inc, b_ub=g, bounds=[(None, None)]*q, method="highs")
    assert r.status == 0, r.message
    return -r.fun

def two_block_max(g, masks, q):
    full = 2**q - 1; idx = {m: i for i, m in enumerate(masks)}
    gQ = g[idx[full]]; best = -np.inf
    for m in masks:
        if m != full:
            best = max(best, gQ - g[idx[m]] - g[idx[full ^ m]])
    return best

def dual_sum(g, masks, inc, sizes, q):
    full = 2**q - 1; gQ = g[masks.index(full)]
    r = g/sizes
    tot = 0.0
    for i in range(q):
        tot += gQ/q - r[inc[:, i] > 0].min()
    return tot

def mN(N):
    if N == 1:
        return 0.0
    f = lambda x: x*N*math.exp(-x*x/2)/math.sqrt(2*math.pi)*special.ndtr(x)**(N - 1)
    return integrate.quad(f, -12, 12, limit=400, points=[0, math.sqrt(2*math.log(N))])[0]

def thmB_eval(n, tau, q):
    """Theorem B(a) and B(b) as proved, my evaluation; odd q through q - 1 (Lemma 7). Units: absolute."""
    if q % 2 == 1:
        q -= 1
    a = q//2
    if a < 2:
        return 0.0, 0.0
    den = math.sqrt(2*(n - a)*(n - a + tau))
    gfun = lambda l: 1 - l**1.5 - (1 - l)**1.5
    c1 = a//2; c2 = a - c1
    Ba = (8/(3*math.pi))*tau**1.5*(a**1.5 - c1**1.5 - c2**1.5)/den
    pair = math.sqrt(Ba)/math.sqrt(2*math.pi)
    best = 0.0
    for lo in range(1, a):
        for hi in range(lo, a):
            p = (sum(math.comb(a, j) for j in range(0, lo)) + sum(math.comb(a, j) for j in range(hi + 1, a + 1)))/2**a
            N = math.ceil(1/p - 1e-12)
            if N < 2:
                continue
            d2 = (8/(3*math.pi))*tau**1.5*a**1.5*min(gfun(lo/a), gfun(hi/a))/den
            best = max(best, math.sqrt(d2/2)*mN(min(N, 10**8)))
    return pair, best

def Kc(c, lam0, q):
    gamma0 = 2/math.sqrt(math.e); mu = lam0**2/(2*c) - gamma0
    return lam0 + (c/(lam0*math.sqrt(q)))*math.exp(-mu*math.sqrt(q))*(1 + 2/(mu*math.sqrt(q)))

t0 = time.time()
rec = {"master_seed": MASTER, "normal": [], "markets": [], "propF": []}

say("Route N: exact cover deficit of the normal vector G^Q (covariance of Lemma 1 by my quadrature). Values in units "
    "tau^(3/4) n^(-1/2); se in brackets.")
say("| n | tau | q | draws | min eig | B(d) | B(a) | B(b) mine | two-block (se) | W (se) | dual sum (se) | A: K(2,2.95,q) | A: 3.26 | W/q^(5/4) | viol (2.3)/(2.4) |")
say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
cellsN = [(10, 1/16, 2, 2000), (10, 1/16, 3, 2000), (10, 1/16, 4, 2000), (10, 1/16, 6, 2000), (10, 1/16, 8, 1500),
          (20, 1/16, 4, 2000), (20, 1/16, 8, 1500), (20, 1/16, 10, 500),
          (12, 1.0, 4, 2000), (12, 1.0, 10, 500),
          (5, 4.0, 4, 2000), (7, 1/16, 6, 2000), (9, 1.9, 8, 1500), (9, 4.0, 4, 2000), (40, 0.25, 9, 800)]
for ci, (n, tau, q, D) in enumerate(cellsN):
    C, masks, inc, sizes = cov_matrix(n, tau, q)
    w, V = np.linalg.eigh(C)
    L = V*np.sqrt(np.clip(w, 0, None))
    rng = np.random.default_rng([MASTER, 92, ci])
    G = rng.standard_normal((D, len(masks))) @ L.T
    full = 2**q - 1; iQ = masks.index(full)
    W = np.empty(D); TB = np.empty(D); DS = np.empty(D); viol = 0
    for d in range(D):
        g = G[d]
        W[d] = g[iQ] - cover_min(g, inc)
        TB[d] = two_block_max(g, masks, q) if q >= 2 else 0
        DS[d] = dual_sum(g, masks, inc, sizes, q)
        if TB[d] > W[d] + 1e-9 or W[d] > DS[d] + 1e-9:
            viol += 1
    unit = tau**0.75/math.sqrt(n)
    sbar = math.sqrt(2/(3*math.pi*n))*tau**0.75
    pair, code = thmB_eval(n, tau, q)
    Bd = 0.015*q**1.25*unit if (tau <= 4 and q >= 4) else 0.0
    se = lambda x: x.std(ddof=1)/math.sqrt(len(x))
    row = dict(n=n, tau=tau, q=q, draws=D, min_eig=float(w.min()), Bd=Bd/unit, Ba=pair/unit, Bb=code/unit,
               two_block=TB.mean()/unit, two_block_se=se(TB)/unit, W=W.mean()/unit, W_se=se(W)/unit,
               dual=DS.mean()/unit, dual_se=se(DS)/unit, A_K=Kc(2, 2.95, q)*q**1.25*sbar/unit,
               A_326=3.26*q**1.25*sbar/unit, violations=viol, seed=[MASTER, 92, ci])
    rec["normal"].append(row)
    say(f"| {n} | {tau:g} | {q} | {D} | {w.min():.1e} | {row['Bd']:.3f} | {row['Ba']:.3f} | {row['Bb']:.3f} | "
        f"{row['two_block']:.3f} ({row['two_block_se']:.3f}) | {row['W']:.3f} ({row['W_se']:.3f}) | "
        f"{row['dual']:.3f} ({row['dual_se']:.3f}) | {row['A_K']:.2f} | {row['A_326']:.2f} | {row['W']/q**1.25:.3f} | {viol} |")
say(f"  (Route N took {time.time()-t0:.0f} s)")

say("Route M: W_T(Q) from simulated markets (no Lemma 1). Units tau^(3/4) n^(-1/2).")
say("| n | tau | q | T | ventures | what | W_T (se) | two-block (se) | bound | W_T/bound |")
say("|---|---|---|---|---|---|---|---|---|---|")
def W_T_markets(n, tau, q, T, V, cell):
    masks, inc = subsets(q)
    sizes = inc.sum(1).astype(int)
    ph = np.array([phi(s, n, tau) for s in sizes])
    full = 2**q - 1; iQ = masks.index(full)
    W = np.empty(V); TB = np.empty(V)
    for v_ in range(V):
        rng = np.random.default_rng([MASTER, 93, cell, v_])
        acc = np.zeros(len(masks)); done = 0
        while done < T:
            m = min(T - done, 20000)
            z = rng.standard_normal((m, 1)) + math.sqrt(tau)*rng.standard_normal((m, n))
            ZN = z.sum(1); sg = np.sign(ZN)[:, None]; aZN = np.abs(ZN)[:, None]
            ZA = z[:, :q] @ inc.T
            acc += np.maximum(sg*ZA - aZN, 0).sum(0)
            done += m
        g = math.sqrt(T)*(acc/T - ph)
        W[v_] = g[iQ] - cover_min(g, inc)
        TB[v_] = two_block_max(g, masks, q)
    return W, TB
cellsM = [
    (10, 1/16, 4, 4000, 400, "large T, compare route N"),
    (10, 1/16, 8, 4000, 300, "large T, compare route N"),
    (12, 1.0, 4, 4000, 400, "large T, compare route N"),
    (10, 1/16, 2, math.ceil(11.6*math.sqrt(1 + 1/160)*4*10*math.sqrt(2)), 400, "Theorem D at threshold"),
    (10, 1/16, 4, math.ceil(11.6*math.sqrt(1 + 1/160)*4*10*2), 400, "Theorem D at threshold"),
    (10, 1/16, 8, math.ceil(11.6*math.sqrt(1 + 1/160)*4*10*math.sqrt(8)), 300, "Theorem D at threshold"),
    (12, 1.0, 6, math.ceil(11.6*math.sqrt(1 + 1/12)*1*12*math.sqrt(6)), 300, "Theorem D at threshold"),
    (5, 4.0, 4, math.ceil(11.6*math.sqrt(1 + 4/5)*0.5*5*2), 400, "Theorem D at threshold"),
    (10, 1/16, 4, 1, 4000, "Prop F, T = 1"),
    (10, 1/16, 8, 20, 1000, "Prop F, T = 20"),
]
for cj, (n, tau, q, T, V, lab) in enumerate(cellsM):
    W, TB = W_T_markets(n, tau, q, T, V, cj)
    unit = tau**0.75/math.sqrt(n); sbar = math.sqrt(2/(3*math.pi*n))*tau**0.75
    if lab.startswith("Theorem D"):
        bound = 5.39*sbar*q**1.25
    elif lab.startswith("Prop F"):
        bound = 0.352*(q//4)*unit*(3 + 2984*n/(math.sqrt(tau)*T))**-0.5
    else:
        bound = 3.26*sbar*q**1.25
    se = lambda x: x.std(ddof=1)/math.sqrt(len(x))
    row = dict(n=n, tau=tau, q=q, T=T, ventures=V, what=lab, W_T=W.mean()/unit, W_T_se=se(W)/unit,
               two_block=TB.mean()/unit, two_block_se=se(TB)/unit, bound=bound/unit,
               seed=[MASTER, 93, cj, "venture"])
    rec["markets"].append(row)
    say(f"| {n} | {tau:g} | {q} | {T} | {V} | {lab} | {row['W_T']:.3f} ({row['W_T_se']:.3f}) | "
        f"{row['two_block']:.3f} ({row['two_block_se']:.3f}) | {row['bound']:.4f} | {row['W_T']/row['bound']:.3g} |")

say("Proposition F, one market: E D^2 (estimated) against x = 0.49723 tau^(3/2)/n, E D^4 against y = 737.54 tau^(5/2)/n,"
    " and E S^+ at T = 1, 4 against (x^(1/2)/2)(3 + y/(x^2 T))^(-1/2).")
for ck, (n, tau) in enumerate([(5, 4.0), (5, 1/16), (10, 1/16), (30, 1.0)]):
    m = 4_000_000; rng = np.random.default_rng([MASTER, 94, ck])
    z = rng.standard_normal((m, 1)) + math.sqrt(tau)*rng.standard_normal((m, n))
    ZN = z.sum(1); sg = np.sign(ZN); aZN = np.abs(ZN)
    f = lambda S: np.maximum(sg*z[:, S].sum(1) - aZN, 0)
    D = f([0, 1]) + f([2, 3]) - f([0, 2]) - f([1, 3])
    x = 0.49723*tau**1.5/n; y = 737.54*tau**2.5/n
    d2 = (D**2).mean(); d4 = (D**4).mean(); d4se = (D**4).std()/math.sqrt(m)
    S4 = D[: (m//4)*4].reshape(-1, 4).sum(1)/2.0
    sp1 = np.maximum(D, 0).mean(); sp4 = np.maximum(S4, 0).mean()
    b1 = (math.sqrt(x)/2)*(3 + y/(x*x*1))**-0.5; b4 = (math.sqrt(x)/2)*(3 + y/(x*x*4))**-0.5
    rec["propF"].append(dict(n=n, tau=tau, ED2=d2, x=x, ED4=d4, ED4_se=d4se, y=y, ESplus_T1=sp1, bound_T1=b1,
                             ESplus_T4=sp4, bound_T4=b4, seed=[MASTER, 94, ck]))
    say(f"  n={n} tau={tau:g}: E D^2 {d2:.3e} vs x {x:.3e} (ratio {d2/x:.3f}); E D^4 {d4:.3e} ({d4se:.1e}) vs y {y:.3e} "
        f"(ratio {d4/y:.2e}); E S^+ T=1 {sp1:.3e} vs {b1:.3e}; T=4 {sp4:.3e} vs {b4:.3e}")

say(f"Runtime {time.time()-t0:.0f} s; numpy {np.__version__}, scipy {__import__('scipy').__version__}, python {sys.version.split()[0]}")
rec["runtime_s"] = time.time() - t0
open(os.path.join(HERE, "a3_cover.txt"), "w").write("\n".join(lines) + "\n")
json.dump(rec, open(os.path.join(HERE, "a3_cover.json"), "w"), indent=1, default=float)
