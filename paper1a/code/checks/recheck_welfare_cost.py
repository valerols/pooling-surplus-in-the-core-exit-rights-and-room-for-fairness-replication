"""Independent check, 7 Nov 2026: Corollary 11 (cor:joint) theta0/n0 requirements and Proposition 5 (prop:welfare-cost) / Lemma 26 (lem:welfare-gap).
Deterministic except the random sampling below (master seed 20261107). Not a result of the paper."""
import math, random
import numpy as np

rng = random.Random(20261107)
nrng = np.random.default_rng(20261107)
S2P = math.sqrt(2 * math.pi)

def h(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / S2P

worst = 0.0
for tau in [0.01, 0.0625, 0.25, 1, 4, 25]:
    c0 = tau / (2 * S2P)
    for n in range(2, 400):
        pibar = (n - 1) * h(n, tau) - n * h(n - 1, tau)
        kap = 2 / (math.sqrt(1 + tau / (n - 1)) + math.sqrt(1 + tau / n))
        worst = max(worst, abs(pibar - c0 * kap) / (c0 * kap))
        assert kap <= 1
print("1. max rel diff Pibar vs c0*kappa_{n-1}:", worst)

for tau in [0.01, 0.0625, 0.25, 1, 4, 25]:
    beta = math.sqrt(1 + tau) - 1; a1 = math.sqrt((1 + tau) / (2 * math.pi))
    for n in range(max(1, math.ceil(tau / beta)), 2000):
        assert h(n, tau) / n >= beta / (2 * S2P) - 1e-15 and h(n, tau) / n <= a1
print("2. h(n)/n bounds OK")

us = np.concatenate([np.linspace(1e-6, 1, 200001), np.linspace(1, 1e4, 200001)])
g = us - 1 - np.log(us); lb = (us - 1) ** 2 / (2 * np.maximum(1, us) ** 2)
print("3. min g - lb:", float((g - lb).min()))

def Phi(x, w): return float(np.sum(w * np.log(x / w))) if np.all(x > 0) else -np.inf
viol_b = viol_a = 0; minU = np.inf
for _ in range(20000):
    n = int(nrng.integers(2, 12)); w = nrng.uniform(0.2, 5, n); V = float(nrng.uniform(0.5, 20))
    p = V * w / w.sum(); r = nrng.dirichlet(np.full(n, nrng.uniform(0.05, 5))) * V
    if r.min() <= 0: continue
    U = (r / p).max(); minU = min(minU, U); L = np.abs(p - r).sum()
    gap = Phi(p, w) - Phi(r, w)
    b1 = np.sum(w * (r / p - 1) ** 2) / (2 * U * U); b2 = w.min() * L * L / (2 * U * U * n * p.max() ** 2)
    if gap < b1 - 1e-9 * abs(gap) - 1e-12 or b1 < b2 - 1e-12: viol_b += 1
    M = r + nrng.exponential(1, n) * nrng.uniform(0, 3); Pi = float((M - r).sum())
    x = M - nrng.dirichlet(np.ones(n)) * float((M.sum() - V))
    if Phi(x, w) - Phi(r, w) > w.max() / r.min() * Pi + 1e-9: viol_a += 1
print("4. lem:welfare-gap violations (b),(a):", viol_b, viol_a, " min U_r seen:", minU)

def C_of(tau, om, m0):
    beta = math.sqrt(1 + tau) - 1; a1 = math.sqrt((1 + tau) / (2 * math.pi)); a2 = beta / (4 * S2P)
    U0 = om * (a1 + .5) / a2
    CA = 2 * tau * om ** 3 * U0 ** 2 * (a1 + .5) ** 2 / (S2P * a2 ** 3 * m0 ** 2)
    CB = 2 * tau * om ** 5 * (a1 + .5) ** 4 / (S2P * a2 ** 5 * m0 ** 2)
    num = om * tau / (S2P * a2)
    den = 1 * a2 ** 2 * m0 ** 2 / (2 * U0 ** 2 * om ** 2 * (a1 + .5) ** 2)
    return CA, CB, num / den
for tau, om, m0 in [(0.0625, 2, 0.3), (1, 3, 0.5), (4, 1.5, 0.1)]:
    CA, CB, Cd = C_of(tau, om, m0)
    print(f"5. tau={tau} om={om} m0={m0}: C two forms {CA:.6g} {CB:.6g}, direct {Cd:.6g}")

for tau in [0.01, 0.0625, 1, 25]:
    for m0 in [0.01, 0.3, 1.9]:
        beta = math.sqrt(1 + tau) - 1; a1 = math.sqrt((1 + tau) / (2 * math.pi)); a2 = beta / (4 * S2P)
        eta = min(1, beta / (2 * S2P), beta * m0 / (4 * S2P))
        assert beta / (2 * S2P) - eta / 2 >= a2 - 1e-15
        assert beta / (2 * S2P) - eta / 2 >= a2 - 1e-15
        assert beta * m0 / (2 * S2P) - eta >= a2 * m0 - 1e-15
print("5b. Step 1 bounds OK at eta = eta0")

fails = []
for k in range(200000):
    tau = 10 ** rng.uniform(-3, 2); m0 = rng.uniform(1e-3, 2); cst = 10 ** rng.uniform(-4, 2)
    beta = math.sqrt(1 + tau) - 1; c0 = tau / (2 * S2P); c = c0 / math.sqrt(1 + tau)
    CF, Cr, Cg, ng = [10 ** rng.uniform(-2, 4) for _ in range(4)]
    C3 = tau ** 2 / (beta ** 2 * m0)
    Ca = math.sqrt(3 / cst) + 2 * CF * (math.sqrt(3 / cst) + 1 / c)
    Cd = 2 * S2P * (1 + 2 * c0) / (beta * m0)
    Ce = math.sqrt(3 / cst) + 3 * Cd
    Cf = 4 * beta * (C3 + Cg) / tau
    th0 = max(1, 192 / cst, (16 * CF * (math.sqrt(3 / cst) + 1 / c)) ** 2, (16 * S2P / (beta * m0)) ** 2,
              (4 * Cd) ** 2, (4 * Ca) ** 2, 4 * Ce ** 2)
    n0 = max(ng, 2 * CF, 2 * Cr, tau / beta, 2 * tau / (beta * m0) + 1, 4 * Cd, 4 * Ca, 2 * Ce, Cf, 4 * beta * Cg / tau)
    n = math.ceil(n0); th = th0 * (1 + 1e-12); eta = th ** -0.5; dn = math.sqrt(3 / (cst * th)); y = eta + 1 / n
    Finf = CF / n
    eps = Finf * (dn + eta * n / c) / (1 - Finf)
    req = {
        "eta<=1": eta <= 1, "Finf<=1/2": Finf <= .5, "rinf>=1/2": 1 - Cr / n >= .5,
        "n>=tau/beta": n >= tau / beta, "delta<=1/8": dn <= 1 / 8 + 1e-12, "eps<=1/8": eps <= 1 / 8 + 1e-12,
        "neta/Lbar<=1/8": 2 * S2P * eta / (beta * m0) <= 1 / 8 + 1e-12,
        "Cd y<=1/2": Cd * y <= .5 + 1e-12, "Ca y<=1/2": Ca * y <= .5 + 1e-12, "Ce y<=1": Ce * y <= 1 + 1e-12,
        "Cf/n<=1": Cf / n <= 1 + 1e-12, "2Cr/n<=1": 2 * Cr / n <= 1 + 1e-12,
        "4sqrt2pi eta/(b m0)<=1": 4 * S2P * eta / (beta * m0) <= 1,
        "n>2tau/(b m0)": n > 2 * tau / (beta * m0), "n>=4bCg/tau": n >= 4 * beta * Cg / tau, "n>=ng": n >= ng,
        "delta+eps<=1": dn + eps <= 1,
        "Ca bound": dn + eps <= Ca * y + 1e-12,
        "Cd bound": (eta * n / 2 + dn * c0) / (beta * n * m0 / (4 * S2P)) <= Cd * y + 1e-12,
        "Ce bound": (1 + dn) / (1 - Cd * y) <= 1 + Ce * y + 1e-12,
    }
    bad = [k2 for k2, v in req.items() if not v]
    if bad: fails.append((tau, m0, cst, bad))
print("6. cor:joint requirement failures over 200000 draws:", len(fails), fails[:3])

Y = nrng.uniform(0, 1, (10 ** 6, 3)); print("7. product rule max excess:",
      float((np.prod(1 + Y, 1) - 1 - 3 * Y.sum(1)).max()))
