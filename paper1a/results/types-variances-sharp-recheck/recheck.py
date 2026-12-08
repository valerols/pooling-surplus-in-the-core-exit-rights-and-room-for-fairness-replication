"""Independent recheck for the independent check of a working note (recheckor's own code).

R1  Corollary A / V4: location of inf_r I_Lambda(r)/J_psi(r) and theta_var/theta_low(s0), two-point laws and others.
R2  Lemma VO: exact mgf of Y = sum l_i u_i u'_i (enumeration) against both bounds.
Index  Lemma P1: skew coefficients T_3, a_21, a_12 of cut frames (exact rationals for even n, 50 digits for odd n).
R4  Facts (F2): I_n(r) between r^2/(2m) and min{I(r), r^2/(2m) + l_max^4 r^4/2} (the last for r < tanh(l_min/l_max)).
R5  Claim A3(b): the constant 2/eta against the worst case of the proof's own inequality.
Master seed: SeedSequence([2026, 12, 2, 41]). Floating point; nothing is certified.
Usage: python recheck.py <out.json>
"""
import itertools, json, math, sys
import numpy as np
from scipy import integrate, optimize, stats
import mpmath as mp
from fractions import Fraction as Fr

SEED = [2026, 12, 2, 41]
rng = np.random.default_rng(np.random.SeedSequence(SEED))
out = {"master_seed": SEED}

phi = stats.norm.pdf
Phi = stats.norm.cdf


def P(k):
    return 2 * Phi(k) - 1


def P2(k, r):
    if r >= 1:
        return P(k)
    s = math.sqrt(1 - r * r)
    f = lambda x: phi(x) * (Phi((k - r * x) / s) - Phi((-k - r * x) / s))
    return integrate.quad(f, -k, k, epsabs=1e-14, epsrel=1e-12)[0]


def J_psi(r):
    f = lambda k: math.log(P2(k, r) / P(k) ** 2)
    a = integrate.quad(f, 0, 1, limit=200, epsabs=1e-12)[0]
    b = integrate.quad(f, 1, 12, limit=200, epsabs=1e-12)[0]
    return 2 * (a + b)


J1 = 2 * (integrate.quad(lambda k: -math.log(P(k)), 0, 1, limit=200)[0]
          + integrate.quad(lambda k: -math.log(P(k)), 1, 12, limit=200)[0])
wfun = lambda k: -2 * k * phi(k) / P(k)
J2 = 2 * integrate.quad(lambda k: wfun(k) ** 2 / 2, 0, 12, limit=200)[0]
out["J1"] = J1
out["J2"] = J2


def lncosh(x):
    x = abs(x)
    return x - math.log(2) + math.log1p(math.exp(-2 * x))


def I_law(r, ls, ps):
    if r >= 1:
        return math.log(2)
    g = lambda y: r - sum(p * l * math.tanh(y * l) for l, p in zip(ls, ps))
    hi = 1.0
    while g(hi) > 0:
        hi *= 2
    y = optimize.brentq(g, 0, hi, xtol=1e-14)
    return y * r - sum(p * lncosh(y * l) for l, p in zip(ls, ps))


rgrid = np.concatenate([np.linspace(0.02, 0.9, 45), np.linspace(0.905, 1.0, 20)])
Jg = {float(r): J_psi(float(r)) for r in rgrid}


def law_ratio(ls, ps):
    m = sum(p * l * l for l, p in zip(ls, ps))
    vals = sorted((I_law(r, ls, ps) / Jg[r], r) for r in Jg)
    at1 = math.log(2) / J1
    lim0 = 1 / (2 * m * J2)
    return {"argmin_r_on_grid": vals[0][1], "theta_var_over_theta_low": min(vals[0][0], lim0) / at1,
            "limit_at_0_over_value_at_1": lim0 / at1, "m": m}


laws = {}
for a in [0.5, 0.7, 0.78, 0.80, 0.81, 0.82, 0.85, 0.90]:
    laws[f"two-point a={a} (ratio {(1 + a) / (1 - a):.2f})"] = ([1 - a, 1 + a], [0.5, 0.5])
laws["three-point 0.5,1,1.5"] = ([0.5, 1, 1.5], [1 / 3] * 3)
laws["three-point 0.2,1,1.8"] = ([0.2, 1, 1.8], [1 / 3] * 3)
laws["0.8@0.625, 0.2@2.5"] = ([0.625, 2.5], [0.8, 0.2])
for (pl, la) in [(0.1, 0.2), (0.05, 0.15), (0.2, 0.15), (0.3, 0.15), (0.1, 0.12), (0.02, 0.2), (0.5, 0.25)]:
    lb = (1 - pl * la) / (1 - pl)
    laws[f"{pl}@{la:.3f}, {1 - pl:.2f}@{lb:.3f} (ratio {lb / la:.2f})"] = ([la, lb], [pl, 1 - pl])
out["R1"] = {k: law_ratio(*v) for k, v in laws.items()}


def cuts(N, e):
    for S in itertools.combinations(range(N), (N + e) // 2):
        u = -np.ones(N)
        u[list(S)] = 1
        yield u


worst_mid, worst_fin = -1e9, -1e9
for N in range(2, 13):
    e = 0 if N % 2 == 0 else 1
    U = np.array(list(cuts(N, e)))
    for rep in range(3):
        l = rng.uniform(0.25, 4.0, N)
        if rep == 2:
            l[0] = 4.0
            l[1:] = 0.3
        lmax = 4.0
        lB = l.mean()
        vB = ((l - lB) ** 2).mean()
        DlB = np.abs(l - lB).max()
        Ymat = (U * l) @ U.T
        Xmat = U @ U.T
        for s in np.linspace(-1 / (4 * lmax), 1 / (4 * lmax), 9):
            mgfY = np.mean(np.exp(s * Ymat))
            mgfX = np.mean(np.exp(s * lB * Xmat))
            mid = math.exp(2 * s * s * vB * math.exp(2 * abs(s) * DlB) * N) * mgfX
            fin = (1 + (N % 2) / N) * math.exp(s * s / 2 * ((l ** 2).sum() + 7 * N * vB + 10 * lmax ** 2))
            worst_mid = max(worst_mid, math.log(mgfY / mid))
            worst_fin = max(worst_fin, math.log(mgfY / fin))
out["R2"] = {"max_log_ratio_to_middle_bound": worst_mid, "max_log_ratio_to_final_bound": worst_fin}

r3 = {}
for n in [10, 40, 400]:
    worst = Fr(0)
    for k in range(0, n // 2 + 1):
        mu = {(1, 1): Fr(k, n), (1, -1): Fr(1, 2) - Fr(k, n), (-1, 1): Fr(1, 2) - Fr(k, n), (-1, -1): Fr(k, n)}
        T3 = Fr(1, 2) - Fr(1, 2)
        a21 = sum(m * Fr(j) ** 2 * jp for (j, jp), m in mu.items())
        a12 = sum(m * Fr(j) * jp ** 2 for (j, jp), m in mu.items())
        worst = max(worst, abs(T3), abs(a21), abs(a12))
    r3[f"even n={n}"] = str(worst)
mp.mp.dps = 50
for n in [11, 41, 401]:
    al = mp.sqrt(mp.mpf(n - 1) / (n + 1))
    v = {1: al, -1: -1 / al}
    sp, sm = mp.mpf(n + 1) / (2 * n), mp.mpf(n - 1) / (2 * n)
    T3 = sp * v[1] ** 3 + sm * v[-1] ** 3
    worst = mp.mpf(0)
    m1 = (n + 1) // 2
    for l in range(0, m1 + 1):
        mu = {(1, 1): mp.mpf(l) / n, (1, -1): mp.mpf(m1 - l) / n, (-1, 1): mp.mpf(m1 - l) / n,
              (-1, -1): mp.mpf(n - 2 * m1 + l) / n}
        if min(mu.values()) < 0:
            continue
        a21 = sum(m * v[j] ** 2 * v[jp] for (j, jp), m in mu.items())
        a12 = sum(m * v[j] * v[jp] ** 2 for (j, jp), m in mu.items())
        worst = max(worst, abs(a21), abs(a12))
    r3[f"odd n={n}"] = {"T3": float(T3), "T3_formula_-2/sqrt(n^2-1)": float(-2 / mp.sqrt(n * n - 1)),
                        "n_times_max_|a21|,|a12|": float(n * worst), "note_bound_n*4/(n-1)": 4 * n / (n - 1)}
out["R3"] = r3

worst = {"min I_n - r^2/(2m)": 1e9, "max I_n - I": -1e9, "max I_n - (r^2/(2m) + lmax^4 r^4/2), r<c_l": -1e9}


def I_eq(r):
    return 0.5 * ((1 + r) * math.log(1 + r) + (1 - r) * math.log(1 - r))


for rep in range(40):
    n = 30
    s2 = rng.uniform(0.2, 1.0, n) if rep % 2 else rng.choice([0.1, 1.0], n)
    l = s2 / s2.mean()
    m = (l ** 2).mean()
    LMAX = s2.max() / s2.min()
    LMIN = s2.min() / s2.max()
    cl = math.tanh(LMIN / LMAX)
    for r in np.linspace(0.005, 0.99, 60):
        Ir = I_law(r, list(l), [1 / n] * n)
        worst["min I_n - r^2/(2m)"] = min(worst["min I_n - r^2/(2m)"], Ir - r * r / (2 * m))
        worst["max I_n - I"] = max(worst["max I_n - I"], Ir - I_eq(r))
        if r < cl:
            k = "max I_n - (r^2/(2m) + lmax^4 r^4/2), r<c_l"
            worst[k] = max(worst[k], Ir - (r * r / (2 * m) + LMAX ** 4 * r ** 4 / 2))
out["R4"] = worst

r5 = {}
for eta in [0.01, 0.1, 1.0]:
    ps = np.linspace(0, 2000, 400001)
    excess = float(np.max((ps + 2) ** 2 - (1 + eta) * ps ** 2))
    r5[f"eta={eta}"] = {"excess/(a^2+a^2)": excess / 2, "note 2/eta": 2 / eta, "repair 4/eta": 4 / eta}
out["R5"] = r5

json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
