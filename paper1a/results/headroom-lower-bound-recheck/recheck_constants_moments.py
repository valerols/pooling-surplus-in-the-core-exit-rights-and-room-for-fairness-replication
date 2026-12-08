"""Recheck recheck (independent code) of the constants, the Theorem H table and the moment
bounds of Lemma 6 in a working note

Written by the independent checker from the formulas of the note; it does not import the author's script.
Quadratures are floating point (computed, not certified). Monte Carlo parts use
numpy.random.default_rng([MASTER, part, n, round(1000 tau), k]) with MASTER = 20261203.
Output: constants_moments.json next to this file.
"""
import json, math, sys, time
import numpy as np
from scipy import integrate, stats
import mpmath as mp

MASTER = 20261203
OUT = {"script": "recheck_constants_moments.py", "master_seed": MASTER,
       "seed_rule": "default_rng([MASTER, part, n, round(1000*tau), k])",
       "python": sys.version.split()[0], "numpy": np.__version__}
SQ2PI = math.sqrt(2 * math.pi)

mp.mp.dps = 50
psi_mp = lambda y: mp.npdf(y) - y * mp.ncdf(-y)
J2 = mp.quad(lambda y: psi_mp(y) ** 2, [0, 2, 6, mp.inf])
J4 = mp.quad(lambda y: y ** 2 * psi_mp(y) ** 2, [0, 2, 6, mp.inf])
Kinf_coef = 2 * J2 / mp.sqrt(2 * mp.pi)
win_coef = 8 * mp.sqrt(2 * mp.pi) * J2
asym_coef = (2 * mp.pi) ** mp.mpf(0.25) * mp.sqrt(J2 / 2)
tau_t = mp.mpf(3) / 7
c0_t = tau_t / (2 * mp.sqrt(2 * mp.pi))
K_t = Kinf_coef * tau_t ** mp.mpf(1.5)
OUT["K2_constants"] = {
    "J2": float(J2), "J4": float(J4), "Kinf_over_tau32": float(Kinf_coef),
    "8sqrt2pi_J2": float(win_coef), "asym_coef": float(asym_coef),
    "identity_window_resid": float(K_t / (c0_t ** 2 * tau_t ** 2) - win_coef * tau_t ** mp.mpf(-2.5)),
    "identity_asym_resid": float(mp.sqrt(K_t) / (4 * c0_t) - asym_coef * tau_t ** mp.mpf(-0.25)),
}

def theorem_H_terms(n, theta, tau, t, x, omega, m_w):
    T = theta * n ** 1.5
    c0 = tau / (2 * SQ2PI)
    beta = math.sqrt(1 + tau) - 1
    su = math.sqrt(n * (n + tau)); cn = 1 - 1 / n
    se2 = tau * (1 - 1 / n); se = math.sqrt(se2)
    J2f, J4f = float(J2), float(J4)
    Glo = 2 / (SQ2PI * su * cn) * se ** 3 * (J2f - se2 * J4f / (2 * cn ** 2 * su ** 2))
    sig_lo = (1 - t / n) * math.sqrt(max(n * n * Glo - c0 ** 2, 0.0)) \
        - math.sqrt(2 / (3 * math.pi) * tau ** 1.5 * t ** 0.5 * (1 - t / n) ** 1.5)
    mu_up = c0 * tau * (1 - t / n) / (2 * t)
    sD2 = tau * t * (1 - t / n)
    g_up = ((n - t) * (3 * se2 ** 2 / (4 * SQ2PI * n * cn)) ** (1 / 3)
            + (3 * sD2 ** 2 / (4 * SQ2PI * t)) ** (1 / 3) + mu_up) ** 3
    etap = beta * m_w / (4 * SQ2PI)
    eps_ev = 16 * (1 + tau) ** 2 * (3 + 48 / T) * (n + omega ** 4) / (etap ** 4 * T ** 2) \
        + 32 * (1 + tau) / (3 * math.sqrt(tau) * theta * math.sqrt(n))
    BE = 0.56 * g_up / (sig_lo ** 3 * math.sqrt(T)) if sig_lo > 0 else float("inf")
    in_window = sig_lo > 0 and T <= x * x * sig_lo ** 2 / (4 * mu_up ** 2)
    prob = stats.norm.cdf(-x) - BE - eps_ev
    ratio = x * sig_lo / (4 * c0 * math.sqrt(T))
    asym = float(asym_coef) * x * (1 - t / n) * tau ** -0.25 * theta ** -0.5 * n ** -0.25
    cor_needs = 8 * tau / (beta * m_w)
    return dict(n=n, theta=theta, tau=tau, t=t, sigma_lo=sig_lo, mu_up=mu_up, gamma_up=g_up,
                BE=BE, eps_ev=eps_ev, in_window=bool(in_window), prob_lower=prob,
                Hminus_over_Pi_lower=ratio, asymptotic=asym, corH_n_threshold=cor_needs)

rows = []
for tau in (1.0, 1 / 16):
    for n in (400, 2000, 10 ** 4, 10 ** 5):
        for theta in (100.0, 1000.0, 10000.0):
            rows.append(theorem_H_terms(n, theta, tau, n // 2, 1.0, 2.0, 1 / 3))
OUT["K2_table"] = rows

def iota_A_moments(n, t, tau):
    """E iota_t(A) and E iota_t(A)^2 exactly (2D quadrature): iota = (|D| - (t/n)|u|)^+ on
    the half of the sign space where s_t = -sign(D), probability 1/2, |D| and |u| independent."""
    su = math.sqrt(n * (n + tau)); sD = math.sqrt(tau * t * (1 - t / n))
    a = t / n
    def inner(k, d):
        ub = d / a
        f = lambda y: (d - a * y) ** k * 2 * stats.norm.pdf(y, scale=su)
        return integrate.quad(f, 0, ub, limit=200)[0]
    res = []
    for k in (1, 2, 3):
        g = lambda d: inner(k, d) * 2 * stats.norm.pdf(d, scale=sD)
        res.append(0.5 * integrate.quad(g, 0, 12 * sD, limit=200)[0])
    return res

def single_cap_moments(n, tau):
    """E iota_t(N\\{1})^k, k = 1, 2, 3: (e - c_n|u|)^+ with e ~ N(0, se2) independent of u."""
    su = math.sqrt(n * (n + tau)); se = math.sqrt(tau * (1 - 1 / n)); cn = 1 - 1 / n
    out = []
    for k in (1, 2, 3):
        def g(y):
            b = cn * y
            return integrate.quad(lambda e: (e - b) ** k * stats.norm.pdf(e, scale=se), b, b + 12 * se)[0]
        out.append(integrate.quad(lambda y: g(y) * 2 * stats.norm.pdf(y, scale=su), 0, 12 * se / cn + 1,
                                  limit=200)[0])
    return out

def var_Pi_minus_exact(n, t, tau):
    """E[(Pi^-_t)^2] = E_u[ m E(e1-b)^+^2 + m(m-1) E(e1-b)^+(e2-b)^+ ], m = n - t, b = c_n|u|,
    (e1, e2) bivariate normal with variance se2 and correlation -1/(n-1). Returns Var Pi^-_t."""
    m = n - t
    su = math.sqrt(n * (n + tau)); se2 = tau * (1 - 1 / n); se = math.sqrt(se2); cn = 1 - 1 / n
    rho = -1 / (n - 1)
    def cross(b):
        cs = math.sqrt(1 - rho ** 2) * se
        def h(e1):
            mu = rho * e1
            z = (mu - b) / cs
            return (e1 - b) * (cs * stats.norm.pdf(z) + (mu - b) * stats.norm.cdf(z)) * stats.norm.pdf(e1, scale=se)
        return integrate.quad(h, b, b + 12 * se)[0]
    def sq(b):
        return integrate.quad(lambda e: (e - b) ** 2 * stats.norm.pdf(e, scale=se), b, b + 12 * se)[0]
    def one(b):
        return integrate.quad(lambda e: (e - b) * stats.norm.pdf(e, scale=se), b, b + 12 * se)[0]
    up = 12 * se / cn + 1
    E2 = integrate.quad(lambda y: (m * sq(cn * y) + m * (m - 1) * cross(cn * y)) * 2 * stats.norm.pdf(y, scale=su),
                        0, up, limit=200)[0]
    E1 = integrate.quad(lambda y: m * one(cn * y) * 2 * stats.norm.pdf(y, scale=su), 0, up, limit=200)[0]
    jensen = integrate.quad(lambda y: (m * one(cn * y)) ** 2 * 2 * stats.norm.pdf(y, scale=su), 0, up, limit=200)[0]
    return E2 - E1 ** 2, E1, jensen

mom = []
for n, tau in ((40, 1.0), (400, 1.0), (40, 1 / 16), (400, 1 / 16), (12, 1.0)):
    t = n // 2
    c0 = tau / (2 * SQ2PI)
    kap = lambda s: 2 / (math.sqrt(1 + tau / s) + math.sqrt(1 + tau / n))
    su = math.sqrt(n * (n + tau)); cn = 1 - 1 / n; se2 = tau * (1 - 1 / n)
    sD2 = tau * t * (1 - t / n)
    EA1, EA2, EA3 = iota_A_moments(n, t, tau)
    E1c, E2c, E3c = single_cap_moments(n, tau)
    varPim, EPim, jensen = var_Pi_minus_exact(n, t, tau)
    J2f, J4f = float(J2), float(J4)
    Glo = 2 / (SQ2PI * su * cn) * se2 ** 1.5 * (J2f - se2 * J4f / (2 * cn ** 2 * su ** 2))
    mom.append(dict(
        n=n, tau=tau, t=t,
        E_iotaA=EA1, E_iotaA_formula=c0 * (1 - t / n) * kap(t),
        E_iotaA2=EA2, E_iotaA2_bound=2 / (3 * math.pi) * sD2 ** 1.5 / t,
        E_iotaA3=EA3, E_iotaA3_bound=3 * sD2 ** 2 / (4 * SQ2PI * t),
        E_cap=E1c, E_cap_formula=c0 * (1 / n) * kap(n - 1),
        E_cap2=E2c, E_cap2_bound=2 * se2 ** 1.5 / (3 * math.pi * n * cn),
        E_cap3=E3c, E_cap3_bound=3 * se2 ** 2 / (4 * SQ2PI * n * cn),
        E_Pim=EPim, E_Pim_formula=(1 - t / n) * c0 * kap(n - 1),
        Var_Pim=varPim, Var_Pim_lower=(1 - t / n) ** 2 * (n * n * Glo - c0 ** 2),
        Jensen_second_moment=jensen, Jensen_lower=(n - t) ** 2 * Glo,
    ))
OUT["moments_quadrature"] = mom

mc = []
for n, tau in ((40, 1.0), (40, 1 / 16), (200, 1.0)):
    t = n // 2
    rng = np.random.default_rng([MASTER, 3, n, round(1000 * tau), 0])
    M = 400_000 if n <= 40 else 100_000
    Ws = []
    for _ in range(M // 50_000):
        a = rng.standard_normal(50_000)
        eps = rng.standard_normal((50_000, n)) * math.sqrt(tau)
        z = a[:, None] + eps
        u = z.sum(1); s = np.sign(u)
        ZA = z[:, :t].sum(1)
        iA = np.maximum(-s * ZA, 0)
        caps = np.maximum(-s[:, None] * (u[:, None] - z[:, t:]), 0).sum(1)
        Ws.append(caps - iA)
    W = np.concatenate(Ws)
    h = theorem_H_terms(n, 100.0, tau, t, 1.0, 2.0, 1 / 3)
    c0 = tau / (2 * SQ2PI)
    kap = lambda s_: 2 / (math.sqrt(1 + tau / s_) + math.sqrt(1 + tau / n))
    muW = c0 * (1 - t / n) * (kap(n - 1) - kap(t))
    mc.append(dict(n=n, tau=tau, markets=len(W), seed=[MASTER, 3, n, round(1000 * tau), 0],
                   mean_W=float(W.mean()), se_mean_W=float(W.std() / math.sqrt(len(W))), mu_W=muW,
                   mu_up=h["mu_up"], sd_W=float(W.std()), sigma_lo=h["sigma_lo"],
                   third_abs=float(np.mean(np.abs(W - W.mean()) ** 3)), gamma_up=h["gamma_up"]))
OUT["W_montecarlo"] = mc

json.dump(OUT, open(__file__.replace("recheck_constants_moments.py", "constants_moments.json"), "w"), indent=1)
print(json.dumps(OUT["K2_constants"], indent=1))
for r in rows:
    print({k: (float("%.6g" % v) if isinstance(v, float) else v) for k, v in r.items()})
for r in mom:
    print({k: (float("%.6g" % v) if isinstance(v, float) else v) for k, v in r.items()})
for r in mc:
    print(r)
