"""Recheck recheck (Part II of a working note): closed forms, constants and the explicit bound L_S.

Own code, written for the independent check without reading the author's implementation of these quantities. No randomness.
Output: constants.json next to this file. Floating point (scipy quadrature) and mpmath at 40 digits for L_S.
"""
import json, math, os
import numpy as np
from scipy import integrate
from scipy.special import ndtr, ndtri
import mpmath as mp

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}

def phi(x): return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
def psi(y): return phi(y) - y * ndtr(-y)

rows = []
for a, b in [(1, 1), (0.2, 3.0), (2.5, 0.4), (7, 7.5), (0.03, 1.1), (1.3, 1.9)]:
    closed = (a + b - math.hypot(a, b)) / (2 * math.sqrt(2 * math.pi) * a * b)
    quad = integrate.quad(lambda x: ndtr(-a * x) * ndtr(-b * x), 0, np.inf, epsabs=0, epsrel=1e-13, limit=500)[0]
    rows.append(dict(a=a, b=b, closed=closed, quad=quad, rel=abs(closed - quad) / quad))
out["lemma9a"] = dict(rows=rows, largest_rel=max(r["rel"] for r in rows))

def w_s(n, s, tau): return math.sqrt(tau * n * s / (n - s))
def sig_s(n, s, tau): return math.sqrt(tau * s * (1 - s / n))
rows = []
for n, k, q, tau in [(40, 20, 4, 1.0), (300, 150, 30, 1.0), (500, 100, 160, 0.25), (2000, 1400, 90, 4.0), (12, 3, 1, 2.0)]:
    b = n - k; qp = b - q; w, wp = w_s(n, q, tau), w_s(n, qp, tau)
    d = lambda x: ndtr(-x / wp) - ndtr(-x / w)
    Id = (math.hypot(w, wp) - (w + wp) / math.sqrt(2)) / math.sqrt(2 * math.pi)
    Idq = integrate.quad(lambda x: d(x) ** 2, 0, np.inf, epsrel=1e-12, limit=500)[0]
    x2 = integrate.quad(lambda x: x * x * d(x) ** 2, 0, np.inf, epsrel=1e-12, limit=500)[0]
    su = math.sqrt(n * (n + tau))
    dlo = 2 / (math.sqrt(2 * math.pi) * su) * (Id - math.sqrt(math.pi) * wp ** 3 / (32 * su ** 2))
    Ed2 = integrate.quad(lambda x: d(x) ** 2 * 2 / su * phi(x / su), 0, np.inf, epsrel=1e-12, limit=500)[0]
    grid = np.linspace(0, 20 * wp, 20001)
    dg = ndtr(-grid / wp) - ndtr(-grid / w)
    rows.append(dict(n=n, k=k, q=q, tau=tau, I_d=Id, I_d_quad=Idq, x2d2=x2, x2d2_bound=math.sqrt(math.pi) * wp ** 3 / 16,
                     E_d2=Ed2, delta_lo=dlo, E_d2_over_delta_lo=Ed2 / dlo, d_min_grid=float(dg.min()),
                     d_max_grid=float(dg.max()), tail_ok=bool(np.all(ndtr(-grid / wp) <= 0.5 * np.exp(-grid ** 2 / (2 * wp ** 2)) + 1e-16))))
out["lemma9b_delta"] = rows

v = 0.5 - 1 / (2 * math.pi)
out["higher_chaos_share_positive_part"] = (v - 0.25) / v
lams = np.linspace(0, 6, 601)
var = [(lambda l: integrate.quad(lambda x: (x - l) ** 2 * phi(x), l, np.inf)[0] - psi(l) ** 2)(l) for l in lams]
out["var_pos_part_max"] = max(var)

def consts(rho, pi):
    lam = -ndtri(pi)
    pt, ptp = pi * (1 - rho), (1 - pi) * (1 - rho)
    a, ap = pt / (1 - pt), ptp / (1 - ptp)
    om = math.sqrt(a + ap) - (math.sqrt(a) + math.sqrt(ap)) / math.sqrt(2)
    C1 = 2 * math.sqrt(2) * (1 - rho) * phi(lam) * math.sqrt(om)
    C2 = (1 - rho) ** 2 * phi(lam) ** 2 * ((pt * (1 - pt)) ** -0.5 + (ptp * (1 - ptp)) ** -0.5)
    ys = C1 / (2 * C2)
    return dict(rho=rho, pi=pi, lam=lam, omega=om, C1=C1, C2=C2, y_star=ys, g_max=C1 ** 2 / (4 * C2),
                theta_sqrt_tau_at_y_star=ys ** -2, theta_sqrt_tau_positive_alpha1=(C2 / C1) ** 2)
out["constants_rho_half_pi_0.2"] = consts(0.5, 0.2)
grid = np.arange(0.001, 0.5, 0.0005)
c1s = [consts(0.5, p)["C1"] for p in grid]; gms = [consts(0.5, p)["g_max"] for p in grid]
i, j = int(np.argmax(c1s)), int(np.argmax(gms))
out["best_pi_C1"] = consts(0.5, float(grid[i])); out["best_pi_gmax"] = consts(0.5, float(grid[j]))
n = 10 ** 8; k = n // 2; b = n - k; q = round(0.2 * b); qp = b - q
w, wp = w_s(n, q, 1.0), w_s(n, qp, 1.0)
Id = (math.hypot(w, wp) - (w + wp) / math.sqrt(2)) / math.sqrt(2 * math.pi)
out["omega_limit_check"] = dict(n=n, Id_over_sqrt_n_times_sqrt2pi=Id / math.sqrt(n) * math.sqrt(2 * math.pi),
                                omega=consts(0.5, 0.2)["omega"])

def L_S(n, theta, tau, rho, pi, r, alpha=1.0):
    n = mp.mpf(n); tau = mp.mpf(tau); r = mp.mpf(r)
    k = mp.floor(rho * n); b = n - k
    b1 = mp.ceil(alpha * b); q1 = mp.floor(pi * b1); q0 = mp.floor(pi * (b - b1))
    q = q1 + q0; qp = b - q
    assert q < qp
    T = mp.mpf(theta) * n ** mp.mpf(1.5)
    p = q1 / b1 + 2 * r / mp.sqrt(b1)
    if p >= mp.mpf(1) / 2: return None
    lam = -mp.sqrt(2) * mp.erfinv(2 * p - 1)
    assert abs(mp.ncdf(-lam) - p) < mp.mpf(10) ** -30
    psil = mp.npdf(lam) - lam * mp.ncdf(-lam)
    ws = lambda s: mp.sqrt(tau * n * s / (n - s)); sg = lambda s: mp.sqrt(tau * s * (1 - s / n))
    w, wp = ws(q), ws(qp)
    su = mp.sqrt(n * (n + tau))
    Id = (mp.sqrt(w ** 2 + wp ** 2) - (w + wp) / mp.sqrt(2)) / mp.sqrt(2 * mp.pi)
    dlo = 2 / (mp.sqrt(2 * mp.pi) * su) * (Id - mp.sqrt(mp.pi) * wp ** 3 / (32 * su ** 2))
    Nup = b1 * p + r * mp.sqrt(b1 * p * (1 - p))
    H1 = b1 * p - q1 - r * mp.sqrt(b1 * p * (1 - p))
    glo = q1 * lam + q1 / Nup * max(b1 * psil - r * mp.sqrt(b1 / 2), 0) - r * mp.sqrt(q0)
    gup = q1 * lam + b1 * psil + r * mp.sqrt(b1 / 2) + r * mp.sqrt(q0)
    gh = gup + r * mp.sqrt(b)
    c0 = tau / (2 * mp.sqrt(2 * mp.pi))
    lead = mp.sqrt(tau) * glo * max(mp.sqrt(T * max(dlo, 0)) - r / 2, 0)
    second = tau * gh ** 2 * (1 / sg(q) + 1 / sg(qp)) / (2 * mp.sqrt(2 * mp.pi))
    meanfix = c0 * T * tau * (1 - k / n) / (2 * k)
    fl = r * (mp.sqrt(8 / (3 * mp.pi) * tau ** 1.5 * n * T) + mp.sqrt(tau * b * T) / 2 + 1.5 * mp.sqrt(tau * n * T)
              + mp.sqrt(mp.mpf(5) / 4 * tau * n * T + 5 * tau * gh ** 2))
    LS = lead - second - meanfix - fl
    return dict(n=float(n), theta=theta, r=float(r), H1_slack=float(H1), H2_glo=float(glo),
                LS_over_c0T=float(LS / (c0 * T)), lead=float(lead / (c0 * T)), second=float(second / (c0 * T)),
                meanfix=float(meanfix / (c0 * T)), fluct=float(fl / (c0 * T)))
rows = []
for r in (3, 10):
    for e in range(4, 19, 2):
        for th in (4, 16, 64, 1000):
            rr = L_S(10 ** e, th, 1.0, 0.5, 0.2, r)
            if rr: rows.append(rr)
out["L_S_table"] = rows
first_pos = {}
for r in (3, 10):
    for th in (4, 16, 64, 1000):
        pos = [x["n"] for x in rows if x["r"] == r and x["theta"] == th and x["LS_over_c0T"] > 0]
        first_pos[f"r={r},theta={th}"] = min(pos) if pos else None
out["L_S_first_positive_n_on_grid_10^even"] = first_pos
c = consts(0.5, 0.2)
out["asymptotic_g_alpha1"] = {th: c["C1"] * th ** -0.5 - c["C2"] / th for th in (4, 16, 64, 1000)}
json.dump(out, open(os.path.join(HERE, "constants.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("lemma9a", "constants_rho_half_pi_0.2", "best_pi_C1", "best_pi_gmax",
                  "higher_chaos_share_positive_part", "var_pos_part_max", "omega_limit_check",
                  "L_S_first_positive_n_on_grid_10^even", "asymptotic_g_alpha1")}, indent=1))
for r in out["lemma9b_delta"]: print(r)
for r in rows:
    if r["n"] >= 1e10: print(r)
