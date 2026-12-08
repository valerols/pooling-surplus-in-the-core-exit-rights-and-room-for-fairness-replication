"""Independent check of a working note. Section 7: independent recheck, part 2 (Lemma WT on shifted triangles).

Written by the independent checker. Generators from numpy.random.SeedSequence([2026, 12, 2, 7, k]), k the section number below.

The standard normal measure of a triangle is computed exactly up to quadrature as a sum over its edges of signed
measures of the triangles (origin, v_i, v_{i+1}), each a one-dimensional integral over the angle:
gamma(O v w) = (1/2pi) int (1 - exp(-rho(th)^2/2)) d th with rho the distance to the line vw along the ray. Integrals of
xi phi and (xi xi^T - I) phi over a triangle use Gauss-Legendre on the square mapped to the triangle (Duffy). p_2 is
int_A phi(d) Pr(K^T d + C^{1/2} Z in A') dd with C = I - K^T K. All numbers here are computed (floating point).

W1  p_3 from the angular formula against the one-dimensional formula of part 1 (sanity).
W2  (T2): |m(A)| <= |sh| e_1(kappa), with both branches of e_1.
W3  (T3): ||W(A) - w_3 I|| <= |sh| c_W(kappa) and ||W(A)|| <= e_W(kappa); and the order: ||W(A) - w_3 I||/|sh| does not
    tend to zero as sh -> 0 (so (A2) fails at the first order, which is why Setting P'' is needed).
W4  (T4): gamma(A) >= e^{-|sh|^2/2} p_3 and b(A) <= bbar_3; also gamma(A) <= p_3 (log-concavity; not claimed by the note).
W5  (T1): p_2/(gamma gamma') <= 1 + |m^T K m'| + (1/2)||W|| ||W'|| |K|_F^2 + sigma_1^3 sqrt(b b').
W6  (T6): ln(p_2/(gamma gamma')) <= 3|K|_F^2 + (4/3)|K|_F |m| |m'| for kappa <= 1/4, |sh| <= 1/4, |K|_F <= 1/2.
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
MASTER = [2026, 12, 2, 7]
res = {"master_seed": MASTER, "grade": "computed (floating point quadrature)"}

AX, AW = np.polynomial.legendre.leggauss(96)
SX, SW = np.polynomial.legendre.leggauss(64)
SX, SW = 0.5 * (SX + 1), 0.5 * SW


def gtri(V):
    """Standard normal measure of triangles. V has shape (..., 3, 2)."""
    tot = 0.0
    for i in range(3):
        v, w = V[..., i, :], V[..., (i + 1) % 3, :]
        a1 = np.arctan2(v[..., 1], v[..., 0])
        a2 = np.arctan2(w[..., 1], w[..., 0])
        da = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
        e = w - v
        cross = v[..., 0] * e[..., 1] - v[..., 1] * e[..., 0]
        h = np.abs(cross) / np.linalg.norm(e, axis=-1)
        nrm = np.arctan2(-e[..., 0], e[..., 1])
        th = a1[..., None] + 0.5 * da[..., None] * (AX + 1)
        c = np.cos(th - nrm[..., None])
        c2 = np.maximum(c * c, 1e-300)
        integ = 1 - np.exp(-(h[..., None] ** 2) / (2 * c2))
        tot = tot + 0.5 * da * (integ * AW).sum(-1) / (2 * np.pi)
    return np.abs(tot)


def tri_vertices(kappa, s=1, sh=(0.0, 0.0)):
    r = math.sqrt(2) * kappa
    V = np.array([[0.0, 2 * r], [-math.sqrt(3) * r, -r], [math.sqrt(3) * r, -r]])
    return s * V - np.asarray(sh)


def tri_nodes(V):
    v0, v1, v2 = V
    S, T = np.meshgrid(SX, SX, indexing="ij")
    WS = np.outer(SW, SW)
    P = v0 + S[..., None] * (v1 - v0) + (S * T)[..., None] * (v2 - v1)
    jac = abs((v1 - v0)[0] * (v2 - v1)[1] - (v1 - v0)[1] * (v2 - v1)[0])
    return P.reshape(-1, 2), (WS * S * jac).reshape(-1)


def phi2(P):
    return np.exp(-(P ** 2).sum(-1) / 2) / (2 * math.pi)


def window_stats(V):
    P, w = tri_nodes(V)
    f = phi2(P) * w
    g = f.sum()
    m = (P * f[:, None]).sum(0) / g
    W = np.einsum("ki,kj,k->ij", P, P, f) / g - np.eye(2)
    return g, m, W


def p3_alpha(kappa):
    g, m, W = window_stats(tri_vertices(kappa))
    return g, (np.trace(W) / 2) * g


def p2(V, Vp, K):
    """Pr(d in V, d' in Vp) for standard normal d, d' in R^2 with cross covariance K (||K|| < 1)."""
    P, w = tri_nodes(V)
    C = np.eye(2) - K.T @ K
    ev, U = np.linalg.eigh(C)
    Cmh = U @ np.diag(ev ** -0.5) @ U.T
    mu = P @ K
    Vw = np.einsum("ij,knj->kni", Cmh, Vp[None, :, :] - mu[:, None, :])
    return (phi2(P) * w * gtri(Vw)).sum()


def consts(kappa, sh_norm=None):
    rk = max(math.sqrt(2) * kappa - 0.5, 0.0)
    tau = (rk ** 2 + 3) * math.exp(-rk ** 2 / 2)
    p3, al = p3_alpha(kappa)
    e1 = min(max(1.0, 8 * kappa ** 2), math.exp(1 / 8) * tau / p3)
    eW = math.exp(1 / 8) * tau / p3
    bbar3 = math.exp(1 / 8) * math.exp(-rk ** 2 / 2) / p3
    cW = 1 + 8 * kappa ** 2 + 23 * kappa ** 3
    return dict(p3=p3, w3=al / p3, e1=e1, eW=eW, bbar3=bbar3, cW=cW)


w1 = []
for k in (0.05, 0.3, 1.0, 2.0, 3.5):
    g1 = float(gtri(tri_vertices(k)[None])[0])
    g2 = p3_alpha(k)[0]
    w1.append(dict(kappa=k, angular=g1, duffy=g2, diff=abs(g1 - g2)))
res["W1"] = w1

rng = np.random.default_rng(np.random.SeedSequence(MASTER + [2]))
kgrid = [0.02, 0.1, 0.25, 0.5, 0.8, 1.2, 1.8, 2.5, 3.5]
w2, w3, w4 = [], [], []
for k in kgrid:
    c = consts(k)
    for _ in range(30):
        s = rng.choice([-1, 1])
        ang = rng.uniform(0, 2 * math.pi)
        rad = 0.5 * math.sqrt(rng.uniform())
        sh = rad * np.array([math.cos(ang), math.sin(ang)])
        g, m, W = window_stats(tri_vertices(k, s, sh))
        nsh = np.linalg.norm(sh)
        w2.append(dict(kappa=k, sh=nsh, m=float(np.linalg.norm(m)), bound=nsh * c["e1"],
                       ok=bool(np.linalg.norm(m) <= nsh * c["e1"] + 1e-10)))
        dev = np.linalg.norm(W - c["w3"] * np.eye(2), 2)
        w3.append(dict(kappa=k, sh=nsh, dev=float(dev), bound=nsh * c["cW"], ok1=bool(dev <= nsh * c["cW"] + 1e-10),
                       normW=float(np.linalg.norm(W, 2)), eW=c["eW"],
                       ok2=bool(np.linalg.norm(W, 2) <= c["eW"] + 1e-10)))
        b = 1 / g - 1
        w4.append(dict(kappa=k, sh=nsh, gamma=g, lower=math.exp(-nsh ** 2 / 2) * c["p3"], p3=c["p3"],
                       ok_lower=bool(g >= math.exp(-nsh ** 2 / 2) * c["p3"] - 1e-12),
                       ok_b=bool(b <= c["bbar3"] + 1e-10), ok_upper_logconcave=bool(g <= c["p3"] + 1e-12)))
res["W2"] = dict(all_ok=all(x["ok"] for x in w2), max_ratio=max(x["m"] / max(x["bound"], 1e-300) for x in w2))
res["W3"] = dict(all_ok_dev=all(x["ok1"] for x in w3), all_ok_norm=all(x["ok2"] for x in w3),
                 max_ratio_dev=max(x["dev"] / max(x["bound"], 1e-300) for x in w3))
res["W4"] = dict(all_ok_lower=all(x["ok_lower"] for x in w4), all_ok_b=all(x["ok_b"] for x in w4),
                 all_gamma_below_p3=all(x["ok_upper_logconcave"] for x in w4))
order = []
for k in (0.3, 1.0, 2.0):
    c = consts(k)
    for t in (1e-1, 1e-2, 1e-3):
        sh = t * np.array([0.0, 1.0])
        g, m, W = window_stats(tri_vertices(k, 1, sh))
        order.append(dict(kappa=k, sh=t, defect_over_sh=float(np.linalg.norm(W - c["w3"] * np.eye(2), 2) / t)))
res["W3_order"] = order

w5, w6 = [], []
for it in range(60):
    k = float(rng.choice([0.15, 0.4, 0.8, 1.3, 2.0]))
    s = int(rng.choice([-1, 1]))
    shs = []
    for _ in range(2):
        ang = rng.uniform(0, 2 * math.pi)
        shs.append(0.5 * math.sqrt(rng.uniform()) * np.array([math.cos(ang), math.sin(ang)]))
    U1 = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    U2 = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    sv = np.sort(rng.uniform(0, 0.8, 2))[::-1]
    K = U1 @ np.diag(sv) @ U2.T
    V, Vp = tri_vertices(k, s, shs[0]), tri_vertices(k, s, shs[1])
    g, m, W = window_stats(V)
    gp, mp, Wp = window_stats(Vp)
    ratio = p2(V, Vp, K) / (g * gp)
    rhs = 1 + abs(m @ K @ mp) + 0.5 * np.linalg.norm(W, 2) * np.linalg.norm(Wp, 2) * (K ** 2).sum() \
        + sv[0] ** 3 * math.sqrt((1 / g - 1) * (1 / gp - 1))
    w5.append(dict(kappa=k, sv=sv.tolist(), ratio=float(ratio), rhs=float(rhs), ok=bool(ratio <= rhs + 1e-8)))
for it in range(40):
    k = float(rng.uniform(0.01, 0.25))
    s = int(rng.choice([-1, 1]))
    shs = []
    for _ in range(2):
        ang = rng.uniform(0, 2 * math.pi)
        shs.append(0.25 * math.sqrt(rng.uniform()) * np.array([math.cos(ang), math.sin(ang)]))
    U1 = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    U2 = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    sv = rng.uniform(0, 1, 2)
    sv = sv / np.linalg.norm(sv) * rng.uniform(0.01, 0.5)
    K = U1 @ np.diag(sv) @ U2.T
    V, Vp = tri_vertices(k, s, shs[0]), tri_vertices(k, s, shs[1])
    g, m, W = window_stats(V)
    gp, mp, Wp = window_stats(Vp)
    lr = math.log(p2(V, Vp, K) / (g * gp))
    F = math.sqrt((K ** 2).sum())
    rhs = 3 * F ** 2 + (4 / 3) * F * np.linalg.norm(m) * np.linalg.norm(mp)
    w6.append(dict(kappa=k, KF=F, lnratio=lr, rhs=float(rhs), ok=bool(lr <= rhs + 1e-8), ratio_to_rhs=lr / rhs))
res["W5"] = dict(all_ok=all(x["ok"] for x in w5), max_lhs_over_rhs=max(x["ratio"] / x["rhs"] for x in w5), cases=w5)
res["W6"] = dict(all_ok=all(x["ok"] for x in w6), max_lhs_over_rhs=max(x["ratio_to_rhs"] for x in w6), cases=w6)
res["W2_cases"], res["W3_cases"], res["W4_cases"] = w2, w3, w4
(OUT / "recheck_wt.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if not k.endswith("_cases") and k not in ("W5", "W6")}, indent=1))
print("W5", res["W5"]["all_ok"], res["W5"]["max_lhs_over_rhs"])
print("W6", res["W6"]["all_ok"], res["W6"]["max_lhs_over_rhs"])
