"""Second independent check of a working note, Proposition S3 (ii)-(iv): independent checks (computed, floating point).

D1. Pointwise, on every overlap with k = ||K°(mu)||_F <= r_0 (exact enumeration of a box around x_0), for n multiple of
    three and not: ell <= 3 (1 + gamma_n) k <= 4k; every n_ab >= 1; I_nu(mu) >= (k^2/2)(1 - 4k/3 - 9/n); and
    Pr(mu) <= c_n 729/((2 pi)^2 n^2) e^(27 k) e^(-n I_nu(mu)) (exact Pr(mu) by log-gamma).
D2. The lattice sums G(b) = c_n 729/((2 pi)^2 n^2) sum_{x in Z^4} e^(-n b k^2), evaluated by Poisson's formula with all
    m in a box (the dual terms decay like e^(-n |m|^2/5)), against (1 + 50/n)/(4 b^2), for b in a grid of (0, 1/2];
    and ||A_n|| <= 94, sqrt(det A_n) = 729 (det L~)^(-4).
D3. The scalar inequalities of (ii)-(iv) over a grid of n >= 30.
D4. The k <= r_0 part of R_3 with Psi' replaced by its bound from (i), (n x/2) k^2 + e-bar n k^3, against the bound of (iv).
No random numbers. Run: python3 recheck_s3.py <output.json>
"""
import sys, json, math
import numpy as np
from scipy.special import gammaln
from scipy.linalg import sqrtm

Q = np.array([[1/math.sqrt(2), 1/math.sqrt(6)], [-1/math.sqrt(2), 1/math.sqrt(6)], [0, -2/math.sqrt(6)]])

def setup(n):
    q, e = divmod(n, 3)
    sizes = [q + 1] * e + [q] * (3 - e)
    sizes.sort(reverse=True)
    nu = np.array(sizes) / n
    Sig = np.diag(nu) - np.outer(nu, nu)
    B = Q.T @ (3 * Sig) @ Q
    Lt = np.real(sqrtm(B)); Lti = np.linalg.inv(Lt)
    beta = 2 / n + 4 / n**2
    gamma1 = (1 + beta) / (1 - 2 / n) ** 2
    cn = np.prod(3 * nu) ** (-2) * math.exp(sum(1 / (6 * s) for s in sizes))
    def Emat(y):
        y11, y12, y21, y22 = y
        return np.array([[y11, y12, -(y11 + y12)], [y21, y22, -(y21 + y22)],
                         [-(y11 + y21), -(y12 + y22), y11 + y12 + y21 + y22]])
    A = np.zeros((4, 4))
    cols = []
    for j in range(4):
        y = np.zeros(4); y[j] = 1
        M = 3 * Lti @ (Q.T @ Emat(y) @ Q) @ Lti
        cols.append(M.ravel())
    Mlin = np.array(cols).T
    A = Mlin.T @ Mlin
    return dict(sizes=sizes, nu=nu, Lt=Lt, Lti=Lti, beta=beta, gamma1=gamma1, cn=cn, A=A, Mlin=Mlin)

def d1(n, r0):
    S = setup(n); sizes = S["sizes"]; nu = S["nu"]
    x0 = n * np.outer(nu, nu)[:2, :2].ravel()
    R = int(math.ceil((1 + S["beta"]) * n * r0 / 3 * 1.2)) + 2
    rng = np.arange(-R, R + 1)
    base = np.floor(x0).astype(int)
    g = np.stack(np.meshgrid(rng, rng, rng, rng, indexing="ij"), -1).reshape(-1, 4) + base
    n11, n12, n21, n22 = g.T
    n13 = sizes[0] - n11 - n12; n23 = sizes[1] - n21 - n22
    n31 = sizes[0] - n11 - n21; n32 = sizes[1] - n12 - n22; n33 = sizes[2] - n31 - n32
    N = np.stack([n11, n12, n13, n21, n22, n23, n31, n32, n33], 1)
    ok = (N >= 0).all(1)
    y = g - x0
    k = np.sqrt(np.einsum("ij,jk,ik->i", y, S["A"], y)) / n
    sel = ok & (k <= r0)
    N = N[sel].astype(float); k = k[sel]
    mu = N / n
    nn = np.outer(nu, nu).ravel()
    Lab = mu / nn
    ell = np.abs(Lab - 1).max(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = np.where(mu > 0, mu * np.log(mu / nn), 0).sum(1)
    logPr = (2 * sum(gammaln(s + 1) for s in sizes) - gammaln(n + 1) - gammaln(N + 1).sum(1))
    logB = (math.log(S["cn"] * 729 / ((2 * math.pi) ** 2 * n ** 2)) + 27 * k - n * I)
    return {"n": n, "sizes": sizes, "overlaps_with_k_le_r0": int(sel.sum()), "r0": r0,
            "max_ell_over_3(1+gamma)k": float((ell[k > 0] / (3 * S["gamma1"] * k[k > 0])).max()) if (k > 0).any() else None,
            "1+gamma_n": S["gamma1"], "min_nab": float(N.min()) if len(k) else None,
            "min_I_minus_lower": float((I - (k**2 / 2) * (1 - 4 * k / 3 - 9 / n)).min()) if len(k) else None,
            "max_logPr_minus_logbound": float((logPr - logB).max()) if len(k) else None,
            "pass": bool(len(k) > 0 and (ell <= 3 * S["gamma1"] * k + 1e-12).all() and (ell <= 4 * k).all() and N.min() >= 1
                         and (I >= (k**2 / 2) * (1 - 4 * k / 3 - 9 / n) - 1e-13).all() and (logPr <= logB + 1e-9).all())}

def d2(n):
    S = setup(n); A = S["A"]
    detLt = np.linalg.det(S["Lt"])
    sqdet = math.sqrt(np.linalg.det(A))
    Ainv = np.linalg.inv(A)
    nu = S["nu"]; x0 = n * np.outer(nu, nu)[:2, :2].ravel()
    mr = np.arange(-3, 4)
    m = np.stack(np.meshgrid(mr, mr, mr, mr, indexing="ij"), -1).reshape(-1, 4)
    out = []
    worst = 0.0
    for b in np.linspace(0.02, 0.5, 25):
        terms = np.exp(2j * math.pi * (m @ x0)) * np.exp(-(math.pi**2 * n / b) * np.einsum("ij,jk,ik->i", m, Ainv, m))
        lat = (math.pi * n / b) ** 2 / sqdet * np.real(terms.sum())
        G = S["cn"] * 729 / ((2 * math.pi) ** 2 * n ** 2) * lat
        bound = (1 + 50 / n) / (4 * b * b)
        worst = max(worst, G / bound)
    return {"n": n, "normA": float(np.linalg.norm(A, 2)), "sqrt_detA_over_729_detLt^-4": sqdet / (729 * detLt ** -4),
            "max_G_over_bound": worst, "pass": bool(np.linalg.norm(A, 2) <= 94 and worst <= 1)}

def d3():
    ok = True; worst = {}
    for n in range(30, 200001):
        beta = 2 / n + 4 / n**2
        g1 = (1 + beta) / (1 - 2 / n) ** 2
        c1 = g1 <= 1.23
        c2 = n * (1 / 9) * (1 - 2 / n) ** 2 * (2 / 3) >= 1
        c3 = (1 - beta) ** 2 / (1 + 2 / n) ** 2 >= 1 - 9 / n
        c4 = (1 - beta) ** -2 <= 1.16
        v = 12 / (n - 2) + 3 / (2 * (n - 2)) + 4 * beta + 11 * math.exp(-n / 5)
        c5 = v <= 25 / n and math.exp(v) <= 1 + 50 / n
        c6 = 136 / n <= 25 / math.sqrt(n)
        c7 = 1 + 50 / n <= 2.7
        if not (c1 and c2 and c3 and c4 and c5 and c6 and c7):
            ok = False; worst[n] = [c1, c2, c3, c4, c5, c6, c7]; break
    const = {"(3/(e/4))^(3/2)": (12 / math.e) ** 1.5, "27 (e/4)^(-1/2)": 27 * (4 / math.e) ** 0.5,
             "e^(27/12)": math.exp(27 / 12), "pi^2/(0.5*94)": math.pi**2 / 47,
             "(1+2.01e^-6)^4-1 over e^-6": ((1 + 2.01 * math.exp(-6)) ** 4 - 1) / math.exp(-6),
             "sum_j e^(-6 j^2) - 1 over 2e^-6": (sum(math.exp(-6 * j * j) for j in range(-20, 21)) - 1) / (2 * math.exp(-6)),
             "9.5*43.2*39.2": 9.5 * 43.2 * 39.2, "9.5*43.2*9.3": 9.5 * 43.2 * 9.3,
             "max over v in [0,1/4] of (1-v)^-2 - 1 - 4v": max((1 - v) ** -2 - 1 - 4 * v for v in np.linspace(0, 0.25, 1001))}
    cok = (const["(3/(e/4))^(3/2)"] <= 9.3 and const["27 (e/4)^(-1/2)"] <= 33 and const["e^(27/12)"] <= 9.5
           and const["pi^2/(0.5*94)"] >= 0.2 and const["(1+2.01e^-6)^4-1 over e^-6"] <= 11
           and const["sum_j e^(-6 j^2) - 1 over 2e^-6"] <= 1.005 and const["9.5*43.2*39.2"] <= 16100
           and const["9.5*43.2*9.3"] <= 3820 and const["max over v in [0,1/4] of (1-v)^-2 - 1 - 4v"] <= 0)
    return {"n_range": [30, 200000], "first_failure": worst, "constants": const, "pass": bool(ok and cok)}

def d4(n, xp, eb, x):
    r0 = min(1 / 12, (1 - xp) / (8 * (2 / 3 + eb)))
    S = setup(n); sizes = S["sizes"]; nu = S["nu"]
    x0 = n * np.outer(nu, nu)[:2, :2].ravel()
    R = int(math.ceil((1 + S["beta"]) * n * r0 / 3 * 1.2)) + 2
    rng = np.arange(-R, R + 1); base = np.floor(x0).astype(int)
    g = np.stack(np.meshgrid(rng, rng, rng, rng, indexing="ij"), -1).reshape(-1, 4) + base
    n11, n12, n21, n22 = g.T
    n13 = sizes[0] - n11 - n12; n23 = sizes[1] - n21 - n22
    n31 = sizes[0] - n11 - n21; n32 = sizes[1] - n12 - n22; n33 = sizes[2] - n31 - n32
    N = np.stack([n11, n12, n13, n21, n22, n23, n31, n32, n33], 1)
    ok = (N >= 0).all(1); y = g - x0
    k = np.sqrt(np.einsum("ij,jk,ik->i", y, S["A"], y)) / n
    sel = ok & (k <= r0); N = N[sel]; k = k[sel]
    logPr = (2 * sum(gammaln(s + 1) for s in sizes) - gammaln(n + 1) - gammaln(N + 1).sum(1))
    Ssum = float(np.exp(logPr + (n * x / 2) * k**2 + eb * n * k**3).sum())
    main = (1 - x) ** -2
    bound = main + 136 * (1 - xp) ** -3 / n + (16100 + 3820 * eb) * (1 - xp) ** -3.5 / math.sqrt(n)
    return {"n": n, "x_plus": xp, "e_bar": eb, "x": x, "r0": r0, "sum_k_le_r0": Ssum, "(1-x)^-2": main,
            "sqrt_n_times_excess": math.sqrt(n) * (Ssum - main), "bound_of_iv": bound, "pass": bool(Ssum <= bound)}

out = {"note": "no random numbers"}
out["D1"] = [d1(n, 1 / 12) for n in (45, 46, 47, 90, 91, 92, 180, 181, 182)]
out["D2"] = [d2(n) for n in (30, 31, 32, 45, 46, 47, 90, 91, 92, 300, 301, 302, 3000, 3001, 3002)]
out["D3"] = d3()
out["D4"] = [d4(n, 0.2, 0.5, 0.2) for n in (45, 46, 47, 90, 91, 92, 180, 181, 182)] + \
            [d4(n, 0.5, 0.1, 0.5) for n in (72, 73, 74, 150, 151, 152)]
out["pass"] = bool(all(r["pass"] for r in out["D1"]) and all(r["pass"] for r in out["D2"]) and out["D3"]["pass"]
                   and all(r["pass"] for r in out["D4"]))
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("pass", out["pass"])
for r in out["D1"]: print({k: r[k] for k in ("n", "sizes", "overlaps_with_k_le_r0", "max_ell_over_3(1+gamma)k", "min_nab", "min_I_minus_lower", "max_logPr_minus_logbound", "pass")})
for r in out["D2"]: print(r)
print(out["D3"])
for r in out["D4"]: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
