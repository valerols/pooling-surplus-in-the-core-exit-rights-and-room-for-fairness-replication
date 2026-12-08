"""Independent recheck for the independent check of a working note (recheckor's own code).

Master seed: numpy default_rng([20261202, 7, k]) for block k. Nothing here is a proof; the checks look for errors.
Run from paper1a/:  python3 results/threeway-upper-types-recheck/recheck.py
Writes recheck.json and console.txt next to this file.
"""
import json, math, os, time
import numpy as np
from scipy import integrate, optimize
from scipy.special import ndtr
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
LOG = []
t0 = time.time()


def rng(k):
    return np.random.default_rng([20261202, 7, k])


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


Q = np.column_stack([np.array([1, -1, 0]) / math.sqrt(2), np.array([1, 1, -2]) / math.sqrt(6)])


def poly_measure(A, b):
    """Standard normal measure of the bounded polygon {z in R^2: A z <= b}, by slicing in x."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    verts = []
    k = len(b)
    for i in range(k):
        for j in range(i + 1, k):
            M = A[[i, j]]
            if abs(np.linalg.det(M)) < 1e-14:
                continue
            v = np.linalg.solve(M, b[[i, j]])
            if np.all(A @ v <= b + 1e-9 * (1 + np.abs(b))):
                verts.append(v)
    if not verts:
        return 0.0
    xs = np.sort(np.array(verts)[:, 0])
    if xs[-1] - xs[0] < 1e-14:
        return 0.0

    def slice_(x):
        u, l = np.inf, -np.inf
        for (a1, a2), bb in zip(A, b):
            if a2 > 1e-15:
                u = min(u, (bb - a1 * x) / a2)
            elif a2 < -1e-15:
                l = max(l, (bb - a1 * x) / a2)
        if u <= l:
            return 0.0
        return math.exp(-x * x / 2) / math.sqrt(2 * math.pi) * (ndtr(u) - ndtr(l))

    tot = 0.0
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 > 1e-14:
            tot += integrate.quad(slice_, x0, x1, epsabs=1e-15, epsrel=1e-12, limit=200)[0]
    return tot


def tri(c, s=1, m=(0, 0)):
    """{d : d in s T(c) - m} as A d <= b: q_a . s(d + m) <= 2c/sqrt3."""
    m = np.asarray(m, float)
    return s * Q, 2 * c / math.sqrt(3) - s * (Q @ m)


def p3(c):
    return poly_measure(*tri(c))


def setup(n):
    q, e = divmod(n, 3)
    sizes = sorted([q + 1] * e + [q] * (3 - e), reverse=True)
    nu = np.array(sizes, float) / n
    Snu = np.diag(nu) - np.outer(nu, nu)
    Sp = 3 * Q.T @ Snu @ Q
    w, V = np.linalg.eigh(Sp)
    Lt = V @ np.diag(np.sqrt(w)) @ V.T
    return sizes, nu, Sp, w, Lt


def exact_prob(n, kappa, s, m):
    """Pr(s g_t in T_nu(kappa) | F_R) in plane coordinates: d = e + m, e = Lt z, z standard normal.
    Constraint: s q_a . (Lt z + m) <= sqrt3 (1 - nu_a) kappa."""
    sizes, nu, Sp, w, Lt = setup(n)
    A = s * (Q @ Lt)
    b = math.sqrt(3) * (1 - nu) * kappa - s * (Q @ np.asarray(m, float))
    return poly_measure(A, b)


r1 = []
for c in [0.05, 0.3, 0.7, 1.0, 1.5, 2.5]:
    p = p3(c)
    best = -1
    for s in (1, -1):
        for start in rng(1).normal(size=(8, 2)) * (0.3 + c):
            res = optimize.minimize(lambda m: -poly_measure(*tri(c, s, m)), start, method="Nelder-Mead",
                                    options=dict(xatol=1e-9, fatol=1e-16, maxiter=2000))
            best = max(best, -res.fun)
    r1.append(dict(c=c, p3=p, max_over_shifts=best, rel_excess=(best - p) / p))
    log(f"R1 c={c}: p3={p:.12g} max_m F={best:.12g} rel excess={(best - p) / p:.2e}")
OUT["R1_G3_max_over_shifts"] = r1

r2 = dict(max_eig_dev_over_beta=0.0, max_Linv_dev_over_beta=0.0, max_dil_over_cprime=0.0, min_dil_nonmult=9.0,
          count_nonmult_dil_gt1=0, count_nonmult=0, exact_one_minus_nu_ok=True, beta_le_half=True)
for n in range(12, 601):
    beta = 2 / n + 4 / n ** 2
    if beta > 0.5:
        r2["beta_le_half"] = False
    sizes, nu, Sp, w, Lt = setup(n)
    r2["max_eig_dev_over_beta"] = max(r2["max_eig_dev_over_beta"], float(np.max(np.abs(w - 1)) / beta))
    Li = np.linalg.inv(Lt)
    r2["max_Linv_dev_over_beta"] = max(r2["max_Linv_dev_over_beta"], float(np.linalg.norm(Li - np.eye(2), 2) / beta))
    for sz in sizes:
        if Fraction(n - sz, n) > Fraction(2, 3) * (1 + Fraction(1, n)):
            r2["exact_one_minus_nu_ok"] = False
    dil = 0.0
    for a in range(3):
        x = np.array([1 - nu[bb] for bb in range(3)])
        x[a] = -(x.sum() - x[a])
        z = Li @ (math.sqrt(3) * Q.T @ x)
        dil = max(dil, float(np.max(Q @ z) / (2 / math.sqrt(3))))
    cp = (1 + 1 / n) * (1 + 2 * beta)
    r2["max_dil_over_cprime"] = max(r2["max_dil_over_cprime"], dil / cp)
    if n % 3:
        r2["count_nonmult"] += 1
        r2["min_dil_nonmult"] = min(r2["min_dil_nonmult"], dil)
        if dil > 1:
            r2["count_nonmult_dil_gt1"] += 1
log("R2", r2)
OUT["R2_lemmaB_constants"] = r2

r3 = []
for n in [12, 13, 14, 16, 17, 25, 50]:
    beta = 2 / n + 4 / n ** 2
    cp = (1 + 1 / n) * (1 + 2 * beta)
    for kappa in [0.3, 1.0, 2.0]:
        for s in (1, -1):
            best = -1
            for start in rng(3).normal(size=(6, 2)) * 0.3:
                res = optimize.minimize(lambda m: -exact_prob(n, kappa, s, m), start, method="Nelder-Mead",
                                        options=dict(xatol=1e-10, fatol=1e-16, maxiter=3000))
                best = max(best, -res.fun)
            p0 = exact_prob(n, kappa, s, (0, 0))
            bd = p3(cp * kappa)
            r3.append(dict(n=n, kappa=kappa, s=s, zero_shift=p0, max_shift=best, p3=p3(kappa), bound=bd,
                           excess_over_bound=best - bd))
log(f"Index largest (max_m prob - p3(c'_n kappa)) over {len(r3)} cases: {max(r['excess_over_bound'] for r in r3):.3e}")
for r in r3:
    if r["n"] in (13, 14) and r["kappa"] == 0.3:
        log(f"Index n={r['n']} s={r['s']}: zero shift {r['zero_shift']:.6f}, max over shifts {r['max_shift']:.6f}, "
            f"p3(0.3)={r['p3']:.6f}, bound {r['bound']:.6f}")
OUT["R3_lemmaB_statement"] = r3

r4 = []
sigma = 1.0
for case, (n, kind) in enumerate([(13, "skewed"), (14, "clusters"), (20, "uniform"), (13, "equal")]):
    g = rng(10 + case)
    if kind == "skewed":
        b = g.exponential(1.5, n) - 1.5
    elif kind == "clusters":
        b = np.where(np.arange(n) % 2 == 0, 2.0, -1.5)
    elif kind == "uniform":
        b = g.uniform(-2, 2, n)
    else:
        b = np.zeros(n)
    sizes, nu, Sp, w, Lt = setup(n)
    order = np.argsort(b)
    parts, i0 = [], 0
    for sz in sizes:
        parts.append(order[i0:i0 + sz])
        i0 += sz
    member = np.zeros((3, n))
    for a in range(3):
        member[a, parts[a]] = 1
    bbar = b.mean()
    Delta = member @ (b - bbar)
    mpi = math.sqrt(3) * Q.T @ Delta / (sigma * math.sqrt(n))
    beta = 2 / n + 4 / n ** 2
    cp = (1 + 1 / n) * (1 + 2 * beta)
    for kappa in [0.3, 1.0]:
        for s in (1, -1):
            E = g.normal() * sigma * math.sqrt(n)
            R = s * kappa * sigma * math.sqrt(n)
            a_t = (R - E) / n - bbar
            M = 200000
            xi = g.normal(size=(M, n)) * sigma
            eps = xi - xi.mean(1, keepdims=True) + E / n
            z = a_t + b + eps
            ZN = z.sum(1)
            assert np.allclose(ZN, R)
            ok = np.ones(M, bool)
            for a in range(3):
                ZC = ZN - z[:, parts[a]].sum(1)
                ok &= (ZC * ZN >= 0)
            ph = ok.mean()
            se = math.sqrt(ph * (1 - ph) / M)
            pq = exact_prob(n, kappa, s, mpi)
            bd = p3(cp * kappa)
            r4.append(dict(n=n, types=kind, kappa=kappa, s=s, shift_norm=float(np.linalg.norm(mpi)), sim=ph, se=se,
                           quad=pq, z=(ph - pq) / se, bound=bd))
            log(f"R4 n={n} {kind} |m|={np.linalg.norm(mpi):.2f} kappa={kappa} s={s}: sim {ph:.5f} (se {se:.1e}) "
                f"quad {pq:.5f} z={(ph - pq) / se:.2f} bound {bd:.5f}")
OUT["R4_end_to_end"] = r4


def h(k):
    return -math.log(p3(k))


area_coef = 6 * math.sqrt(3)
eps0 = 1e-4
small = eps0 * (math.log(2 * math.pi / area_coef) - 2 * math.log(eps0) + 2)
body = integrate.quad(h, eps0, 1, limit=200, epsabs=1e-13)[0] + integrate.quad(h, 1, 12, limit=200, epsabs=1e-14)[0]
J31 = 2 * (small + body)
s0 = 1 / math.sqrt(2 * math.pi)
th = math.log(3) / (s0 * J31)
log(f"R5 J_31 = {J31:.10f}, ln3/(s0 J_31) = {th:.11f}; small-c ratio p3/(area/2pi) at 1e-3: "
    f"{p3(1e-3) / (area_coef * 1e-6 / (2 * math.pi)):.8f}")
hb = max(h(k) + math.log(1 - math.exp(-k * k)) for k in np.linspace(0.02, 5, 60))
log(f"R5 max of h(k) - (-ln(1 - e^-k^2)) on [0.02, 5]: {hb:.2e} (must be <= 0)")
T3000 = math.ceil(1.1 * th * 3000 ** 1.5)
log(f"R5 T at n=3000, theta = 1.1 ln3/(s0 J): {T3000}; n ln3 - 1.005 theta s0 J n = "
    f"{3000 * math.log(3) * (1 - 1.005 * 1.1):.1f}")
cert = json.load(open(os.path.join(HERE, "..", "sharp", "constants_certified.json")))["theta_three"]
log(f"R5 certified theta_three {cert}; computed value inside: {cert[0] <= th <= cert[1]}")
OUT["R5_constants"] = dict(J31=J31, theta=th, h_disc_bound_max=hb, T_n3000=T3000, certified=cert,
                           inside=bool(cert[0] <= th <= cert[1]))

r6 = []
for k in (4, 5):
    g = rng(20 + k)
    M = 400000
    G = g.normal(size=(M, k))
    X = G - G.mean(1, keepdims=True)
    for c in (0.3, 1.0, 2.0):
        for s in (1, -1):
            base = (np.max(s * X, 1) <= c)
            worst = -99.0
            for _ in range(40):
                d = g.normal(size=k) * g.choice([0.1, 0.5, 1.5])
                d -= d.mean()
                sh = (np.max(s * (X + d), 1) <= c)
                diff = sh.astype(float) - base
                sd = diff.std()
                zz = diff.mean() / (sd / math.sqrt(M)) if sd > 0 else 0.0
                worst = max(worst, zz)
            r6.append(dict(k=k, c=c, s=s, F0=float(base.mean()), max_z_excess=worst))
log("R6 largest z of F(delta) - F(0) for simplices:", max(r["max_z_excess"] for r in r6))
OUT["R6_simplex"] = r6

ok = True
for n in range(12, 400):
    q, e = divmod(n, 3)
    sizes = [q + 1] * e + [q] * (3 - e)
    cnt = math.factorial(n) // math.prod(math.factorial(x) for x in sizes)
    if cnt > 3 ** n or math.log(cnt) < n * math.log(3) - 4 / n - 2 * math.log(n + 1):
        ok = False
log("Berry-Esseen 3^n e^(-4/n)/(n+1)^2 <= |Pi_n| <= 3^n for n = 12..399:", ok)
OUT["R7_count"] = ok
OUT["seconds"] = time.time() - t0
OUT["seed"] = "numpy default_rng([20261202, 7, k]), k = block"
json.dump(OUT, open(os.path.join(HERE, "recheck.json"), "w"), indent=1, default=float)
open(os.path.join(HERE, "console.txt"), "w").write("\n".join(LOG) + f"\nseconds {OUT['seconds']:.0f}\n")
