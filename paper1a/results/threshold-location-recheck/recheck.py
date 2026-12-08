r"""recheck.py: independent recheck (independent check) of the numbers of a working note

Written by the independent checker without reading the author's check scripts' code (only their output records were read).
Master seed 20261203 (fixed integers); every random draw uses numpy default_rng([MASTER, part, ...]).

Parts
  R1  iota by direct maximization over s (not the parametric form), A_inf, M, theta_inf, F(sig), F(0+).
  R2  Proposition 4, Step 2: cross covariance of two explicit covers on the face, member by member, against the
      closed forms (j, l > s: s/(m(m - s)); otherwise as within one cover).
  index  p_k by a saddle-point Fourier integral (own code), checked against Monte Carlo; the face pair probability against
      a Monte Carlo of the two covers' cut sums; B_{m,s}, A_m, theta_{m,r} and face ratios at selected (m, r, s).
  R4  Lemma 11 on games of five members: a market with 0 < R < min_S |y(S)| leaves no balanced collection of
      zero-slack proper coalitions (LP feasibility, highspy through scipy).
  python recheck.py [part ...]     writes recheck.json next to this file
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import special, optimize, integrate
from scipy.optimize import linprog

MASTER = 20261203
OUT = Path(__file__).resolve().parent
S0 = 1 / math.sqrt(2 * math.pi)


def Ups(u, s):
    return -s * s / 2 - special.log_ndtr(u - s)


def iota(u):
    """Max over s of Upsilon(u, s); concave in s, maximizer in (0, 1/u) by Lemma 125(iii) (lem:hazard(iii))."""
    r = optimize.minimize_scalar(lambda s: -Ups(u, s), bounds=(0.0, 1.0 / u + 1.0), method="bounded",
                                 options={"xatol": 1e-13})
    return -r.fun


def iota_vec(us):
    return np.array([iota(float(u)) for u in np.atleast_1d(us)])


def A_inf():
    f = lambda u: iota(u)
    tot = 0.0
    for a, b in [(0, 1e-6), (1e-6, 1e-3), (1e-3, 0.1), (0.1, 1), (1, 3), (3, 6), (6, 12)]:
        tot += integrate.quad(f, a, b, limit=200, epsabs=1e-13, epsrel=1e-12)[0]
    return 2 * tot


def H(x):
    return -x * math.log(x) - (1 - x) * math.log(1 - x)


def M_const():
    r = optimize.minimize_scalar(lambda x: -H(x) * math.sqrt(x / (1 - x)), bounds=(0.5, 0.999), method="bounded",
                                 options={"xatol": 1e-12})
    return -r.fun, r.x


def R2_of(c, sig):
    lo, hi = -c / (1 - sig), c / sig
    f = lambda d: sig * iota(c + (1 - sig) * d) + 2 * (1 - sig) * iota(c - sig * d) + sig * (1 - sig) * d * d / 2
    eps = 1e-12 * (hi - lo)
    r = optimize.minimize_scalar(f, bounds=(lo + eps, 0.0), method="bounded", options={"xatol": 1e-12})
    return min(r.fun, f(0.0))


def D_sig(c, sig):
    return 2 * iota(c) - R2_of(c, sig)


def int_D(sig):
    f = lambda c: D_sig(c, sig)
    tot = 0.0
    for a, b in [(0, 1e-4), (1e-4, 1e-2), (1e-2, 0.3), (0.3, 1), (1, 2.5), (2.5, 5), (5, 9)]:
        tot += integrate.quad(f, a, b, limit=100, epsabs=1e-12, epsrel=1e-9)[0]
    return tot


def iota_prime(u, h=1e-6):
    return (iota(u + h) - iota(u - h)) / (2 * h)


def E0(c):
    """Lim D_sig(c)/sig = sup_d [2 iota(c) + 2 d iota'(c) - iota(c + d) - d^2/2] (d > -c), as stated in the note."""
    ip = iota_prime(c)
    f = lambda d: -(2 * iota(c) + 2 * d * ip - iota(c + d) - d * d / 2)
    r = optimize.minimize_scalar(f, bounds=(-c * (1 - 1e-12), 0.0), method="bounded", options={"xatol": 1e-12})
    return -min(r.fun, f(0.0))


def part_R1():
    A = A_inf(); M, xs = M_const(); th = M / (S0 * A)
    out = dict(A_inf=A, M=M, x_star=xs, theta_inf=th, F={})
    for sig in [0.001, 0.01, 0.05, 0.1, 0.5, 0.9]:
        ID = int_D(sig)
        out["F"][str(sig)] = dict(two_int_D=2 * ID, F=sig * A / (2 * ID), F_theta_inf=sig * A / (2 * ID) * th)
    tot = 0.0
    for a, b in [(1e-6, 1e-3), (1e-3, 0.1), (0.1, 1), (1, 3), (3, 6)]:
        tot += integrate.quad(E0, a, b, limit=100, epsrel=1e-8)[0]
    out["F_0plus"] = A / (2 * tot)
    out["F_0plus_theta_inf"] = A / (2 * tot) * th
    return out


def face_covers(m, r, s, L):
    """Two fully balanced (m, r) covers on the face F_s, as lists of patterns (n = C L_s copies arranged exactly)."""
    pats = [frozenset(p) for p in itertools.combinations(range(m), r)]
    C = len(pats)
    groups = {}
    for p in pats:
        groups.setdefault(frozenset(j for j in p if j < s), []).append(p)
    A, Ap = [], []
    for p in pats:
        same = groups[frozenset(j for j in p if j < s)]
        CB = len(same)
        k = L // CB
        for q in same:
            A += [p] * k; Ap += [q] * k
    return A, Ap, C


def part_R2():
    res = []
    for (m, r, s) in [(4, 1, 1), (4, 2, 1), (5, 2, 2), (6, 3, 2), (7, 2, 3), (6, 2, 4)]:
        pats = list(itertools.combinations(range(m), r))
        Bsizes = {}
        for p in pats:
            b = frozenset(j for j in p if j < s)
            Bsizes[b] = Bsizes.get(b, 0) + 1
        L = math.lcm(*Bsizes.values())
        A, Ap, C = face_covers(m, r, s, L)
        n = len(A); rho = r / m
        F = np.array([[(1.0 if j in a else 0.0) - rho for j in range(m)] for a in A])
        Fp = np.array([[(1.0 if j in a else 0.0) - rho for j in range(m)] for a in Ap])
        assert np.allclose(F.sum(0), 0) and np.allclose(Fp.sum(0), 0)
        cross = (F.T @ Fp) / n * (1 - 1 / m) / (rho * (1 - rho))
        within = (F.T @ F) / n * (1 - 1 / m) / (rho * (1 - rho))
        target = np.array([[(1 - 1 / m) if j == l else -1 / m for l in range(m)] for j in range(m)])
        exp_cross = target.copy()
        for j in range(s, m):
            for l in range(s, m):
                exp_cross[j, l] = s / (m * (m - s))
        res.append(dict(m=m, r=r, s=s, n=n, err_within=float(np.abs(within - target).max()),
                        err_cross=float(np.abs(cross - exp_cross).max())))
    return res


def chi(x):
    return math.sqrt(2 / math.pi) / special.erfcx(x / math.sqrt(2))


def xi_of_b(b):
    """x with chi(x) - x = b (vectorized bisection)."""
    b = np.asarray(b, float)
    lo = np.full(b.shape, -80.0); hi = np.maximum(3.0 / np.maximum(b, 1e-300), 10.0)
    for _ in range(120):
        mid = (lo + hi) / 2
        v = np.sqrt(2 / np.pi) / special.erfcx(mid / np.sqrt(2)) - mid
        big = v > b
        lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
    return (lo + hi) / 2


GW = np.polynomial.legendre.leggauss(128)
FAILED_SMALL_B = 0


def ln_pk(k, b):
    """Ln p_k(b) for b > 0 (array). With X_j iid N(0, 1): p_k(b) = Pr(all X_j <= b | sum X = 0)
    = sqrt(2 pi k) (1/2 pi) int_R M(lam + i u)^k du,  M(z) = E[e^{zX} 1{X <= b}] = e^{z^2/2} Phi(b - z)
    = (1/2) e^{b z - b^2/2} w(zeta),  zeta = (-u + i (lam - b))/sqrt 2  (w the Faddeeva function),
    lam the real saddle (lam = chi(lam - b), the tilted mean is zero). |M(lam + iu)| <= M(lam). The u-integral is taken
    on (0, inf) with u = U t/(1 - t), U = 1/sqrt(k L''), by Gauss-Legendre in t on panels."""
    b = np.atleast_1d(np.asarray(b, float))
    if k == 1:
        return np.where(b >= 0, 0.0, -np.inf)
    if k == 2:
        return np.log(special.erf(b))
    x = xi_of_b(b)
    lam = np.sqrt(2 / np.pi) / special.erfcx(x / np.sqrt(2))
    L2 = 1 / (1 + np.maximum(x, 0) ** 2)
    U = 1 / np.sqrt(k * L2)
    w0 = special.wofz(1j * x / np.sqrt(2)).real
    lnM0 = b * lam - b * b / 2 + np.log(w0 / 2)
    tot = np.zeros(b.shape)
    edges = np.concatenate([np.linspace(0, 0.9, 19), 1 - np.geomspace(0.05, 1e-7, 14)])
    nodes, weights = GW
    for a0, a1 in zip(edges[:-1], edges[1:]):
        t = (a1 - a0) / 2 * nodes + (a1 + a0) / 2
        jt = (a1 - a0) / 2 * weights / (1 - t) ** 2
        u = U[:, None] * (t / (1 - t))[None, :]
        zeta = (-u + 1j * x[:, None]) / np.sqrt(2)
        ratio = np.exp(1j * b[:, None] * u) * special.wofz(zeta) / w0[:, None]
        val = np.real(ratio ** k)
        tot += (val * jt[None, :]).sum(1) * U
    tot *= 2
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.log(np.sqrt(2 * np.pi * k) / (2 * np.pi) * tot) + k * lnM0
    bad = ~np.isfinite(out)
    if np.any(bad & (b > 1e-6)):
        raise RuntimeError("ln p_k failed at b = %r" % b[bad & (b > 1e-6)][:3])
    global FAILED_SMALL_B
    FAILED_SMALL_B += int(bad.sum())
    return np.where(bad, -np.inf, out)


def mc_pk(k, b, draws, rng):
    G = rng.standard_normal((draws, k))
    mx = (G - G.mean(1, keepdims=True)).max(1)
    return np.array([(mx <= bb).mean() for bb in b])


CN, CW = np.polynomial.legendre.leggauss(160)
DN, DW = np.polynomial.legendre.leggauss(200)


def p2_face(m, s, c):
    """(ln p_m(c), ln p2(c)) by the face formula, integral over d on (-c/(1-sig), c/sig) by Gauss-Legendre in a variable
    clustered at the ends."""
    sig = s / m
    v = m / (s * (m - s)); sd = math.sqrt(v)
    lo, hi = -c / (1 - sig), c / sig
    lo, hi = max(lo, -14 * sd), min(hi, 14 * sd)
    t = (DN + 1) / 2
    d = lo + (hi - lo) * (1 - np.cos(np.pi * t)) / 2
    jac = (hi - lo) * np.pi * np.sin(np.pi * t) / 2 * DW / 2
    a1 = ln_pk(s, c + (1 - sig) * d); a2 = ln_pk(m - s, c - sig * d)
    lw = np.log(jac) - d * d / (2 * v) - 0.5 * math.log(2 * math.pi * v)
    return special.logsumexp(lw + a1 + a2), special.logsumexp(lw + a1 + 2 * a2)


def B_and_A(m, s, cmin=1e-7, cmax=12.0):
    tt = (CN + 1) / 2 * (math.log(cmax) - math.log(cmin)) + math.log(cmin)
    cs = np.exp(tt); jw = CW / 2 * (math.log(cmax) - math.log(cmin)) * cs
    lnpm = ln_pk(m, cs)
    psi = []
    for c in cs:
        l1, l2 = p2_face(m, s, c)
        psi.append(l2 - 2 * l1)
    psi = np.array(psi)
    return 2 * (jw * psi).sum(), 2 * (jw * (-lnpm)).sum(), float(np.abs(np.array(
        [p2_face(m, s, c)[0] for c in cs[::40]]) - lnpm[::40]).max())


def entropy_B(m, r, s):
    """Shannon entropy of B(A) = A cap {1..s}, A a uniform r-subset of {1..m}."""
    C = math.comb(m, r); h = 0.0
    for j in range(0, min(s, r) + 1):
        cnt = math.comb(m - s, r - j)
        if cnt == 0:
            continue
        p = cnt / C
        h += math.comb(s, j) * p * -math.log(p)
    return h


def a_mr(m, r):
    return math.sqrt((m - r) / r) * math.sqrt((m - 1) / m)


def part_R3():
    rng = np.random.default_rng([MASTER, 3, 0])
    out = dict(pk_vs_mc=[], p2_vs_mc=[], faces=[])
    for k in [2, 3, 5, 8]:
        b = np.array([0.3, 0.8, 1.5])
        pf = np.exp(ln_pk(k, b)); pm = mc_pk(k, b, 400000, rng)
        se = np.sqrt(pm * (1 - pm) / 400000)
        out["pk_vs_mc"].append(dict(k=k, formula=pf.tolist(), mc=pm.tolist(), z=((pm - pf) / se).tolist()))
    for (m, r, s, c) in [(4, 2, 1, 0.6), (5, 2, 2, 0.5), (6, 3, 2, 0.7)]:
        pats = list(itertools.combinations(range(m), r))
        Bs = {}
        for p in pats:
            b = frozenset(j for j in p if j < s); Bs[b] = Bs.get(b, 0) + 1
        A, Ap, C = face_covers(m, r, s, math.lcm(*Bs.values()))
        n = len(A); rho = r / m
        F = np.array([[(1.0 if j in a else 0.0) - rho for j in range(m)] for a in A])
        Fp = np.array([[(1.0 if j in a else 0.0) - rho for j in range(m)] for a in Ap])
        scale = math.sqrt(1 - 1 / m) / math.sqrt(n * rho * (1 - rho))
        g = np.random.default_rng([MASTER, 3, m, r, s])
        hits1 = hits2 = 0; N = 400000
        for _ in range(4):
            eps = g.standard_normal((N // 4, n))
            W = eps @ F * scale; Wp = eps @ Fp * scale
            e1 = (W <= c).all(1); e2 = e1 & (Wp <= c).all(1)
            hits1 += e1.sum(); hits2 += e2.sum()
        p1m, p2m = hits1 / N, hits2 / N
        p1f, p2f = np.exp(p2_face(m, s, c))
        out["p2_vs_mc"].append(dict(m=m, r=r, s=s, c=c, n=n, p1_formula=p1f, p1_mc=p1m,
                                    z1=(p1m - p1f) / math.sqrt(p1f * (1 - p1f) / N), p2_formula=p2f, p2_mc=p2m,
                                    z2=(p2m - p2f) / math.sqrt(p2f * (1 - p2f) / N)))
    for (m, r, s) in [(4, 1, 1), (4, 1, 2), (4, 1, 3), (5, 2, 2), (7, 2, 6), (12, 4, 1), (12, 2, 1), (20, 3, 1),
                      (20, 3, 19), (64, 11, 1)]:
        B, A, dec = B_and_A(m, s)
        th = math.log(math.comb(m, r)) * a_mr(m, r) / (S0 * A)
        face = entropy_B(m, r, s) * a_mr(m, r) / (S0 * B)
        out["faces"].append(dict(m=m, r=r, s=s, A_m=A, B_ms=B, B_over_m=B / m, theta_mr=th, face_ratio=face,
                                 I_mu_s=entropy_B(m, r, s), decomposition_err=dec))
    for (m, s) in [(32, 8), (64, 32)]:
        B, A, _ = B_and_A(m, s)
        out["faces"].append(dict(m=m, s=s, B_over_m=B / m, A_over_m=A / m))
    return out


def part_R4():
    rng = np.random.default_rng([MASTER, 4, 0])
    n = 5
    props = [S for k in range(1, n) for S in itertools.combinations(range(n), k)]
    tried = killed = 0
    while tried < 300:
        b = rng.uniform(-0.5, 0.5, n)
        eps = rng.standard_normal(n)
        y = (b - b.mean()) + (eps - eps.mean())
        Y = min(abs(sum(y[i] for i in S)) for S in props)
        Rv = rng.uniform(0, Y)
        z = y + Rv / n
        zero_slack = [S for S in props if sum(z[i] for i in S) * Rv >= 0]
        if not zero_slack:
            tried += 1; killed += 1; continue
        Aeq = np.array([[1.0 if i in S else 0.0 for S in zero_slack] for i in range(n)])
        lp = linprog(np.zeros(len(zero_slack)), A_eq=Aeq, b_eq=np.ones(n), bounds=(0, None), method="highs")
        tried += 1
        killed += int(lp.status == 2)
    return dict(n=n, markets=tried, no_balanced_zero_slack_collection=killed)


def main():
    parts = sys.argv[1:] or ["R1", "R2", "R3", "R4"]
    t0 = time.time()
    path = OUT / "recheck.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update(dict(master_seed=MASTER, numpy=np.__version__, python=sys.version.split()[0]))
    for p in parts:
        out[p] = globals()["part_" + p]()
        if p == "R3":
            out[p]["failed_small_b_evaluations"] = FAILED_SMALL_B
        print(p, json.dumps(out[p], indent=1)[:3000], flush=True)
    out["seconds_last_run"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
