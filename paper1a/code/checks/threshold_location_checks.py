r"""threshold_location_checks.py: the second moment of regular covers on the face of shared sets, its limit for many
sets, and two facts about games made of independent markets. Paper 1A, Appendix on the core-thickening threshold.
Floating point: every number written here is COMPUTED or ESTIMATED, none is certified.

Model and notation (as in Proposition 45 (prop:covers)). p_k(b) = P(max_j (G_j - Gbar) <= b) for k independent standard normals G_j with
mean Gbar (p_1(b) = 1{b >= 0}); A_m = 2 int_0^inf ln(1/p_m); a_{m,r} = sqrt((m - r)/r) sqrt((m - 1)/m);
theta_{m,r} = ln C(m, r) a_{m,r}/(s0 A_m), s0 = 1/sqrt(2 pi). Two fully balanced (m, r) covers are on the face F_s when
they share their first s sets and, given the pattern A cap {1..s} of a member, the rest of its two patterns are drawn
independently and uniformly. On F_s, in a market at threshold c (in the units of G), the probability that all
complements of both covers have zero slack is
    p2_{m,s}(c) = E[p_s(c + (1 - sig) d) p_{m-s}(c - sig d)^2],   sig = s/m,  d ~ N(0, m/(s (m - s))),
and p_m(c) = E[p_s(c + (1 - sig) d) p_{m-s}(c - sig d)] (the same decomposition for one cover). With
psi = ln p2 - 2 ln p_m >= 0, B_{m,s} = 2 int_0^inf psi and I_{m,r,s} the entropy of A cap {1..s} for A a uniform
r-subset of {1..m}, the second-moment ratio of the face is theta_face = I_{m,r,s} a_{m,r}/(s0 B_{m,s}).

Parts.
 A. The face formula. A1: the decomposition of p_m against p_m itself, on a grid of (m, s, c). A2: psi >= 0 on the
    grid. A3: the exact covariance of the two covers' cut sums, built member by member, against the covariance of the
    representation behind the formula. A4: Monte Carlo of the probability that both covers pass one market, member
    by member, against p2 (seeds numpy default_rng([MASTER, 1, m, r, s, index])). A5: k = 4 to 7 partitions (r = 1)
    against the shared-parts face of the earlier Monte Carlo probe (results/second_moment_probe_k*.json, family F1).
    A6: convergence (twice the nodes in both integrals).
 B. Finite m: theta_{m,r}, theta_face for every s (or a list of s for m >= 32), the smallest over s and whether the
    face binds (smallest below theta_{m,r}); for each m the best r of min(theta_{m,r}, smallest face value).
 C. The limit of many sets: iota(u) = max_s [-s^2/2 - ln Phi(u - s)] by its parametric form, A_inf = 2 int iota
    (against the certified enclosure [2.3014158699, 2.3014159147]), theta_inf, and for sig in (0, 1)
    D_sig(c) = 2 iota(c) - min_d [sig iota(c + (1 - sig) d) + 2 (1 - sig) iota(c - sig d) + sig (1 - sig) d^2/2],
    F(sig) = sig A_inf/(2 int_0^inf D_sig); the pointwise margin D_sig - sig iota; F(0+) from the limit integrand; the
    bound F theta_inf. Also finite-m values of B_{m,s}/m against 2 int D_sig at s = sig m.
 D. Games made of independent markets, n = 6, standard normal shocks and noise, zero types. Held: some balanced
    collection of proper coalitions with zero slack at the market split in every market (linear program over all 62
    proper coalitions, HiGHS). For T = 3, 5, 8: 3,000 games of 2T markets (seed default_rng([MASTER, 2, T])); every
    game held in all 2T markets must be held in each block of T (deterministic count of violations, expected 0);
    h(2T) against h(T)^2 with standard errors.
 E. A market that kills every balanced collection: 400 held games of T = 3 markets (seed default_rng([MASTER, 3]));
    a market with positions R/n + y_i, y summing to zero, 0 < R < min over proper S of |y(S)|, is added; the game must
    no longer be held.

  python checks/threshold_location_checks.py       # about 3 minutes on 4 cores; writes results/threshold-location/
Master seed MASTER = 20261202.
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import integrate, optimize, special
from scipy.optimize import linprog
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kway_independent as kw
import runmeta

VERSION = "1.0"
MASTER = 20261202
S0 = 1 / math.sqrt(2 * math.pi)
RES = Path(__file__).resolve().parents[2] / "results" / "threshold-location"
A_INF_CERT = (2.3014158699, 2.3014159147)
M_HC_CERT = (1.0075194, 1.0075755)
RAY = kw._rule(48, 6)
PROCESSES = int(sys.argv[sys.argv.index("--processes") + 1]) if "--processes" in sys.argv else 4


def lnp(k, b, ray=None):
    b = np.atleast_1d(np.asarray(b, float)); out = np.full(b.shape, -np.inf)
    if k == 1:
        out[b >= 0] = 0.0
        return out
    ray = RAY if ray is None else ray
    pos = b > 0
    if not pos.any():
        return out
    bb = b[pos]; res = np.empty_like(bb); sx = 1 / math.sqrt(k); y = bb * math.sqrt(k) / (k - 1)
    sm = bb < 1e-3
    if sm.any():
        res[sm] = kw.lnvolphi(k) + (k - 1) * np.log(bb[sm]) - k * (k - 1) * bb[sm] ** 2 / (2 * (k + 1))
    big = ~sm
    if big.any():
        Cb = bb[big]; yb = y[big]
        g = lambda lam: k * sx * (sx * lam - kw._r(sx * lam, Cb))
        lo = np.zeros(len(yb)); hi = np.ones(len(yb))
        for _ in range(200):
            m = g(hi) < 0
            if not m.any():
                break
            hi[m] *= 2
        for _ in range(110):
            mid = (lo + hi) / 2; m = g(mid) > 0
            hi = np.where(m, mid, hi); lo = np.where(m, lo, mid)
        lam = (lo + hi) / 2; T = sx * lam
        K = k * kw._K_real(T, Cb); sd = np.sqrt(kw._K2_real(T, Cb))
        ea = complex(math.cos(5 * math.pi / 8), math.sin(5 * math.pi / 8))
        V = np.minimum(np.maximum(12.0, 60 * sd / (abs(math.cos(5 * math.pi / 8)) * (k - 1) * yb)), 400.0)
        v = ray[0][None, :] * V[:, None]; w = ray[1][None, :] * V[:, None]
        s = lam[:, None] + (v / sd[:, None]) * ea
        L = k * kw.ln_M_vec(sx * s, np.broadcast_to(Cb[:, None], s.shape))
        I = np.sum(w * np.exp(L - K[:, None]), 1) * ea / sd
        res[big] = 0.5 * math.log(2 * math.pi) + K + np.log(I.imag / math.pi)
    out[pos] = res
    return out


def lnp2(m, s, cs, power=2, nd=240):
    """Ln E[p_s(c + (1 - sig) d) p_{m-s}(c - sig d)^power], d ~ N(0, m/(s (m - s))), for an array of c > 0."""
    sig = s / m; sd = math.sqrt(m / (s * (m - s))); xg, wg = np.polynomial.legendre.leggauss(nd)
    cs = np.atleast_1d(np.asarray(cs, float))
    half = max(14 * sd, 3.0)
    lo = np.maximum(-cs / (1 - sig), -half); hi = np.minimum(cs / sig, half)
    d = 0.5 * (hi - lo)[:, None] * xg[None, :] + 0.5 * (hi + lo)[:, None]; w = 0.5 * (hi - lo)[:, None] * wg[None, :]
    C = np.broadcast_to(cs[:, None], d.shape)
    v = lnp(s, (C + (1 - sig) * d).ravel()).reshape(d.shape) + power * lnp(m - s, (C - sig * d).ravel()).reshape(d.shape)
    v = v - 0.5 * (d / sd) ** 2
    ref = np.max(v, 1)
    return ref + np.log(np.sum(w * np.exp(v - ref[:, None]), 1)) - math.log(sd * math.sqrt(2 * math.pi))


def cgrid(n=120, cmin=1e-7, cmax=12.0):
    xg, wg = np.polynomial.legendre.leggauss(n); a, b = math.log(cmin), math.log(cmax)
    x = a + (b - a) * (xg + 1) / 2; c = np.exp(x)
    return c, (b - a) / 2 * wg * c


def A_and_B(m, slist, nc=120, nd=240):
    c, w = cgrid(nc); l1 = lnp(m, c); A = 2 * float(np.sum(w * (-l1))); B = {}
    for s in slist:
        B[s] = 2 * float(np.sum(w * (lnp2(m, s, c, nd=nd) - 2 * l1)))
    return A, B


def lnC(m, r):
    return special.gammaln(m + 1) - special.gammaln(r + 1) - special.gammaln(m - r + 1)


def I_face(m, r, s):
    """Entropy of A cap {1..s}, A a uniform r-subset of {1..m}: sum_j P(|B| = j) ln(C(m, r)/C(m - s, r - j))."""
    tot = 0.0
    for j in range(0, min(s, r) + 1):
        if r - j > m - s:
            continue
        lcb = lnC(m - s, r - j); P = math.exp(lnC(s, j) + lcb - lnC(m, r))
        tot += P * (lnC(m, r) - lcb)
    return tot


def a_mr(m, r):
    return math.sqrt((m - r) / r) * math.sqrt((m - 1) / m)


def part_A():
    out = {}
    cs = np.array([0.05, 0.3, 1.0, 2.5, 5.0])
    worst = 0.0; minpsi = np.inf
    for m, s in [(4, 1), (4, 2), (4, 3), (5, 2), (7, 1), (7, 3), (7, 6), (12, 5), (24, 1), (24, 12), (48, 6)]:
        l1 = lnp(m, cs); ls = lnp2(m, s, cs, power=1); l2 = lnp2(m, s, cs, power=2)
        worst = max(worst, float(np.max(np.abs(ls - l1)))); minpsi = min(minpsi, float(np.min(l2 - 2 * l1)))
    out["A1_decomposition_max_abs_error_ln_p"] = worst
    out["A2_min_psi_on_grid"] = minpsi

    rows3, rows4 = [], []
    for (m, r, s) in [(4, 1, 1), (4, 2, 1), (4, 2, 2), (5, 2, 2), (6, 2, 3)]:
        pats = list(itertools.combinations(range(m), r)); C = len(pats); rho = r / m
        comp = {}
        for A in pats:
            b = tuple(x for x in A if x < s)
            comp.setdefault(b, []).append(A)
        L = 1
        for b in comp:
            L = L * len(comp[b]) // math.gcd(L, len(comp[b]))
        n = C * L
        F1 = np.zeros((n, m)); F2 = np.zeros((n, m)); i = 0
        for A in pats:
            b = tuple(x for x in A if x < s); completions = comp[b]; per = L // len(completions)
            for A2 in completions:
                for _ in range(per):
                    F1[i, list(A)] = 1; F2[i, list(A2)] = 1; i += 1
        assert i == n
        F1 -= rho; F2 -= rho
        cov_members = np.vstack([F1.T, F2.T]) @ np.vstack([F1.T, F2.T]).T
        Lm = np.zeros((2 * m, 2 * m - s))
        Lm[:m, :m] = np.eye(m) - 1.0 / m
        Lm[m:m + s, :m] = Lm[:s, :m]
        for j in range(s, m):
            Lm[m + j, s:m] += 1.0 / (m - s)
            Lm[m + j, :m] -= 1.0 / m
            Lm[m + j, m:] -= 1.0 / (m - s)
            Lm[m + j, m + (j - s)] += 1.0
        v = n * rho * (1 - rho); scale = v / (1 - 1 / m)
        diff = float(np.max(np.abs(cov_members - scale * (Lm @ Lm.T))))
        rows3.append(dict(m=m, r=r, s=s, n=n, max_abs_cov_difference=diff, scale=scale))
        for idx, c in enumerate([0.4, 1.0, 1.8]):
            rng = np.random.default_rng([MASTER, 1, m, r, s, idx]); N = 400_000; hits = 0; hits1 = 0
            wthr = c * math.sqrt(v / (1 - 1 / m))
            for _ in range(8):
                e = rng.standard_normal((N // 8, n))
                W1 = e @ F1; W2 = e @ F2
                ok1 = W1.max(1) <= wthr; ok2 = W2.max(1) <= wthr
                hits += int(np.sum(ok1 & ok2)); hits1 += int(np.sum(ok1))
            p2 = math.exp(float(lnp2(m, s, np.array([c]))[0])); p1 = math.exp(float(lnp(m, np.array([c]))[0]))
            ph = hits / N; ph1 = hits1 / N
            z2 = (ph - p2) / math.sqrt(p2 * (1 - p2) / N); z1 = (ph1 - p1) / math.sqrt(p1 * (1 - p1) / N)
            rows4.append(dict(m=m, r=r, s=s, n=n, c=c, draws=N, seed=[MASTER, 1, m, r, s, idx], p2_formula=p2,
                              p2_mc=ph, z_p2=z2, p1_formula=p1, p1_mc=ph1, z_p1=z1))
    out["A3_covariance"] = rows3
    out["A4_monte_carlo"] = rows4
    out["A4_max_abs_z"] = max(max(abs(x["z_p2"]), abs(x["z_p1"])) for x in rows4)

    rows5 = []
    for k in [4, 5, 6, 7]:
        p = Path(__file__).resolve().parents[2] / "results" / f"second_moment_probe_k{k}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        A, B = A_and_B(k, list(range(1, k)))
        for rr in d["results"]:
            if rr["family"] == "F1" and not rr.get("skipped"):
                s = rr["s"]; mine = I_face(k, 1, s) * a_mr(k, 1) / (S0 * B[s])
                rows5.append(dict(k=k, s=s, here=mine, probe=rr["ratio"], probe_rel_err=rr.get("ratio_rel_err"),
                                  rel_difference=(mine - rr["ratio"]) / rr["ratio"]))
    out["A5_against_probe"] = rows5

    rows6 = []
    for m, s in [(7, 3), (24, 1), (24, 12)]:
        A, B = A_and_B(m, [s]); A2, B2 = A_and_B(m, [s], nc=240, nd=480)
        rows6.append(dict(m=m, s=s, A=A, A_fine=A2, B=B[s], B_fine=B2[s], rel_change_B=abs(B2[s] / B[s] - 1)))
    out["A6_convergence"] = rows6
    return out


def _B_task(ms):
    m, s = ms
    c, w = cgrid(); l1 = lnp(m, c)
    return ms, 2 * float(np.sum(w * (lnp2(m, s, c) - 2 * l1)))


def _A_task(m):
    c, w = cgrid()
    return m, 2 * float(np.sum(w * (-lnp(m, c))))


MS_B = [4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64]


def s_list(m):
    if m <= 24:
        return list(range(1, m))
    return sorted(set([1, 2, 3, 4, 6, 8, m // 4, m // 2, 3 * m // 4, m - 2, m - 1]))


def part_B(pool):
    rows = []; best_per_m = []
    Avals = dict(pool.map(_A_task, MS_B))
    Bvals = dict(pool.map(_B_task, [(m, s) for m in MS_B for s in s_list(m)]))
    for m in MS_B:
        sl = s_list(m); A = Avals[m]; B = {s: Bvals[(m, s)] for s in sl}
        best = None
        for r in range(1, m):
            th = lnC(m, r) * a_mr(m, r) / (S0 * A)
            faces = {s: I_face(m, r, s) * a_mr(m, r) / (S0 * B[s]) for s in sl}
            smin = min(faces, key=faces.get)
            rec = dict(m=m, r=r, theta_mr=th, face_min=faces[smin], face_argmin_s=smin,
                       binds=bool(faces[smin] < th * (1 - 1e-9)), allowed=min(th, faces[smin]))
            if m <= 12:
                rec["faces"] = faces
            rows.append(rec)
            if best is None or rec["allowed"] > best["allowed"]:
                best = rec
        best_per_m.append(dict(m=m, A_m=A, B_over_m={s: B[s] / m for s in sl}, best_r=best["r"],
                               theta_mr=best["theta_mr"], face_min=best["face_min"], face_argmin_s=best["face_argmin_s"],
                               allowed=best["allowed"], binds=best["binds"]))
        print("  m = %d: best r = %d, theta_mr = %.5f, smallest face %.5f (s = %d), binds = %s" % (
            m, best["r"], best["theta_mr"], best["face_min"], best["face_argmin_s"], best["binds"]), flush=True)
    return dict(rows=rows, best_per_m=best_per_m)


def nu_f(x):
    """nu(x) = chi(x) - x, chi(x) = phi(x)/Phi(-x); an asymptotic series where the difference cancels (x >= 30)."""
    if x < 30:
        return math.sqrt(2 / math.pi) / special.erfcx(x / math.sqrt(2)) - x
    return 1 / x - 2 / x ** 3 + 10 / x ** 5 - 74 / x ** 7


def iota_param(x):
    """(nu(x), iota(nu(x))), iota(nu(x)) = -chi^2/2 - ln Phi(-x), in the scaled form for x > 3."""
    u = nu_f(x); h = u + x
    if x <= 3:
        return u, -h * h / 2 - special.log_ndtr(-x)
    return u, -u * (h + x) / 2 - math.log(special.erfcx(x / math.sqrt(2)) / 2)


def iota(u):
    if u <= 0:
        return math.inf
    x = optimize.brentq(lambda x: nu_f(x) - u, -max(60.0, u + 10), max(10.0, 2 / u), xtol=1e-14, rtol=1e-15, maxiter=500)
    return iota_param(x)[1]


def R2(c, sig):
    f = lambda d: sig * iota(c + (1 - sig) * d) + 2 * (1 - sig) * iota(c - sig * d) + sig * (1 - sig) * d * d / 2
    lo = -c / (1 - sig) * (1 - 1e-12); hi = c / sig * (1 - 1e-12)
    r = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-11})
    return min(r.fun, f(0.0))


def int_D(sig):
    """2 int_0^inf D_sig."""
    return 2 * integrate.quad(lambda c: 2 * iota(c) - R2(c, sig), 0, 30, limit=300, points=[0.01, 0.1, 1, 3])[0]


def dio(u):
    """iota'(u) = -chi(x) at the point x with nu(x) = u (the envelope formula), so no difference quotient is needed."""
    x = optimize.brentq(lambda x: nu_f(x) - u, -max(60.0, u + 10), max(10.0, 2 / u), xtol=1e-14, rtol=1e-15, maxiter=500)
    return -(nu_f(x) + x)


def E0(c):
    """The limit of D_sig(c)/sig as sig -> 0: sup_d [2 iota(c) + 2 d iota'(c) - iota(c + d) - d^2/2]."""
    di = dio(c); ic = iota(c)
    f = lambda d: -(2 * ic + 2 * d * di - iota(c + d) - d * d / 2)
    r = optimize.minimize_scalar(f, bounds=(-c * (1 - 1e-12), 12), method="bounded", options={"xatol": 1e-11})
    return -min(r.fun, f(0.0))


def _C_task(task):
    kind, x = task
    if kind == "F":
        sig = x
        margins = [dict(sigma=sig, c=c, D_minus_sig_iota=2 * iota(c) - R2(c, sig) - sig * iota(c), sig_iota=sig * iota(c))
                   for c in [0.01, 0.1, 0.5, 1, 2, 4, 6]]
        return task, dict(two_int_D=int_D(sig), margins=margins)
    if kind == "E":
        return task, 2 * integrate.quad(E0, 0, 30, limit=300, points=[0.01, 0.1, 1, 3])[0]
    m, s = x
    c, w = cgrid(); l1 = lnp(m, c)
    return task, dict(A=2 * float(np.sum(w * (-l1))), B=2 * float(np.sum(w * (lnp2(m, s, c) - 2 * l1))),
                      two_int_D=int_D(s / m))


SIGS = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99]


def part_C(pool):
    out = {}
    Ainf = 2 * (integrate.quad(iota, 0, 1, limit=200, points=[1e-6, 1e-3])[0] + integrate.quad(iota, 1, 40, limit=200)[0])
    xs = np.linspace(0.5, 1 - 1e-6, 200001); Hc = (-xs * np.log(xs) - (1 - xs) * np.log(1 - xs)) * np.sqrt(xs / (1 - xs))
    M = float(Hc.max()); xstar = float(xs[np.argmax(Hc)]); th = M / (S0 * Ainf)
    out.update(A_inf=Ainf, A_inf_inside_certified=bool(A_INF_CERT[0] <= Ainf <= A_INF_CERT[1]), M=M, x_star=xstar,
               theta_inf=th)
    tasks = [("F", s) for s in SIGS] + [("E", 0)] + [("m", (m, int(round(sg * m)))) for m in [32, 64, 128]
                                                    for sg in [0.25, 0.5]]
    res = dict(pool.map(_C_task, tasks))
    Fs = []; margins = []
    for sig in SIGS:
        r = res[("F", sig)]; F = sig * Ainf / r["two_int_D"]
        Fs.append(dict(sigma=sig, int_D=r["two_int_D"] / 2, F=F, bound=F * th)); margins += r["margins"]
        print("  sigma = %.3f: F = %.5f, F theta_inf = %.5f" % (sig, F, F * th), flush=True)
    out["F"] = Fs
    out["margins"] = margins
    out["min_relative_margin"] = min(x["D_minus_sig_iota"] / x["sig_iota"] for x in margins)
    out["F_0plus"] = Ainf / res[("E", 0)]
    out["bound_0plus"] = out["F_0plus"] * th
    fin = []
    for m in [32, 64, 128]:
        for sg in [0.25, 0.5]:
            s = int(round(sg * m)); r = res[("m", (m, s))]
            fin.append(dict(m=m, s=s, B_over_m=r["B"] / m, limit_2int_D=r["two_int_D"], A_over_m=r["A"] / m,
                            A_inf=Ainf))
    out["finite_m_against_limit"] = fin
    return out


N6 = 6
COAL = [S for k in range(1, N6) for S in itertools.combinations(range(N6), k)]
INC = np.zeros((N6, len(COAL)))
for j, S in enumerate(COAL):
    INC[list(S), j] = 1.0


def zero_slack(z):
    """z: (T, n) positions. Boolean vector over proper coalitions: zero slack in every market."""
    R = z.sum(1); Z = z @ INC
    return np.all(Z * R[:, None] >= 0, axis=0)


def held(mask):
    if not mask.any():
        return False
    A = INC[:, mask]
    res = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=np.ones(N6), bounds=(0, None), method="highs")
    return res.status == 0


def part_D():
    rows = []
    for T in [3, 5, 8]:
        rng = np.random.default_rng([MASTER, 2, T]); G = 3000
        hT = []; h2T = []; viol = 0
        for _ in range(G):
            z = rng.standard_normal((2 * T, 1)) + rng.standard_normal((2 * T, N6))
            a = held(zero_slack(z[:T])); b = held(zero_slack(z[T:])); ab = held(zero_slack(z))
            if ab and not (a and b):
                viol += 1
            hT.append(a); hT.append(b); h2T.append(ab)
        hT = np.array(hT, float); h2T = np.array(h2T, float)
        p1 = hT.mean(); p2 = h2T.mean()
        se2 = math.sqrt(p2 * (1 - p2) / G); se1sq = 2 * p1 * math.sqrt(p1 * (1 - p1) / (2 * G))
        rows.append(dict(T=T, games=G, seed=[MASTER, 2, T], h_T=p1, h_2T=p2, h_T_squared=p1 * p1,
                         z=(p2 - p1 * p1) / math.sqrt(se2 ** 2 + se1sq ** 2), monotone_violations=viol))
        print("  T = %d: h(T) = %.4f, h(2T) = %.4f, h(T)^2 = %.4f, violations %d" % (T, p1, p2, p1 * p1, viol), flush=True)
    return rows


def part_E():
    rng = np.random.default_rng([MASTER, 3]); tried = 0; killed = 0; heldcount = 0
    while heldcount < 400:
        tried += 1
        z = rng.standard_normal((3, 1)) + rng.standard_normal((3, N6))
        if not held(zero_slack(z)):
            continue
        heldcount += 1
        y = rng.standard_normal(N6); y -= y.mean()
        my = float(np.min(np.abs(y @ INC))); R = my / 2
        znew = np.vstack([z, (R / N6 + y)[None, :]])
        if not held(zero_slack(znew)):
            killed += 1
    return dict(held_games=heldcount, games_drawn=tried, killed=killed, seed=[MASTER, 3])


def main():
    RES.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="numpy default_rng([MASTER, part, ...]) as listed in the docstring",
                         settings=dict(ray="Gauss-Legendre 48 x 6 panels", c_nodes=120, d_nodes=240))
    t0 = time.time(); out = {}
    print("Part A", flush=True); out["A"] = part_A()
    print("  A1 %.2e, A2 %.3e, A4 max |z| %.2f" % (out["A"]["A1_decomposition_max_abs_error_ln_p"],
                                                  out["A"]["A2_min_psi_on_grid"], out["A"]["A4_max_abs_z"]), flush=True)
    with Pool(PROCESSES) as pool:
        print("Part B", flush=True); out["B"] = part_B(pool)
        print("Part C", flush=True); out["C"] = part_C(pool)
    print("Part D", flush=True); out["D"] = part_D()
    print("Part E", flush=True); out["E"] = part_E()
    print("  E: killed %d of %d" % (out["E"]["killed"], out["E"]["held_games"]), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    out["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(RES / "threshold_location_checks.json", out)
    print("written", RES / "threshold_location_checks.json", "in %.0f s" % out["seconds"])


if __name__ == "__main__":
    main()
