"""Independent recheck for the independent check of a working note (recheckor's own code).

R1  [certified] J_1, J_2, m_crit = J_1/(2 J_2 ln 2), K_crit = (2m-1) + sqrt((2m-1)^2 - 1) in Arb ball arithmetic
    (python-flint), with cut points EPS = 1/2048 and Y = 9 (the author's script uses 1/128 and 8).
R2  [certified] an upper bound of theta_var/theta_low for the two-point law with equal masses at 1 -+ 81/100, at
    r = 15/16: I_Lambda(r) <= E I(rho(l)) for an own feasible pair, and J_psi(r) >= 2 int_{1/4096}^{6} ln(P_2/P^2), with
    P_2 written as the conditional normal integral 2 int_0^k phi(x)[Phi((k - r x)/s) - Phi((-k - r x)/s)] dx (not
    Plackett's identity).
Index  [exact rationals] coverage of the staircase of Theorem V(c): the sets [lo_j, (5/29) hi_j] cover [5/29, 1], and
    lo_j < 1 <= hi_j, for the 600 intervals of the record.
R4  [computed] Plackett's identity against scipy's bivariate normal distribution at random points.
R5  [computed] monotonicity of Jbar/r^2, I/r^2, J_psi <= Jbar, J_psi <= J_1 - M; the ratio inf_r I/J over t* for the
    heavy-minority law at K = 5.8 and 5.9 and the equal-mass law at a = 0.8 and 0.81.
R6  [computed] Lemma T2: det C(lam) = 3 e_2(lam), tr C = 2; gamma_{C(lam)}(T(k)) against p_3(k) across k, and
    J_{3,1}(lam) against J_{3,1}(1/3) (the "consequence" drawn from Lemma T2).
Berry-Esseen  [computed] Lemma L in d = 1: |Theta(sh, sh') - Theta(0, 0)|/(g (|sh| + |sh'|)) for A = He_3, A_x = g (w^2 w' + w w'^2),
    K_0 = [-k, 2k], as g -> 0.

Master seed 20261207 (numpy SeedSequence, entropy from fixed integers). Run: python recheck.py (a few minutes).
Writes recheck.json and console.txt next to this file.
"""
import json, math, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy import integrate, stats, optimize, special
import flint
from flint import arb, acb, ctx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20261207
out, lines = {}, []
def say(s):
    print(s, flush=True); lines.append(s)

t0 = time.time()
ctx.prec = 80
E0 = arb(1) / 2048
Y0 = arb(9)
s2 = acb(2).sqrt(); s2pi = (2 * acb.pi()).sqrt()
def erfP(z): return (z / s2).erf()
def dens(z): return (-(z * z) / 2).exp() / s2pi
def Phi(z): return (1 + (z / s2).erf()) / 2
def re(v): return acb(v).real
core1 = re(acb.integral(lambda y, an: (1 / erfP(y)).log(analytic=an), E0, Y0, rel_tol=1e-15, abs_tol=1e-15))
c0, cE = re(2 * dens(acb(0))), re(2 * dens(acb(E0)))
near_lo = E0 * (1 - (c0 * E0).log())
near_hi = E0 * (1 - (cE * E0).log())
tailP = re(2 * (dens(acb(Y0)) - Y0 * (1 - Phi(acb(Y0)))))
J1lo = 2 * (core1 + near_lo)
J1hi = 2 * (core1 + near_hi + tailP / re(erfP(acb(Y0))))
core2 = re(acb.integral(lambda y, an: 2 * y * y * dens(y) ** 2 / erfP(y) ** 2, E0, Y0, rel_tol=1e-15, abs_tol=1e-15))
tail2 = 2 * (Y0 * Y0 + 1) * (-(Y0 * Y0)).exp() / (2 * Y0) / (2 * arb.pi()) / re(erfP(acb(Y0))) ** 2
J2lo = 2 * (core2 + E0 * (-(E0 * E0)).exp() / 2)
J2hi = 2 * (core2 + E0 / 2 + tail2)
L2 = arb(2).log()
mlo, mhi = J1lo / (2 * J2hi * L2), J1hi / (2 * J2lo * L2)
kc = lambda m: (2 * m - 1) + ((2 * m - 1) ** 2 - 1).sqrt()
out["R1"] = dict(EPS="1/2048", Y=9, prec=ctx.prec, J1=[J1lo.str(12), J1hi.str(12)], J2=[J2lo.str(12), J2hi.str(12)],
                 m_crit=[mlo.str(12), mhi.str(12)], K_crit=[kc(mlo).str(12), kc(mhi).str(12)],
                 m_crit_in_2_001638_2_001640=bool(mlo > arb("2.001638") and mhi < arb("2.001640")),
                 K_crit_in_5_83518_5_83519=bool(kc(mlo) > arb("5.83518") and kc(mhi) < arb("5.83519")))
say("R1 J1 in [%s, %s], J2 in [%s, %s]" % (J1lo.str(10), J1hi.str(10), J2lo.str(10), J2hi.str(10)))
say("R1 m_crit in [%s, %s], K_crit in [%s, %s]; inside the note's intervals: %s %s" % (
    mlo.str(10), mhi.str(10), kc(mlo).str(10), kc(mhi).str(10), out["R1"]["m_crit_in_2_001638_2_001640"],
    out["R1"]["K_crit_in_5_83518_5_83519"]))

a = Fraction(81, 100); r = Fraction(15, 16)
lo, hi = 1 - a, 1 + a
def tob(q): return arb(q.numerator) / arb(q.denominator)
g = lambda y: 0.5 * float(lo) * math.tanh(y * float(lo)) + 0.5 * float(hi) * math.tanh(y * float(hi)) - float(r)
ys = optimize.brentq(g, 0, 50, xtol=1e-14)
rlo = Fraction(round(math.tanh(ys * float(lo)) * 2 ** 40), 2 ** 40)
rhi = (r - Fraction(1, 2) * lo * rlo) / (Fraction(1, 2) * hi)
assert -1 < rlo < 1 and -1 < rhi < 1
Hf = lambda x: (1 + x) / 2 * (1 + x).log() + (1 - x) / 2 * (1 - x).log()
Iup = (Hf(tob(rlo)) + Hf(tob(rhi))) / 2
rr = tob(r); sr = (1 - rr * rr).sqrt()
def P2(k):
    f = lambda x, an: dens(x) * (Phi((k - rr * x) / sr) - Phi((-k - rr * x) / sr))
    return 2 * acb.integral(f, 0, k, rel_tol=1e-13, abs_tol=1e-16)
Jlo_r = 2 * re(acb.integral(lambda k, an: (P2(k) / erfP(k) ** 2).log(analytic=an), arb(1) / 4096, arb(6),
                            rel_tol=1e-11, abs_tol=1e-12))
bound = Iup / Jlo_r * J1hi / L2
out["R2"] = dict(a="81/100", r="15/16", rho_lo=str(rlo), rho_hi=float(rhi), I_upper=Iup.str(12),
                 J_psi_lower=Jlo_r.str(12), ratio_upper=bound.str(10), below_0_99038=bool(bound < arb("0.99038")))
say("R2 a = 0.81, r = 15/16: I <= %s, J_psi >= %s, theta_var/theta_low <= %s; below 0.99038: %s" % (
    Iup.str(10), Jlo_r.str(10), bound.str(10), out["R2"]["below_0_99038"]))

cert = json.load(open(ROOT / "results" / "variance-infimum" / "certificate.json"))
iv = [(Fraction(x), Fraction(y)) for x, y in cert["ratio"]["intervals_list"]]
K0 = Fraction(29, 5)
ok_shape = all(l < 1 <= h for l, h in iv)
segs = sorted((l, min(Fraction(1), h / K0)) for l, h in iv)
cov, ok_cov = 1 / K0, True
for l, u in segs:
    if l > cov: ok_cov = False; break
    cov = max(cov, u)
ok_cov = ok_cov and cov >= 1
out["R3"] = dict(intervals=len(iv), shape_ok=ok_shape, covers_5_29_to_1=ok_cov)
say("Index staircase: %d intervals, lo < 1 <= hi: %s; [lo, 5 hi/29] cover [5/29, 1]: %s" % (len(iv), ok_shape, ok_cov))

rng = np.random.default_rng(np.random.SeedSequence([SEED, 4]))
def P2_plackett(k, r):
    f = lambda t: math.exp(-k * k / (1 + math.sin(t))) - math.exp(-k * k / (1 - math.sin(t)))
    return special.erf(k / math.sqrt(2)) ** 2 + integrate.quad(f, 0, math.asin(r), epsabs=1e-14)[0] / math.pi
def P2_mvn(k, r):
    mv = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
    return mv.cdf([k, k]) - mv.cdf([k, -k]) - mv.cdf([-k, k]) + mv.cdf([-k, -k])
errs = []
for _ in range(400):
    k, r_ = rng.uniform(0.02, 4), rng.uniform(0, 0.98)
    errs.append(abs(P2_plackett(k, r_) - P2_mvn(k, r_)))
out["R4"] = dict(points=400, max_abs_diff=max(errs))
say("R4 Plackett vs scipy bivariate normal, 400 points: max |diff| = %.2e" % max(errs))

def Pf(k): return special.erf(k / math.sqrt(2))
def P2f(k, r):
    s = math.sqrt(1 - r * r)
    f = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi) * (special.ndtr((k - r * x) / s) - special.ndtr((-k - r * x) / s))
    return 2 * integrate.quad(f, 0, k, epsabs=1e-15, epsrel=1e-12)[0]
def Jpsi(r, bar=False):
    def f(k):
        v = P2f(k, r) / Pf(k) ** 2
        return (v - 1) if bar else math.log(v)
    return 2 * (integrate.quad(f, 1e-9, 1, limit=200)[0] + integrate.quad(f, 1, 12, limit=200)[0])
J1f, J2f = float(J1lo.mid()), float(J2lo.mid())
tstar = math.log(2) / J1f
def Ilaw(r, pts, w):
    h = lambda y: -(y * r - sum(wi * math.log(math.cosh(y * li)) for li, wi in zip(pts, w)))
    res = optimize.minimize_scalar(h, bounds=(0, 200), method="bounded", options=dict(xatol=1e-12))
    return -res.fun
grid = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
Jv = [Jpsi(x) for x in grid]; Jb = [Jpsi(x, True) for x in grid]
Mv = [2 / math.sqrt(math.pi) * (math.sqrt(1 + x) + math.sqrt(1 - x) - math.sqrt(2)) for x in grid]
mono_bar = all(Jb[i] / grid[i] ** 2 <= Jb[i + 1] / grid[i + 1] ** 2 + 1e-9 for i in range(len(grid) - 1))
le_bar = all(Jv[i] <= Jb[i] + 1e-9 for i in range(len(grid)))
le_M = all(Jv[i] <= J1f - Mv[i] + 1e-8 for i in range(len(grid)))
laws = {"heavy K=5.8": (5.8,), "heavy K=5.9": (5.9,), "equal a=0.80": (0.80, "eq"), "equal a=0.81": (0.81, "eq")}
ratios = {}
for name, spec in laws.items():
    if len(spec) == 2:
        pts, w = [1 - spec[0], 1 + spec[0]], [0.5, 0.5]
    else:
        K = spec[0]; pts, w = [(K + 1) / (2 * K), (K + 1) / 2], [K / (K + 1), 1 / (K + 1)]
    Iv = [Ilaw(x, pts, w) for x in grid]
    q = [Iv[i] / Jv[i] / tstar for i in range(len(grid))]
    m = sum(wi * li * li for li, wi in zip(pts, w))
    ratios[name] = dict(m=m, limit_r0=1 / (2 * m * J2f) / tstar, min_on_grid=min(q), argmin=grid[q.index(min(q))],
                        I_over_r2_monotone=all(Iv[i] / grid[i] ** 2 <= Iv[i + 1] / grid[i + 1] ** 2 + 1e-9 for i in range(len(grid) - 1)))
out["R5"] = dict(grid=grid, Jbar_over_r2_nondecreasing=mono_bar, Jpsi_le_Jbar=le_bar, Jpsi_le_J1_minus_M=le_M, laws=ratios)
say("R5 Jbar/r^2 nondecreasing %s; J_psi <= Jbar %s; J_psi <= J_1 - M %s" % (mono_bar, le_bar, le_M))
for k_, v in ratios.items():
    say("R5 %s: m = %.5f, limit at r=0 over t* = %.5f, min over grid of (I/J)/t* = %.5f at r = %s" % (
        k_, v["m"], v["limit_r0"], v["min_on_grid"], v["argmin"]))

Q = np.linalg.qr(np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]], float).T)[0][:, 1:]
U = Q / np.linalg.norm(Q, axis=1, keepdims=True)
rng6 = np.random.default_rng(np.random.SeedSequence([SEED, 6]))
dev = 0.0
for _ in range(200):
    lam = rng6.dirichlet([1, 1, 1]); C = 3 * Q.T @ np.diag(lam) @ Q
    e2 = lam[0] * lam[1] + lam[0] * lam[2] + lam[1] * lam[2]
    dev = max(dev, abs(np.linalg.det(C) - 3 * e2), abs(np.trace(C) - 2))
def tri_prob(C, k):
    """gamma_C(T(k)), T(k) = {y : <u_a, y> <= sqrt2 k}, in polar coordinates after whitening."""
    S = np.linalg.cholesky(C); W = U @ S
    h = math.sqrt(2) * k
    def rad(th):
        e = np.array([math.cos(th), math.sin(th)]); c = W @ e
        return min(h / ci for ci in c if ci > 1e-15)
    f = lambda th: 1 - math.exp(-rad(th) ** 2 / 2)
    angs = sorted([math.atan2(-wv[0], wv[1]) % (2 * math.pi) for wv in W] + [math.atan2(wv[0], -wv[1]) % (2 * math.pi) for wv in W])
    br = [0.0] + angs + [2 * math.pi]
    return sum(integrate.quad(f, br[i], br[i + 1], epsabs=1e-13)[0] for i in range(len(br) - 1)) / (2 * math.pi)
def J31(lam):
    C = 3 * Q.T @ np.diag(lam) @ Q
    f = lambda v: math.log(1 / tri_prob(C, v))
    return 2 * (integrate.quad(f, 1e-8, 1, limit=100)[0] + integrate.quad(f, 1, 7, limit=100)[0])
eq = np.array([1 / 3] * 3)
Ceq = 3 * Q.T @ np.diag(eq) @ Q
rows = []
for lam in ([0.4, 0.3, 0.3], [0.5, 0.25, 0.25], [0.2, 0.4, 0.4], [0.5, 0.3, 0.2]):
    lam = np.array(lam); C = 3 * Q.T @ np.diag(lam) @ Q
    kap = [0.05, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0]
    ratio_k = [tri_prob(C, k) / tri_prob(Ceq, k) for k in kap]
    rows.append(dict(lam=lam.tolist(), small_window_factor=(3 * (lam[0] * lam[1] + lam[0] * lam[2] + lam[1] * lam[2])) ** -0.5,
                     kappa=kap, prob_ratio=ratio_k, J31=J31(lam)))
J31eq = J31(eq)
out["R6"] = dict(max_dev_det_trace=dev, J31_equal=J31eq, cases=rows)
say("R6 det C = 3 e_2 and tr C = 2 at 200 random shares: max deviation %.1e; J_{3,1}(1/3) = %.5f" % (dev, J31eq))
for rw in rows:
    say("R6 lam %s: small-window factor %.4f; gamma_C(T)/p_3 at kappa %s = %s; J_{3,1}(lam) = %.5f (%s than at equal shares)" % (
        rw["lam"], rw["small_window_factor"], rw["kappa"], ["%.4f" % x for x in rw["prob_ratio"]], rw["J31"],
        "larger" if rw["J31"] > J31eq else "smaller"))

def Theta(k, sh, shp, gam):
    """A = He_3, A_x = gam (w^2 w' + w w'^2); K = [-k, 2k] - sh, K' = [-k, 2k] - shp; correlation gam."""
    A = lambda w: w ** 3 - 3 * w
    phi = lambda w: math.exp(-w * w / 2) / math.sqrt(2 * math.pi)
    a, b = -k - sh, 2 * k - sh; ap, bp = -k - shp, 2 * k - shp
    s = math.sqrt(1 - gam * gam)
    def inner(w):
        m = gam * w; za, zb = (ap - m) / s, (bp - m) / s
        P0 = special.ndtr(zb) - special.ndtr(za)
        P1 = m * P0 + s * (phi(za) - phi(zb))
        P2_ = (m * m + s * s) * P0 + 2 * m * s * (phi(za) - phi(zb)) + s * s * (za * phi(za) - zb * phi(zb))
        P3 = (m ** 3 + 3 * m * s * s) * P0 + (3 * m * m * s + 2 * s ** 3) * (phi(za) - phi(zb)) + 3 * m * s * s * (za * phi(za) - zb * phi(zb)) + s ** 3 * (za * za * phi(za) - zb * zb * phi(zb))
        return P0, P1, P2_, P3
    def num(w):
        P0, P1, P2_, P3 = inner(w)
        return phi(w) * (A(w) * P0 + (P3 - 3 * P1) + gam * (w * w * P1 + w * P2_))
    den = integrate.quad(lambda w: phi(w) * inner(w)[0], a, b, epsabs=1e-15, epsrel=1e-13)[0]
    N = integrate.quad(num, a, b, epsabs=1e-15, epsrel=1e-13)[0]
    one = lambda lo_, hi_: integrate.quad(lambda w: phi(w) * A(w), lo_, hi_, epsabs=1e-15)[0] / integrate.quad(phi, lo_, hi_, epsabs=1e-15)[0]
    return N / den - one(a, b) - one(ap, bp)
r7 = []
for k in (0.3, 1.0, 2.0, 3.0):
    for gam in (0.2, 0.05, 0.0125):
        sh, shp = 0.1, -0.07
        q = abs(Theta(k, sh, shp, gam) - Theta(k, 0, 0, gam)) / (gam * (abs(sh) + abs(shp)))
        r7.append(dict(kappa=k, gamma=gam, quotient=q))
out["R7"] = r7
say("Berry-Esseen Lemma L, d = 1: quotient by kappa and gamma: " + "; ".join("k=%.1f g=%.4f: %.4f" % (x["kappa"], x["gamma"], x["quotient"]) for x in r7))

out["seconds"] = round(time.time() - t0, 1); out["seed"] = SEED
out["python_flint"] = flint.__version__; out["numpy"] = np.__version__
say("seconds %.0f" % (time.time() - t0))
json.dump(out, open(HERE / "recheck.json", "w"), indent=1)
open(HERE / "console.txt", "w").write("\n".join(lines) + "\n")
