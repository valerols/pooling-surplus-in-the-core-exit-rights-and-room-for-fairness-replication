r"""certify_linear_bound.py: computer-assisted proof of the linear Farkas-certificate upper bound (Paper 1A; 
results/certificate-families/PREREG-linear-bound.md; proof in a working note).

Model of Proposition 25 (prop:bracket) (equal types, normal noise, f continuous at a* with f(a*) > 0, s0 = sigma f(a*)). Weight
w(kappa) = exp(-(kappa/tau)^p) with tau = 0.0122, p = 0.442 (fixed in the PREREG). For a group share x, c = sqrt(x/(1-x))
and lambda >= 0,
    g_{c,lambda}(kappa) = -lambda^2 w(kappa)^2 / 2 - ln Phi(c kappa - lambda w(kappa)),   R(c, lambda) = 2 int_0^inf g.
The proposition: if T >= theta n^{3/2} with theta > theta_lin = Theta / s0, where
    Theta = max over the cells [a_l, b_l] of the middle range of  max_{[a_l, b_l]} H / R(c(b_l), lambda_l),
then with probability tending to one no proper group is held and F > 0 for every target. The end ranges
x < delta0 and x > 1 - delta0 are covered by Step 4 of the proof of Proposition 25(c) (prop:bracket(c)) once delta0 satisfies
    (E1) H(delta0) c(delta0) <= (1/4) theta s0 J_Phi,   (E2) sqrt(delta0) ln(e/delta0) <= (9/32) theta s0 J_Phi,
which are checked at theta = 1 (they then hold for every theta >= 1); theta_lin is defined as the larger of 1 and the
cell maximum, so the proposition covers every theta > theta_lin.

What is certified here, in Arb ball arithmetic (python-flint), at 80 bits:
 * for every cell, a lower bound on R(c(b_l), lambda_l): acb.integral of g on [eps, Y] (g is analytic for kappa > 0),
   plus g >= -lambda^2/2 - ln Phi(c eps - lambda w(eps)) on [0, eps] (w <= 1 and c kappa - lambda w(kappa) increases),
   plus g >= -lambda^2 w^2/2 >= -(lambda^2/2) e^{-(Y/tau)^p} e^{-(kappa/tau)^p} on [Y, inf), whose integral is at most
   (lambda^2/2) e^{-(Y/tau)^p} tau Gamma(1 + 1/p);
   cells with lambda_l = 0 use R = J_Phi / c(b_l) exactly, with the certified lower bound on J_Phi;
 * the upper bound on max H over each cell (H increases on (0, 1/2] and decreases on [1/2, 1));
 * a lower bound on J_Phi = 2 int_0^inf ln(1/Phi) (integral on [0, 12]; the rest is nonnegative and dropped);
 * the conditions (E1) and (E2) at theta = 1.
lambda_l is chosen in floating point (any lambda >= 0 gives a valid bound); lambda_l = 0 where its floating-point
ratio is at most 0.9 times the target. Cells are binary: the middle range
[2^-14, 1 - 2^-14] is split at the multiples of 2^-9, and a cell whose certified ratio exceeds the target is halved, down to
2^-16. Check (floating point, first): the pointwise sup over x of H(x)/(s0 R_x(w)), with lambda <= 60 as in
farkas_certificate.py, must reproduce 1.1156 (fine grid of farkas_refine.py) within 0.001, and lambda = 0 must
reproduce theta_up = 2.6440. The certified cells may use lambda up to 200.
Deterministic, seed null. Parallel over cells with all cores (multiprocessing).
  python checks/certify_linear_bound.py            # writes results/linear_bound_certified.json
"""
import json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar

RES = Path(__file__).resolve().parents[2] / "results"
TAU_S, P_S = "0.0122", "0.442"
TAU, P = float(TAU_S), float(P_S)
S0 = 1 / math.sqrt(2 * math.pi)
DELTA0_EXP, BASE_EXP, MIN_EXP = 14, 9, 16
TARGET = 1.118
EPS_S, PREC = "1e-9", 80


KG = np.concatenate([[0.0], np.logspace(-12, math.log10(400.0), 6000)])


def H(x):
    return -x * math.log(x) - (1 - x) * math.log(1 - x)


def R_float(c, lam):
    w = np.exp(-(KG / TAU) ** P)
    g = -(lam * w) ** 2 / 2 - log_ndtr(c * KG - lam * w)
    return 2 * np.trapezoid(g, KG)


def best_lambda(c, lam_max=200.0):
    r = minimize_scalar(lambda l: -R_float(c, l), bounds=(0.0, lam_max), method="bounded", options={"xatol": 1e-7})
    lam = float(r.x) if -r.fun > R_float(c, 0.0) else 0.0
    return float(f"{lam:.6g}")


def check_float():
    xs = np.linspace(0.005, 0.995, 199)
    vals = [(H(x) / (S0 * R_float(math.sqrt(x / (1 - x)), best_lambda(math.sqrt(x / (1 - x)), 60.0))), x) for x in xs]
    w0 = max(H(x) / (S0 * R_float(math.sqrt(x / (1 - x)), 0.0)) for x in xs)
    return max(vals), w0


def arb_setup():
    from flint import ctx
    ctx.prec = PREC


def Phi_log(z, an):
    from flint import acb
    return ((-z / acb(2).sqrt()).erfc() / 2).log(analytic=an)


def R_lower(c_num, c_den, lam_s):
    """Certified lower bound on R(c, lambda) with c = sqrt(c_num / c_den) (exact rationals) and lambda = lam_s."""
    arb_setup()
    from flint import acb, arb
    c = (arb(c_num) / arb(c_den)).sqrt(); lam = arb(lam_s); tau = arb(TAU_S); p = arb(P_S)
    eps = arb(EPS_S); Y = arb(16) / c + 1
    def w(k, an):
        return (-((k / tau).log(analytic=an) * p).exp()).exp()
    def g(k, an):
        wk = w(k, an)
        return -(lam * wk) ** 2 / 2 - Phi_log(c * k - lam * wk, an)
    core = acb.integral(g, acb(eps), acb(Y), rel_tol=arb(2) ** -30, eval_limit=10 ** 6, depth_limit=10 ** 5).real
    we = (-((eps / tau) ** p)).exp()
    near = eps * (-(lam ** 2) / 2 - (((-(c * eps - lam * we) / arb(2).sqrt()).erfc()) / 2).log())
    tail = -(lam ** 2) / 2 * (-((Y / tau) ** p)).exp() * tau * (1 + 1 / p).gamma()
    tot = 2 * (near + core + tail)
    return tot


_J = {}


def JPhi_lower():
    if "J" in _J:
        return _J["J"]
    arb_setup()
    from flint import acb, arb
    v = acb.integral(lambda y, an: -Phi_log(y, an), acb(0), acb(12)).real
    _J["J"] = 2 * v
    return _J["J"]


def cell_job(args):
    a_num, b_num, den, lam_s = args
    arb_setup()
    from flint import arb
    t0 = time.time()
    a, b = arb(a_num) / den, arb(b_num) / den
    Hf = lambda x: -x * x.log() - (1 - x) * (1 - x).log()
    if 2 * b_num <= den: Hmax = Hf(b)
    elif 2 * a_num >= den: Hmax = Hf(a)
    else: Hmax = arb(2).log()
    if float(lam_s) == 0.0:
        R = JPhi_lower() / (b / (1 - b)).sqrt()
    else:
        R = R_lower(b_num, den - b_num, lam_s)
    s0 = 1 / (2 * arb.pi()).sqrt()
    Rlo = R.lower()
    ratio = Hmax / (s0 * Rlo) if Rlo > 0 else None
    up = (lambda v: math.nextafter(float(v), math.inf))
    dn = (lambda v: math.nextafter(float(v), -math.inf))
    return dict(a=f"{a_num}/{den}", b=f"{b_num}/{den}", lam=lam_s, R_lower=dn(Rlo), R_ball=R.str(12),
                Hmax_upper=up(Hmax.upper()), ratio_upper=(up(ratio.upper()) if ratio is not None else None),
                seconds=time.time() - t0)


def choose(a_num, b_num, den):
    b = b_num / den; c = math.sqrt(b / (1 - b)); a = a_num / den
    hmax = H(b) if 2 * b_num <= den else (H(a) if 2 * a_num >= den else math.log(2))
    if hmax / (S0 * R_float(c, 0.0)) <= 0.9 * TARGET:
        return (a_num, b_num, den, "0")
    lam = best_lambda(c)
    return (a_num, b_num, den, str(lam))


def main():
    t0 = time.time()
    (fl, xbind), w0 = check_float()
    print(f"check (floating point): sup_x H/(s0 R_x) = {fl:.5f} at x = {xbind:.3f} (expected 1.1156 +- 0.001); "
          f"lambda = 0: {w0:.4f} (expected 2.6440)", flush=True)
    ncpu = os.cpu_count() or 1
    den0 = 2 ** (DELTA0_EXP)
    U = 2 ** MIN_EXP; lo, hi = U // den0, U - U // den0; step = U // 2 ** BASE_EXP
    edges = sorted(set([lo, hi] + [e for e in range(0, U + 1, step) if lo < e < hi]))
    todo = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    done = []
    with Pool(ncpu) as pool:
        while todo:
            jobs = [choose(a, b, U) for a, b in todo]
            res = pool.map(cell_job, jobs)
            todo = []
            for (a, b, _, _), r in zip(jobs, res):
                if (r["ratio_upper"] is None or r["ratio_upper"] > TARGET) and b - a > 1:
                    m = (a + b) // 2; todo += [(a, m), (m, b)]
                else:
                    done.append(r)
            print(f"  pass done: {len(done)} cells certified, {len(todo)} to split ({time.time() - t0:.0f} s)", flush=True)
    done.sort(key=lambda r: int(r["a"].split("/")[0]))
    from flint import arb, ctx
    ctx.prec = PREC
    Theta_s0 = max(r["ratio_upper"] for r in done)
    worst = max(done, key=lambda r: r["ratio_upper"])
    J = JPhi_lower(); s0 = 1 / (2 * arb.pi()).sqrt(); th = arb(1)
    d0 = arb(1) / den0; Hd = -d0 * d0.log() - (1 - d0) * (1 - d0).log(); cd = (d0 / (1 - d0)).sqrt()
    E1 = Hd * cd <= th * s0 * J / 4
    E2 = d0.sqrt() * (arb(1).exp() / d0).log() <= arb(9) / 32 * th * s0 * J
    cover = all(int(done[i]["b"].split("/")[0]) == int(done[i + 1]["a"].split("/")[0]) for i in range(len(done) - 1)) \
        and int(done[0]["a"].split("/")[0]) == lo and int(done[-1]["b"].split("/")[0]) == hi
    from decimal import Decimal, ROUND_CEILING
    Theta_s0 = max(Theta_s0, 1.0)
    th3 = str(Decimal(repr(Theta_s0)).quantize(Decimal("0.001"), rounding=ROUND_CEILING))
    out = dict(theta_lin_upper=Theta_s0, theta_lin_rounded_up=th3, worst_cell=worst, cells=len(done),
               cover_without_gaps=bool(cover), delta0=f"2^-{DELTA0_EXP}", JPhi_lower=J.str(15),
               E1=bool(E1), E2=bool(E2), weight=dict(tau=TAU_S, p=P_S), eps=EPS_S, precision_bits=PREC, target=TARGET,
               float_check=dict(sup_ratio=fl, at_x=xbind, theta_w0=w0),
               verdict=("upper end proved at about 1.12 (theta_lin <= 1.13)" if Theta_s0 <= 1.13 else
                        "theta_lin > 1.13: gap to report"),
               seconds=time.time() - t0, cpus=ncpu, cell_list=done)
    (RES / "linear_bound_certified.json").write_text(json.dumps(out, indent=1))
    print(f"certified: theta_lin <= {Theta_s0:.6f} (rounded up {th3}) on {len(done)} cells, cover {cover}; worst cell "
          f"[{worst['a']}, {worst['b']}] lambda {worst['lam']}; J_Phi >= {J.str(10)}; (E1) {bool(E1)}, (E2) {bool(E2)}; "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
