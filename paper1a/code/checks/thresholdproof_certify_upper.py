r"""thresholdproof_certify_upper.py: two certificates for a working note (Paper 1A; rerun).

Model of Proposition 25 (prop:bracket) and Proposition 27 (prop:linear) with standard normal shocks and noise and zero types, s0 = 1/sqrt(2 pi).
Notation: Phi and phi the standard normal distribution function and density, h(x) = phi(x)/Phi(-x),
H(x) = -x ln x - (1 - x) ln(1 - x), c(x) = sqrt(x/(1 - x)), Gamma(u, s) = -s^2/2 - ln Phi(u - s).

PART A (the floor of the linear-certificate method).
  iota(u) = max_s Gamma(u, s). With u(x) = h(x) - x, a decreasing bijection of the real line onto (0, inf), the
  maximizer at u(x) is s = h(x), and iota(u(x)) = -h(x)^2/2 - ln Phi(-x). So
     A_inf = 2 int_0^inf iota(u) du = 2 int_{-inf}^{inf} iota(u(x)) D(x) dx,   D(x) = 1 - h(x) (h(x) - x) in (0, 1).
  Certified here: an enclosure of A_inf, an enclosure of M = sup_x H(x) c(x), and of
     theta_inf = M / (s0 A_inf).
  Pieces: x in [-12, 4] by the direct formulas; x in [4, X2] (X2 = 10^9) in the scaled form
     iota = -u (h + x)/2 - ln(erfcx(x/sqrt 2)/2),  h = sqrt(2/pi)/erfcx(x/sqrt 2),  erfcx(z) = U(1/2, 1/2, z^2)/sqrt(pi);
  x < -12: 0 <= iota D <= 2 (1 - Phi(|x|)), so the piece is in [0, 2 phi(12)/144];
  x > X2: in the variable u the piece is int_0^{u2} iota, u2 = u(X2), and 0 <= iota(u) <= ln(2 sqrt(2 pi)/u) - 1 for
  u <= 1/4 (note, Lemma U2), so the piece is in [0, u2 ln(2 sqrt(2 pi)/u2)].
  M: lower bound H c at x = 54769/65536; upper bound max over cells of width 2^-16 of [1/2, 1 - 2^-10] of
  (max of H on the cell) c(right end), with H c <= ln 2 on (0, 1/2] and H c <= sqrt(d) ln(e/d), d = 2^-10, beyond.

PART B (a lower upper end). The linear certificate of Proposition 27 (prop:linear) with another weight. Fixed constants
  c0 = 9/4, kappa1 = 2^-12, b = 8.22, gamma = 0.143, q = 0.1346,
  shat(u) = exp(-u^2/2) (1/(u (1 + b u^2)^gamma) + q)       (positive and decreasing on u > 0),
  Lambda = shat(c0 kappa1),   w(kappa) = 1 on [0, kappa1],   w(kappa) = shat(c0 kappa)/Lambda on (kappa1, inf).
  So 0 < w <= 1 and w is integrable. For a cell [a_l, b_l] and beta_l >= 0, lambda_l = beta_l Lambda and
     R_l = R(c(b_l), lambda_l) = 2 int_0^inf Gamma(c kappa, lambda_l w(kappa)) d kappa.
  Certified lower bound on R_l: acb.integral on [0, kappa1] (integrand -lambda^2/2 - ln Phi(c kappa - lambda)),
  on [kappa1, kappa_s] (in dyadic pieces) in the scaled form -s a + a^2/2 - ln(erfcx((s - a)/sqrt 2)/2), a = c kappa, s = beta shat(c0 kappa)
  (kappa_s is the largest point kappa1 2^j at which, in floating point, s - a >= 8; the integrand returns a
  non-finite value on any ball where Re(s - a) > 0 is not certain, so the routine never uses the scaled form outside
  its domain), on [kappa_s, Y] directly (in dyadic pieces), Y = max(16/c + 1, 6), and beyond Y:
     Gamma >= -s^2/2 and s <= beta exp(-c0^2 kappa^2/2)(1/(c0 Y) + q), so the piece is at least
     -(beta^2/2)(1/(c0 Y) + q)^2 sqrt(pi)/(2 c0) erfc(c0 Y).
  Cells with beta_l = 0 use R_l = J_Phi/c(b_l) with a certified lower bound on J_Phi, as certify_linear_bound.py.
  Cells are binary, as in certify_linear_bound.py: [2^-14, 1 - 2^-14] split at the multiples of 2^-9, a cell halved
  while its certified ratio exceeds TARGET, down to width 2^-16. beta_l is chosen in floating point (every beta >= 0
  gives a valid bound) and rounded to six significant digits. (E1) and (E2) of Proposition 27 (prop:linear) are checked at delta0 = 2^-14.

Arb ball arithmetic through python-flint, 128 bits (256 bits in Part A). Deterministic, no seed.
  python checks/thresholdproof_certify_upper.py            # writes results/threshold/upper_certified.json
  python checks/thresholdproof_certify_upper.py --target 1.0985
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar

RES = Path(__file__).resolve().parents[2] / "results" / "threshold"
S0 = 1 / math.sqrt(2 * math.pi)
B_S, GAM_S, Q_S = "8.22", "0.143", "0.1346"
C0_NUM, C0_DEN, K1_EXP = 9, 4, 12
DELTA0_EXP, BASE_EXP, MIN_EXP = 14, 9, 16
PREC = 128
B_F, GAM_F, Q_F, C0_F, K1_F = float(B_S), float(GAM_S), float(Q_S), C0_NUM / C0_DEN, 2.0 ** -K1_EXP


def shat_f(u):
    return np.exp(-u * u / 2) * (1 / (u * (1 + B_F * u * u) ** GAM_F) + Q_F)


LAM_F = float(shat_f(np.array(C0_F * K1_F)))
KG = np.concatenate([np.linspace(0.0, K1_F, 40, endpoint=False), np.geomspace(K1_F, 1e-2, 500, endpoint=False),
                     np.geomspace(1e-2, 1.0, 1500, endpoint=False), np.linspace(1.0, 400.0, 4000)])
SG = np.where(KG <= K1_F, LAM_F, shat_f(np.maximum(C0_F * KG, 1e-300)))


def H(x):
    return -x * math.log(x) - (1 - x) * math.log(1 - x)


def R_float(c, beta):
    s = beta * SG
    g = -s * s / 2 - log_ndtr(c * KG - s)
    return 2 * float(np.sum((g[1:] + g[:-1]) * np.diff(KG)) / 2)


def best_beta(c):
    r = minimize_scalar(lambda be: -R_float(c, be), bounds=(0.0, 3.0 + 3.0 * C0_F / c), method="bounded",
                        options={"xatol": 1e-7})
    be = float(r.x) if -r.fun > R_float(c, 0.0) else 0.0
    return float(f"{be:.6g}")


def check_float():
    xs = np.linspace(0.005, 0.995, 397)
    vals = [(H(x) / (S0 * R_float(math.sqrt(x / (1 - x)), best_beta(math.sqrt(x / (1 - x))))), float(x)) for x in xs]
    return max(vals)


def arb_setup(prec=PREC):
    from flint import ctx
    ctx.prec = prec


def erfcx(z):
    """exp(z^2) erfc(z) for Re z > 0, as U(1/2, 1/2, z^2)/sqrt(pi)."""
    from flint import acb
    half = acb(1) / 2
    return (z * z).hypgeom_u(half, half) / acb.pi().sqrt()


def Phi_log(z, an):
    from flint import acb
    return ((-z / acb(2).sqrt()).erfc() / 2).log(analytic=an)


def nonfinite():
    from flint import acb, arb
    return acb(arb(float("nan")))


def shat(u, an):
    from flint import acb, arb
    u = acb(u)
    return (-(u * u) / 2).exp() * (((1 + arb(B_S) * u * u).log(analytic=an) * (-arb(GAM_S))).exp() / u + arb(Q_S))


def R_lower(c_num, c_den, beta_s):
    """Enclosure from below of R(c, beta Lambda), c = sqrt(c_num/c_den), for the weight of Part B."""
    arb_setup()
    from flint import acb, arb
    c = (arb(c_num) / arb(c_den)).sqrt(); beta = arb(beta_s)
    c0 = arb(C0_NUM) / C0_DEN; k1 = arb(1) / 2 ** K1_EXP; q = arb(Q_S)
    Lam = shat(c0 * k1, False).real; lam = beta * Lam
    tol = arb(2) ** -34
    I1 = acb.integral(lambda k, an: -(lam * lam) / 2 - Phi_log(c * k - lam, an), acb(0), acb(k1), rel_tol=tol).real
    cf, bf = math.sqrt(c_num / c_den), float(beta_s)
    j = 0
    while bf * float(shat_f(np.array(C0_F * K1_F * 2 ** (j + 1)))) - cf * K1_F * 2 ** (j + 1) >= 8.0:
        j += 1
    ks = k1 * 2 ** j
    Y = arb(16) / c + 1
    if not (Y > 6): Y = arb(6)

    def f_scaled(k, an):
        s = beta * shat(c0 * k, an); a = c * k; Z = s - a
        if not (Z.real > 0):
            return nonfinite()
        return -s * a + a * a / 2 - (erfcx(Z / acb(2).sqrt()) / 2).log(analytic=an)

    def f_direct(k, an):
        s = beta * shat(c0 * k, an)
        return -(s * s) / 2 - Phi_log(c * k - s, an)

    I2a = arb(0)
    for i in range(j):
        I2a += acb.integral(f_scaled, acb(k1 * 2 ** i), acb(k1 * 2 ** (i + 1)), rel_tol=tol, eval_limit=10 ** 6,
                            depth_limit=10 ** 5).real
    I2b = arb(0); lo = ks
    while True:
        hi = lo * 2
        if not (hi < Y): hi = Y
        I2b += acb.integral(f_direct, acb(lo), acb(hi), rel_tol=tol, eval_limit=10 ** 6, depth_limit=10 ** 5).real
        if not (hi < Y): break
        lo = hi
    tail = -(beta ** 2) / 2 * (1 / (c0 * Y) + q) ** 2 * arb.pi().sqrt() / (2 * c0) * (c0 * Y).erfc()
    return 2 * (I1 + I2a + I2b + tail)


_J = {}


def JPhi_lower():
    if "J" not in _J:
        arb_setup()
        from flint import acb
        _J["J"] = 2 * acb.integral(lambda y, an: -Phi_log(y, an), acb(0), acb(12)).real
    return _J["J"]


def up(v): return math.nextafter(float(v), math.inf)
def dn(v): return math.nextafter(float(v), -math.inf)


def cell_job(args):
    a_num, b_num, den, beta_s = args
    arb_setup()
    from flint import arb
    t0 = time.time()
    a, b = arb(a_num) / den, arb(b_num) / den
    Hf = lambda x: -x * x.log() - (1 - x) * (1 - x).log()
    if 2 * b_num <= den: Hmax = Hf(b)
    elif 2 * a_num >= den: Hmax = Hf(a)
    else: Hmax = arb(2).log()
    if float(beta_s) == 0.0:
        R = JPhi_lower() / (b / (1 - b)).sqrt()
    else:
        R = R_lower(b_num, den - b_num, beta_s)
    s0 = 1 / (2 * arb.pi()).sqrt()
    ok = R.is_finite() and R.lower() > 0
    Rlo = R.lower() if ok else None
    ratio = Hmax / (s0 * Rlo) if ok else None
    return dict(a=f"{a_num}/{den}", b=f"{b_num}/{den}", beta=beta_s, R_lower=(dn(Rlo) if ok else None),
                R_ball=R.str(12), Hmax_upper=up(Hmax.upper()), ratio_upper=(up(ratio.upper()) if ok else None),
                seconds=time.time() - t0)


def choose(a_num, b_num, den, target):
    b = b_num / den; c = math.sqrt(b / (1 - b)); a = a_num / den
    hmax = H(b) if 2 * b_num <= den else (H(a) if 2 * a_num >= den else math.log(2))
    if hmax / (S0 * R_float(c, 0.0)) <= 0.9 * target:
        return (a_num, b_num, den, "0")
    return (a_num, b_num, den, str(best_beta(c)))


def part_a():
    arb_setup(256)
    from flint import acb, arb
    tol = arb(2) ** -60
    sq2 = acb(2).sqrt()

    def direct(x, an):
        Pm = (x / sq2).erfc() / 2
        h = (-(x * x) / 2).exp() / (2 * acb.pi()).sqrt() / Pm
        return (-(h * h) / 2 - Pm.log(analytic=an)) * (1 - h * (h - x))

    def scaled(x, an):
        if not (x.real > 0):
            return nonfinite()
        E = erfcx(x / sq2); h = (2 / acb.pi()).sqrt() / E; u = h - x
        return (-u * (h + x) / 2 - (E / 2).log(analytic=an)) * (1 - h * u)

    t0 = time.time()
    X0, X2 = 12, 10 ** 9
    pieces = {}
    pieces["[-12, 4] direct"] = acb.integral(direct, acb(-X0), acb(4), rel_tol=tol, eval_limit=10 ** 6,
                                             depth_limit=10 ** 5).real
    cuts = [4, 6, 8, 12, 100, 10 ** 4, 10 ** 6, X2]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        pieces[f"[{lo}, {hi}] scaled"] = acb.integral(scaled, acb(lo), acb(hi), rel_tol=tol, eval_limit=10 ** 7,
                                                      depth_limit=10 ** 6).real
        print(f"  A_inf piece [{lo}, {hi}]: {pieces[f'[{lo}, {hi}] scaled'].str(20)} ({time.time() - t0:.0f} s)", flush=True)
    core = sum(pieces.values(), arb(0))
    left_hi = 2 * (-(arb(X0) ** 2) / 2).exp() / (2 * arb.pi()).sqrt() / arb(X0) ** 2
    hX = ((2 / acb.pi()).sqrt() / erfcx(acb(X2) / sq2)).real; u2 = hX - X2
    assert u2 < arb(1) / 4
    right_hi = u2 * (2 * (2 * arb.pi()).sqrt() / u2).log()
    A_lo = 2 * core.lower(); A_hi = 2 * (core + left_hi + right_hi).upper()
    Hf = lambda x: -x * x.log() - (1 - x) * (1 - x).log()
    cf = lambda x: (x / (1 - x)).sqrt()
    x0 = arb(54769) / 65536
    M_lo = (Hf(x0) * cf(x0)).lower()
    den = 2 ** 16; M_hi = arb(2).log().upper()
    d = arb(1) / 2 ** 10; end = (d.sqrt() * (arb(1).exp() / d).log()).upper()
    if end > M_hi: M_hi = end
    best = None
    for i in range(den // 2, den - den // 2 ** 10):
        a, b = arb(i) / den, arb(i + 1) / den
        v = (Hf(a) * cf(b)).upper()
        if v > M_hi: M_hi = v; best = i
    s0 = 1 / (2 * arb.pi()).sqrt()
    th_lo = (M_lo / (s0 * A_hi)).lower(); th_hi = (M_hi / (s0 * A_lo)).upper()
    out = dict(A_inf_lower=dn(A_lo), A_inf_upper=up(A_hi), A_inf_core=(2 * core).str(25),
               pieces={k: v.str(25) for k, v in pieces.items()}, left_tail_upper=up(left_hi.upper()),
               right_tail_upper=up(right_hi.upper()), u_at_X2=u2.str(10), X2="10^9",
               M_lower=dn(M_lo), M_upper=up(M_hi), M_lower_at="54769/65536",
               M_upper_cell=(f"[{best}/{den}, {best + 1}/{den}]" if best is not None else "end"),
               theta_inf_lower=dn(th_lo), theta_inf_upper=up(th_hi), precision_bits=256, seconds=time.time() - t0)
    print(f"PART A: A_inf in [{out['A_inf_lower']:.12f}, {out['A_inf_upper']:.12f}]; M in [{out['M_lower']:.9f}, "
          f"{out['M_upper']:.9f}]; theta_inf in [{out['theta_inf_lower']:.8f}, {out['theta_inf_upper']:.8f}] "
          f"({out['seconds']:.0f} s)", flush=True)
    return out


def part_b(target):
    t0 = time.time()
    fl, xbind = check_float()
    print(f"check (floating point): sup_x H/(s0 R_x) = {fl:.6f} at x = {xbind:.4f}; Lambda = {LAM_F:.4f}", flush=True)
    ncpu = os.cpu_count() or 1
    den0 = 2 ** DELTA0_EXP
    U = 2 ** MIN_EXP; lo, hi = U // den0, U - U // den0; step = U // 2 ** BASE_EXP
    edges = sorted(set([lo, hi] + [e for e in range(0, U + 1, step) if lo < e < hi]))
    todo = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    done = []
    with Pool(ncpu) as pool:
        while todo:
            jobs = pool.starmap(choose, [(a, b, U, target) for a, b in todo])
            res = pool.map(cell_job, jobs, chunksize=4)
            todo = []
            for (a, b, _, _), r in zip(jobs, res):
                if (r["ratio_upper"] is None or r["ratio_upper"] > target) and b - a > 1:
                    m = (a + b) // 2; todo += [(a, m), (m, b)]
                else:
                    done.append(r)
            print(f"  pass done: {len(done)} cells certified, {len(todo)} to split ({time.time() - t0:.0f} s)", flush=True)
    done.sort(key=lambda r: int(r["a"].split("/")[0]))
    arb_setup()
    from flint import arb
    bad = [r for r in done if r["ratio_upper"] is None]
    Theta = max((r["ratio_upper"] for r in done if r["ratio_upper"] is not None), default=float("inf"))
    worst = max((r for r in done if r["ratio_upper"] is not None), key=lambda r: r["ratio_upper"])
    J = JPhi_lower(); s0 = 1 / (2 * arb.pi()).sqrt()
    d0 = arb(1) / den0; Hd = -d0 * d0.log() - (1 - d0) * (1 - d0).log(); cd = (d0 / (1 - d0)).sqrt()
    E1 = Hd * cd <= s0 * J / 4
    E2 = d0.sqrt() * (arb(1).exp() / d0).log() <= arb(9) / 32 * s0 * J
    cover = all(int(done[i]["b"].split("/")[0]) == int(done[i + 1]["a"].split("/")[0]) for i in range(len(done) - 1)) \
        and int(done[0]["a"].split("/")[0]) == lo and int(done[-1]["b"].split("/")[0]) == hi
    Theta = max(Theta, 1.0) if not bad else float("inf")
    Lam = shat(arb(C0_NUM) / C0_DEN / 2 ** K1_EXP, False).real
    out = dict(theta_lin_upper=Theta, target=target, worst_cell=worst, cells=len(done), cells_without_bound=len(bad),
               cover_without_gaps=bool(cover), delta0=f"2^-{DELTA0_EXP}", JPhi_lower=J.str(15), E1=bool(E1), E2=bool(E2),
               weight=dict(c0=f"{C0_NUM}/{C0_DEN}", kappa1=f"2^-{K1_EXP}", b=B_S, gamma=GAM_S, q=Q_S,
                           Lambda=Lam.str(15)),
               precision_bits=PREC, float_check=dict(sup_ratio=fl, at_x=xbind), seconds=time.time() - t0, cpus=ncpu,
               cell_list=done)
    print(f"PART B: theta_lin <= {Theta:.7f} on {len(done)} cells ({len(bad)} without a bound), cover {cover}; worst "
          f"cell [{worst['a']}, {worst['b']}] beta {worst['beta']}; (E1) {bool(E1)}, (E2) {bool(E2)}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=1.099)
    ap.add_argument("--part", choices=["a", "b", "ab"], default="ab")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    f = RES / "upper_certified.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    if "a" in args.part:
        out["part_a"] = part_a(); f.write_text(json.dumps(out, indent=1))
    if "b" in args.part:
        out["part_b"] = part_b(args.target); f.write_text(json.dumps(out, indent=1))
    import flint
    out["versions"] = dict(python=sys.version.split()[0], python_flint=flint.__version__, numpy=np.__version__)
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
