r"""farkas_certificate.py: an upper bound on the core-thickening threshold from Farkas certificates (Paper 1A,
Section 4.3, Proposition 27(c) (prop:bracket(c))). Deterministic numerical integration, no random numbers, no solver: seed null.

Model of Proposition 27 (prop:bracket): Assumption gauss with all types equal, standard normal shocks and noise, so a* = 0 and
s0 = sigma f(a*) = 1/sqrt(2 pi). Market t has scaled distance from balance y_t = Z_t(N)/(sqrt(n) sigma); the y_t near
zero form a Poisson process of intensity s0 T/sqrt(n) = theta n s0 per unit of y (T = theta n^{3/2}).

Facts used (derivation in the README of results/farkas-certificate/):
 * A group S with |S| = x n has Z_t(S) = x Z_t(N) + sqrt(x(1-x)n) sigma D_t(S), with D_t(S) ~ N(0, 1) independent of
   Z_t(N). S has zero slack at the market split iff s_t D_t(S) >= -k_x |y_t| in every market, s_t = sgn Z_t(N),
   k_x = sqrt(x/(1-x)) (one-sided constraint).
 * F = 0 (needs target) iff 1_N lies in the cone of the indicators of the proper zero-slack groups (Theorem 2(b) (thm:duality(b)) at
   the market split). By Farkas, F > 0 if some y has y(N) < 0 and y(S) >= 0 for every zero-slack S.
 * Certificate family: y = h - alpha 1 with h_i = sum_t w(y_t) s_t z_it and alpha just above h(N)/n. Then
   h(S)/|S| - h(N)/n is a positive multiple of G(S) = sum_t w(y_t) s_t D_t(S), so the certificate works iff G(S) > 0
   for every zero-slack S.
 * First moment (Chernoff, lambda >= 0 per x): E #{S zero-slack, G(S) <= 0, |S| = xn} <= exp(n [H(x) - theta s0 R_x(w)]),
   R_x(w) = sup_lambda int -ln( exp(lambda^2 w(y)^2 / 2) Phi(k_x |y| - lambda w(y)) ) dy.
   So F > 0 with probability tending to one for theta > theta_cert(w) = sup_x H(x) / (s0 R_x(w)).
   With w = 0, R_x = J_Phi / k_x and theta_cert = theta_up of Proposition 27(c) (prop:bracket(c)) (2.64): the check below.

  python checks/farkas_certificate.py            # writes results/farkas_certificate.json and .txt (about a minute)
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar, minimize
from decimal import Decimal, ROUND_CEILING

RES = Path(__file__).resolve().parents[2] / "results"
S0 = 1 / np.sqrt(2 * np.pi)
XS = np.linspace(0.01, 0.99, 99)
U = np.linspace(0.0, 12.0, 4801)


def H(x):
    return -x * np.log(x) - (1 - x) * np.log(1 - x)


def R_x(x, w, lam_max=60.0):
    k = np.sqrt(x / (1 - x))
    wy = w(U / k)
    def neg(lam):
        f = -(lam ** 2 * wy ** 2 / 2 + log_ndtr(U - lam * wy))
        return -2.0 / k * np.trapezoid(f, U)
    if not np.any(wy > 0):
        return -neg(0.0), 0.0
    r = minimize_scalar(neg, bounds=(0.0, lam_max), method="bounded", options={"xatol": 1e-6})
    return max(-r.fun, -neg(0.0)), (r.x if -r.fun > -neg(0.0) else 0.0)


def theta_cert(w):
    vals = [(H(x) / (S0 * R_x(x, w)[0]), x) for x in XS]
    return max(vals)


FAMILIES = {
    "box": lambda p: (lambda y: (np.abs(y) <= abs(p[0])).astype(float)),
    "gauss": lambda p: (lambda y: np.exp(-y ** 2 / (2 * p[0] ** 2))),
    "tent": lambda p: (lambda y: np.clip(1 - np.abs(y) / abs(p[0]), 0, None)),
}
KNOTS = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])


def ceil_to(x, d):
    """An upper bound rounded up to d decimals (outward rounding)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_CEILING))


def pwl(p):
    v = np.concatenate([[1.0], np.abs(p)])
    return lambda y: np.interp(np.abs(y), KNOTS, v, right=0.0)


def main():
    t0 = time.time(); out = {}
    zero = theta_cert(lambda y: np.zeros_like(y))
    out["check_w0"] = dict(theta=zero[0], argmax_x=zero[1], prop_bracket_theta_up=2.64)
    print(f"w = 0: theta_cert = {zero[0]:.4f} at x = {zero[1]:.2f} (prop:bracket theta_up = 2.64)")
    best = None
    for name, fam in FAMILIES.items():
        r = minimize_scalar(lambda s: theta_cert(fam([s]))[0], bounds=(0.05, 6.0), method="bounded", options={"xatol": 1e-3})
        th, xa = theta_cert(fam([r.x]))
        out[name] = dict(scale=r.x, theta=th, argmax_x=xa)
        print(f"{name:6s}: scale {r.x:.3f} -> theta_cert = {th:.4f} (binding x = {xa:.2f})")
        if best is None or th < best[1]: best = (name, th)
    p0 = np.array([0.95, 0.85, 0.6, 0.4, 0.25, 0.1, 0.02])
    r = minimize(lambda p: theta_cert(pwl(p))[0], p0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
    th, xa = theta_cert(pwl(r.x))
    out["piecewise_linear"] = dict(knots=KNOTS.tolist(), values=[1.0] + np.abs(r.x).tolist(), theta=th, argmax_x=xa, iterations=r.nit)
    print(f"pwl   : theta_cert = {th:.4f} (binding x = {xa:.2f}), knots {KNOTS.tolist()}, values {[1.0] + np.round(np.abs(r.x), 3).tolist()}")
    out["best"] = min(((k, v["theta"]) for k, v in out.items() if isinstance(v, dict) and "theta" in v and k != "check_w0"), key=lambda kv: kv[1])
    out["seconds"] = time.time() - t0
    out["note"] = ("Upper bound from one certificate family (linear in positions, sign-weighted near balance). First moment, "
                   "union over group sizes x on a grid of 99 values; numerical integration on u in [0, 12], 4801 points.")
    json.dump(out, open(RES / "farkas_certificate.json", "w"), indent=1)
    lines = [f"farkas_certificate: theta_up (w = 0, check) = {ceil_to(zero[0], 4)}; best theta_cert = {ceil_to(out['best'][1], 4)} ({out['best'][0]})"]
    lines += [f"  {k}: theta {ceil_to(v['theta'], 4)}, binding x {v['argmax_x']:.2f}" for k, v in out.items() if isinstance(v, dict) and "theta" in v]
    (RES / "farkas_certificate.txt").write_text("\n".join(lines) + "\n")
    print(lines[0], f"({out['seconds']:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
