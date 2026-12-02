"""Independent check of a working note: recompute J_Phi, sup H(x)c(x), theta_up*s0 (deterministic, no seed).

Floating-point quadrature with mpmath at 30 digits (computed, not certified)."""
import mpmath as mp

mp.mp.dps = 30
Phi = lambda y: mp.ncdf(y)
JPhi = 2 * mp.quad(lambda y: -mp.log(Phi(y)), [0, 1, 4, 10, mp.inf])
H = lambda x: -x * mp.log(x) - (1 - x) * mp.log(1 - x)
c = lambda x: mp.sqrt(x / (1 - x))
g = lambda x: H(x) * c(x)
xs = mp.re(mp.findroot(lambda x: mp.re(mp.diff(g, x)), 0.83))
sup = g(xs)
tu = sup / JPhi
print("J_Phi =", mp.nstr(JPhi, 12))
print("argmax x of H(x)c(x) =", mp.nstr(xs, 10), " sup H c =", mp.nstr(sup, 12))
print("theta_up * s0 =", mp.nstr(tu, 12))
print("theta_up at s0 = 1/sqrt(2 pi):", mp.nstr(tu * mp.sqrt(2 * mp.pi), 12))
print("theta_up at s0 = 0.25*phi(0) =", mp.nstr(0.25 / mp.sqrt(2 * mp.pi), 8), ":", mp.nstr(tu / (0.25 / mp.sqrt(2 * mp.pi)), 8))
print("theta_low/2 at s0=1/sqrt(2pi) uses J1; J1 =", end=" ")
P = lambda y: 2 * Phi(y) - 1
J1 = 2 * mp.quad(lambda y: -mp.log(P(y)) if y > 0 else mp.mpf(0), [0, 0.01, 1, 4, 10, mp.inf])
print(mp.nstr(J1, 10), " ln2/(s0 J1) =", mp.nstr(mp.log(2) * mp.sqrt(2 * mp.pi) / J1, 10))
rho3 = {
    "normal": 2 * mp.sqrt(2 / mp.pi),
    "uniform": mp.sqrt(3) ** 3 / 4,
    "rademacher": mp.mpf(1),
    "centred exponential": mp.quad(lambda x: abs(x - 1) ** 3 * mp.exp(-x), [0, 1, mp.inf]),
    "student5": None,
}
nu = 5
Et3 = nu ** 1.5 * mp.gamma(2) * mp.gamma((nu - 3) / mp.mpf(2)) / (mp.sqrt(mp.pi) * mp.gamma(nu / mp.mpf(2)))
rho3["student5"] = Et3 / (mp.mpf(nu) / (nu - 2)) ** 1.5
lo, hi = None, None
for law, r in rho3.items():
    for n in (25, 100, 400):
        for x in (0.2, 0.5, 0.84):
            b = 0.56 * r / mp.sqrt(n * x * (1 - x))
            lo = b if lo is None or b < lo else lo
            hi = b if hi is None or b > hi else hi
    print("rho3", law, mp.nstr(r, 6))
print("Berry-Esseen term 0.56 rho3/sqrt(n x(1-x)) over the 45 law-size-share cells: from", mp.nstr(lo, 4), "to", mp.nstr(hi, 4))
print("sqrt(2/pi) =", mp.nstr(mp.sqrt(2 / mp.pi), 6))
