"""Independent check of a working note: independent re-enclosure of the certified constants.

Written by the independent checker from the formulas of the note (Sections 5 to 7), not from the author's script
certify_constants.py. Two independent engines: python-flint arb (ball arithmetic, 256 bits) and mpmath.iv
(interval arithmetic, 120 digits). A claim is certified only if both engines decide it.

Run: python3 recheck_certify.py  (writes recheck_certify.txt and recheck_certify.json next to this file).
"""
import json
import os
import sys

import flint
from flint import arb, ctx
import mpmath
from mpmath import iv

ctx.prec = 256
iv.dps = 120

HERE = os.path.dirname(os.path.abspath(__file__))


class Eng:
    """A thin layer so that each formula is written once and evaluated in both engines."""

    def __init__(self, name):
        self.name = name

    def c(self, p, q=1):
        if self.name == "arb":
            return arb(p) / arb(q)
        return iv.mpf(p) / iv.mpf(q)

    def sqrt(self, x):
        return x.sqrt() if self.name == "arb" else iv.sqrt(x)

    def pi(self):
        return arb.pi() if self.name == "arb" else iv.pi

    def pow(self, x, e):
        if self.name == "arb":
            return (x.log() * e).exp()
        return iv.exp(iv.log(x) * e)

    def lo(self, x):
        if self.name == "arb":
            return float(x.lower())
        return float(x.a)

    def hi(self, x):
        if self.name == "arb":
            return float(x.upper())
        return float(x.b)

    def gt(self, x, y):
        if self.name == "arb":
            return bool(x > y)
        return bool((x - y).a > 0)

    def lt(self, x, y):
        return self.gt(y, x)

    def text(self, x):
        if self.name == "arb":
            return x.str(15)
        return "[%s, %s]" % (mpmath.nstr(mpmath.mpf(x.a.a), 15), mpmath.nstr(mpmath.mpf(x.b.b), 15))


def constants(E):
    c, sqrt, pi, pw = E.c, E.sqrt, E.pi(), E.pow
    lam = c(1, 2)
    sp, sm = sqrt(1 + lam), sqrt(1 - lam)
    iota0 = (sp - sm) / sqrt(pi)
    iota2 = (4 * (sp - sm) - c(2, 3) * ((1 + lam) * sp - (1 - lam) * sm)) / (4 * sqrt(pi))
    kappa2 = iota2 / iota0
    rho_min = 1 - c(4, 9) * kappa2
    cinf = c(1, 2) * pw(pi, c(-3, 4)) * pw(c(2), c(-5, 4)) * sqrt(iota0 * rho_min)
    cinf1 = c(1, 2) * pw(pi, c(-3, 4)) * pw(c(2), c(-5, 4)) * sqrt(iota0)
    slope = 2 * sqrt(2 / pi) * iota0 * rho_min
    e1 = 1 / (2 * sqrt(slope))
    e2 = 1 / (2 * slope)
    f47 = pw(c(4, 7), c(5, 4))

    def bracket_exact(rho):
        x = slope * rho
        return 1 - 1 / (2 * sqrt(x)) - 1 / (2 * x)

    def bracket_rounded(rho):
        return 1 - c(8361, 10000) / sqrt(rho) - c(1398, 1000) / rho

    out = {}
    out["iota0(1/2)"] = iota0
    out["iota2(1/2)"] = iota2
    out["kappa2"] = kappa2
    out["rho_min"] = rho_min
    out["c_inf"] = cinf
    out["c_inf at rho=1"] = cinf1
    out["slope (varsigma)"] = slope
    out["e1"] = e1
    out["e2"] = e2
    out["(4/7)^(5/4)"] = f47
    for r in (c(116, 10), c(47)):
        tag = "11.6" if E.hi(r) < 12 else "47"
        out["r^2 = slope*rho at " + tag] = slope * r
        out["bracket exact at " + tag] = bracket_exact(r)
        out["c_4 at " + tag] = cinf * bracket_exact(r)
        out["c_all at " + tag] = cinf * bracket_exact(r) * f47
        out["0.0421 x rounded bracket at " + tag] = c(421, 10000) * bracket_rounded(r)
    out["rounded bracket at 2.8"] = bracket_rounded(c(28, 10))
    out["rounded bracket at 2.79"] = bracket_rounded(c(279, 100))
    out["zero ratio, large classes"] = 1 / (pi * pi * 2 * sqrt(2 / pi) * iota0)
    out["c_inf (4/7)^(5/4)"] = cinf * f47
    out["0.0132 sqrt(2 pi)"] = c(132, 10000) * sqrt(2 * pi)
    tau = c(1, 16)
    CG = c(330, 10000) / (c(1, 2) + tau / 8)
    out["C_G(1/16)"] = CG
    env = CG * pw(tau, c(-1, 4)) * pw(c(1, 2), c(9, 4))
    out["envelope floor / n^(3/4), tau=1/16, k=n/2"] = env
    out["half of it"] = env / 2
    T2 = (CG * (2 - tau)) ** 2 * pw(tau, c(-5, 2)) * pw(c(1, 2), c(9, 2)) / 16
    out["T_2/n^(7/2), tau=1/16, k=n/2"] = T2
    th0max = c(116, 10) * sqrt(1 + tau / 3) / sqrt(tau)
    out["theta_0 at n=3 (largest), tau=1/16"] = th0max
    out["sqrt(theta_0max / T2coef)"] = sqrt(th0max / T2)
    out["sqrt(100 / T2coef)"] = sqrt(c(100) / T2)
    for n in (32, 33, 34, 47, 48):
        th0n = c(116, 10) * sqrt(1 + tau / n) / sqrt(tau)
        out["T_2/n^(3/2) - theta_0(n) at n=%d" % n] = T2 * n * n - th0n
        out["T_2/n^(3/2) - 100 at n=%d" % n] = T2 * n * n - 100
    v = c(9, 5)
    out["Prop F at 11.6 T_D over unit (v<=1.8)"] = c(352, 4000) * sqrt(c(116, 10) * sqrt(v) / 2984)
    out["Prop F limit coefficient 0.352/(4 sqrt3)"] = c(352, 1000) / (4 * sqrt(c(3)))
    out["q below which Prop F limit > 0.0209"] = pw(out["Prop F limit coefficient 0.352/(4 sqrt3)"] / c(209, 10000), c(4))
    out["(0.0209/0.015)^2"] = (c(209, 10000) / c(15, 1000)) ** 2
    out["C_D(1/16) tau^(-1/4) with 6.23"] = c(623, 100) / (c(1, 2) - tau / 4) * 2
    out["C_D(1/16) tau^(-1/4) with 5.39 sqrt(4/3)"] = c(539, 100) * sqrt(c(4, 3)) / (c(1, 2) - tau / 4) * 2
    out["1 - kappa2"] = 1 - kappa2
    return out


def claims(E, k):
    c = E.c
    gt, lt = E.gt, E.lt
    L = []
    L.append(("0.2920 < iota0(1/2) < 0.2921", gt(k["iota0(1/2)"], c(2920, 10000)) and lt(k["iota0(1/2)"], c(2921, 10000))))
    L.append(("0.5223 < kappa2 < 0.5224", gt(k["kappa2"], c(5223, 10000)) and lt(k["kappa2"], c(5224, 10000))))
    L.append(("3(1 + kappa2) - 4 > 0", gt(3 * (1 + k["kappa2"]) - 4, c(0))))
    L.append(("rho_min > 0.7678", gt(k["rho_min"], c(7678, 10000))))
    L.append(("c_inf > 0.0421", gt(k["c_inf"], c(421, 10000))))
    L.append(("c_inf at rho = 1 > 0.0481", gt(k["c_inf at rho=1"], c(481, 10000))))
    L.append(("slope > 0.3577", gt(k["slope (varsigma)"], c(3577, 10000))))
    L.append(("r^2 > 4.150 at 11.6", gt(k["r^2 = slope*rho at 11.6"], c(4150, 1000))))
    L.append(("bracket > 0.6340 at 11.6", gt(k["bracket exact at 11.6"], c(6340, 10000))))
    L.append(("c_4 > 0.0267 at 11.6", gt(k["c_4 at 11.6"], c(267, 10000))))
    L.append(("c_all > 0.0132 at 11.6", gt(k["c_all at 11.6"], c(132, 10000))))
    L.append(("r^2 > 16.81 at 47", gt(k["r^2 = slope*rho at 47"], c(1681, 100))))
    L.append(("bracket > 0.8483 at 47", gt(k["bracket exact at 47"], c(8483, 10000))))
    L.append(("c_4 > 0.0357 at 47", gt(k["c_4 at 47"], c(357, 10000))))
    L.append(("c_all > 0.0177 at 47", gt(k["c_all at 47"], c(177, 10000))))
    L.append(("e1 < 0.8361 and e2 < 1.398", lt(k["e1"], c(8361, 10000)) and lt(k["e2"], c(1398, 1000))))
    L.append(("rounded bracket > 0 at 2.8 and < 0 at 2.79", gt(k["rounded bracket at 2.8"], c(0)) and lt(k["rounded bracket at 2.79"], c(0))))
    L.append(("0.21 < zero ratio < 0.22", gt(k["zero ratio, large classes"], c(21, 100)) and lt(k["zero ratio, large classes"], c(22, 100))))
    L.append(("c_inf (4/7)^(5/4) > 0.0209", gt(k["c_inf (4/7)^(5/4)"], c(209, 10000))))
    L.append(("0.0132 sqrt(2 pi) > 0.0330", gt(k["0.0132 sqrt(2 pi)"], c(330, 10000))))
    L.append(("envelope floor > 0.0273 and half > 0.0136", gt(k["envelope floor / n^(3/4), tau=1/16, k=n/2"], c(273, 10000)) and gt(k["half of it"], c(136, 10000))))
    L.append(("0.0448 < T_2/n^(7/2) < 0.0449", gt(k["T_2/n^(7/2), tau=1/16, k=n/2"], c(448, 10000)) and lt(k["T_2/n^(7/2), tau=1/16, k=n/2"], c(449, 10000))))
    L.append(("32 < sqrt(theta_0max/T2) < 33 and 47 < sqrt(100/T2) < 48",
              gt(k["sqrt(theta_0max / T2coef)"], c(32)) and lt(k["sqrt(theta_0max / T2coef)"], c(33))
              and gt(k["sqrt(100 / T2coef)"], c(47)) and lt(k["sqrt(100 / T2coef)"], c(48))))
    L.append(("Prop F at 11.6 T_D < 0.0064 < 0.0132", lt(k["Prop F at 11.6 T_D over unit (v<=1.8)"], c(64, 10000))))
    L.append(("[extra] theta_0 at n=3 < 46.9", lt(k["theta_0 at n=3 (largest), tau=1/16"], c(469, 10))))
    L.append(("[extra] range empty at n=32, nonempty at n=33 and n=34 (exact theta_0(n))",
              lt(k["T_2/n^(3/2) - theta_0(n) at n=32"], c(0)) and gt(k["T_2/n^(3/2) - theta_0(n) at n=33"], c(0))
              and gt(k["T_2/n^(3/2) - theta_0(n) at n=34"], c(0))))
    L.append(("[extra] theta = 100 outside at n=47, inside at n=48", lt(k["T_2/n^(3/2) - 100 at n=47"], c(0)) and gt(k["T_2/n^(3/2) - 100 at n=48"], c(0))))
    L.append(("[extra] Prop F limit coefficient > 0.0209 exactly for q < 34.92 (34 < q* < 35)",
              gt(k["q below which Prop F limit > 0.0209"], c(34)) and lt(k["q below which Prop F limit > 0.0209"], c(35))))
    L.append(("[extra] 1 - kappa2 > 0.4776", gt(k["1 - kappa2"], c(4776, 10000))))
    L.append(("[extra] C_D(1/16) tau^(-1/4): 25.7 < value with 6.23 (so 25.7 does not follow from 6.23)",
              gt(k["C_D(1/16) tau^(-1/4) with 6.23"], c(257, 10))))
    L.append(("[extra] C_D(1/16) tau^(-1/4) with 5.39 sqrt(4/3) < 25.7 (so 25.7 follows from the sharper constant)",
              lt(k["C_D(1/16) tau^(-1/4) with 5.39 sqrt(4/3)"], c(257, 10))))
    L.append(("[extra] 0.0421 x rounded bracket at 11.6 < 0.0267 (the displayed form of G(a) alone does not give 0.0267)",
              lt(k["0.0421 x rounded bracket at 11.6"], c(267, 10000))))
    L.append(("[extra] 0.0421 x rounded bracket at 47 > 0.0357", gt(k["0.0421 x rounded bracket at 47"], c(357, 10000))))
    L.append(("[extra] 0.0421 x rounded bracket at 11.6 x (4/7)^(5/4) > 0.0132",
              gt(k["0.0421 x rounded bracket at 11.6"] * k["(4/7)^(5/4)"], c(132, 10000))))
    return L


def main():
    lines = ["recheck_certify.py (recheckor's own code); python-flint %s at %d bits and mpmath %s iv at %d digits."
             % (flint.__version__, ctx.prec, mpmath.__version__, iv.dps)]
    rec = {"engines": {}, "claims": []}
    results = {}
    for name in ("arb", "iv"):
        E = Eng(name)
        k = constants(E)
        cl = claims(E, k)
        results[name] = (E, k, cl)
        rec["engines"][name] = {key: [E.lo(x), E.hi(x)] for key, x in k.items()}
    E, k, _ = results["arb"]
    Ei, ki, _ = results["iv"]
    lines.append("Constants (arb ball; mpmath iv interval):")
    for key in k:
        lines.append("  %s = %s ; %s" % (key, E.text(k[key]), Ei.text(ki[key])))
    lines.append("Claims (decided in arb / in iv):")
    allok = True
    for (lab, a), (_, b) in zip(results["arb"][2], results["iv"][2]):
        ok = a and b
        allok &= ok
        lines.append("  %-110s arb=%s iv=%s" % (lab, a, b))
        rec["claims"].append({"claim": lab, "arb": a, "iv": b})
    n_author = sum(1 for lab, _ in results["arb"][2] if not lab.startswith("[extra]"))
    lines.append("Author's claims re-enclosed: %d; all decided True in both engines: %s" % (
        n_author, all(a and b for (lab, a), (_, b) in zip(results["arb"][2], results["iv"][2]) if not lab.startswith("[extra]"))))
    lines.append("All claims (with the independent checker's extras) True in both engines: %s" % allok)
    open(os.path.join(HERE, "recheck_certify.txt"), "w").write("\n".join(lines) + "\n")
    rec["all_true"] = allok
    json.dump(rec, open(os.path.join(HERE, "recheck_certify.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
