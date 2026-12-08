r"""certify_constants.py: the constants of a working note, certified in ball
arithmetic (Arb through python-flint, 256 bits). Every number below is a closed-form expression in square roots and pi;
each claim "X > c" or "X < c" is decided on the enclosing ball, so a printed True is a certified inequality.

No randomness. Run from the repository root:  python paper1a/results/plateau-finite-lower/certify_constants.py
Writes certify.txt and certify.json beside this file.
"""
import json
import platform
import sys
from pathlib import Path

from flint import arb, ctx
import flint

ctx.prec = 256
HERE = Path(__file__).resolve().parent


def A(p, q=1):
    return arb(p) / arb(q)


def iota0(lam):
    return ((1 + lam).sqrt() - (1 - lam).sqrt()) / arb.pi().sqrt()


def iota2(lam):
    return (4 * ((1 + lam).sqrt() - (1 - lam).sqrt())
            - A(2, 3) * ((1 + lam) ** A(3, 2) - (1 - lam) ** A(3, 2))) / (4 * arb.pi().sqrt())


def main():
    L, out = [], {}

    def val(name, x, digits=12):
        out[name] = dict(mid=float(x.mid()), rad=float(x.rad()), ball=x.str(digits))
        L.append(f"{name} = {x.str(digits)}")

    def claim(name, ok):
        ok = bool(ok)
        out.setdefault("claims", {})[name] = ok
        L.append(f"  claim {name}: {ok}")
        return ok

    L.append(f"certify_constants.py; python-flint {flint.__version__}, Python {platform.python_version()}, "
             f"precision {ctx.prec} bits.")
    half = A(1, 2)
    pi = arb.pi()
    i0, i2 = iota0(half), iota2(half)
    val("iota0(1/2) = (sqrt(3/2) - sqrt(1/2))/sqrt(pi)", i0)
    val("iota2(1/2)", i2)
    k2 = i2 / i0
    val("kappa2 = iota2(1/2)/iota0(1/2)", k2)
    allok = True
    allok &= claim("0.2920 < iota0(1/2) < 0.2921", (i0 > arb("0.2920")) and (i0 < arb("0.2921")))
    allok &= claim("0.5223 < kappa2 < 0.5224", (k2 > arb("0.5223")) and (k2 < arb("0.5224")))
    allok &= claim("3 (1 + kappa2) - 4 > 0", 3 * (1 + k2) - 4 > 0)
    rho = 1 - A(4, 9) * k2
    val("rho_min = 1 - (4/9) kappa2  (tau <= 4, n >= 5)", rho)
    allok &= claim("rho_min > 0.7678", rho > arb("0.7678"))
    rho_any = 1 - k2
    val("1 - kappa2  (every tau > 0)", rho_any)
    front = half * pi ** A(-3, 4) * arb(2) ** A(-5, 4)
    val("(1/2) pi^(-3/4) 2^(-5/4)", front)
    c_inf1 = front * i0.sqrt()
    val("c_inf at rho = 1: (1/2) pi^(-3/4) 2^(-5/4) sqrt(iota0(1/2))", c_inf1)
    c_inf = front * (i0 * rho).sqrt()
    val("c_inf = (1/2) pi^(-3/4) 2^(-5/4) sqrt(iota0(1/2) rho_min)", c_inf)
    allok &= claim("c_inf > 0.0421", c_inf > arb("0.0421"))
    allok &= claim("c_inf at rho = 1 > 0.0481", c_inf1 > arb("0.0481"))
    slope = 2 * (2 / pi).sqrt() * i0 * rho
    val("slope = 2 sqrt(2/pi) iota0(1/2) rho_min  (mu_lo/m2 >= slope T/T_D)", slope)
    allok &= claim("slope > 0.3577", slope > arb("0.3577"))
    for cthr, lo_r2, lo_B, lo_c4, lo_call in (("11.6", "4.150", "0.6340", "0.0267", "0.0132"),
                                              ("47", "16.81", "0.8483", "0.0357", "0.0177")):
        r2 = arb(cthr) * slope
        val(f"r^2 at T = {cthr} T_D", r2)
        r = r2.sqrt()
        B1 = 1 - 1 / (2 * r) - 1 / (2 * r2)
        val(f"bracket at m2 = 1, T = {cthr} T_D: 1 - 1/(2r) - 1/(2 r^2)", B1)
        Binf = 1 - (1 / pi) / r
        val(f"bracket as m2 -> infinity, T = {cthr} T_D: 1 - 1/(pi r)", Binf)
        c4 = c_inf * B1
        val(f"c_4 = c_inf * bracket, T >= {cthr} T_D, q divisible by four", c4)
        call = c4 * A(4, 7) ** A(5, 4)
        val(f"c_all = c_4 (4/7)^(5/4), T >= {cthr} T_D, every q >= 4", call)
        allok &= claim(f"r^2 > {lo_r2}", r2 > arb(lo_r2))
        allok &= claim(f"bracket > {lo_B}", B1 > arb(lo_B))
        allok &= claim(f"c_4 > {lo_c4}", c4 > arb(lo_c4))
        allok &= claim(f"c_all > {lo_call}", call > arb(lo_call))
    val("(4/7)^(5/4)", A(4, 7) ** A(5, 4))
    e1 = 1 / (2 * slope.sqrt())
    e2 = 1 / (2 * slope)
    val("e1 = 1/(2 sqrt(slope))", e1)
    val("e2 = 1/(2 slope)", e2)
    allok &= claim("e1 < 0.8361 and e2 < 1.398", (e1 < arb("0.8361")) and (e2 < arb("1.398")))
    br = lambda rho: 1 - arb("0.8361") / arb(rho).sqrt() - arb("1.398") / arb(rho)
    val("1 - 0.8361 rho^(-1/2) - 1.398/rho at rho = 2.8", br("2.8"))
    val("1 - 0.8361 rho^(-1/2) - 1.398/rho at rho = 2.79", br("2.79"))
    allok &= claim("the bracket of Corollary G(a) is positive at rho = 2.8 and negative at rho = 2.79",
                   (br("2.8") > 0) and (br("2.79") < 0))
    big = 1 / (pi ** 2 * 2 * (2 / pi).sqrt() * i0)
    val("large classes in halves, n/u = rho = 1: T/T_D at which 1 - (1/pi) sqrt(m2/(T mu_1)) vanishes, "
        "1/(pi^2 2 sqrt(2/pi) iota0(1/2))", big)
    allok &= claim("0.21 < that ratio < 0.22", (big > arb("0.21")) and (big < arb("0.22")))
    val("c_inf (4/7)^(5/4)", c_inf * A(4, 7) ** A(5, 4))
    allok &= claim("c_inf (4/7)^(5/4) > 0.0209", c_inf * A(4, 7) ** A(5, 4) > arb("0.0209"))
    cg = arb("0.0132") * (2 * pi).sqrt()
    val("0.0132 sqrt(2 pi)", cg)
    allok &= claim("0.0132 sqrt(2 pi) > 0.0330", cg > arb("0.0330"))
    tau = A(1, 16)
    CG16 = arb("0.0330") / (half + tau / 8)
    val("C_G(1/16) = 0.0330/(1/2 + 1/128)", CG16)
    val("C_G(1/16) 2^(-9/4)  (k = n/2)", CG16 * arb(2) ** A(-9, 4))
    floor16 = CG16 * arb(2) ** A(-9, 4) * tau ** A(-1, 4)
    val("C_G(1/16) 2^(-9/4) tau^(-1/4) at tau = 1/16  (floor of the envelope over n^(3/4), k = n/2)", floor16)
    val("(1/2) C_G(1/16) 2^(-9/4) tau^(-1/4) at tau = 1/16  (floor of m(T) over n^(3/4), k = n/2)", half * floor16)
    allok &= claim("floor of the envelope > 0.0273 and half of it > 0.0136",
                   (floor16 > arb("0.0273")) and (half * floor16 > arb("0.0136")))
    CD16 = arb("6.23") / (half - tau / 4) * tau ** A(-1, 4)
    val("C_D(1/16) tau^(-1/4) = 6.23/(1/2 - 1/64) * 2  (ceiling of m(T) over n^(3/4), order note)", CD16)
    T2c = (CG16 * (2 - tau)) ** 2 * tau ** A(-5, 2) * arb(2) ** A(-9, 2) / 16
    val("T_2/n^(7/2) at tau = 1/16, k = n/2", T2c)
    theta0 = arb("11.6") * (1 + tau / 3).sqrt() / tau.sqrt()
    val("theta_0 = 11.6 (1 + tau/n)^(1/2) tau^(-1/2) at tau = 1/16, n = 3 (largest)", theta0)
    val("n above which T_2 > theta_0 n^(3/2) at tau = 1/16, k = n/2: sqrt(theta_0/(T_2/n^(7/2)))", (theta0 / T2c).sqrt())
    val("n above which T_2 > 100 n^(3/2) at tau = 1/16, k = n/2: sqrt(100/(T_2/n^(7/2)))", (100 / T2c).sqrt())
    allok &= claim("0.0448 < T_2/n^(7/2) < 0.0449 at tau = 1/16, k = n/2", (T2c > arb("0.0448")) and (T2c < arb("0.0449")))
    allok &= claim("32 < sqrt(theta_0/(T_2/n^(7/2))) < 33 and 47 < sqrt(100/(T_2/n^(7/2))) < 48",
                   ((theta0 / T2c).sqrt() > 32) and ((theta0 / T2c).sqrt() < 33)
                   and ((100 / T2c).sqrt() > 47) and ((100 / T2c).sqrt() < 48))
    Fthr = arb("0.352") / 4 * (arb("11.6") * A(9, 5).sqrt() / 2984).sqrt()
    val("Proposition F at T = 11.6 T_D over the unit, upper bound for tau <= 4, n >= 5", Fthr)
    allok &= claim("Proposition F at 11.6 T_D < 0.0064 < 0.0132", Fthr < arb("0.0064"))
    Flim = arb("0.352") / 4 / arb(3).sqrt()
    val("Proposition F as T -> infinity over the unit, times q^(1/4): 0.352/(4 sqrt 3)", Flim)
    val("q below which 0.352/(4 sqrt 3) q^(-1/4) > 0.0209", (Flim / arb("0.0209")) ** 4)
    val("(0.0209/0.015)^2", (arb("0.0209") / arb("0.015")) ** 2)
    L.append(f"All claims certified: {allok}.")
    out["all_claims"] = bool(allok)
    out["run"] = dict(script="paper1a/results/plateau-finite-lower/certify_constants.py", precision_bits=ctx.prec,
                      python_flint=flint.__version__, python=platform.python_version())
    (HERE / "certify.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (HERE / "certify.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
