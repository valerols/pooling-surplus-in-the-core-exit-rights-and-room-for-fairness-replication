"""recheck_shapes_moments.py -- independent check of the any-shape note: moments of one row given the noise sum (Lemma 5.1) and the
constant 2 + k4 - k3^2 of the first cycle statistic, for gamma noise, by exact Dirichlet moments.

Purpose (a check that looks for errors, not part of any proof). For noise eps = (G - a)/sqrt(a), G ~ Gamma(a, 1), the
standardized tilted row of the note given its sum is zeta_i = sqrt(a)(n D_i - 1) with D ~ Dirichlet(a, ..., a)
(see recheck_shapes_dirichlet.py). Its third and fourth cumulants are k3 = 2/sqrt(a), k4 = 6/a for every tilt, so
sigma_q^2 = 2 + k4 - k3^2 = 2 + 2/a and q(y) = y^2 - k3 y - 1.

 (M1) Exact rational values (a rational; exact arithmetic with fractions, so these numbers are certified):
      E_0 zeta_i zeta_j (i != j) against -1/n (Lemma 5.1 (b4)); E_0 q(zeta_i) against -sigma_q^2/(2n) ((b1));
      Var_0 sum_i q(zeta_i) = Var_0 sum_i zeta_i^2 against n sigma_q^2 (the variance n sigma^4 (2 + k4 - k3^2) of the
      dispersion in Remark (b) after Theorem L3, and the constant of s_1^2 in Section 5.1); E_0 zeta_i^2 zeta_j^2 against 1
      ((b3)); E_0 q(zeta_i)^2 against sigma_q^2 ((b2)).
 (M2) The planted law of one halving (a = 1, even n): the row conditioned on |V^T zeta| <= kappa. Floating-point
      quadrature against the Beta law of the side sum (computed): E_V q(zeta_i) against (sigma_q^2/(2n))(w(kappa) - 1)
      ((b1) with |v_i|^2 = 1/n), and E_V zeta_i zeta_j for i, j on the same side and on different sides against
      -1/n + w(kappa) u_i u_j/n ((b4) with Pi_ij = u_i u_j/n).

Method. No random draws (no seed). Dirichlet moments E prod D_i^(r_i) = prod (a)_(r_i)/(n a)_(sum r_i) with rising
factorials, and, under the planted law, the facts that given the side sum B the members of a side share B as a
Dirichlet(a, ..., a) vector and that B ~ Beta(a n/2, a n/2). Run: python recheck_shapes_moments.py [--out DIR]. Runtime a
few seconds.
"""
import argparse
import json
import math
import os
from fractions import Fraction as Fr

from scipy import special


def rising(x, k):
    out = Fr(1)
    for j in range(k):
        out *= (x + j)
    return out


def dmom(a, n, rs):
    """E prod_i D_i^(r_i) for D ~ Dirichlet(a, ..., a) of dimension n (only the listed coordinates)."""
    num = Fr(1)
    for r in rs:
        num *= rising(a, r)
    return num / rising(n * a, sum(rs))


def exact_row(a, n):
    """Exact E_0 of the statistics of Lemma 5.1 for zeta_i = sqrt(a)(n D_i - 1); returns values as Fractions times a
    possible factor sqrt(a)^k, handled by working with zeta^2-type quantities only, and the k3-terms via E zeta = 0."""
    m = lambda rs: dmom(a, n, rs)
    EX2 = n * n * m([2]) - 2 * n * m([1]) + 1
    EXX = n * n * m([1, 1]) - 2 * n * m([1]) + 1
    def EXpow(p):
        return sum(Fr(math.comb(p, k)) * (n ** k) * m([k]) * (-1) ** (p - k) if k > 0 else Fr((-1) ** p) for k in range(p + 1))
    def EX2X2():
        tot = Fr(0)
        for k1 in range(3):
            for k2 in range(3):
                c = math.comb(2, k1) * math.comb(2, k2) * (-1) ** (4 - k1 - k2) * n ** (k1 + k2)
                rs = [r for r in (k1, k2) if r > 0]
                tot += c * (m(rs) if rs else 1)
        return tot
    EX3, EX4 = EXpow(3), EXpow(4)
    E2X2 = EX2X2()
    Eq = a * EX2 - 1
    Eq2 = a * a * EX4 - 4 * a * EX3 + (4 - 2 * a) * EX2 + 1
    var_disp = a * a * (n * EX4 + n * (n - 1) * E2X2 - n * n * EX2 * EX2)
    return {"E0_zeta_i_zeta_j": a * EXX, "E0_q": Eq, "E0_zeta_i2_zeta_j2": a * a * E2X2, "E0_q2": Eq2,
            "Var0_sum_q": var_disp}


def planted_halving(n, kappa):
    """a = 1. Side sum B ~ Beta(n/2, n/2); window |V^T zeta| = sqrt(n)|2B - 1| <= kappa. Given B, the n/2 members of
    the first side have D_i = B E_i with E ~ Dirichlet(1^(n/2)), and the second side (1 - B) E'_i likewise."""
    al = n / 2.0
    c = kappa / math.sqrt(n)
    lo, hi = 0.5 - c / 2.0, 0.5 + c / 2.0
    def mB(k):
        num = math.exp(special.betaln(al + k, al) - special.betaln(al, al)) * (special.betainc(al + k, al, hi) - special.betainc(al + k, al, lo))
        den = special.betainc(al, al, hi) - special.betainc(al, al, lo)
        return num / den
    h = n // 2
    EB1, EB2 = mB(1), mB(2)
    ED = EB1 / h
    ED2 = EB2 * 2.0 / (h * (h + 1))
    EDD_same = EB2 / (h * (h + 1))
    EDD_diff = (mB(1) - mB(2)) / (h * h)
    Ez = n * ED - 1
    Ez2 = n * n * ED2 - 2 * n * ED + 1
    Eq = Ez2 - 2 * Ez - 1
    Ezz_same = n * n * EDD_same - 2 * n * ED + 1
    Ezz_diff = n * n * EDD_diff - n * ED - n * ((1 - EB1) / h) + 1
    return Eq, Ezz_same, Ezz_diff


def wfun(k):
    return -2.0 * k * math.exp(-k * k / 2.0) / math.sqrt(2 * math.pi) / math.erf(k / math.sqrt(2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "results", "anyshape-recheck"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"script": "checks/recheck_shapes_moments.py", "seed": None,
           "note": "M1 exact rational arithmetic (certified); M2 floating point (computed)", "M1": [], "M2": []}
    print("M1 exact, gamma shape a: n times the deviations, and Var_0 sum q / n against sigma_q^2 = 2 + 2/a")
    for a in (Fr(1, 2), Fr(1), Fr(2), Fr(5)):
        sq2 = 2 + 2 / a
        for n in (10, 40, 160, 640):
            r = exact_row(a, n)
            row = {"a": str(a), "n": n,
                   "n2_times_(E0_zeta_i_zeta_j_plus_1_over_n)": float(n * n * (r["E0_zeta_i_zeta_j"] + Fr(1, n))),
                   "n2_times_(E0_q_plus_sigma_q2_over_2n)": float(n * n * (r["E0_q"] + sq2 / (2 * n))),
                   "Var0_sum_q_over_n": float(r["Var0_sum_q"] / n), "sigma_q2": float(sq2),
                   "sqrt_n_times_(E0_zeta2zeta2_minus_1)": math.sqrt(n) * float(r["E0_zeta_i2_zeta_j2"] - 1),
                   "sqrt_n_times_(E0_q2_minus_sigma_q2)": math.sqrt(n) * float(r["E0_q2"] - sq2),
                   "exact": {k: str(v) for k, v in r.items()}}
            rec["M1"].append(row)
            print("  a=%-4s n=%4d  n^2(Ezz+1/n)=%8.4f  n^2(Eq+s2/2n)=%8.4f  Var/n=%9.5f (s2=%6.3f)  sqrt(n)(Ez2z2-1)=%8.4f  sqrt(n)(Eq2-s2)=%8.4f" % (
                a, n, row["n2_times_(E0_zeta_i_zeta_j_plus_1_over_n)"], row["n2_times_(E0_q_plus_sigma_q2_over_2n)"],
                row["Var0_sum_q_over_n"], float(sq2), row["sqrt_n_times_(E0_zeta2zeta2_minus_1)"],
                row["sqrt_n_times_(E0_q2_minus_sigma_q2)"]))
    print("M2 planted halving, a = 1 (sigma_q^2 = 4): n E_V q against 2(w - 1); n E_V zeta zeta against -1 + w (same) and -1 - w (diff)")
    for n in (40, 160, 640, 2560):
        for k in (0.1, 0.5, 1.0, 2.0):
            Eq, Es, Ed = planted_halving(n, k)
            w = wfun(k)
            row = {"n": n, "kappa": k, "n_EV_q": n * Eq, "pred_n_EV_q": 2 * (w - 1), "n_EV_zz_same": n * Es,
                   "pred_same": -1 + w, "n_EV_zz_diff": n * Ed, "pred_diff": -1 - w}
            rec["M2"].append(row)
            print("  n=%5d kappa=%.1f  nE_V q=%8.4f pred %8.4f   same %8.4f pred %8.4f   diff %8.4f pred %8.4f" % (
                n, k, row["n_EV_q"], row["pred_n_EV_q"], row["n_EV_zz_same"], row["pred_same"], row["n_EV_zz_diff"], row["pred_diff"]))
    path = os.path.join(args.out, "moments_checks.json")
    with open(path, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    print("written", path)


if __name__ == "__main__":
    main()
