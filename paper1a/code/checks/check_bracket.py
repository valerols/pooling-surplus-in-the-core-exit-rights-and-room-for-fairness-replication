"""Computer-assisted part of Proposition 25 (prop:bracket) (Section 4.3, Appendix D.2.1 (app:mirror)), and numerical checks of its
proof. Smooth model: standard normal shocks and noise, all types equal, s0 = phi(0).

1. theta_low = (1/s0) inf_{0<r<=1} I(r) / J_psi(r) equals ln 2 / (s0 J1), the value at r = 1. Three regions:
   A. 0 < r <= 0.1: J_psi(r) <= J2 r^2 + J3(r) (Step 3 of the proof of Proposition 30 (prop:mirror)), I(r) >= r^2/2, and
      J3(r) <= 2 gamma (2 + ln(1/gamma)) + 2 r^4 B1 with gamma = r^4 / (2 phi(1)) and B1 = int_1^inf b (Step 4 of
      that proof), so I/J_psi >= 1 / (2 (J2 + J3bound(0.1) / 0.01)) on the whole region (the bound increases in r).
   B. 0.1 <= r <= 0.995: I increases and J_psi does not decrease, so on a cell [r_g, r_g+1] the ratio is at least
      I(r_g) / J_psi(r_g+1). Cells of width 0.0025.
   C. 0.995 <= r < 1, eps = 1 - r: J_psi(r) <= J1 - M(r) with M(r) = int (P - P_2) = E| |X1| - |X2| |
      = (2/sqrt(pi)) (sqrt(1+r) + sqrt(1-r) - sqrt 2) >= (2/sqrt(pi)) sqrt(eps) (1 - sqrt(eps/2)), and
      ln 2 - I(r) = H((1+r)/2) <= (eps/2)(1 + ln(2/eps)). The ratio exceeds ln 2 / J1 when
      ln 2 M > J1 (eps/2)(1 + ln(2/eps)), which holds on (0, eps1] if it holds with the monotone bounds at eps1.
   In every region the lower bound must exceed ln 2 / J1.
2. theta_mir = (1/s0) sup_{0<x<1} H(x) / Lambda(x) (symmetric in x and 1 - x). Upper bound:
   x <= 0.02: Lambda(x) >= J_Phi / c(x) since q_x(k) <= Phi(c k), and H(x) c(x) increases, so H / Lambda <=
   H(0.02) c(0.02) / J_Phi. On a cell [x_g, x_g+1] of [0.02, 0.5]: H(x) <= H(x_g+1) and q_x <= Phi(c(x_g+1) k) +
   Phi(k / c(x_g)) - 1, which bounds Lambda from below. Cells of width 0.002, 0.0005 on [0.4, 0.49] and 0.0001 on [0.49, 0.5].
3. The bounds on the overlap of two random halvings used in Step 2 of the proof, exactly for several n:
   P(rho = 4m/n - 1) <= (n+1) e^{-n I(rho)} for every m; for |rho| <= 1/2 the Robbins bound
   P <= (4 / sqrt(2 pi n)) e^{1/(3n)} e^{-n I(rho)} / (1 - rho^2); and the Laplace sum over |rho| <= r0 = 1/2 is at
   most e^{1/(3n)} / (1 - r0^2) (1 / sqrt(1 - 2 lam) + 4 / sqrt(2 pi n)).
4. The identity int (P(|y|) - P_2(|y|, r)) dy = M(r), and J_psi(r) <= J1 - M(r), at a few overlaps.
5. The measured second-moment ratios (results/threshold_moments.jsonl) against the proven limit sqrt(1 - 2 theta s0 J2)
   of the Paley-Zygmund bound 1/Q below theta_low.

No random draws. Run: python checks/check_bracket.py   (about two minutes)
Out: ../results/bracket_check.json and ../theory/bracket-data.tex (macros, do not edit by hand)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, special
from scipy.special import gammaln, ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from make_threshold_tex import I_OVL, H_ENT, P_ABS, PHI0, halfline, j_psi, p2  # noqa: E402

LN2 = math.log(2)
phi = lambda y: math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
a_fun = lambda y: 2 * y * y * phi(y) ** 2 / max(P_ABS(y), 1e-300) ** 2
b_fun = lambda y: (1 - P_ABS(y)) / max(P_ABS(y), 1e-300)
c_of = lambda x: math.sqrt(x / (1 - x))


def theta_low_regions(J1, J2):
    target = LN2 / J1
    B1 = integrate.quad(b_fun, 1, 40, limit=400)[0]
    rA = 0.1
    gam = rA ** 4 / (2 * phi(1))
    j3bd = 2 * gam * (2 + math.log(1 / gam)) + 2 * rA ** 4 * B1
    regA = 1 / (2 * (J2 + j3bd / rA ** 2))
    grid = np.round(np.arange(0.1, 0.995 + 1e-9, 0.0025), 6)
    J = [j_psi(r) for r in grid]
    assert all(J[i] <= J[i + 1] + 1e-12 for i in range(len(J) - 1)), "J_psi should not decrease"
    regB = min(I_OVL(grid[i]) / J[i + 1] for i in range(len(grid) - 1))
    e1 = 0.005
    lhs = 2 * LN2 / math.sqrt(math.pi) * (1 - math.sqrt(e1 / 2))
    rhs = J1 / 2 * math.sqrt(e1) * (1 + math.log(2 / e1))
    return dict(target=target, regionA=regA, regionB=regB, regionC_lhs=lhs, regionC_rhs=rhs, cellsB=len(grid) - 1,
                B1=B1, okA=regA > target, okB=regB > target, okC=lhs > rhs)


def lam_lower(c_hi, c_lo):
    """Integral of ln(1 / (Phi(c_hi k) + Phi(k / c_lo) - 1)) over the real line: a lower bound on Lambda on a cell."""
    return halfline(lambda y: -math.log(max(ndtr(c_hi * y) + ndtr(y / c_lo) - 1, 1e-300)))


def theta_mir_upper():
    Jphi = halfline(lambda y: -math.log(ndtr(y)))
    x0 = 0.02
    small = H_ENT(x0) * c_of(x0) / Jphi
    xs = (list(np.round(np.arange(0.02, 0.4, 0.002), 6)) + list(np.round(np.arange(0.4, 0.49, 0.0005), 6))
          + list(np.round(np.arange(0.49, 0.5 + 1e-12, 0.0001), 6)))
    best, where = 0.0, None
    for lo, hi in zip(xs[:-1], xs[1:]):
        v = H_ENT(hi) / lam_lower(c_of(hi), c_of(lo))
        if v > best:
            best, where = v, (lo, hi)
    return dict(small=small, cells=len(xs) - 1, best=max(best, small), cell=where, Jphi=Jphi)


def overlap_checks():
    out = []
    for n in (16, 50, 100, 400, 2000):
        h = n // 2
        m = np.arange(h + 1)
        lp = 2 * (gammaln(h + 1) - gammaln(m + 1) - gammaln(h - m + 1)) - (gammaln(n + 1) - 2 * gammaln(h + 1))
        rho = 4 * m / n - 1
        Ir = np.array([I_OVL(abs(x)) for x in rho])
        glob = float(np.max(lp - (math.log(n + 1) - n * Ir)))
        mid = np.abs(rho) <= 0.5
        rob = lp[mid] - (math.log(4 / math.sqrt(2 * math.pi * n)) + 1 / (3 * n) - n * Ir[mid] - np.log(1 - rho[mid] ** 2))
        lap = []
        for lam in (0.1, 0.3, 0.45):
            exact = float(np.exp(lp[mid] + lam * n * rho[mid] ** 2).sum())
            bound = math.exp(1 / (3 * n)) / (1 - 0.25) * (1 / math.sqrt(1 - 2 * lam) + 4 / math.sqrt(2 * math.pi * n))
            lap.append((lam, exact, bound))
        out.append(dict(n=n, global_excess=glob, robbins_excess=float(rob.max()), laplace=lap))
    return out


def m_checks(J1):
    rows = []
    for r in (0.3, 0.9, 0.99, 0.999):
        lhs = halfline(lambda y: P_ABS(y) - p2(y, r))
        M = 2 / math.sqrt(math.pi) * (math.sqrt(1 + r) + math.sqrt(1 - r) - math.sqrt(2))
        rows.append(dict(r=r, integral=lhs, M=M, Jpsi=j_psi(r), J1_minus_M=J1 - M))
    return rows


def moment_comparison(sJ2, theta_low):
    path = ROOT.parent / "results" / "threshold_moments.jsonl"
    rows = [json.loads(l) for l in open(path)]
    out = []
    for ratio in sorted({r["ratio"] for r in rows}):
        for n in sorted({r["n"] for r in rows}):
            z = sorted(math.exp(-r["lnQ"]) for r in rows if r["n"] == n and r["ratio"] == ratio)
            if z:
                limit = math.sqrt(1 - 2 * ratio * sJ2) if ratio < theta_low else float("nan")
                out.append(dict(ratio=ratio, n=n, median=z[len(z) // 2], limit=limit))
    return out


def main():
    J1 = halfline(lambda y: -math.log(max(P_ABS(y), 1e-300)))
    J2 = halfline(a_fun)
    lo = theta_low_regions(J1, J2)
    print(f"1. theta_low: target ln2/J1 = {lo['target']:.5f}; region A bound {lo['regionA']:.5f} ({lo['okA']}), "
          f"region B bound {lo['regionB']:.5f} over {lo['cellsB']} cells ({lo['okB']}), region C "
          f"{lo['regionC_lhs']:.4f} > {lo['regionC_rhs']:.4f} ({lo['okC']})")
    assert lo["okA"] and lo["okB"] and lo["okC"]
    mi = theta_mir_upper()
    print(f"2. theta_mir: s0 theta_mir <= {mi['best']:.5f} (x <= 0.02: {mi['small']:.5f}; worst cell {mi['cell']}, "
          f"{mi['cells']} cells) against ln2/J1 = {lo['target']:.5f}; theta_mir in "
          f"[{lo['target'] / PHI0:.4f}, {mi['best'] / PHI0:.4f}]")
    ov = overlap_checks()
    for row in ov:
        print(f"3. n = {row['n']:4d}: global bound excess {row['global_excess']:.3f} (<= 0), Robbins excess "
              f"{row['robbins_excess']:.4f} (<= 0); Laplace sums "
              + ", ".join(f"lam {l}: {e:.4f} <= {b:.4f}" for l, e, b in row["laplace"]))
        assert row["global_excess"] <= 1e-9 and row["robbins_excess"] <= 1e-9
        assert all(e <= b for _, e, b in row["laplace"])
    mc = m_checks(J1)
    for row in mc:
        print(f"4. r = {row['r']}: int(P - P2) = {row['integral']:.6f}, M = {row['M']:.6f}; "
              f"J_psi = {row['Jpsi']:.5f} <= J1 - M = {row['J1_minus_M']:.5f}")
        assert abs(row["integral"] - row["M"]) < 1e-6 and row["Jpsi"] <= row["J1_minus_M"]
    sJ2 = PHI0 * J2
    mo = moment_comparison(sJ2, lo["target"] / PHI0)
    for row in mo:
        print(f"5. T/n^1.5 = {row['ratio']}, n = {row['n']}: median 1/Q = {row['median']:.3f}, "
              f"proven limit sqrt(1 - 2 theta s0 J2) = {row['limit']:.3f}")
    res = dict(J1=J1, J2=J2, theta_low=lo, theta_mir=mi, overlaps=ov, M=mc, moments=mo)
    (ROOT.parent / "results" / "bracket_check.json").write_text(json.dumps(res, indent=1, default=float))
    mac = {
        "brcellsB": str(lo["cellsB"]),
        "brmarginA": "%.0f" % (100 * (lo["regionA"] / lo["target"] - 1)),
        "brmarginB": "%.0f" % math.floor(100 * (lo["regionB"] / lo["target"] - 1)),
        "brmarginC": "%.1f" % (math.floor(1000 * (lo["regionC_lhs"] / lo["regionC_rhs"] - 1)) / 10),
        "brmirhi": "%.4f" % (math.ceil(1e4 * mi["best"] / PHI0) / 1e4),
        "brmirlo": "%.4f" % (math.floor(1e4 * lo["target"] / PHI0) / 1e4),
        "brmircells": str(mi["cells"]),
    }
    with open(ROOT.parent / "theory" / "bracket-data.tex", "w") as fh:
        fh.write("% generated by code/checks/check_bracket.py -- do not edit by hand\n")
        for k, v in mac.items():
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print("macros:", mac)


if __name__ == "__main__":
    main()
