r"""pivotfloor_certify_check.py: a floating-point test of the reductions behind pivotfloor_certify.py (not part of the certificate).

Lemma C1 of a working note turns the two-dimensional integral

    M~_{j,j}(lam, gam) = E[ exp(-lam (S - (n-j) x)^+) K~(S/j - (n-1) x) ],
    K~(c) = G_j(c; a)^j for c < 0 and exp(a j c) G_j(-c; a)^j for c >= 0,   a = lam gam,

into a one-dimensional integral, which pivotfloor_certify.py encloses. This script evaluates the two-dimensional integral
directly, by Gauss-Legendre quadrature in double precision on panels that respect the two kinks S = (n-j) x and
S = j (n-1) x, and compares it with the stored enclosure. It does the same for the member moments of Lemma C2,
through pivotfloor_mgf.logM_member on a fine grid. A wrong sign, a wrong coefficient or a wrong piece in Lemma C1 or C2
would show as a difference of the order of M - 1 itself, about 1e-3, far above the quadrature error of this
test (below 1e-9 on the grid used; a coarser grid in x gave 5e-7 at n = 40, j = 39, and the difference fell to
4e-10 as the grid was refined).

Usage: python pivotfloor_certify_check.py     (reads results/tightness-pivot-certified/enclosures.jsonl; writes
       results/tightness-pivot-certified/reduction_check.txt; about two minutes). No random numbers.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

np.seterr(over="ignore")
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pivotfloor_mgf import Gm1, logM_member, panels          # noqa: E402

REC = Path(__file__).resolve().parents[2] / "results" / "tightness-pivot-certified"
CELLS = ((10, 8760, "1/16"), (20, 4000, "1/16"), (40, 8760, "1/16"), (10, 2000, "1"), (25, 8760, "1"), (40, 4000, "1"))


def M_group_direct(n, tau, j, lam, gam, nx=200, mx=12, ms=32):
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(j * tau * (1 - j / n))
    v = tau * (1 - 1 / j)
    a = lam * gam
    R = 12.0 * sig + a * sig * sig
    Xa = min(2 * R / (n - j), 12 * s)
    X2 = min((R / j + 12 * math.sqrt(v) + a * v) / (n - 1), Xa)
    parts = [panels(np.linspace(0, X2, nx + 1), mx)]
    if X2 < Xa:
        parts.append(panels(np.linspace(X2, Xa, nx + 1), mx))
    if Xa < 12 * s:
        parts.append(panels(np.linspace(Xa, 12 * s, 41), mx))
    x, wx = np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
    dens = 2 * np.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    t, w = np.polynomial.legendre.leggauss(ms)
    u, wu = (t + 1) / 2, w / 2
    S0 = np.minimum((n - j) * x, R)
    S1 = np.minimum(j * (n - 1) * x, R)
    total = np.zeros_like(x)
    for lo, hi in ((-R * np.ones_like(x), S0), (S0, S1), (S1, R * np.ones_like(x))):
        for sub in range(4):
            l2 = lo + (hi - lo) * sub / 4
            width = ((hi - lo) / 4)[:, None]
            S = l2[:, None] + width * u[None, :]
            c = S / j - (n - 1) * x[:, None]
            expo = np.where(c < 0, j * np.log1p(Gm1(c, a, v)), a * j * c + j * np.log1p(Gm1(-c, a, v)))
            expo = expo - lam * np.maximum(S - (n - j) * x[:, None], 0)
            phiS = np.exp(-S * S / (2 * sig * sig)) / (sig * math.sqrt(2 * math.pi))
            total += (np.expm1(expo) * phiS * wu[None, :]).sum(axis=1) * width[:, 0]
    return float((total * dens * wx).sum())


def main():
    lines, worst_g, worst_m = [], 0.0, 0.0
    recs = [json.loads(l) for l in (REC / "enclosures.jsonl").read_text().splitlines() if l.strip()]
    for n, T, tau_s in CELLS:
        r = next(q for q in recs if (q["n"], q["T"], q["tau"]) == (n, T, tau_s))
        num, den = (tau_s.split("/") + ["1"])[:2]
        tau = int(num) / int(den)
        gam = r["gamma_float"]
        W = n + r["k"]
        dmax = 0.0
        for js, d in r["groups"].items():
            lo_, hi_ = float(d["M_minus_1"][0]), float(d["M_minus_1"][1])
            direct = M_group_direct(n, tau, int(js), d["lam"], gam)
            dmax = max(dmax, abs(direct - (lo_ + hi_) / 2))
        worst_g = max(worst_g, dmax)
        mK = math.expm1(logM_member(n, tau, r["member_K"]["lam"], 1 - 2 / W, -2 / W, gam, nx=160, ms=48))
        mKc = math.expm1(logM_member(n, tau, r["member_Kc"]["lam"], -(1 - 1 / W), 1 / W, -gam, nx=160, ms=48))
        dK = abs(mK - (float(r["member_K"]["M_minus_1"][0]) + float(r["member_K"]["M_minus_1"][1])) / 2)
        dKc = abs(mKc - (float(r["member_Kc"]["M_minus_1"][0]) + float(r["member_Kc"]["M_minus_1"][1])) / 2)
        worst_m = max(worst_m, dK, dKc)
        lines.append(f"n={n} T={T} tau={tau_s}: {len(r['groups'])} group moments, largest |direct - enclosure midpoint| "
                     f"of M - 1: {dmax:.1e}; member moments: {dK:.1e}, {dKc:.1e}")
    lines.append(f"largest difference over all cells: groups {worst_g:.1e}, members {worst_m:.1e}")
    (REC / "reduction_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    assert worst_g < 1e-9 and worst_m < 1e-9


if __name__ == "__main__":
    main()
