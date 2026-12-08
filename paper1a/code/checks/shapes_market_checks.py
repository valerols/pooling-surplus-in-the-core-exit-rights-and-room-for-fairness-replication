"""shapes_market_checks.py -- one-market probabilities of halvings with noise that is not normal (any-shape rerun).

Purpose (a check that looks for errors, not part of any proof). The note a working note
conditions on the shocks and on the sum E_t of the noises of each market. Given E_t = e, a halving u has the cut sum
Y = alpha - beta, where alpha and beta are the sums of the noises on its two sides (alpha + beta = e), and it mirrors
the grand coalition when |Y| <= r. The note claims, for noise with a density and enough moments:

 (C1) pi(kappa, xi) = Pr(|Y| <= kappa sqrt(n) sigma_h | E = xi sqrt(n)) equals P(kappa) = 2 Phi(kappa) - 1 up to a
      relative error of order 1/n, when the window is measured in units of sigma_h sqrt(n), sigma_h^2 being the variance
      of the exponentially tilted noise law whose mean is e/n. So n (ln pi - ln P) stays bounded as n grows.
 (C2) for two halvings with overlap zero, n (ln pi_2 - 2 ln pi) tends to ((k4 - k3^2)/4) w(kappa)^2, where
      w(kappa) = -2 kappa phi(kappa) / P(kappa) and k3, k4 are the third and fourth cumulants of the tilted,
      standardized noise (at xi = 0, of the noise itself).

What the check would detect: a wrong scale (sigma instead of sigma_h) shows as n (ln pi - ln P) growing like sqrt(n)
for skewed noise at xi != 0; a wrong constant in (C2) shows as a limit different from the predicted one (for uniform
noise the prediction is negative, -0.3 w^2, for Laplace noise +0.75 w^2, for centred exponential noise +0.5 w^2 at
xi = 0).

Method. No random draws (no seed). The density of a sum of k noises is computed on a lattice of step delta by a fast
Fourier inversion of the k-th power of the characteristic function. Probabilities of windows are trapezoid sums on the
lattice, with half weights on the boundary of the window, which is placed on lattice points. Numbers are computed in
floating point without rigorous error control. Run: python shapes_market_checks.py [--out DIR]. Runtime about one minute.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from scipy import integrate, optimize
from scipy.special import ndtr

SQ3 = math.sqrt(3.0)


def cf_uniform(u):
    x = SQ3 * u
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-12
    out[nz] = np.sin(x[nz]) / x[nz]
    return out.astype(complex)


def cf_exponential(u):
    return np.exp(-1j * u) / (1.0 - 1j * u)


def cf_laplace(u):
    return (1.0 / (1.0 + u * u / 2.0)).astype(complex)


def dens_uniform(x):
    return np.where(np.abs(x) <= SQ3, 1.0 / (2 * SQ3), 0.0)


def dens_exponential(x):
    return np.where(x >= -1.0, np.exp(-(x + 1.0)), 0.0)


def dens_laplace(x):
    return np.exp(-math.sqrt(2.0) * np.abs(x)) / math.sqrt(2.0)


LAWS = {
    "uniform": (cf_uniform, dens_uniform, (-SQ3, SQ3), 0.0, -1.2),
    "exponential": (cf_exponential, dens_exponential, (-1.0, 60.0), 2.0, 6.0),
    "laplace": (cf_laplace, dens_laplace, (-40.0, 40.0), 0.0, 3.0),
}


def tilted_moments(dens, support, h):
    """Mean, variance, third and fourth cumulants of the law with density proportional to exp(h x) dens(x)."""
    lo, hi = support
    pts = [p for p in (-1.0, 0.0, 1.0) if lo < p < hi]
    def mom(j):
        return integrate.quad(lambda x: (x ** j) * math.exp(h * x) * float(dens(np.array(x))), lo, hi,
                              points=pts, limit=400)[0]
    z = mom(0)
    m1 = mom(1) / z
    def cmom(j):
        return integrate.quad(lambda x: ((x - m1) ** j) * math.exp(h * x) * float(dens(np.array(x))), lo, hi,
                              points=pts, limit=400)[0] / z
    v = cmom(2)
    k3 = cmom(3) / v ** 1.5
    k4 = cmom(4) / v ** 2 - 3.0
    return m1, v, k3, k4


def tilt_for_mean(dens, support, target):
    if abs(target) < 1e-15:
        return 0.0
    f = lambda h: tilted_moments(dens, support, h)[0] - target
    return optimize.brentq(f, -0.5, 0.5, xtol=1e-14)


def sum_density(cf, k, delta, npts):
    """Density of the sum of k noises at the lattice points (j - npts/2) delta, j = 0..npts-1."""
    u = 2.0 * math.pi * np.fft.fftfreq(npts, d=delta)
    vals = cf(u) ** k
    shift = np.exp(1j * u * (npts // 2) * delta)
    f = np.fft.fft(vals * shift).real / (npts * delta)
    return np.maximum(f, 0.0)


def P(kappa):
    return 2.0 * ndtr(kappa) - 1.0


def w_fun(kappa):
    return -2.0 * kappa * math.exp(-kappa * kappa / 2.0) / math.sqrt(2.0 * math.pi) / P(kappa)


def one_market(law, n, xi, kappas, delta):
    cf, dens, support, k3, k4 = LAWS[law]
    k = n // 4
    sd = math.sqrt(k)
    half = int(math.ceil(11.0 * sd / delta))
    npts = 1 << int(math.ceil(math.log2(2 * half + 2)))
    fk = sum_density(cf, k, delta, npts)
    c = npts // 2
    lo, hi = c - half, c + half + 1
    f = fk[lo:hi]
    L = f.size
    outer = np.outer(f, f)
    A = np.zeros((2 * L - 1, L))
    for a in range(L):
        d = np.diagonal(outer, offset=a)
        s_idx = 2 * np.arange(L - a) + a
        A[s_idx, a] += d if a == 0 else 2.0 * d
    e_idx = int(round(xi * math.sqrt(n) / delta))
    e = e_idx * delta
    h = tilt_for_mean(dens, support, e / n)
    m1, v, k3h, k4h = tilted_moments(dens, support, h)
    sig_h = math.sqrt(v)
    tot = e_idx + 4 * half
    s1 = np.arange(max(0, tot - (2 * L - 2)), min(2 * L - 2, tot) + 1)
    s2 = tot - s1
    res = []
    mass = A.sum(axis=1)
    denom = float(np.dot(mass[s1], mass[s2]))
    for kappa in kappas:
        r_idx = int(round(kappa * sig_h * math.sqrt(n) / delta))
        if (r_idx - e_idx) % 2 != 0:
            r_idx += 1
        kap_eff = r_idx * delta / (sig_h * math.sqrt(n))
        g = mass * delta
        Lg = g.size
        i = np.arange(max(0, tot - (Lg - 1)), min(Lg - 1, tot) + 1)
        j = tot - i
        diff = np.abs(i - j)
        wgt = np.where(diff < r_idx, 1.0, np.where(diff == r_idx, 0.5, 0.0))
        pi1 = float(np.sum(g[i] * g[j] * wgt) / np.sum(g[i] * g[j]))
        num = 0.0
        for q1, q2 in zip(s1, s2):
            rowP = A[q1]
            rowQ = A[q2]
            if rowP.sum() == 0.0 or rowQ.sum() == 0.0:
                continue
            cumQ = np.cumsum(rowQ)
            a_idx = np.nonzero(rowP)[0]
            a_idx = a_idx[a_idx <= r_idx]
            if a_idx.size == 0:
                continue
            Lb = r_idx - a_idx
            Lb_c = np.clip(Lb, 0, L - 1)
            inner = cumQ[Lb_c] - 0.5 * rowQ[Lb_c]
            inner = np.where(Lb > 0, inner, 0.0)
            wP = np.where(a_idx < r_idx, 1.0, 0.5)
            num += float(np.sum(rowP[a_idx] * wP * inner))
        pi2 = num / denom
        Pk = P(kap_eff)
        res.append({
            "law": law, "n": n, "xi": e / math.sqrt(n), "kappa": kap_eff, "h": h, "sigma_h": sig_h,
            "k3_h": k3h, "k4_h": k4h, "pi": pi1, "pi2": pi2, "P": Pk,
            "n_ln_pi_over_P": n * (math.log(pi1) - math.log(Pk)),
            "n_ln_pi_over_P_plain_sigma": n * (math.log(pi1) - math.log(P(kap_eff * sig_h))),
            "n_ln_pi2_over_pi_sq": n * (math.log(pi2) - 2.0 * math.log(pi1)),
            "predicted_C2": (k4h - k3h ** 2) / 4.0 * w_fun(kap_eff) ** 2,
        })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "results", "anyshape"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rows = []
    for law in ("uniform", "exponential", "laplace"):
        for n in (32, 64, 128, 256):
            delta = 0.04 if law != "uniform" else 0.02
            for xi in (0.0, 1.0):
                rows += one_market(law, n, xi, (0.25, 0.5, 1.0, 2.0), delta)
            print(law, n, "done", round(time.time() - t0, 1), "s", flush=True)
    path = os.path.join(args.out, "market_checks.json")
    with open(path, "w", newline="\n") as fh:
        json.dump({"script": "checks/shapes_market_checks.py", "seed": None,
                   "note": "deterministic lattice computation, floating point, no rigorous error control",
                   "rows": rows}, fh, indent=1)
    print("%-11s %4s %5s %6s %10s %12s %12s %10s" % ("law", "n", "xi", "kappa", "n ln pi/P", "plain sigma", "n ln pi2/pi^2", "predicted"))
    for r in rows:
        print("%-11s %4d %5.2f %6.3f %10.4f %12.4f %12.4f %10.4f" % (
            r["law"], r["n"], r["xi"], r["kappa"], r["n_ln_pi_over_P"], r["n_ln_pi_over_P_plain_sigma"],
            r["n_ln_pi2_over_pi_sq"], r["predicted_C2"]))
    print("written", path, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
