"""recheck_shapes_dirichlet.py -- independent check of the any-shape note: one-market conditional probabilities for gamma noise,
by exact Beta and Dirichlet integrals (a method independent of the author's lattice Fourier inversion).

Purpose (a check that looks for errors, not part of any proof). For noise eps = (G - a)/sqrt(a), G ~ Gamma(a, 1), the
noise vector of a market given its sum is the sum times a Dirichlet(a, ..., a) vector. The standardized vector of the
note's tilting, zeta_i = (eps_i - m_n(h_t))/sigma~_t, is then exactly zeta_i = sqrt(a) (n D_i - 1), whatever the sum
(the tilted law of a gamma law is a gamma law with the same shape and a new scale: tilt invariance (T5) in closed form).
So the conditional probabilities of the note's windows, given the noise sum, are exact Beta/Dirichlet probabilities that
depend on the window kappa only, not on xi. The check computes:

 (D1) even n, one halving: pi = Pr(|V^T zeta| <= kappa), V^T zeta = sqrt(a n) (2 B - 1), B ~ Beta(a n/2, a n/2);
      Lemma 4.4(a) with a symmetric window: n (ln pi - ln P(kappa)) is bounded; its limit, from Lemma 4.3, is
      <B_1>/P with <B_1> = (k4/24)(2 phi'''(kappa) - 12 phi'(kappa)) + (k3^2/72)(-18 phi'''(kappa) + 36 phi'(kappa)).
 (D2) n a multiple of four, two halvings with overlap zero: n (ln pi_2 - 2 ln pi) -> c_4 w(kappa)^2 with
      c_4 = (k4 - k3^2)/4 = 1/(2a) and w = -2 kappa phi/P (Lemma 4.4(b) at K = 0, where it is an equality up to o(1/n)).
 (D3) odd n = 2m + 1, the frame (u - 1/n)/sqrt(n - 1/n) of the count (2o), symmetric window: n (ln pi - ln P) bounded.
 (D4) n a multiple of three, one partition into equal parts, windows s kappa T(1) for s = +1 and s = -1:
      sqrt(n)(ln pi_s - ln p_3(kappa)) -> s <A>/p_3 with A(w) = (k3/(2 sqrt 3)) sum_a (q_a . w)^3 (Lemma 4.3 for one
      frame of three equal parts), and the sum over the two orientations, n (ln pi_+ + ln pi_- - 2 ln p_3), is bounded:
      the term of order n^(-1/2) is antisymmetric under the reflection of the triangle (Lemma 4.4, goal (d)).

Method. No random draws (no seed). One- and two-dimensional integrals against Beta densities, with the regularized
incomplete beta function of scipy for the inner integral and Gauss-Legendre quadrature for the outer one; normal
integrals over the triangle by Gauss-Legendre quadrature in two dimensions. Floating point, no rigorous error control
(computed). Run: python recheck_shapes_dirichlet.py [--out DIR]. Runtime under a minute.
"""
import argparse
import json
import math
import os

import numpy as np
from scipy import special, stats

SQ2PI = math.sqrt(2.0 * math.pi)


def phi(x):
    return math.exp(-x * x / 2.0) / SQ2PI


def Pk(k):
    return math.erf(k / math.sqrt(2.0))


def wfun(k):
    return -2.0 * k * phi(k) / Pk(k)


def gl(lo, hi, m):
    x, w = np.polynomial.legendre.leggauss(m)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w


def pieces(lo, hi, centre, width, m=64, npieces=24):
    """Gauss-Legendre nodes on [lo, hi], with pieces concentrated within a few widths of the centre."""
    edges = np.unique(np.clip(np.concatenate([[lo, hi], centre + width * np.linspace(-12, 12, npieces + 1)]), lo, hi))
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            x, w = gl(a, b, m)
            xs.append(x)
            ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


def halving_pi(a, n, kappa):
    c = kappa / math.sqrt(a * n)
    al = a * n / 2.0
    return float(special.betainc(al, al, 0.5 + c / 2.0) - special.betainc(al, al, 0.5 - c / 2.0))


def odd_pi(a, n, kappa):
    m = (n - 1) // 2
    c = kappa * math.sqrt(n - 1.0 / n) / (math.sqrt(a) * n)
    return float(special.betainc(a * (m + 1), a * m, 0.5 + c / 2.0) - special.betainc(a * (m + 1), a * m, 0.5 - c / 2.0))


def pair_pi(a, n, kappa):
    """Two halvings with overlap zero: groups A, B, C, D of n/4 members, Dirichlet(a n/4 x 4).
    Y = (A + B) - (C + D), Y' = (A + C) - (B + D); X1 = A + B ~ Beta(a n/2, a n/2); given X1, U = A/X1 and
    W = C/(1 - X1) are independent Beta(a n/4, a n/4). Y' = X1 (2U - 1) + (1 - X1)(2W - 1)."""
    c = kappa / math.sqrt(a * n)
    al2, al4 = a * n / 2.0, a * n / 4.0
    sd4 = 1.0 / math.sqrt(4 * al4 + 2)
    xs, wx = gl(0.5 - c / 2.0, 0.5 + c / 2.0, 40)
    fx = stats.beta.pdf(xs, al2, al2)
    us, wu = pieces(-1.0, 1.0, 0.0, 2 * sd4, m=48, npieces=24)
    fu = 0.5 * stats.beta.pdf((us + 1) / 2.0, al4, al4)
    tot = 0.0
    for x, wxi, fxi in zip(xs, wx, fx):
        hi = (c - x * us) / (1 - x)
        lo = (-c - x * us) / (1 - x)
        Fh = special.betainc(al4, al4, np.clip((hi + 1) / 2.0, 0, 1))
        Fl = special.betainc(al4, al4, np.clip((lo + 1) / 2.0, 0, 1))
        inner = float(np.sum(wu * fu * (Fh - Fl)))
        tot += wxi * fxi * inner
    return tot


def b1_const(a, kappa):
    k3, k4 = 2.0 / math.sqrt(a), 6.0 / a
    p1 = -kappa * phi(kappa)
    p3 = -(kappa ** 3 - 3 * kappa) * phi(kappa)
    B1 = (k4 / 24.0) * (2 * p3 - 12 * p1) + (k3 ** 2 / 72.0) * (-18 * p3 + 36 * p1)
    return B1 / Pk(kappa)


Q = np.array([[1 / math.sqrt(2), 1 / math.sqrt(6)], [-1 / math.sqrt(2), 1 / math.sqrt(6)], [0.0, -2 / math.sqrt(6)]])


def tri_normal(kappa, s, m=200):
    """p_3(kappa) and <A>/p_3 for the triangle s kappa T(1) = {d : s q_a . d <= 2 kappa/sqrt 3}, A = sum_a (q_a.w)^3
    times k3/(2 sqrt 3) (returned without the factor k3)."""
    r = 2 * kappa / math.sqrt(3)
    verts = []
    for a in range(3):
        b, c = [j for j in range(3) if j != a]
        M = np.array([Q[b], Q[c]])
        verts.append(np.linalg.solve(M, np.array([r, r])))
    verts = s * np.array(verts)
    v0, v1, v2 = verts
    x, w = gl(0.0, 1.0, m)
    U, V = np.meshgrid(x, x, indexing="ij")
    WU, WV = np.meshgrid(w, w, indexing="ij")
    J = abs(np.linalg.det(np.array([v1 - v0, v2 - v1])))
    P = v0[None, None, :] + U[..., None] * (v1 - v0)[None, None, :] + (U * V)[..., None] * (v2 - v1)[None, None, :]
    dens = np.exp(-(P ** 2).sum(-1) / 2.0) / (2 * math.pi)
    wt = WU * WV * U * J
    p3 = float(np.sum(wt * dens))
    proj = P @ Q.T
    Avals = (proj ** 3).sum(-1) / (2 * math.sqrt(3))
    return p3, float(np.sum(wt * dens * Avals)) / p3


def three_pi(a, n, kappa, s):
    """Pr(s (D_b - 1/3) <= c' for b = 1, 2, 3), D ~ Dirichlet(a n/3 x 3), c' = 2 kappa/(3 sqrt(a n))."""
    al = a * n / 3.0
    cp = 2 * kappa / (3 * math.sqrt(a * n))
    if s > 0:
        lo1, hi1 = max(0.0, 1.0 / 3 - 2 * cp), 1.0 / 3 + cp
    else:
        lo1, hi1 = 1.0 / 3 - cp, 1.0 / 3 + 2 * cp
    xs, wx = gl(lo1, hi1, 400)
    fx = stats.beta.pdf(xs, al, 2 * al)
    tot = 0.0
    for x, wxi, fxi in zip(xs, wx, fx):
        rest = 1.0 - x
        if s > 0:
            lo2, hi2 = 2.0 / 3 - x - cp, 1.0 / 3 + cp
        else:
            lo2, hi2 = 1.0 / 3 - cp, 2.0 / 3 - x + cp
        lo2, hi2 = max(lo2, 0.0), min(hi2, rest)
        if hi2 <= lo2:
            continue
        pr = special.betainc(al, al, hi2 / rest) - special.betainc(al, al, lo2 / rest)
        tot += wxi * fxi * pr
    return float(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "results", "anyshape-recheck"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rec = {"script": "checks/recheck_shapes_dirichlet.py", "seed": None,
           "note": "exact Beta/Dirichlet integrals in floating point (computed), no random draws", "D1": [], "D2": [],
           "D3": [], "D4": []}
    kappas = (0.05, 0.25, 0.5, 1.0, 2.0)
    for a in (1.0, 0.5, 4.0):
        for n in (32, 64, 128, 256, 512, 1024):
            for k in kappas:
                pi = halving_pi(a, n, k)
                rec["D1"].append({"a": a, "n": n, "kappa": k, "pi": pi, "n_ln_pi_over_P": n * (math.log(pi) - math.log(Pk(k))),
                                  "predicted_limit": b1_const(a, k)})
    for a in (1.0, 0.5):
        for n in (32, 64, 128, 256, 512):
            for k in (0.05, 0.25, 0.5, 1.0, 2.0):
                pi = halving_pi(a, n, k)
                p2 = pair_pi(a, n, k)
                rec["D2"].append({"a": a, "n": n, "kappa": k, "pi2": p2, "n_ln_pi2_over_pi_sq": n * (math.log(p2) - 2 * math.log(pi)),
                                  "predicted_c4_w2": (1.0 / (2 * a)) * wfun(k) ** 2})
    for a in (1.0,):
        for n in (33, 65, 129, 257, 513, 1025):
            for k in kappas:
                pi = odd_pi(a, n, k)
                rec["D3"].append({"a": a, "n": n, "kappa": k, "n_ln_pi_over_P": n * (math.log(pi) - math.log(Pk(k)))})
    for a in (1.0,):
        k3 = 2.0 / math.sqrt(a)
        for k in (0.05, 0.25, 0.5, 1.0, 2.0):
            p3p, Ap = tri_normal(k, +1)
            p3m, Am = tri_normal(k, -1)
            for n in (48, 96, 192, 384, 768, 1536):
                pp, pm = three_pi(a, n, k, +1), three_pi(a, n, k, -1)
                rec["D4"].append({"a": a, "n": n, "kappa": k, "p3": p3p, "p3_reflected": p3m,
                                  "sqrt_n_ln_pi_plus": math.sqrt(n) * (math.log(pp) - math.log(p3p)),
                                  "sqrt_n_ln_pi_minus": math.sqrt(n) * (math.log(pm) - math.log(p3m)),
                                  "predicted_plus": k3 * Ap, "predicted_minus": k3 * Am,
                                  "n_ln_sum_both": n * (math.log(pp) + math.log(pm) - 2 * math.log(p3p))})
    path = os.path.join(args.out, "dirichlet_checks.json")
    with open(path, "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    print("D1 even n, one halving: n (ln pi - ln P) and the predicted limit <B_1>/P")
    for r in rec["D1"]:
        if r["n"] in (32, 256, 1024):
            print("  a=%.1f n=%5d kappa=%.2f  %9.4f  pred %9.4f" % (r["a"], r["n"], r["kappa"], r["n_ln_pi_over_P"], r["predicted_limit"]))
    print("D2 overlap zero: n (ln pi2 - 2 ln pi) and c4 w^2")
    for r in rec["D2"]:
        print("  a=%.1f n=%5d kappa=%.2f  %9.4f  pred %9.4f" % (r["a"], r["n"], r["kappa"], r["n_ln_pi2_over_pi_sq"], r["predicted_c4_w2"]))
    print("D3 odd n: n (ln pi - ln P)")
    for r in rec["D3"]:
        if r["kappa"] in (0.05, 0.5, 2.0):
            print("  n=%5d kappa=%.2f  %9.4f" % (r["n"], r["kappa"], r["n_ln_pi_over_P"]))
    print("D4 three parts: sqrt n (ln pi_s - ln p3) against s k3 <A>/p3, and n (ln pi_+ + ln pi_- - 2 ln p3)")
    for r in rec["D4"]:
        print("  n=%5d kappa=%.2f  +: %8.4f pred %8.4f   -: %8.4f pred %8.4f   both: %8.4f" % (
            r["n"], r["kappa"], r["sqrt_n_ln_pi_plus"], r["predicted_plus"], r["sqrt_n_ln_pi_minus"], r["predicted_minus"],
            r["n_ln_sum_both"]))
    print("written", path)


if __name__ == "__main__":
    main()
