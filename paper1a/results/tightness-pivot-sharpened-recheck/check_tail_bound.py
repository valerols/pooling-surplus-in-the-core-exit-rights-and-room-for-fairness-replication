r"""check_tail_bound.py (independent check of a working note, Section 6, "The Hoelder factor"): the pointwise
bound behind the tail of the two-sided moment with the Hoelder factor,

    G_k(-S/k - x; a k/m)^m G_k(S/k - (n-1)x; b k/(k-m))^(k-m) P(x, S)^(n-k)
        <= G_k(0; a k/m)^m G_k(0; b k/(k-m))^(k-m) G_{v'}(0; lam b2)^(n-k) (exp(al S^-) + exp(b S^+)),  x >= 0,

al = a + lam b2, tested at 400,000 points (x, S) drawn from the law of the integral and from a wide box, for every
two-sided moment with theta < 1 in the two records (recheck's own G and P, double precision; the largest ratio of the
left side to the right side is printed: it must be at most 1). Then the closed-form tail of Section 6 is compared with
a Monte Carlo estimate of E[integrand; outside the box] for a small box (X, R chosen so that the tail is visible).
Master seed 20261122; draws with default_rng([MASTER, 5, i]).
Usage: python check_tail_bound.py   (writes check_tail_bound.txt)
"""
import json
import math
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from recheck_moments import P_closed, logG

MASTER = 20261122
HERE = Path(__file__).resolve().parent
REC = HERE.parent / "tightness-pivot-sharpened"
L = []


def logF(x, S, n, tau, k, a, b, B1, B2, m):
    svk = math.sqrt(tau * (1 - 1 / k))
    return (m * logG(-S / k - x, a * k / m, svk) + (k - m) * logG(S / k - (n - 1) * x, b * k / (k - m), svk)
            + (n - k) * np.log1p(P_closed(x, S, n, k, tau, B1, B2)))


def logbound(S, n, tau, k, a, b, B2, m):
    svk = math.sqrt(tau * (1 - 1 / k))
    svc = math.sqrt(tau * (1 - 1 / (n - k)))
    c = m * logG(0.0, a * k / m, svk) + (k - m) * logG(0.0, b * k / (k - m), svk) + (n - k) * logG(0.0, B2, svc)
    al = a + B2
    return c + np.logaddexp(al * np.maximum(-S, 0), b * np.maximum(S, 0))


cases = []
for name in ("fixed.jsonl", "random.jsonl"):
    for line in (REC / name).read_text().splitlines():
        r = json.loads(line)
        items = [r] if "theta" in r else r.get("per_k", [])
        for d in items:
            if d.get("theta") is None or Fr(d["theta"]) >= 1:
                continue
            k = d["k"]
            W = r["n"] + k
            rho, th = Fr(d["rho"]), Fr(d["theta"])
            lam = d["lam_rho"]
            cases.append((r["n"], float(Fr(r["tau"])), k, lam * float(rho * (1 - Fr(2 * k, W))), lam * float(1 - th),
                          -lam * float(rho * Fr(2 * k, W)), lam, f"{name[:-6]} n {r['n']} T {r['T']} tau {r['tau']} k {k} theta {th}"))
worst = -math.inf
for i, (n, tau, k, a, b, B1, B2, label) in enumerate(cases):
    rng = np.random.default_rng([MASTER, 5, i])
    s = math.sqrt(1 + tau / n)
    sig = math.sqrt(k * tau * (1 - k / n))
    x = np.concatenate([np.abs(rng.normal(0, s, 200000)), rng.uniform(0, 12 * s, 200000)])
    S = np.concatenate([rng.normal(0, sig, 200000), rng.uniform(-30 * sig, 30 * sig, 200000)])
    ratio = float(np.max(logF(x, S, n, tau, k, a, b, B1, B2, 1) - logbound(S, n, tau, k, a, b, B2, 1)))
    worst = max(worst, ratio)
    L.append(f"  {label}: max log(left/right) = {ratio:+.3e}")
L.insert(0, f"Pointwise tail inequality of Section 6 at {len(cases)} two-sided moments with theta < 1 (400,000 points each);"
            f" largest log ratio {worst:+.3e} (must be <= 0)")
n, tau, k, a, b, B1, B2, label = cases[0]
s = math.sqrt(1 + tau / n)
sig = math.sqrt(k * tau * (1 - k / n))
al = a + B2
svk = math.sqrt(tau * (1 - 1 / k))
svc = math.sqrt(tau * (1 - 1 / (n - k)))
cst = math.exp(logG(0.0, a * k, svk) + (k - 1) * logG(0.0, b * k / (k - 1), svk) + (n - k) * logG(0.0, B2, svc))
for X, R in ((1.0 * s, 1.0 * sig), (2.0 * s, 2.0 * sig)):
    tail = cst * (2 * ndtr(-X / s) * (2 * math.exp(al ** 2 * sig ** 2 / 2) + 2 * math.exp(b ** 2 * sig ** 2 / 2))
                  + 2 * math.exp(al ** 2 * sig ** 2 / 2) * ndtr(-(R - al * sig ** 2) / sig)
                  + 2 * math.exp(b ** 2 * sig ** 2 / 2) * ndtr(-(R - b * sig ** 2) / sig))
    rng = np.random.default_rng([MASTER, 5, 999])
    xs = np.abs(rng.normal(0, s, 2_000_000))
    Ss = rng.normal(0, sig, 2_000_000)
    out = (xs > X) | (np.abs(Ss) > R)
    vals = np.exp(logF(xs, Ss, n, tau, k, a, b, B1, B2, 1)) * out
    L.append(f"  {label}, box X = {X:.3f}, R = {R:.3f}: closed-form tail {tail:.4f} >= estimated E[integrand; outside] "
             f"{vals.mean():.4f} (SE {vals.std(ddof=1) / math.sqrt(len(vals)):.4f})")
print("\n".join(L))
(HERE / "check_tail_bound.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
