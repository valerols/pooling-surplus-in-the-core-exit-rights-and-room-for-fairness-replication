"""G5 check 2: Lemma 3 of a working note (the rate for smooth densities), Gaussian noise.

Deterministic. For normal-mixture shock laws (closed forms) the script evaluates
  rel(s) = |mu_n(s)/(c0 (1 - s/n)) - 1|  for 1 <= s <= n-1
and compares s * rel(s) with the bound (3/sqrt 2) K sigma^2 / f(0), K = sup |f''| (found on a grid of step 1e-4
over [-12, 12]). A failure (ratio above one) would detect a wrong constant or a wrong power of s in Lemma 3.
Output: g5_rate_check.txt.
"""
import math, os
import numpy as np
from scipy import stats
from g5_limit_game import Mixture, h_table

LAWS = [
    Mixture("normal(0,1)", [(1.0, 0.0, 1.0)]),
    Mixture("bimodal 0.5N(-1.5,1)+0.5N(1.5,1)", [(0.5, -1.5, 1.0), (0.5, 1.5, 1.0)]),
    Mixture("skewed 0.7N(-0.5,1)+0.3N(1.5,0.25)", [(0.7, -0.5, 1.0), (0.3, 1.5, 0.5)]),
    Mixture("narrow off-centre 0.5N(0.3,0.09)+0.5N(-1,1)", [(0.5, 0.3, 0.3), (0.5, -1.0, 1.0)]),
]

def K_of(law):
    x = np.arange(-12, 12, 1e-4)
    f2 = np.zeros_like(x)
    for p, m, s in law.comps:
        u = (x - m) / s
        f2 += p * (u * u - 1) * stats.norm.pdf(u) / s ** 3
    return float(np.abs(f2).max())

lines = ["%-46s %6s %5s %12s %12s %8s" % ("shock law", "tau", "n", "max s*rel(s)", "bound", "ratio")]
worst = 0.0
for law in LAWS:
    K = K_of(law)
    for tau in (1 / 16, 1.0, 4.0):
        for n in (10, 100, 1000):
            c0 = law.f0 * tau / 2
            h = h_table(law, tau, n)
            s = np.arange(1, n)
            mu = s * h[n] / n - h[1:n]
            rel = np.abs(mu / (c0 * (1 - s / n)) - 1)
            lhs = float((s * rel).max())
            bound = 3 / math.sqrt(2) * K * tau / law.f0
            worst = max(worst, lhs / bound)
            lines.append("%-46s %6.3f %5d %12.6f %12.6f %8.4f" % (law.name, tau, n, lhs, bound, lhs / bound))
lines.append("largest ratio of s*rel(s) to the bound of Lemma 3: %.4f (must be at most 1)" % worst)
print("\n".join(lines))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "g5_rate_check.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
