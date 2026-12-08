"""Goal 4, part A recheck (not registered in advance): the one cell of g4_threshold_check.py, part A, whose largest
deviation was 3.9 standard errors (skewed shock, Rademacher noise, n = 400, x = 0.84), rerun with 16 times as many
draws and fresh seeds default_rng([20261123, 44, rep]), rep = 0..63. Same estimator. Output: g4_partA_recheck.txt."""
import math, os
import numpy as np
from scipy import stats
from g4_threshold_check import SHOCKS, n_rademacher, SIG, MASTER
sh = SHOCKS[1]; n = 400; k = int(round(0.84 * n)); xx = k / n; c = math.sqrt(xx / (1 - xx))
num = np.zeros(12); den = np.zeros(12); phi = np.zeros(12); cnt = np.zeros(12)
for rep in range(64):
    rng = np.random.default_rng([MASTER, 44, rep])
    eps = n_rademacher(rng, (50000, n)); v = rng.uniform(-3, 3, 50000)
    R = SIG * math.sqrt(n) * v; a = (R - eps.sum(axis=1)) / n; wgt = sh.pdf(a)
    zero = ((k * a + eps[:, :k].sum(axis=1)) * R >= 0).astype(float)
    b = np.minimum((np.abs(v) / 0.25).astype(int), 11)
    np.add.at(num, b, wgt * zero); np.add.at(den, b, wgt); np.add.at(phi, b, wgt * stats.norm.cdf(c * np.abs(v))); np.add.at(cnt, b, 1.0)
p = num / den; pb = phi / den; se = np.sqrt(np.maximum(p * (1 - p), 1e-12) / cnt)
lines = ["bin  kappa range   p_hat    Phi_bar   dev      s.e."]
for i in range(12):
    lines.append("%2d   %.2f-%.2f   %.4f   %.4f   %+.4f   %.4f" % (i, 0.25 * i, 0.25 * (i + 1), p[i], pb[i], p[i] - pb[i], se[i]))
lines.append("largest |dev| %.4f; largest s.e. %.4f; draws %d" % (np.abs(p - pb).max(), se.max(), int(cnt.sum())))
print("\n".join(lines))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "g4_partA_recheck.txt"), "w").write("\n".join(lines) + "\n")
