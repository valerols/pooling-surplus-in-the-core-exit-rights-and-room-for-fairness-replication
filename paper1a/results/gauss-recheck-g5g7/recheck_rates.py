"""Independent check g5g7: Lemma 3 (G5) and Lemma 3' (G7) against exact means, by the route of recheck_limit_game.py.

Deterministic. For each shock law (normal mixtures) and noise law, the largest s*|mu_n(s)/(c0(1-s/n)) - 1| over
1 <= s <= n-1 is compared with s times the lemma's bound:
  Lemma 3  (normal noise):  (3/sqrt 2) K sigma^2 / f(0)
  Lemma 3' (any noise):     (mu4~ K sigma^2/sqrt 2 + |f'(0)| |m3| / sigma^2) / f(0),  mu4~ = max(E eps^4/sigma^4, 3)
with K = sup|f''| evaluated on a fine grid (a floating-point evaluation, not a certified bound).
Output: recheck_rates.txt
"""
import math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from recheck_limit_game import psi_table, SHOCKS, mix_cdf, phi

SHOCKS["narrow"] = (mix_cdf([(0.5, 0.3, 0.3), (0.5, -1.0, 1.0)]), 0.5 * phi(1.0) / 0.3 + 0.5 * phi(1.0),
                    [(0.5, 0.3, 0.3), (0.5, -1.0, 1.0)])

def derivs(comps, x):
    f1 = sum(w * (-(x - m) / s ** 2) * phi((x - m) / s) / s for w, m, s in comps)
    f2 = sum(w * (((x - m) / s) ** 2 - 1) / s ** 2 * phi((x - m) / s) / s for w, m, s in comps)
    return f1, f2

def K_of(comps):
    xs = np.linspace(-12, 12, 240001)
    f2 = sum(w * (((xs - m) / s) ** 2 - 1) / s ** 3 * np.exp(-((xs - m) / s) ** 2 / 2) / math.sqrt(2 * math.pi)
             for w, m, s in comps)
    return float(np.max(np.abs(f2)))

NOISE_MOM = {"normal": (3.0, 0.0), "Rademacher": (1.0, 0.0), "cexp": (9.0, 2.0)}

def main():
    out = []
    worst = {}
    for sh in ("normal", "bimodal", "skewed", "narrow"):
        comps = SHOCKS[sh][2]; f0 = SHOCKS[sh][1]
        K = K_of(comps); fp0 = derivs(comps, 0.0)[0]
        for nz, s2list, nlist in (("normal", (1 / 16, 1.0, 4.0), (10, 100, 1000)),
                                  ("Rademacher", (1 / 16, 1.0), (10, 100, 400)),
                                  ("cexp", (1 / 16, 1.0), (10, 100, 200))):
            mu4, m3n = NOISE_MOM[nz]; mu4t = max(mu4, 3.0)
            for s2 in s2list:
                sig = math.sqrt(s2)
                psi = psi_table(sh, nz, s2, max(nlist))
                for n in nlist:
                    s = np.arange(1, n)
                    mu = s / 2 * (psi[s] - psi[n])
                    c0 = f0 * s2 / 2
                    rel = s * np.abs(mu / (c0 * (1 - s / n)) - 1)
                    b3 = 3 / math.sqrt(2) * K * s2 / f0
                    b3p = (mu4t * K * s2 / math.sqrt(2) + abs(fp0) * m3n * sig ** 3 / s2) / f0
                    ratio = rel.max() / (b3p if nz != "normal" else b3)
                    key = "Lemma 3" if nz == "normal" else "Lemma 3'"
                    worst[key] = max(worst.get(key, 0), ratio)
                    out.append("%-8s %-10s sig2=%6.4f n=%5d  max s*rel=%.6f  bound=%.6f  ratio=%.4f  (K=%.4f f'(0)=%.4f)"
                               % (sh, nz, s2, n, rel.max(), b3p if nz != "normal" else b3, ratio, K, fp0))
    out.append("largest ratio: " + ", ".join("%s %.4f" % kv for kv in worst.items()))
    open(sys.argv[1] if len(sys.argv) > 1 else "recheck_rates.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out[-6:]))

if __name__ == "__main__":
    main()
