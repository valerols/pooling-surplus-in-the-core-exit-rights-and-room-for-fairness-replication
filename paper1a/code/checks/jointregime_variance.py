r"""jointregime_variance.py: the variance of one market's pivot cost against its leading-order form, for the note
a working note (Section 8). Not pre-registered.

f_1(A) = (sigma Z(A) - |Z(N)|)^+ for a group A of a members. Leading order in tau:
    Var f_1(A) ~ 2 phi_U(0) tau^(3/2) sqrt(2/pi) (a (1 - a/n))^(3/2) / (3 (1 - a/n)),   phi_U(0) = 1/sqrt(2 pi (n^2 + n tau)).
Truth source: Monte Carlo, 2,000,000 markets per n, seed default_rng([MASTER, 3, n]). Output: variance.txt.
Run: python jointregime_variance.py
"""
from __future__ import annotations

import math

import numpy as np

import jointregime_common as c


def main():
    tau = c.TAU_SIM
    lines = [f"jointregime_variance.py, master seed {c.MASTER}, {c.utc_now()}", "",
             "| n | a | sd of f_1(A) divided by a | variance (Monte Carlo) | leading order | ratio |", "|---|---|---|---|---|---|"]
    for n in (10, 20, 40):
        rng = np.random.default_rng([c.MASTER, 3, n])
        M = 2_000_000
        Z = rng.standard_normal((M, 1)) + math.sqrt(tau) * rng.standard_normal((M, n))
        U = Z.sum(1)
        zeta = Z * np.where(U >= 0, 1.0, -1.0)[:, None]
        aU = np.abs(U)
        for a in (1, 2, n // 4, n // 2):
            f = np.maximum(zeta[:, :a].sum(1) - aU, 0.0)
            var = float(f.var())
            pred = (2 / math.sqrt(2 * math.pi * (n * n + n * tau)) * tau ** 1.5 * math.sqrt(2 / math.pi)
                    * (a * (1 - a / n)) ** 1.5 / (3 * (1 - a / n)))
            lines.append(f"| {n} | {a} | {math.sqrt(var) / a:.5f} | {var:.4e} | {pred:.4e} | {var / pred:.3f} |")
    with open(c.RECORD / "variance.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
