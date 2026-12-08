r"""plateau_variance.py: the one-market moments used in a working note, checked against
simulated markets and scanned in closed form.

Part A (Monte Carlo). E f_1(A) f_1(B) of Lemma 1 against simulated markets, for several (n, tau) and several
        (|A|, |B|, |A cap B|). Each cell: the simulated mean with its standard error, the closed form, the z-score.
        Detects: a wrong closed form (a factor, a sign, a wrong base point of the integral).
Part B (Monte Carlo). E (Y_A - Y_B)^2 = E (f(A) + f(Q-A) - f(B) - f(Q-B))^2 of Lemma 2 for two half-sets, against the
        same simulated markets, with the closed form and the lower bound of Lemma 2. Also the simulated mean of
        f(A) + f(Q-A) - f(B) - f(Q-B), which the proof says is zero.
Part C (closed forms, no randomness). Scans over n, tau and all sizes:
        C1 the closed form against quadrature of the integral of Lemma 1 (largest difference, relative to
           sqrt(E f(A)^2 E f(B)^2), because E f(A) f(B) is exactly zero when B is the complement of A);
        C2 the bound of Lemma 2 against the closed form (smallest and largest ratio bound/exact; must be <= 1);
        C3 the checked independently bound E f_1(A)^2 <= (2/(3 pi n)) tau^(3/2) a^(3/2) (1 - a/n)^(1/2) (largest ratio; must be <= 1);
        C4 Cov(f_1(A), f_1(Q)) >= 0 for A inside Q (Lemma 3; smallest value; must be >= 0);
        C5 the covariance matrix of a class is positive semidefinite (smallest eigenvalue), for small q.

Seeds: numpy.random.default_rng([20261122, 1, cell index, chunk index]); written into every line of the record.
Record: paper1a/results/plateau-order/variance.json and variance.txt.
Run: python paper1a/code/checks/plateau_variance.py     (about 3 minutes, one process)
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

import plateau_common as pc
import runmeta

VERSION = "1.1"
TAG = 1
CELLS = [
    (10, 1.0 / 16, 8_000_000, 1_000_000),
    (20, 1.0 / 16, 8_000_000, 500_000),
    (40, 1.0 / 16, 8_000_000, 250_000),
    (12, 1.0, 8_000_000, 1_000_000),
    (20, 0.25, 8_000_000, 500_000),
]


def triples(n):
    """(a, b, c) cases: equal sizes with several overlaps, unequal sizes, nested sets, disjoint sets."""
    q = n // 2
    a = max(2, q // 2)
    out = [(1, 1, 1), (1, 1, 0), (2, 2, 1), (a, a, a), (a, a, a // 2), (a, a, 0), (1, a, 1), (1, a, 0),
           (a, q, a), (2, q, 2), (q, q, q), (n - 1, n - 1, n - 1), (n - 1, 1, 1), (q, n - 1, q)]
    return sorted(set(out))


def sets_for(a, b, c):
    A = list(range(a))
    B = list(range(a - c, a - c + b))
    return A, B


def part_ab(out):
    rows_a, rows_b = [], []
    for ci, (n, tau, M, chunk) in enumerate(CELLS):
        tr = triples(n)
        halves = []
        for q in sorted({2 * (n // 4), n - 2}):
            a = q // 2
            for c1 in sorted({a // 2, max(1, a // 4)}):
                halves.append((q, c1))
        sums = np.zeros(len(tr))
        sq = np.zeros(len(tr))
        dsum = np.zeros(len(halves))
        dsq = np.zeros(len(halves))
        d4 = np.zeros(len(halves))
        nch = M // chunk
        seeds = []
        for ch in range(nch):
            seed = [pc.MASTER, TAG, ci, ch]
            seeds.append(seed)
            rng = np.random.default_rng(seed)
            x, eta = pc.sample_markets(rng, n, tau, chunk)

            def f(S):
                return np.maximum(eta[S].sum(0) - (n - len(S)) * x, 0.0)

            for j, (aa, bb, cc) in enumerate(tr):
                if aa + bb - cc > n:
                    continue
                A, B = sets_for(aa, bb, cc)
                p = f(A) * f(B)
                sums[j] += p.sum()
                sq[j] += (p * p).sum()
            for j, (q, c1) in enumerate(halves):
                a = q // 2
                A = list(range(a))
                Ac = list(range(a, q))
                B = list(range(a - c1, 2 * a - c1))
                Bc = [i for i in range(q) if i not in set(B)]
                D = f(A) + f(Ac) - f(B) - f(Bc)
                dsum[j] += D.sum()
                dsq[j] += (D * D).sum()
                d4[j] += (D ** 4).sum()
        Mtot = nch * chunk
        for j, (aa, bb, cc) in enumerate(tr):
            if aa + bb - cc > n:
                continue
            mean = sums[j] / Mtot
            se = math.sqrt(max(sq[j] / Mtot - mean * mean, 0.0) / Mtot)
            exact = pc.second_moment(n, tau, aa, bb, cc)
            rows_a.append(dict(n=n, tau=tau, a=aa, b=bb, c=cc, markets=Mtot, sim=mean, se=se, closed=exact,
                               z=(mean - exact) / se if se > 0 else 0.0, seed_first=seeds[0], seed_last=seeds[-1]))
        for j, (q, c1) in enumerate(halves):
            a = q // 2
            m2 = dsq[j] / Mtot
            se2 = math.sqrt(max(d4[j] / Mtot - m2 * m2, 0.0) / Mtot)
            m1 = dsum[j] / Mtot
            se1 = math.sqrt(max(m2 - m1 * m1, 0.0) / Mtot)
            exact = pc.half_dist2(n, tau, q, c1)
            lb = pc.half_dist2_lb(n, tau, q, c1)
            rows_b.append(dict(n=n, tau=tau, q=q, a=a, c1=c1, markets=Mtot, sim=m2, se=se2, closed=exact, bound=lb,
                               z=(m2 - exact) / se2 if se2 > 0 else 0.0, mean_D=m1, se_mean_D=se1,
                               seed_first=seeds[0], seed_last=seeds[-1]))
        print(f"cell n={n} tau={tau}: done", flush=True)
    out["part_A"] = rows_a
    out["part_B"] = rows_b


def part_c(out):
    taus = [1.0 / 64, 1.0 / 16, 0.25, 1.0, 1.9]
    ns = [3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 60, 80]
    worst = 0.0
    count = 0
    for n in [4, 7, 12, 20, 40]:
        for tau in taus:
            for a in range(1, n):
                for b in sorted({a, max(1, a // 2), n - 1, min(n - 1, a + 1)}):
                    for c in sorted({max(0, a + b - n), min(a, b), (max(0, a + b - n) + min(a, b)) // 2}):
                        e1 = pc.second_moment(n, tau, a, b, c)
                        e2 = pc.second_moment_quad(n, tau, a, b, c)
                        scale = math.sqrt(pc.second_moment_quad(n, tau, a, a, a) * pc.second_moment_quad(n, tau, b, b, b))
                        worst = max(worst, abs(e1 - e2) / scale)
                        count += 1
    out["C1"] = dict(cases=count, largest_relative_difference=worst)
    lo, hi, count, viol = math.inf, 0.0, 0, 0
    for n in ns:
        for tau in taus:
            for q in range(2, n, 2):
                a = q // 2
                for c1 in range(1, a):
                    ex = pc.half_dist2(n, tau, q, c1)
                    lb = pc.half_dist2_lb(n, tau, q, c1)
                    r = lb / ex
                    lo, hi = min(lo, r), max(hi, r)
                    viol += r > 1.0 + 1e-9
                    count += 1
    out["C2"] = dict(cases=count, smallest_ratio=lo, largest_ratio=hi, violations=int(viol))
    hi, lo, count, viol = 0.0, math.inf, 0, 0
    for n in ns:
        for tau in taus:
            for a in range(1, n):
                r = pc.second_moment(n, tau, a, a, a) / pc.second_moment_bound(n, tau, a)
                hi, lo = max(hi, r), min(lo, r)
                viol += r > 1.0 + 1e-9
                count += 1
    out["C3"] = dict(cases=count, smallest_ratio=lo, largest_ratio=hi, violations=int(viol))
    lo, count, viol = math.inf, 0, 0
    for n in ns:
        for tau in taus:
            ph = pc.phi(np.arange(n), n, tau)
            for q in range(2, n):
                vq = pc.second_moment(n, tau, q, q, q) - ph[q] ** 2
                for a in range(1, q):
                    cov = pc.second_moment(n, tau, a, q, a) - ph[a] * ph[q]
                    va = pc.second_moment(n, tau, a, a, a) - ph[a] ** 2
                    r = cov / math.sqrt(va * vq)
                    lo = min(lo, r)
                    viol += r < -1e-9
                    count += 1
    out["C4"] = dict(cases=count, smallest_correlation=lo, violations=int(viol))
    rows = []
    for n, tau, q in [(6, 1.0, 5), (10, 1.0 / 16, 6), (10, 1.0 / 16, 9), (20, 1.0 / 16, 10), (12, 1.0, 10),
                      (40, 1.0 / 16, 10)]:
        C = pc.cov_matrix(n, tau, q)
        ev = np.linalg.eigvalsh(C)
        rows.append(dict(n=n, tau=tau, q=q, smallest_eigenvalue=float(ev[0]), largest_eigenvalue=float(ev[-1])))
    out["C5"] = rows


def write_txt(out, path):
    L = []
    L.append(f"plateau_variance.py version {VERSION}, master seed {pc.MASTER}, {out['run']['started']}")
    L.append("")
    L.append("Part A. E f(A) f(B) of one market: simulated mean (standard error) against the closed form of Lemma 1.")
    L.append("| n | tau | a | b | c | markets | simulated (se) | closed form | z |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in out["part_A"]:
        L.append(f"| {r['n']} | {r['tau']:.4g} | {r['a']} | {r['b']} | {r['c']} | {r['markets']} | "
                 f"{r['sim']:.6g} ({r['se']:.2g}) | {r['closed']:.6g} | {r['z']:+.2f} |")
    zs = np.array([r["z"] for r in out["part_A"]])
    L.append(f"Cells: {len(zs)}. |z| > 2 in {int((abs(zs) > 2).sum())}, |z| > 3 in {int((abs(zs) > 3).sum())}; "
             f"mean z {zs.mean():+.2f}, root mean square z {math.sqrt((zs ** 2).mean()):.2f}.")
    L.append("")
    L.append("Part B. E (Y_A - Y_B)^2 for half-sets: simulated (se), closed form, bound of Lemma 2; mean of D (se).")
    L.append("| n | tau | q | c1 | simulated (se) | closed form | z | bound | bound/closed | mean of D (se) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in out["part_B"]:
        L.append(f"| {r['n']} | {r['tau']:.4g} | {r['q']} | {r['c1']} | {r['sim']:.6g} ({r['se']:.2g}) | "
                 f"{r['closed']:.6g} | {r['z']:+.2f} | {r['bound']:.6g} | {r['bound'] / r['closed']:.5f} | "
                 f"{r['mean_D']:+.2g} ({r['se_mean_D']:.2g}) |")
    L.append("")
    L.append("Part C. Closed-form scans (no randomness).")
    c = out["C1"]
    L.append(f"C1 closed form against quadrature: {c['cases']} cases, largest difference relative to sqrt(E f(A)^2 E f(B)^2) "
             f"{c['largest_relative_difference']:.2e}.")
    c = out["C2"]
    L.append(f"C2 bound of Lemma 2 over closed form: {c['cases']} cases, ratio between {c['smallest_ratio']:.5f} and "
             f"{c['largest_ratio']:.7f}, violations {c['violations']}.")
    c = out["C3"]
    L.append(f"C3 E f^2 over the checked independently bound: {c['cases']} cases, ratio between {c['smallest_ratio']:.5f} and "
             f"{c['largest_ratio']:.7f}, violations {c['violations']}.")
    c = out["C4"]
    L.append(f"C4 correlation of f(A) and f(Q), A inside Q: {c['cases']} cases, smallest {c['smallest_correlation']:.5f}, "
             f"violations {c['violations']}.")
    L.append("C5 covariance matrix of a class: " + "; ".join(
        f"n={r['n']} tau={r['tau']:.4g} q={r['q']}: eigenvalues in [{r['smallest_eigenvalue']:.3e}, "
        f"{r['largest_eigenvalue']:.3e}]" for r in out["C5"]) + ".")
    L.append("")
    L.append(f"Runtime {out['run']['seconds']} s.")
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    pc.RECORD.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=pc.MASTER,
                         seeds="default_rng([20261122, 1, cell index, chunk index])",
                         repetitions=dict(cells=[dict(n=c[0], tau=c[1], markets=c[2], chunk=c[3]) for c in CELLS]),
                         settings=dict(quadrature="scipy.integrate.quad, limit 200", threads=1))
    out = {}
    part_ab(out)
    part_c(out)
    out["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(pc.RECORD / "variance.json", out)
    write_txt(out, pc.RECORD / "variance.txt")
    print(open(pc.RECORD / "variance.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
