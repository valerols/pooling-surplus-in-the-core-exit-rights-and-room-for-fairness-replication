r"""plateau_bounds.py: the inequalities of a working note tested at small sizes against the exact
cover deficit of the normal vector G^Q (the limit object of Theorem 3 of a working note).

For each cell (n, tau, q) the covariance of the pivot costs of all 2^q - 1 nonempty subsets of a class of q members
is built from the closed form of Lemma 1 (plateau_common.cov_matrix), a normal vector with that covariance is drawn
(Cholesky factor of the covariance; if it fails, eigendecomposition with negative eigenvalues set to zero), and for each draw g:
  Delta   the cover deficit Delta_Q(g), by the linear program max z(Q) s.t. z(A) <= g(A) (HiGHS, all rows);
  two     the largest gain of a partition into at most two blocks, max{0, max_A g(Q) - g(A) - g(Q minus A)}, by
          enumeration;
  dual    sum_i max_{A containing i} (g(Q)/q - g(A)/|A|), the upper bound of Proposition 6 of the working note;
  code    max over a code of half-sets (Lemma 4 of the note) of Y_A, for even q >= 4.
Checks:
  K1 in every draw: two <= Delta <= dual (deterministic inequalities; tolerance 1e-9 times the largest |g|);
  K2 in the mean: the proved lower bound of Theorem B <= mean Delta, and mean dual <= the proved upper bounds of
     Theorem A (implicit and explicit); reported with standard errors;
  K3 Lemma 3: the largest ratio of sd(G(Q)/q - G(A)/|A|), computed from the covariance, to its proved bound;
  K4 the comparison inequality (Lemma 6, Sudakov-Fernique) as used in Theorem B: mean of the maximum over the code >= sqrt(delta^2/2) E max of N
     independent standard normals (delta^2 the smallest exact squared distance in the code, N its size);
  K5 one pair of half-sets: mean of max(Y_A, Y_B) - Y_A against d(A, B)/sqrt(2 pi) (an exact identity);
  K6 superadditivity (Lemma 7): mean Delta at q1 + q2 against the sum of the means at q1 and q2, same n and tau.
What a failure would mean: K1 a wrong deterministic inequality or a wrong linear program; K2 a wrong constant or a
wrong direction in Theorem A or B; K3 a wrong standard-deviation bound; K4 a misuse of the comparison theorem or a
wrong distance; K5 a wrong covariance or sampler; K6 a wrong Lemma 7.

Seeds: numpy.random.default_rng([20261122, 2, cell index]); written into every line of the record.
Record: paper1a/results/plateau-order/bounds.json and bounds.txt.
Run: python paper1a/code/checks/plateau_bounds.py     (about 4 minutes, one process)
"""
from __future__ import annotations

import math
import time

import numpy as np

import plateau_common as pc
import runmeta

VERSION = "1.1"
TAG = 2
T16 = 1.0 / 16
CELLS = [
    (10, T16, 2, 2000), (10, T16, 3, 2000), (10, T16, 4, 2000), (10, T16, 5, 2000), (10, T16, 6, 2000),
    (10, T16, 8, 2000),
    (20, T16, 4, 2000), (20, T16, 6, 2000), (20, T16, 8, 2000), (20, T16, 10, 800), (20, T16, 12, 300),
    (40, T16, 4, 2000), (40, T16, 8, 2000), (40, T16, 12, 300),
    (12, 1.0, 4, 2000), (12, 1.0, 6, 2000), (12, 1.0, 10, 800),
]


def pair_code(q, lo, hi):
    """Greedy code of Lemma 4 for even q: words eps in {0,1}^(q/2), the half-set of eps takes member 2j + eps_j of
    the pair {2j, 2j + 1}. Words are scanned in increasing order and kept when the Hamming distance to every kept
    word lies in [lo, hi]. Returns the bitmasks of the half-sets and the words."""
    M = q // 2
    kept = []
    for w in range(1 << M):
        if all(lo <= bin(w ^ u).count("1") <= hi for u in kept):
            kept.append(w)
    masks = []
    for w in kept:
        m = 0
        for j in range(M):
            m |= 1 << (2 * j + ((w >> j) & 1))
        masks.append(m)
    return np.array(masks, dtype=np.int64), kept


def run_cell(ci, n, tau, q, draws):
    t0 = time.time()
    seed = [pc.MASTER, TAG, ci]
    rng = np.random.default_rng(seed)
    C = pc.cov_matrix(n, tau, q)
    try:
        L = np.linalg.cholesky(C)
        sampler = "cholesky"
    except np.linalg.LinAlgError:
        ev, V = np.linalg.eigh(C)
        L = V * np.sqrt(np.maximum(ev, 0.0))[None, :]
        sampler = "eigh"
    size = pc.popcounts(q)
    full = (1 << q) - 1
    unit = tau ** 0.75 / math.sqrt(n)
    sb = pc.sbar(n, tau)
    masks = np.arange(1, full)
    a = size[masks].astype(float)
    var = C[full - 1, full - 1] / q ** 2 + np.diag(C)[masks - 1] / a ** 2 - 2.0 * C[full - 1, masks - 1] / (q * a)
    bound = sb * sb * (np.sqrt((1.0 - a / n) / a) + math.sqrt((1.0 - q / n) / q))
    k3 = float(np.sqrt(np.max(var / bound)))
    code = None
    if q % 2 == 0 and q >= 4:
        M = q // 2
        lob, det = pc.W_lower_even(n, tau, q)
        lo, hi = (det["lo"], det["hi"]) if det.get("kind") == "code" else (1, M - 1)
        cm, words = pair_code(q, lo, hi)
        idx = cm - 1
        cidx = (full ^ cm) - 1
        sub = np.concatenate([idx, cidx])
        Cs = C[np.ix_(sub, sub)]
        k = len(cm)
        CS = Cs[:k, :k] + Cs[:k, k:] + Cs[k:, :k] + Cs[k:, k:]
        d2 = np.diag(CS)[:, None] + np.diag(CS)[None, :] - 2.0 * CS
        off = d2[~np.eye(k, dtype=bool)] if k > 1 else np.array([np.nan])
        code = dict(lo=lo, hi=hi, size=k, masks=cm, d2min=float(off.min()) if k > 1 else float("nan"),
                    d2_01=float(d2[0, 1]) if k > 1 else float("nan"))
    D = np.zeros(draws)
    T2 = np.zeros(draws)
    DU = np.zeros(draws)
    CM = np.zeros(draws)
    P2 = np.zeros(draws)
    viol_low = viol_up = 0
    worst_low = worst_up = 0.0
    allm = np.arange(1, full)
    for r in range(draws):
        g = np.zeros(1 << q)
        g[1:] = L @ rng.standard_normal(full)
        tol = 1e-9 * float(np.abs(g).max())
        D[r] = pc.cover_deficit(g, q)
        y = g[full] - g[allm] - g[full ^ allm]
        T2[r] = max(0.0, float(y.max()))
        DU[r] = pc.dual_sum(g, q, size)
        if T2[r] > D[r] + tol:
            viol_low += 1
        if D[r] > DU[r] + tol:
            viol_up += 1
        worst_low = max(worst_low, T2[r] - D[r])
        worst_up = max(worst_up, D[r] - DU[r])
        if code is not None:
            yc = g[full] - g[code["masks"]] - g[full ^ code["masks"]]
            CM[r] = float(yc.max())
            if code["size"] > 1:
                P2[r] = max(yc[0], yc[1]) - yc[0]

    def ms(x):
        return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))

    lower, det = pc.W_lower(n, tau, q)
    row = dict(n=n, tau=tau, q=q, draws=draws, seed=seed, unit=unit,
               Delta=ms(D), two=ms(T2), dual=ms(DU),
               K1_violations_two_le_Delta=viol_low, K1_violations_Delta_le_dual=viol_up,
               K1_largest_two_minus_Delta=worst_low, K1_largest_Delta_minus_dual=worst_up,
               lower_bound=lower, lower_kind=det.get("kind"),
               upper_implicit=pc.W_upper_implicit(n, tau, q), upper_explicit=pc.W_upper_explicit(n, tau, q),
               upper_old=pc.W_upper_old(n, tau, q), K3_largest_sd_ratio=k3,
               sampler=sampler, seconds=round(time.time() - t0, 1))
    if code is not None:
        N = code["size"]
        row.update(code_band=[code["lo"], code["hi"]], code_size=N, code_d2min=code["d2min"], code_max=ms(CM),
                   K4_bound=(math.sqrt(code["d2min"] / 2.0) * pc.emax_iid_exact(N)) if N > 1 else 0.0)
        if N > 1:
            row.update(pair=ms(P2), K5_exact=math.sqrt(code["d2_01"]) / math.sqrt(2.0 * math.pi))
    return row


def write_txt(out, path):
    L = []
    L.append(f"plateau_bounds.py version {VERSION}, master seed {pc.MASTER}, {out['run']['started']}")
    L.append("All values below are divided by tau^(3/4) n^(-1/2). Standard errors in brackets.")
    L.append("")
    L.append("K1, K2. Cover deficit of the normal vector, its two-block maximum, the dual sum, and the proved bounds.")
    L.append("| n | tau | q | draws | lower bound (Thm B) | mean two-block maximum (se) | mean Delta = W (se) | mean dual sum (se) | "
             "upper implicit (Thm A) | upper explicit (Thm A) | Prop. 6 | W / q^(5/4) | K1 violations |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out["cells"]:
        u = r["unit"]
        L.append(f"| {r['n']} | {r['tau']:.4g} | {r['q']} | {r['draws']} | {r['lower_bound'] / u:.4f} | "
                 f"{r['two'][0] / u:.4f} ({r['two'][1] / u:.4f}) | {r['Delta'][0] / u:.4f} ({r['Delta'][1] / u:.4f}) | "
                 f"{r['dual'][0] / u:.4f} ({r['dual'][1] / u:.4f}) | {r['upper_implicit'] / u:.4f} | "
                 f"{r['upper_explicit'] / u:.4f} | {r['upper_old'] / u:.4f} | {r['Delta'][0] / u / r['q'] ** 1.25:.4f} | "
                 f"{r['K1_violations_two_le_Delta']} + {r['K1_violations_Delta_le_dual']} |")
    cells = out["cells"]
    L.append(f"K1: draws {sum(r['draws'] for r in cells)}; violations of two <= Delta: "
             f"{sum(r['K1_violations_two_le_Delta'] for r in cells)}; of Delta <= dual: "
             f"{sum(r['K1_violations_Delta_le_dual'] for r in cells)}.")
    k2a = sum(r["lower_bound"] > r["Delta"][0] for r in cells)
    k2b = sum(r["dual"][0] > r["upper_implicit"] for r in cells)
    k2c = sum(r["dual"][0] > r["upper_explicit"] for r in cells)
    L.append(f"K2: cells {len(cells)}; lower bound above mean Delta in {k2a}; mean dual above the implicit bound in {k2b}; "
             f"above the explicit bound in {k2c}. Smallest ratio mean Delta / lower bound "
             f"{min(r['Delta'][0] / r['lower_bound'] for r in cells if r['lower_bound'] > 0):.2f}; largest ratio "
             f"mean dual / implicit bound {max(r['dual'][0] / r['upper_implicit'] for r in cells):.3f}.")
    L.append(f"K3: largest ratio of sd(G(Q)/q - G(A)/|A|) to the bound of Lemma 3 over all cells and sets: "
             f"{max(r['K3_largest_sd_ratio'] for r in cells):.4f} (must be <= 1).")
    L.append("")
    L.append("K4, K5. The code of half-sets and one pair.")
    L.append("| n | tau | q | band | code size N | mean max over the code (se) | sqrt(delta^2/2) E max_N | "
             "mean of max(Y_A, Y_B) - Y_A (se) | d/sqrt(2 pi) | z |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in cells:
        if "code_size" not in r:
            continue
        u = r["unit"]
        if r["code_size"] > 1:
            z = (r["pair"][0] - r["K5_exact"]) / r["pair"][1]
            tail = f"{r['pair'][0] / u:.4f} ({r['pair'][1] / u:.4f}) | {r['K5_exact'] / u:.4f} | {z:+.2f}"
        else:
            tail = "n/a | n/a | n/a"
        L.append(f"| {r['n']} | {r['tau']:.4g} | {r['q']} | {r['code_band'][0]} to {r['code_band'][1]} | "
                 f"{r['code_size']} | {r['code_max'][0] / u:.4f} ({r['code_max'][1] / u:.4f}) | "
                 f"{r['K4_bound'] / u:.4f} | {tail} |")
    cc = [r for r in cells if r.get("code_size", 0) > 1]
    L.append(f"K4: cells {len(cc)}; mean maximum over the code below the comparison bound by more than two standard "
             f"errors in {sum(r['code_max'][0] + 2 * r['code_max'][1] < r['K4_bound'] for r in cc)}.")
    zs = [(r["pair"][0] - r["K5_exact"]) / r["pair"][1] for r in cc]
    L.append(f"K5: cells {len(cc)}; |z| > 2 in {sum(abs(z) > 2 for z in zs)}, |z| > 3 in {sum(abs(z) > 3 for z in zs)}.")
    L.append("")
    L.append("K6. Superadditivity: mean Delta at q1 + q2 minus the means at q1 and q2 (same n, tau), with standard error.")
    L.append("| n | tau | q1 | q2 | W(q1 + q2) - W(q1) - W(q2) (se) | z |")
    L.append("|---|---|---|---|---|---|")
    by = {(r["n"], r["tau"], r["q"]): r for r in cells}
    nk6 = bad6 = 0
    for (n, tau, q), r in sorted(by.items()):
        for q1 in range(2, q // 2 + 1):
            q2 = q - q1
            if (n, tau, q1) in by and (n, tau, q2) in by:
                u = r["unit"]
                r1, r2 = by[(n, tau, q1)], by[(n, tau, q2)]
                diff = r["Delta"][0] - r1["Delta"][0] - r2["Delta"][0]
                se = math.sqrt(r["Delta"][1] ** 2 + r1["Delta"][1] ** 2 + r2["Delta"][1] ** 2)
                nk6 += 1
                bad6 += diff < -2 * se
                L.append(f"| {n} | {tau:.4g} | {q1} | {q2} | {diff / u:+.4f} ({se / u:.4f}) | {diff / se:+.1f} |")
    L.append(f"K6: comparisons {nk6}; below zero by more than two standard errors in {bad6}.")
    L.append("")
    L.append(f"Runtime {out['run']['seconds']} s.")
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    pc.RECORD.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=pc.MASTER,
                         seeds="default_rng([20261122, 2, cell index])",
                         repetitions=dict(cells=[dict(n=c[0], tau=c[1], q=c[2], draws=c[3]) for c in CELLS]),
                         settings=dict(lp="scipy linprog highs-ds, all 2^q - 1 rows (jointregime_common.cover_min)",
                                       sampler="Cholesky factor of the closed-form covariance (eigendecomposition if it fails); recorded per cell", threads=1))
    rows = []
    with runmeta.Heartbeat(len(CELLS)) as hb:
        for ci, (n, tau, q, draws) in enumerate(CELLS):
            row = run_cell(ci, n, tau, q, draws)
            rows.append(row)
            hb.tick()
            print(f"cell {ci}: n={n} tau={tau:.4g} q={q} done in {row['seconds']} s", flush=True)
    out = dict(cells=rows)
    out["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(pc.RECORD / "bounds.json", out)
    write_txt(out, pc.RECORD / "bounds.txt")
    print(open(pc.RECORD / "bounds.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
