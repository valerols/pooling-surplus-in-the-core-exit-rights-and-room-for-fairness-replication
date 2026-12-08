"""Independent check of a working note. Section 7: independent recheck, part 3 (the overlap of two block trisections).

Written by the independent checker. Generators from numpy.random.SeedSequence([2026, 12, 2, 7, 30 + j]), j the index of n below.

For pi, pi' independent and uniform on the block family F_n, the overlap is sum_k X_k + E_n; given pi the tables X_k are
independent, and for each block the table of (labels of pi) x (parts of pi') has the exact law
Pr(table) = prod_a (r_a!/prod_b n_ab!) / (N!/prod_b c_b!). The script draws the tables from these exact laws (enumerated),
forms Y_n = sqrt(n) K°(mu) with K° = 3 Lt^{-1} Q^T (mu - nu nu^T) Q Lt^{-1}, Lt = (Q^T 3 Sigma_nu Q)^{1/2}, and estimates:

O1  the covariance of the four entries of Y_n (Lemma TO2(a): tends to I_4); exact variance of each entry from Lemma TO(a)
    for comparison;
O2  E exp(<S, Y_n>) for a few S against exp(|S|_F^2/2) (normal limit) and exp((9/8)|S|_F^2) (Lemma TO2(b));
O3  E exp(lam |Y_n|_F^2) for lam = 0.1, 0.2 against (1 - 2 lam)^(-2) (the limit used in Lemma TO3).
Estimates are means over R repetitions with Monte Carlo standard errors.
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
MASTER = [2026, 12, 2, 7]
QQ = np.array([[1, -1, 0], [1, 1, -2]], dtype=float).T
QQ /= np.linalg.norm(QQ, axis=0)


def table_law(r, c):
    """All 3 x 3 tables with row sums r and column sums c, with exact probabilities (float)."""
    N = sum(r)
    T, P = [], []
    lnorm = math.lgamma(N + 1) - sum(math.lgamma(x + 1) for x in c)
    for n11 in range(min(r[0], c[0]) + 1):
        for n12 in range(min(r[0] - n11, c[1]) + 1):
            n13 = r[0] - n11 - n12
            if n13 > c[2]:
                continue
            for n21 in range(min(r[1], c[0] - n11) + 1):
                for n22 in range(min(r[1] - n21, c[1] - n12) + 1):
                    n23 = r[1] - n21 - n22
                    n31, n32, n33 = c[0] - n11 - n21, c[1] - n12 - n22, c[2] - n13 - n23
                    if min(n23, n31, n32, n33) < 0 or n31 + n32 + n33 != r[2]:
                        continue
                    t = [n11, n12, n13, n21, n22, n23, n31, n32, n33]
                    lp = sum(math.lgamma(x + 1) for x in r) - sum(math.lgamma(x + 1) for x in t) - lnorm
                    T.append(t)
                    P.append(math.exp(lp))
    P = np.array(P)
    assert abs(P.sum() - 1) < 1e-10
    return np.array(T, dtype=float).reshape(-1, 3, 3), P / P.sum()


def blocks(n):
    ell = math.ceil(n ** 0.125 - 1e-12)
    Kb = n // (3 * ell)
    na = [n // 3 + (1 if a < n % 3 else 0) for a in range(3)]
    last = [na[a] - ell * (Kb - 1) for a in range(3)]
    return ell, Kb, na, last


res = {"master_seed": MASTER, "grade": "estimated (Monte Carlo, exact laws of the block tables)"}
runs = []
for j, (n, R) in enumerate([(301, 200000), (3002, 100000), (30000, 40000), (300001, 4000)]):
    rng = np.random.default_rng(np.random.SeedSequence(MASTER + [30 + j]))
    ell, Kb, na, last = blocks(n)
    nu = np.array(na) / n
    Sig = np.diag(nu) - np.outer(nu, nu)
    ev, U = np.linalg.eigh(QQ.T @ (3 * Sig) @ QQ)
    Lt_inv = U @ np.diag(ev ** -0.5) @ U.T
    Tm, Pm = table_law([ell] * 3, [ell] * 3)
    Tl, Pl = table_law(last, last)
    nK = sum(last)
    Em = np.full((3, 3), ell / 3.0)
    El = np.outer(last, last) / nK
    En = (Kb - 1) * Em + El - np.outer(na, na) / n
    Ys = np.empty((R, 4))
    chunk = max(1, 2_000_000 // max(Kb - 1, 1))
    done = 0
    cdf = np.cumsum(Pm)
    while done < R:
        m = min(chunk, R - done)
        idx = np.searchsorted(cdf, rng.random((m, Kb - 1)), side="right").clip(max=len(Pm) - 1)
        S = np.zeros((m, 3, 3))
        for t in range(len(Pm)):
            S += (idx == t).sum(1)[:, None, None] * (Tm[t] - Em)[None]
        il = rng.choice(len(Pl), size=m, p=Pl)
        S += Tl[il] - El
        S += En
        Delta = S / n
        K = 3 * np.einsum("ij,jk,mkl,lp,pq->miq", Lt_inv, QQ.T, Delta, QQ, Lt_inv)
        Ys[done:done + m] = math.sqrt(n) * K.reshape(m, 4)
        done += m
    cov = np.cov(Ys.T)
    out = dict(n=n, ell=ell, K_b=Kb, R=R, cov=cov.round(4).tolist(),
               max_abs_cov_minus_I=float(np.abs(cov - np.eye(4)).max()),
               mean=Ys.mean(0).round(4).tolist())
    mg = []
    for Smat in (np.array([[1.0, 0], [0, 0]]), np.array([[0.7, 0.7], [-0.7, 0.7]]), np.array([[1.5, 0], [0, 1.5]])):
        v = np.exp(Ys @ Smat.reshape(4))
        F2 = (Smat ** 2).sum()
        mg.append(dict(S=Smat.tolist(), est=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(R)),
                       normal=math.exp(F2 / 2), lemma_TO2b=math.exp(9 / 8 * F2)))
    out["mgf"] = mg
    lt = []
    for lam in (0.1, 0.2):
        v = np.exp(lam * (Ys ** 2).sum(1))
        lt.append(dict(lam=lam, est=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(R)), limit=(1 - 2 * lam) ** -2))
    out["laplace"] = lt
    runs.append(out)
    print(json.dumps(out))
res["runs"] = runs
(OUT / "recheck_overlap_sim.json").write_text(json.dumps(res, indent=1))
