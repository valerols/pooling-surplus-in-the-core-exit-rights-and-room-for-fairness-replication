"""Independent check of the exit-cost note: Lemma 1, Lemma 2, Proposition 3, Proposition 10(a) and Section 1.1 in small
ventures. Written by the independent check session, independent of the note's scripts.

Part A (exact): n = 2 and n = 3, integer two-sided ventures and integer games with a nonempty core, rational targets
and costs. The budget is the duality formula over the minimal balanced collections (1 for n = 2, 5 for n = 3) in
exact rational arithmetic (fractions.Fraction), and it is compared with the primal linear program (floats).
Part B (solver): n = 4 and n = 5, primal and dual linear programs over all groups.

What each check would detect is written next to it. Seeds: default_rng([MASTER, 1, n, rep]).
Output: recheck_general.jsonl (one line per instance) and recheck_general_summary.json.
"""
import json
import sys
import time
from fractions import Fraction as Fr

import numpy as np

import recheck_lib as al

OUT = "recheck_general.jsonl"
SUM = "recheck_general_summary.json"


def min_balanced(n):
    full = (1 << n) - 1
    if n == 2:
        return [{1: Fr(1), 2: Fr(1)}]
    if n == 3:
        cols = [{1: Fr(1), 2: Fr(1), 4: Fr(1)}]
        for i in range(3):
            cols.append({1 << i: Fr(1), full ^ (1 << i): Fr(1)})
        cols.append({3: Fr(1, 2), 5: Fr(1, 2), 6: Fr(1, 2)})
        return cols
    raise ValueError


def pS(p, S):
    return sum(p[i] for i in range(len(p)) if (S >> i) & 1)


def exact_F(u, p, n):
    """Duality formula in exact arithmetic. u: dict mask -> Fraction."""
    full = (1 << n) - 1
    best = Fr(1)
    for col in min_balanced(n):
        E = u[full] - sum(lam * u[S] for S, lam in col.items())
        D = sum(lam * max(pS(p, S) - u[S], Fr(0)) for S, lam in col.items())
        assert E >= 0, "E < 0: empty core"
        if D > 0:
            best = min(best, E / D)
    return best


def core_nonempty_exact(u, n):
    full = (1 << n) - 1
    for col in min_balanced(n):
        if u[full] - sum(lam * u[S] for S, lam in col.items()) < 0:
            return False
    return True


def with_cost(u, c, n):
    full = (1 << n) - 1
    w = dict(u)
    for S in range(1, full):
        w[S] = u[S] - c.get(S, Fr(0))
    return w


def size(S):
    return bin(S).count("1")


def form(n, name, k):
    full = (1 << n) - 1
    if name == "G":
        return {S: Fr(k) for S in range(1, full)}
    if name == "M":
        return {S: Fr(k) * size(S) for S in range(1, full)}
    if name == "P":
        return {full ^ (1 << i): Fr(k) for i in range(n)}
    raise ValueError


def exact_instance(n, rep, kind):
    rng = np.random.default_rng([al.MASTER, 1, n, rep, 0 if kind == "two-sided" else 1])
    full = (1 << n) - 1
    fails = []
    if kind == "two-sided":
        T = int(rng.integers(1, 5))
        z = rng.integers(-3, 4, size=(n, T))
        v, xs = al.two_sided_game(z.astype(float))
        u = {S: Fr(int(round(v[S]))) for S in range(1 << n)}
        r = [Fr(int(round(x))) for x in xs]
    else:
        while True:
            u = {S: Fr(int(rng.integers(-3, 6))) for S in range(1 << n)}
            u[0] = Fr(0)
            u[full] = Fr(int(rng.integers(4, 12)))
            if core_nonempty_exact(u, n):
                break
        r = None
    if u[full] == 0:
        return None
    wts = [int(x) for x in rng.integers(1, 5, size=n)]
    if rep % 5 == 0:
        wts = [1] * n
    p = [u[full] * Fr(w, sum(wts)) for w in wts]
    if kind == "game" and rep % 3 == 0:
        p = [p[0] + 2 * u[full]] + [p[i] - 2 * u[full] / (n - 1) for i in range(1, n)]
    F0 = exact_F(u, p, n)
    rec = dict(n=n, rep=rep, kind=kind, seed=[al.MASTER, 1, n, rep, 0 if kind == "two-sided" else 1], F0=str(F0))

    kG = max(u[S] - pS(p, S) for S in range(1, full))
    kM = max((u[S] - pS(p, S)) / size(S) for S in range(1, full))
    grid = [Fr(0), Fr(1, 7), Fr(1, 2), Fr(1), Fr(2), Fr(5)]
    for name, kcap in (("G", kG), ("M", kM)):
        ks = sorted(set(grid + ([kcap, kcap + 1, kcap * Fr(9, 10), kcap / 2] if kcap > 0 else [])))
        prev = None
        for k in ks:
            uc = with_cost(u, form(n, name, k), n)
            F = exact_F(uc, p, n)
            if prev is not None and F < prev:
                fails.append(f"L1a {name} k={k}")
            prev = F
            stable = all(pS(p, S) >= uc[S] for S in range(1, full))
            if (F == 1) != stable or stable != (k >= kcap):
                fails.append(f"L1b {name} k={k}")
            uf = np.array([float(uc[S]) for S in range(1 << n)])
            a, _ = al.budget_primal(uf, np.array([float(x) for x in p]), n)
            if a is None or abs(a - float(F)) > 1e-7:
                fails.append(f"primal-vs-exact {name} k={k}: {a} vs {float(F)}")
            c = form(n, name, k)
            for Q in range(1, full):
                den = pS(p, Q) - u[Q] + c.get(Q, Fr(0))
                if den > 0:
                    EQ = u[full] - u[Q] - u[full ^ Q]
                    if F > (EQ + c.get(Q, Fr(0)) + c.get(full ^ Q, Fr(0))) / den:
                        fails.append(f"P3 {name} k={k} Q={Q}")
            if r is not None and r != p:
                Q = sum(1 << i for i in range(n) if p[i] > r[i])
                Lr = sum(abs(p[i] - r[i]) for i in range(n))
                EQ = u[full] - u[Q] - u[full ^ Q]
                tQ = size(Q)
                bound = {"G": 2 * (EQ + 2 * k) / (Lr + 2 * k), "M": 2 * (EQ + n * k) / (Lr + 2 * k * tQ)}[name]
                if F > bound:
                    fails.append(f"P3-second {name} k={k}")
            if name == "M":
                ub = dict(u)
                ub[full] = u[full] + n * k
                Fb = exact_F(ub, [x + k for x in p], n)
                if Fb != F:
                    fails.append(f"L2 k={k}: {Fb} vs {F}")
                if r is not None and k >= max(r[i] - p[i] for i in range(n)) and F != 1:
                    fails.append(f"L1c k={k}")
        rec[f"cap_{name}"] = str(kcap)
    c2 = {S: Fr(int(rng.integers(0, 5)), 2) for S in range(1, full)}
    c1 = {S: c2[S] * Fr(int(rng.integers(0, 3)), 2) for S in range(1, full)}
    F1 = exact_F(with_cost(u, c1, n), p, n)
    F2 = exact_F(with_cost(u, c2, n), p, n)
    if not (F0 <= F1 <= F2):
        fails.append("L1a nested")
    for col in min_balanced(n):
        D = sum(l * max(pS(p, S) - u[S], Fr(0)) for S, l in col.items())
        Dc = sum(l * max(pS(p, S) - u[S] + c2[S], Fr(0)) for S, l in col.items())
        sg = sum(l * c2[S] for S, l in col.items())
        if not (D <= Dc <= D + sg):
            fails.append("S1.1")
    rec["fails"] = fails
    return rec


def solver_instance(n, rep):
    rng = np.random.default_rng([al.MASTER, 2, n, rep])
    full = (1 << n) - 1
    fails = []
    T = int(rng.integers(2, 9))
    z = rng.integers(-4, 5, size=(n, T)).astype(float)
    v, xs = al.two_sided_game(z)
    if v[full] <= 0:
        return None
    w = rng.integers(1, 4, size=n).astype(float)
    if rep % 5 == 0:
        w = np.ones(n)
    p = v[full] * w / w.sum()
    A = al.membership(n)
    sz = al.sizes(n)
    pSs = A @ p
    prop = np.arange(1, full)
    kG = float(np.max(v[prop] - pSs[prop]))
    kM = float(np.max((v[prop] - pSs[prop]) / sz[prop]))
    rec = dict(n=n, rep=rep, seed=[al.MASTER, 2, n, rep], T=T, cap_G=kG, cap_M=kM)
    maxgap = 0.0
    L = float(np.abs(p - xs).sum())
    for name, kcap, mk in (("G", kG, al.cost_G), ("M", kM, al.cost_M), ("P", None, al.cost_P)):
        ks = [0.0, 0.25, 1.0, 3.0]
        if kcap is not None and kcap > 1e-9:
            ks += [0.5 * kcap, 0.9 * kcap, kcap, kcap + 0.5]
        prev = -1.0
        for k in sorted(ks):
            c = mk(n, k)
            uc = al.cost_game(v, c, n)
            a, r = al.budget_primal(uc, p, n)
            dval, _ = al.budget_dual(uc, p, n)
            maxgap = max(maxgap, abs(a - dval))
            if abs(a - dval) > 1e-7:
                fails.append(f"primal-dual {name} k={k}: {a} {dval}")
            if not (al.in_core(uc, r, n) and al.in_core(uc, (1 - a) * r + a * p, n)):
                fails.append(f"certificate {name} k={k}")
            if a < prev - 1e-8:
                fails.append(f"L1a {name} k={k}")
            prev = a
            if kcap is not None:
                if k >= kcap - 1e-12 and a < 1 - 1e-8:
                    fails.append(f"L1b cap {name} k={k}: {a}")
                if k < kcap - 1e-6 and a > 1 - 1e-9:
                    fails.append(f"L1b below {name} k={k}: {a}")
            for Q in range(1, full):
                den = pSs[Q] - v[Q] + c[Q]
                if den > 1e-9:
                    b = (v[full] - v[Q] - v[full ^ Q] + c[Q] + c[full ^ Q]) / den
                    if a > b + 1e-8:
                        fails.append(f"P3 {name} k={k} Q={Q}")
            if name == "M":
                ub = v.copy()
                ub[full] = v[full] + n * k
                ab, _ = al.budget_primal(ub, p + k, n)
                if abs(ab - a) > 1e-7:
                    fails.append(f"L2 k={k}: {ab} vs {a}")
                if k >= np.max(xs - p) - 1e-12 and a < 1 - 1e-8:
                    fails.append(f"L1c k={k}")
            if name == "G" and L + 2 * k > 0:
                Pi = float(sum(v[full] - v[full ^ (1 << i)] for i in range(n)) - v[full])
                npl = int(np.sum(xs >= p - 1e-12))
                if a > 2 * (Pi + n * k) / (L + 2 * k * npl) + 1e-8:
                    fails.append(f"cor:exit-uniform k={k}")
        rec[f"F_{name}_last"] = prev
    hi = int(sum(1 << i for i in range(n) if w[i] > w.mean()))
    if 0 < hi < full:
        D = max(pSs[hi] - v[hi], 0) + max(pSs[full ^ hi] - v[full ^ hi], 0)
        if D > 1e-9:
            R = (v[full] - v[hi] - v[full ^ hi]) / D
            c = rng.uniform(0, 5, size=1 << n)
            c[0] = c[full] = 0
            c[hi] = c[full ^ hi] = 0
            a, _ = al.budget_primal(al.cost_game(v, c, n), p, n)
            a0, _ = al.budget_primal(v, p, n)
            if not (a0 - 1e-8 <= a <= R + 1e-8):
                fails.append(f"P10a: {a0} {a} {R}")
            rec["P10a"] = [a0, a, R]
    rec["max_primal_dual_gap"] = maxgap
    rec["fails"] = fails
    return rec


def main():
    t0 = time.time()
    nrec = nfail = 0
    maxgap = 0.0
    counts = {}
    with open(OUT, "w") as f:
        for n in (2, 3):
            for kind in ("two-sided", "game"):
                for rep in range(400):
                    rec = exact_instance(n, rep, kind)
                    if rec is None:
                        continue
                    nrec += 1
                    counts[f"exact n={n} {kind}"] = counts.get(f"exact n={n} {kind}", 0) + 1
                    nfail += len(rec["fails"])
                    f.write(json.dumps(rec) + "\n")
        for n in (4, 5):
            for rep in range(150):
                rec = solver_instance(n, rep)
                if rec is None:
                    continue
                nrec += 1
                counts[f"solver n={n}"] = counts.get(f"solver n={n}", 0) + 1
                nfail += len(rec["fails"])
                maxgap = max(maxgap, rec["max_primal_dual_gap"])
                f.write(json.dumps(rec) + "\n")
    summ = dict(instances=nrec, by_cell=counts, failed_checks=nfail, max_primal_dual_gap=maxgap,
                seconds=round(time.time() - t0, 1), master_seed=al.MASTER)
    json.dump(summ, open(SUM, "w"), indent=1)
    print(json.dumps(summ))
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
