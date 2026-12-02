"""exitcost_small.py: exact budgets with exit costs in small ventures (n = 3 to 8). Exploration, not pre-registered.

  python checks/exitcost_small.py            # about 2 minutes, master seed 20261116

Families.
  'random': two-sided ventures with positions z_it = e_it + 0.5 a_t, e and a standard normal, T in {8, 20, 60}
            markets, needs weights uniform on [0.2, 2].
  'gauss':  the one-type Gaussian model of Proposition 43 (prop:tight), z_it = a_t + eps_it, eps ~ N(0, tau), tau in {1/16, 1},
            T = ceil(theta n^1.5) with theta in {10, 100}, needs weights one or two (not all equal).
Cost forms. 'G': k on every proper group. 'M': k |S|. 'P': k on the n groups N minus one member only.
Cost grid. G and P: k = x Pi. M: k = x Pi / n. x in {0, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 64}.

For every instance, form and cost the budget F_k is computed by one linear program over all groups
(exitcost_lib.budget_full), with its primal and dual certificates, and the binding collection is read from the
multipliers and labelled. Recorded beside it: the two-bloc minimum U^c (the smallest ratio over all partitions into
two blocs), the bounds of the paper and of the note, and the candidate formulas. Checks that must hold (a failure
is a bug or a refutation, and exits with status 1):
  (1) F_k is nondecreasing in k;                         (2) primal violation <= 1e-9, |dual ratio - F| <= 1e-7;
  (3) F_k <= U^c;                                         (4) G and P: F_k <= 2(Pi + nk)/(L + 2k n_+) (Corollary 4 (cor:exit-uniform));
  (5) Proposition 3 of the note at the needs divide Q = {p_i > x*_i};
  (6) M: F_k equals the budget of the bond game (V raised by nk, target p + k), Lemma 2 of the note;
  (7) F_k = 1 exactly when k is at least the largest excess (G) or the largest excess per member (M).
Outputs: results/exit-costs/small_exact.jsonl (a header line with the column names, then one line per
instance with one list per form and cost) and small_exact_summary.json. Every instance carries its seed
[20261116, family code, n, replication].
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import exitcost_lib as L

MASTER = 20261116
OUT = Path(__file__).resolve().parents[2] / "results" / "exit-costs"
XGRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0]
REPS = 30
TOLF = 1e-7
COLUMNS = ["x", "k", "F", "label", "n_groups", "primal_violation", "dual_ratio", "dual_balance_dev", "U", "U_side",
           "bound_paper", "bound_prop3", "bound_prop3_L", "cand_G", "cand_M", "cand_M2", "F_bond"]


def instance(family, n, rep):
    fam_code = {"random": 1, "gauss": 2}[family]
    seed = [MASTER, fam_code, n, rep]
    rng = np.random.default_rng(seed)
    if family == "random":
        T = int(rng.choice([8, 20, 60]))
        Z = rng.normal(size=(n, T)) + 0.5 * rng.normal(size=(1, T))
        w = rng.uniform(0.2, 2.0, n)
        meta = dict(T=T)
    else:
        tau = float(rng.choice([1.0 / 16.0, 1.0]))
        theta = int(rng.choice([10, 100]))
        T = int(math.ceil(theta * n ** 1.5))
        Z = L.gaussian_positions(rng, n, T, tau)
        while True:
            w = rng.integers(1, 3, n).astype(float)
            if w.min() != w.max():
                break
        meta = dict(T=T, tau=tau, theta=theta)
    return seed, Z, w, meta


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, fails, skipped = [], [], 0
    for family in ("random", "gauss"):
        for n in range(3, 9):
            full = (1 << n) - 1
            pc = L.popcounts(n)
            for rep in range(REPS):
                seed, Z, w, meta = instance(family, n, rep)
                val = L.values_twosided(Z)
                V = val[full]
                xs = L.market_split(Z)
                p = V * w / w.sum()
                Mi = np.array([V - val[full ^ (1 << i)] for i in range(n)])
                Pi = float(Mi.sum() - V)
                Lr = float(np.abs(p - xs).sum())
                if V <= 1e-9 or Pi <= 1e-9 * V or Lr <= 1e-9 * V:
                    skipped += 1
                    continue
                npos = int((xs >= p).sum())
                pS = L.subset_sums(p)
                Q = sum(1 << i for i in range(n) if p[i] > xs[i])
                EQ = float(V - val[Q] - val[full ^ Q])
                excess = val - pS
                excess[0] = excess[full] = -np.inf
                kstarG = float(excess.max())
                epc = excess / np.maximum(pc, 1)
                kstarM = float(epc.max())
                for form in ("G", "M", "P"):
                    prev = -1.0
                    for x in XGRID:
                        k = x * Pi if form in ("G", "P") else x * Pi / n
                        c = L.cost_vector(n, form, k)
                        vc = val - c
                        res = L.budget_full(n, vc, p)
                        F = res["F"]
                        U, Uarg = L.single_group_bound(n, vc, p)
                        cQ, cQc = c[Q], c[full ^ Q]
                        prop3 = (EQ + cQ + cQc) / (pS[Q] - val[Q] + cQ)
                        prop3b = 2 * (EQ + cQ + cQc) / (Lr + 2 * cQ)
                        kN = k if form in ("G", "P") else k * (n - 1)
                        paper = 2 * (Pi + n * kN) / (Lr + 2 * kN * npos)
                        candG = 2 * (Pi + 2 * k) / (Lr + 2 * k)
                        candM = (Pi + n * k) / np.maximum(p - xs + k, 0).sum()
                        candM2 = 2 * (Pi + n * k) / Lr
                        row = dict(family=family, n=n, rep=rep, seed=seed, **meta, form=form, x=x, k=k, V=V, Pi=Pi, L=Lr,
                                   n_plus=npos, n_minus=bin(Q).count("1"), E_divide=EQ, F=F, label=res["label"],
                                   n_groups=len(res["collection"]), primal_violation=res["primal_violation"],
                                   dual_ratio=res["dual_ratio"], dual_balance_dev=res["dual_balance_dev"], U=U,
                                   U_side=min(bin(Uarg).count("1"), n - bin(Uarg).count("1")) if Uarg else 0,
                                   bound_paper=paper, bound_prop3=prop3, bound_prop3_L=prop3b, cand_G=candG,
                                   cand_M=candM, cand_M2=candM2, kstar_G=kstarG, kstar_M=kstarM)
                        def bad(name, detail):
                            fails.append(dict(check=name, detail=detail, family=family, n=n, rep=rep, form=form, x=x))
                        if F < prev - TOLF:
                            bad("monotone", [prev, F])
                        prev = F
                        if res["primal_violation"] > 1e-9 or abs(res["dual_ratio"] - F) > TOLF or res["dual_balance_dev"] > 1e-7:
                            bad("certificate", [res["primal_violation"], res["dual_ratio"], F, res["dual_balance_dev"]])
                        if F > U + TOLF:
                            bad("two-bloc minimum", [F, U])
                        if form in ("G", "P") and F > paper + TOLF:
                            bad("cor:exit-uniform", [F, paper])
                        if F > prop3 + TOLF or F > prop3b + TOLF:
                            bad("Proposition 3", [F, prop3, prop3b])
                        if form == "M":
                            vb = val.copy(); vb[full] = V + n * k
                            Fb = L.budget_full(n, vb, p + k)["F"]
                            row["F_bond"] = Fb
                            if abs(Fb - F) > TOLF:
                                bad("bond game", [F, Fb])
                        if form in ("G", "M"):
                            ks = kstarG if form == "G" else kstarM
                            if (k >= ks + 1e-9 * V and F < 1 - TOLF) or (k <= ks - 1e-7 * V and F > 1 - 1e-12):
                                bad("cap threshold", [k, ks, F])
                        rows.append(row)
    inst_keys = ["family", "n", "rep", "seed", "T", "tau", "theta", "V", "Pi", "L", "n_plus", "n_minus", "E_divide",
                 "kstar_G", "kstar_M"]
    grouped = {}
    for r in rows:
        g = grouped.setdefault((r["family"], r["n"], r["rep"]), dict({k: r.get(k) for k in inst_keys}, G=[], M=[], P=[]))
        g[r["form"]].append([r.get(c) for c in COLUMNS])
    with open(OUT / "small_exact.jsonl", "w", newline="\n") as f:
        f.write(json.dumps(dict(columns=COLUMNS, note="each later line is one instance; G, M and P hold one list per "
                                "cost level in the order of columns")) + "\n")
        for g in grouped.values():
            f.write(json.dumps(L.compact(g)) + "\n")
    summ = dict(master_seed=MASTER, reps_per_cell=REPS, skipped_degenerate=skipped, rows=len(rows), failures=fails,
                runtime_s=round(time.time() - t0, 1), tables={})
    for family in ("random", "gauss"):
        for form in ("G", "M", "P"):
            tab = []
            for x in XGRID:
                sel = [r for r in rows if r["family"] == family and r["form"] == form and r["x"] == x]
                below = [r for r in sel if r["F"] < 1 - 1e-9]
                labs = {}
                for r in below:
                    key = r["label"] if not r["label"].startswith("partition") else "partition-3+"
                    labs[key] = labs.get(key, 0) + 1
                eqU = sum(1 for r in below if abs(r["F"] - r["U"]) <= 1e-7)
                tab.append(dict(x=x, instances=len(sel), at_cap=len(sel) - len(below), binding=labs,
                                F_equals_two_bloc_min=eqU,
                                mean_F=float(np.mean([r["F"] for r in sel])) if sel else None,
                                mean_F_over_paper_bound=float(np.mean([r["F"] / min(1, r["bound_paper"]) for r in sel])) if sel else None,
                                mean_F_over_prop3=float(np.mean([r["F"] / min(1, r["bound_prop3"]) for r in sel])) if sel else None))
            summ["tables"][f"{family}/{form}"] = tab
    with open(OUT / "small_exact_summary.json", "w", newline="\n") as f:
        json.dump(L.compact(summ), f, indent=1)
        f.write("\n")
    print(f"{len(rows)} rows, {skipped} degenerate instances skipped, {len(fails)} failed checks, {summ['runtime_s']} s")
    for key, tab in summ["tables"].items():
        print(key)
        for t in tab:
            print(f"  x={t['x']:<5} n={t['instances']:3d} cap={t['at_cap']:3d} F=U^c in {t['F_equals_two_bloc_min']:3d}"
                  f" meanF={t['mean_F']:.3f} F/paper={t['mean_F_over_paper_bound']:.3f} F/prop3={t['mean_F_over_prop3']:.3f} {t['binding']}")
    for fl in fails[:20]:
        print("FAIL", fl)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
