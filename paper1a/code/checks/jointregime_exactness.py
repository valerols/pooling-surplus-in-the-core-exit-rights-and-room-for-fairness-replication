r"""jointregime_exactness.py: known values first, for a working note.

Part A  The tied game by enumeration, n = 4 and 5. The tied game has isolation costs c0(S) = gamma (n - |S|). Every
        minimal balanced collection is listed (lib.game_small.minimal_balanced_collections). The binding ones are
        compared with the family of Lemma E: collections whose groups all contain H or all contain N minus H.
Part B  The limit game, n = 4 to 12, weights two (k members) and one, tau = 1/16 and 1. The nearest collection after
        the binding cut, by the linear program of approach_common.second_best_collection (over all balanced collections),
        against the closed form of the note: the smaller of the two patterns
            A: (1 - F_inf) [ l phi(l-1)/(l-1) - phi(l) ] / (dH + cH + excess),   phi(a) = cbar(n - a),
            B: [ k phi(k-1)/(k-1) - phi(k) ] / (dH + cH).
Part C  Simulated ventures, n = 4 to 10, against the budget computed by the linear program over all 2^n groups:
        the bound F <= F_hat(Q) for every group Q (Proposition 4), the share of ventures in which the bound of the
        heavy class is exact, and the share in which the smallest bound over all groups is exact (n <= 7).

Seeds: default_rng([MASTER, 1, part, n, k, T, rep]) with MASTER = 20261117. Output: exactness.txt and exactness.json
in the record folder. Run: python jointregime_exactness.py [workers]
"""
from __future__ import annotations

import itertools
import math
import sys
from multiprocessing import Pool

import numpy as np

import jointregime_common as c

TOL = 1e-9


def part_a(lines):
    from lib import game_small as gs
    out = []
    for n in (4, 5):
        st = gs.Setup(n)
        mbc = gs.minimal_balanced_collections(n)
        sizes = st.member.sum(1)
        gamma = 1.0
        for k in range(1, n):
            for dh in (1.7, 3.0):
                d = np.array([dh] * k + [-dh * k / (n - k)] * (n - k))
                y = np.full(n, 10.0)
                v = st.member @ y - gamma * (n - sizes)
                v[0] = 0.0
                v[st.full] = y.sum()
                p = y + d
                F0 = n * gamma / (n * gamma + k * (dh - gamma))
                H = (1 << k) - 1
                Lm = st.full ^ H
                pS = st.member @ p
                binding, family = 0, 0
                wrong = 0
                for lam in mbc:
                    E = v[st.full] - sum(l * v[S] for S, l in lam.items())
                    D = sum(l * max(pS[S] - v[S], 0.0) for S, l in lam.items())
                    is_b = D > 1e-12 and abs(E / D - F0) < 1e-9
                    in_fam = all((S & H) == H or (S & Lm) == Lm for S in lam)
                    binding += is_b
                    family += in_fam
                    wrong += (is_b != in_fam)
                    if D > 1e-12 and E / D < F0 - 1e-9:
                        wrong += 1
                Flp = float(gs.needs_budget(st, v, p))
                out.append(dict(n=n, k=k, d_heavy=dh, collections=len(mbc), binding=binding, family=family,
                                disagreements=wrong, F0=F0, F_lp=Flp))
                lines.append(f"A n={n} k={k} d_heavy/gamma={dh}: {len(mbc)} minimal balanced collections, "
                             f"{binding} binding, {family} in the family, disagreements {wrong}, "
                             f"F0 = {F0:.10f}, budget by linear program {Flp:.10f}")
    return out


def part_b(lines):
    import approach_common as old
    out = []
    for tau in (1.0 / 16.0, 1.0):
        for n in range(4, 13):
            for k in range(1, n):
                lp = c.limit_profile(n, k, tau)
                if lp["F_inf"] >= 1.0:
                    continue
                l = n - k
                phi = lambda a: float(c.cbar(n - a, n, tau))
                gaps = {}
                if l >= 2:
                    exc = l * phi(l - 1) / (l - 1) - phi(l)
                    gaps["A"] = (1 - lp["F_inf"]) * exc / (lp["dH"] + lp["cH"] + exc)
                if k >= 2:
                    exc = k * phi(k - 1) / (k - 1) - phi(k)
                    gaps["B"] = exc / (lp["dH"] + lp["cH"])
                excL = l * phi(1) - phi(l)
                excH = k * phi(1) - phi(k)
                far = ((1 - lp["F_inf"]) * excL + excH) / (lp["dH"] + lp["cH"] + excL)
                if not gaps:
                    continue
                best = min(gaps, key=gaps.get)
                ratio, supp = old.second_best_collection(n, k, tau)
                gap_lp = ratio - lp["F_inf"]
                rel = abs(gap_lp - gaps[best]) / gaps[best]
                out.append(dict(tau=tau, n=n, k=k, F_inf=lp["F_inf"], gap_lp=gap_lp, gap_closed=gaps[best],
                                pattern=best, rel_diff=rel, gap_farthest=far, groups=len(supp)))
                lines.append(f"B tau={tau:g} n={n} k={k}: F_inf={lp['F_inf']:.6f} nearest gap by program {gap_lp:.4e}, "
                             f"closed form {gaps[best]:.4e} (pattern {best}), relative difference {rel:.1e}; "
                             f"farthest member of the family {far:.4e}")
    return out


def one_c(args):
    n, k, T, tau, rep, allq = args
    rng = np.random.default_rng([c.MASTER, 1, 3, n, k, T, int(round(tau * 1000)), rep])
    Z = rng.standard_normal((1, T)) + math.sqrt(tau) * rng.standard_normal((n, T))
    w = np.array([2.0] * k + [1.0] * (n - k))
    parts = c.venture_parts(Z, w)
    Ft = c.true_budget_small(Z, w)
    fo = c.formula(Z, w, parts=parts)
    best = fo["F_hat"]
    low = fo["F_hat"] - Ft
    if allq:
        for m in range(1, (1 << n) - 1):
            Q = [i for i in range(n) if m >> i & 1]
            b = c.formula(Z, w, H=Q, parts=parts)["F_hat"]
            best = min(best, b)
        low = best - Ft
    return dict(n=n, k=k, T=T, tau=tau, rep=rep, F=Ft, F_hat=fo["F_hat"], F_min=best if allq else None,
                viol=low < -1e-8)


def part_c(lines, workers):
    tasks = []
    for tau in (1.0 / 16.0, 1.0):
        for n, reps in ((4, 6), (5, 6), (6, 6), (7, 4), (8, 4), (10, 3)):
            for T in (1000, 10000, 100000):
                if n == 10 and T == 100000:
                    continue
                for k in range(1, n):
                    for rep in range(reps):
                        tasks.append((n, k, T, tau, rep, n <= 7))
    with Pool(workers) as pool:
        res = pool.map(one_c, tasks, chunksize=4)
    out = []
    for tau in (1.0 / 16.0, 1.0):
        for n in (4, 5, 6, 7, 8, 10):
            for T in (1000, 10000, 100000):
                rows = [r for r in res if r["tau"] == tau and r["n"] == n and r["T"] == T]
                if not rows:
                    continue
                central = [r for r in rows if r["k"] <= n - 3]
                exH = sum(abs(r["F_hat"] - r["F"]) < TOL for r in rows)
                exC = sum(abs(r["F_hat"] - r["F"]) < TOL for r in central)
                viol = sum(r["viol"] for r in rows)
                rec = dict(tau=tau, n=n, T=T, ventures=len(rows), violations=viol, exact_H=exH,
                           central=len(central), exact_H_central=exC)
                msg = (f"C tau={tau:g} n={n} T={T}: {len(rows)} ventures, bound violated in {viol}; heavy class exact "
                       f"in {exH}; with k <= n-3: {exC} of {len(central)}")
                if n <= 7:
                    exM = sum(abs(r["F_min"] - r["F"]) < TOL for r in rows)
                    rec["exact_min_over_groups"] = exM
                    msg += f"; smallest bound over all groups exact in {exM}"
                out.append(rec)
                lines.append(msg)
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    lines = [f"jointregime_exactness.py, master seed {c.MASTER}, {c.utc_now()}", ""]
    a = part_a(lines)
    lines.append("")
    b = part_b(lines)
    lines.append("")
    cc = part_c(lines, workers)
    lines.append("")
    bad_a = sum(r["disagreements"] for r in a)
    worst_b = max(r["rel_diff"] for r in b)
    viol = sum(r["violations"] for r in cc)
    lines.append(f"Summary: Part A disagreements {bad_a} in {len(a)} cases; Part B largest relative difference "
                 f"{worst_b:.2e} in {len(b)} profiles; Part C bound violations {viol} in "
                 f"{sum(r['ventures'] for r in cc)} ventures.")
    c.RECORD.mkdir(parents=True, exist_ok=True)
    with open(c.RECORD / "exactness.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    c.write_json(c.RECORD / "exactness.json", dict(master=c.MASTER, part_a=a, part_b=b, part_c=cc))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
