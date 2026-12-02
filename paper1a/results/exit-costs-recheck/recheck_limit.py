"""Independent check of the exit-cost note: Lemma 4, Theorems 5 and 6, the table of Proposition 9, Proposition 10(c), the
remarks on floored costs and on form P, in the limit game of the one-type Gaussian model.

Truth source: primal and dual linear programs over all groups for n <= 10 (n = 12 for the table), and the formula of
Theorem 5(a) (validated against the programs) for larger n. Seeds: default_rng([MASTER, tag, ...]).
Output: recheck_limit.jsonl, recheck_limit_summary.json.
"""
import json, math, sys, time
import numpy as np
import recheck_lib as al

OUT, SUM = "recheck_limit.jsonl", "recheck_limit_summary.json"
fails, stats = [], {}
rows = []


def note(key, val):
    stats[key] = max(stats.get(key, 0.0), float(val))


def count(key, k=1):
    stats[key] = stats.get(key, 0) + k


def lemma4():
    for n in (3, 4, 5, 6):
        A = al.membership(n); full = (1 << n) - 1; sz = al.sizes(n)
        for rep in range(150):
            rng = np.random.default_rng([al.MASTER, 10, n, rep])
            u = np.zeros(1 << n)
            for _ in range(int(rng.integers(2, 8))):
                Tm = int(rng.integers(1, full + 1))
                u += rng.uniform(0, 3) * ((np.arange(1 << n) & Tm) == Tm)
            if rep % 3 == 0:
                u += rng.uniform(0, 1) * np.maximum(sz - 1, 0) ** 2
            u += A @ rng.uniform(-3, 1, size=n)
            single = np.array([u[1 << i] for i in range(n)])
            room = u[full] - single.sum()
            sh = rng.dirichlet(np.ones(n) * 0.5)
            p = single + room * sh
            a, r = al.budget_primal(u, p, n)
            U = al.single_group_bound(u, p, n)
            count("lemma4_instances"); count("lemma4_negative_values", int(u.min() < -1e-9))
            count("lemma4_negative_target", int(p.min() < -1e-9))
            if a is None or abs(a - U) > 1e-7:
                fails.append(f"Lemma4 n={n} rep={rep}: F={a} U={U}")
            else:
                note("lemma4_max_diff", abs(a - U))
            p2 = p.copy(); j = int(rng.integers(n)); k2 = (j + 1) % n
            shift = (p2[j] - single[j]) + rng.uniform(0.2, 2.0)
            p2[j] -= shift; p2[k2] += shift
            a2, _ = al.budget_primal(u, p2, n)
            U2 = al.single_group_bound(u, p2, n)
            count("lemma4_violated_hypothesis_instances")
            if abs(a2 - U2) > 1e-7:
                count("lemma4_violated_hypothesis_F_differs_from_U")


def weight_profiles(n, rng):
    prof = {"two-level": np.array([2.0] * (n // 2) + [1.0] * (n - n // 2)),
            "random": rng.uniform(1.0, 3.0, size=n),
            "one-high": np.array([5.0] + [1.0] * (n - 1)),
            "one-low": np.array([1.0] + [2.0] * (n - 1))}
    return prof


def schedules(n, q, kap):
    s = np.arange(n + 1, dtype=float)
    return {"G": al.gamma_G(n, kap), "M": al.gamma_M(n, kap / n * 2),
            "a+bs": np.where(s > 0, 0.5 * kap + 0.1 * kap * s, 0.0), "a*sqrt(s)": kap * np.sqrt(s)}


def check_limit():
    for tau in (1 / 16, 1.0):
        for n in range(2, 11):
            rng = np.random.default_rng([al.MASTER, 20, n, int(tau * 16)])
            for wname, w in weight_profiles(n, rng).items():
                if n == 2 and wname == "two-level":
                    w = np.array([2.0, 1.0])
                q = al.limit_quantities(n, tau, w)
                c0, Lb, Pib = q["c0"], q["Lbar"], q["Pibar"]
                capG = max(q["h"][s] - q["Pbot"][s] for s in range(1, n))
                capM = max((q["h"][s] - q["Pbot"][s]) / s for s in range(1, n))
                F0, _ = al.budget_primal(al.limit_game(n, tau), q["pbar"], n)
                dmin = q["d"].min(); m = int(np.sum(np.isclose(q["d"], dmin)))
                if not (Lb / 2 - c0 - 1e-12 <= capG <= Lb / 2 + 1e-12):
                    fails.append(f"T6d G n={n} {wname}")
                if not (-dmin - c0 / m - 1e-12 <= capM <= -dmin + 1e-12):
                    fails.append(f"T6d M n={n} {wname}")
                rows.append(dict(kind="caps", tau=tau, n=n, weights=wname, capG=capG, capM=capM, Lbar_half=Lb / 2,
                                 xbar_minus_pmin=-dmin, c0=c0, m=m, F0=F0))
                for form, cap in (("G", capG), ("M", capM), ("a+bs", None), ("a*sqrt(s)", None)):
                    base = cap if cap is not None and cap > 0 else c0
                    grid = [0.0, 0.05 * c0, 0.25 * c0, c0, 0.5 * base, 0.9 * base, base, 1.3 * base]
                    for kap in grid:
                        s = np.arange(n + 1, dtype=float)
                        g = {"G": al.gamma_G(n, kap), "M": al.gamma_M(n, kap),
                             "a+bs": np.where(s > 0, 0.5 * kap + 0.2 * kap * s, 0.0),
                             "a*sqrt(s)": kap * np.sqrt(s)}[form]
                        g = np.array(g, dtype=float); g[n] = 0.0
                        u = al.limit_game(n, tau, g)
                        a, r = al.budget_primal(u, q["pbar"], n)
                        dv, _ = al.budget_dual(u, q["pbar"], n)
                        f5, targ = al.theorem5_formula(n, tau, w, g)
                        count("T5_games")
                        note("T5_max_primal_dual", abs(a - dv)); note("T5_max_primal_formula", abs(a - f5))
                        if abs(a - dv) > 1e-7 or abs(a - f5) > 1e-7:
                            fails.append(f"T5a {form} tau={tau} n={n} {wname} kap={kap}: {a} {dv} {f5}")
                        capcond = all(g[s] >= q["h"][s] - q["Pbot"][s] - 1e-13 for s in range(1, n))
                        if capcond != (a > 1 - 1e-9):
                            fails.append(f"T5c {form} tau={tau} n={n} {wname} kap={kap}: {a}")
                        if a < F0 - 1e-8:
                            fails.append("monotone")
                        if len(set(np.round(w, 12))) > 1 and form in ("G", "M"):
                            if form == "G":
                                lo = min(1, (F0 * (Lb / 2 + c0) + 2 * kap) / (Lb / 2 + c0 + kap))
                                hi = min(1, (c0 + 2 * kap) / (Lb / 2 + kap))
                            else:
                                S = np.maximum(q["d"] + kap, 0).sum()
                                lo = min(1, F0 + kap * n * (1 - F0) / (S + c0))
                                hi = min(1, (c0 + n * kap) / S)
                            count("T6ab_games")
                            if not (lo - 1e-8 <= a <= hi + 1e-8):
                                fails.append(f"T6ab {form} tau={tau} n={n} {wname} kap={kap}: {lo} {a} {hi}")
                for form in ("G", "M"):
                    for kap in (0.25 * c0, c0, 4 * c0, 0.5 * capG if form == "G" else 0.5 * capM):
                        if kap <= 0:
                            continue
                        s = np.arange(n + 1, dtype=float)
                        g = al.gamma_G(n, kap) if form == "G" else al.gamma_M(n, kap)
                        gf = np.minimum(g, q["h"]); gf[n] = 0.0
                        uf = al.limit_game(n, tau, gf); uu = al.limit_game(n, tau, g)
                        af, _ = al.budget_primal(uf, q["pbar"], n)
                        au, _ = al.budget_primal(uu, q["pbar"], n)
                        Uf = al.single_group_bound(uf, q["pbar"], n)
                        g2 = g.copy(); g2[1] = 0.0
                        a2, _ = al.budget_primal(al.limit_game(n, tau, g2), q["pbar"], n)
                        count("floored_games"); count(f"floored_strictly_below_{form}", int(af < au - 1e-7))
                        note(f"floored_max_shortfall_{form}", au - af)
                        if af > au + 1e-8 or abs(af - Uf) > 1e-7 or abs(af - a2) > 1e-7:
                            fails.append(f"floored {form} tau={tau} n={n} {wname} kap={kap}: {af} {au} {Uf} {a2}")
                if n >= 4:
                    _, t0 = al.theorem5_formula(n, tau, w, np.zeros(n + 1))
                    for kap in (c0, 10 * c0, 1e3):
                        g = np.zeros(n + 1); g[n - 1] = kap
                        u = al.limit_game(n, tau, g)
                        aP, _ = al.budget_primal(u, q["pbar"], n)
                        UP = al.single_group_bound(u, q["pbar"], n)
                        count("formP_games"); count("formP_F_below_U", int(aP < UP - 1e-7))
                        if t0 is not None and 2 <= t0 <= n - 2:
                            count("P10c_cases")
                            if abs(aP - F0) > 1e-7:
                                fails.append(f"P10c tau={tau} n={n} {wname} kap={kap}: {aP} {F0}")


def table():
    tau = 1 / 16
    out = []
    for n in (12, 20, 100, 1000):
        w = np.array([2.0] * (n // 2) + [1.0] * (n // 2))
        q = al.limit_quantities(n, tau, w)
        kap = q["c0"] / 4
        F0, _ = al.theorem5_formula(n, tau, w, np.zeros(n + 1))
        Fk, tb = al.theorem5_formula(n, tau, w, al.gamma_G(n, kap))
        XG = (q["Pibar"] + 2 * kap) / (q["Lbar"] / 2 + kap)
        planned = 2 * (q["Pibar"] + n * kap) / (q["Lbar"] + 2 * kap * (n // 2))
        row = dict(kind="table", n=n, F0=F0, Fk=Fk, XG=XG, planned=planned, binding_t=tb)
        if n == 12:
            a0, _ = al.budget_primal(al.limit_game(n, tau), q["pbar"], n)
            ak, _ = al.budget_primal(al.limit_game(n, tau, al.gamma_G(n, kap)), q["pbar"], n)
            d0, _ = al.budget_dual(al.limit_game(n, tau), q["pbar"], n)
            dk, _ = al.budget_dual(al.limit_game(n, tau, al.gamma_G(n, kap)), q["pbar"], n)
            row.update(F0_primal=a0, Fk_primal=ak, F0_dual=d0, Fk_dual=dk)
            if max(abs(a0 - F0), abs(ak - Fk), abs(d0 - F0), abs(dk - Fk)) > 1e-7:
                fails.append("table n=12 LP against formula")
        out.append(row); rows.append(row)
    return out


def theorem6c():
    out = []
    tau = 1 / 16
    for wname in ("two-level", "uniform", "one-high"):
        for n in (50, 200, 1000, 4000):
            rng = np.random.default_rng([al.MASTER, 30, n])
            w = {"two-level": np.array([2.0] * (n // 2) + [1.0] * (n - n // 2)),
                 "uniform": rng.uniform(1.0, 2.0, size=n),
                 "one-high": np.array([5.0] + [1.0] * (n - 1))}[wname]
            q = al.limit_quantities(n, tau, w)
            capG = max(q["h"][s] - q["Pbot"][s] for s in range(1, n))
            capM = max((q["h"][s] - q["Pbot"][s]) / s for s in range(1, n))
            worst = {}
            for form, cap in (("G", capG), ("M", capM)):
                need = 0.0; ratio_lo, ratio_hi = 9.0, 0.0
                for kap in np.concatenate([[0.0], np.geomspace(1e-4 * q["c0"] / n, 1.5 * cap, 60)]):
                    g = al.gamma_G(n, kap) if form == "G" else al.gamma_M(n, kap)
                    F, _ = al.theorem5_formula(n, tau, w, g)
                    X = (q["Pibar"] + 2 * kap) / (q["Lbar"] / 2 + kap) if form == "G" else \
                        (q["Pibar"] + n * kap) / np.maximum(q["d"] + kap, 0).sum()
                    if F < 1 - 1e-12:
                        need = max(need, n * abs(F / X - 1))
                    elif X < 1:
                        need = max(need, n * (1 / X - 1))
                    ratio_lo = min(ratio_lo, F / min(1, X)); ratio_hi = max(ratio_hi, F / min(1, X))
                worst[form] = dict(C_needed=need, min_ratio=ratio_lo, max_ratio=ratio_hi)
            row = dict(kind="T6c", weights=wname, n=n, MAD=float(np.abs(w / w.mean() - 1).mean()), **{f"{k}_{kk}": vv
                       for k, v in worst.items() for kk, vv in v.items()})
            out.append(row); rows.append(row)
    return out


def main():
    t0 = time.time()
    lemma4(); check_limit(); tb = table(); t6 = theorem6c()
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = dict(failed_checks=len(fails), fails=fails[:40], stats=stats, table=tb, theorem6c=t6,
                seconds=round(time.time() - t0, 1), master_seed=al.MASTER)
    json.dump(summ, open(SUM, "w"), indent=1)
    print(json.dumps(dict(failed=len(fails), fails=fails[:12], stats=stats), indent=1))
    for r in tb: print(r)
    for r in t6: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
