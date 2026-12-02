r"""approach_direct_test.py: the pre-registered comparison C4 of the study, Theorem 1 tested directly where T can be made large.

The plan, the statistics, the tolerances and the decision rules are fixed in
paper1a/results/fixed-n-approach/PREREGISTRATION.md, with its Amendment 1. Both were committed before this script
was first run at registered parameters. A simulation: it
can be consistent or inconsistent with Theorem 1 and proves nothing.

Setting: z_it = a_t + eps_it, shocks N(0, 1), noises N(0, tau), price gap one, no storage, n = 4, 5, 6 members, needs
weights two for k members and one for the others, every k = 0..n, T = 10^4, 10^5, 10^6 markets, with 2,000, 1,000
and 400 ventures per (n, T). One set of markets serves every k of a venture (common random numbers across k,
independent across ventures, n and T). Per venture and k, exact: the values of all 2^n groups, the market split, the
budget F by the linear program over all groups (lib.game_small.needs_budget, HiGHS), L, Pi and r = F L / (2 Pi).
Three arms:
    --arm main    tau = 1/16, the noise of the stored simulations (the arm first registered); stream tags 5, 6, 10
    --arm tau1    tau = 1 (added by Amendment 1, before any registered run); stream tags 8, 9, 11
    --arm long    tau = 1/16 with T = 10^7 and 10^8, 400 ventures each (Amendment 2; a run for a desktop computer, about one
                  to two hours on 24 cores); stream tags 12, 6, 10. This arm is resumable: every finished chunk of 10
                  ventures is appended to direct_test_long_chunks.jsonl, and a restart skips the chunks that are there.

Prediction (Theorem 1): sqrt(T)(r - r_inf) is asymptotically normal with mean zero and standard deviation sigma_r for
a regular profile, and for k = 0 and k = n it converges to sum_i |e_i(G)| / (2 Pi_bar), with mean
n s_n / (sqrt(2 pi) Pi_bar). sigma_r, sigma_F and the law for equal weights come from approach_common.predicted_law (Monte
Carlo, 10^6 markets, seed [20261116, 6 or 9, n, k]).

Separation (Amendment 1): kappa(n, k, T) = sqrt(T / T_1), where T_1 is the largest (sd / gap)^2 over the competitors of
the binding constraint at the limit game: the best other minimal balanced collection (a linear program over all
collections), every two-group cut, and the bound F <= 1; or, when F_inf = 1, every proper group's room under its
target (approach_common.separation_profile with all_collections, 2 x 10^5 markets, seed [20261116, 10 or 11, n, k]). A cell
is "separated" when kappa >= 4.

Two verdicts are computed at T = 10^6. The original one applies the first registered rule to every cell. The amended
one applies it to separated cells, and applies the one-sided check of Proposition 3 to the others.

Seeds of the ventures: default_rng([20261116, 5 or 8, n, T, chunk]) for one chunk of 50 ventures.
Output: paper1a/results/fixed-n-approach/direct_test_<arm>.json, .txt and _ventures.jsonl (one line per venture
and k).
Run from the repository root:  python paper1a/code/checks/approach_direct_test.py --arm main [workers]
                               python paper1a/code/checks/approach_direct_test.py --arm tau1 [workers]
Each run takes about 8 minutes on 4 cores. A debugging mode, --test DIR, uses tau = 1/4 and few ventures and writes
to DIR, outside the record folder.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import approach_common as c
import numpy as np

from lib import game_small as gs

ARMS = {"main": dict(tau=1.0 / 16, tag_sim=5, tag_pred=6, tag_sep=10),
        "tau1": dict(tau=1.0, tag_sim=8, tag_pred=9, tag_sep=11),
        "long": dict(tau=1.0 / 16, tag_sim=12, tag_pred=6, tag_sep=10, reps={10 ** 7: 400, 10 ** 8: 400}, chunk=10,
                     resumable=True)}
N_GRID = (4, 5, 6)
REPS = {10 ** 4: 2000, 10 ** 5: 1000, 10 ** 6: 400}
CHUNK = 50
PRED_MARKETS = 1000000
SEP_MARKETS = 200000
Z_MAX, SD_LOW, SD_HIGH = 3.5, 0.88, 1.12
KAPPA_MIN = 4.0


def run_chunk(args):
    n, T, chunk, reps, tau, tag = args
    st = gs.Setup(n)
    member = st.member
    rng = np.random.default_rng([c.MASTER, tag, n, T, chunk])
    F = np.empty((reps, n + 1))
    r = np.empty((reps, n + 1))
    pi_zero = 0
    for j in range(reps):
        v, x = c.sim_means(rng, n, T, tau, member)
        for k in range(n + 1):
            w = np.array([2.0] * k + [1.0] * (n - k))
            Fk, L, Pi, rk = c.ratio_from_means(st, v, x, w)
            if rk is None:
                pi_zero += 1
                rk = 0.0
            F[j, k] = Fk
            r[j, k] = rk
    return dict(n=n, T=T, chunk=chunk, F=F, r=r, pi_zero=pi_zero)


def main():
    argv = sys.argv[1:]
    test_dir = None
    if "--test" in argv:
        test_dir = Path(argv[argv.index("--test") + 1])
        arm = dict(tau=0.25, tag_sim=95, tag_pred=96, tag_sep=97)
        arm_name = "test"
        reps = {10 ** 3: 100, 10 ** 4: 100}
    else:
        arm_name = argv[argv.index("--arm") + 1]
        arm = ARMS[arm_name]
        reps = arm.get("reps", REPS)
    rest = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in ("--arm", "--test"))]
    workers = int(rest[0]) if rest else 4
    tau = arm["tau"]
    outdir = test_dir if test_dir is not None else c.RECORD
    sw = c.Stopwatch()
    chunk = arm.get("chunk", CHUNK)
    jobs = []
    for n in N_GRID:
        for T, R in reps.items():
            for ch in range(0, R, chunk):
                jobs.append((n, T, ch // chunk, min(chunk, R - ch), tau, arm["tag_sim"]))
    jobs.sort(key=lambda a: -a[1] * (2 ** a[0]))
    res = []
    chunk_file = outdir / f"direct_test_{arm_name}_chunks.jsonl" if arm.get("resumable") else None
    if chunk_file is not None and chunk_file.exists():
        for line in open(chunk_file, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                d["F"], d["r"] = np.array(d["F"]), np.array(d["r"])
                res.append(d)
        have = {(d["n"], d["T"], d["chunk"]) for d in res}
        jobs = [j for j in jobs if (j[0], j[1], j[2]) not in have]
        print(f"resuming: {len(have)} chunks on disk, {len(jobs)} to run", flush=True)
    with mp.Pool(workers) as pool:
        for d in pool.imap_unordered(run_chunk, jobs, chunksize=1):
            res.append(d)
            if chunk_file is not None:
                with open(chunk_file, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(dict(n=d["n"], T=d["T"], chunk=d["chunk"], F=d["F"].tolist(), r=d["r"].tolist(),
                                            pi_zero=d["pi_zero"])) + "\n")
    res.sort(key=lambda d: (d["n"], d["T"], d["chunk"]))
    Tmax, Tmin = max(reps), min(reps)
    cells, aggregate, lines_jsonl = [], [], []
    preds, seps = {}, {}
    for n in N_GRID:
        g_n = 0.0
        for k in range(n + 1):
            cs = c.limit_case([2.0] * k + [1.0] * (n - k), tau)
            pr = c.predicted_law(cs, PRED_MARKETS, [c.MASTER, arm["tag_pred"], n, k])
            pr.update(n=n, k=k, F_inf=cs["F_inf"], r_inf=cs["r_inf"])
            preds[(n, k)] = pr
            sp = c.separation_profile(n, k, tau, SEP_MARKETS, [c.MASTER, arm["tag_sep"], n, k], all_collections=True)
            seps[(n, k)] = sp
            g_n += math.comb(n, k) * 0.5 ** n * (1.0 - cs["r_inf"])
        b_exact = 2.0 ** (1 - n) * c.b_equal_weights(n, tau)
        for T in reps:
            F = np.vstack([d["F"] for d in res if d["n"] == n and d["T"] == T])
            r = np.vstack([d["r"] for d in res if d["n"] == n and d["T"] == T])
            pz = sum(d["pi_zero"] for d in res if d["n"] == n and d["T"] == T)
            R = F.shape[0]
            for j in range(R):
                for k in range(n + 1):
                    lines_jsonl.append(json.dumps(dict(n=n, T=T, k=k, venture=j, tau=tau,
                                                       seed=[c.MASTER, arm["tag_sim"], n, T, j // chunk],
                                                       F=float(F[j, k]), r=float(r[j, k]))))
            wts = np.array([math.comb(n, k) * 0.5 ** n for k in range(n + 1)])
            agg = (1.0 - r) @ wts
            aggregate.append(dict(n=n, T=T, ventures=R, mean_one_minus_r=float(agg.mean()),
                                  se=float(agg.std(ddof=1) / math.sqrt(R)), g=g_n, b=b_exact,
                                  first_order=g_n + b_exact / math.sqrt(T),
                                  sqrtT_times_excess=float(math.sqrt(T) * (agg.mean() - g_n)),
                                  se_sqrtT_times_excess=float(math.sqrt(T) * agg.std(ddof=1) / math.sqrt(R)),
                                  ventures_with_Pi_zero=pz))
            for k in range(n + 1):
                pr = preds[(n, k)]
                dr = math.sqrt(T) * (r[:, k] - pr["r_inf"])
                dF = math.sqrt(T) * (F[:, k] - pr["F_inf"])
                se_r = float(dr.std(ddof=1) / math.sqrt(R))
                se_F = float(dF.std(ddof=1) / math.sqrt(R))
                kappa = c.separation_index(T, seps[(n, k)]["T_1"])
                cell = dict(n=n, k=k, T=T, ventures=R, regime=pr["regime"], F_inf=pr["F_inf"], r_inf=pr["r_inf"],
                            kappa=kappa, separated=bool(kappa >= KAPPA_MIN),
                            pred_mean_r=pr["mean_r"], pred_sd_r=pr["sd_r"], pred_mean_F=pr["mean_F"],
                            pred_sd_F=pr["sd_F"], mean_r=float(dr.mean()), se_r=se_r, sd_r=float(dr.std(ddof=1)),
                            mean_F=float(dF.mean()), se_F=se_F, sd_F=float(dF.std(ddof=1)),
                            share_F_below_F_inf=float((F[:, k] < pr["F_inf"] - 1e-7).mean()))
                cell["z_r"] = (cell["mean_r"] - pr["mean_r"]) / se_r
                cell["sd_ratio_r"] = cell["sd_r"] / pr["sd_r"]
                cell["bias_r_in_sd"] = (cell["mean_r"] - pr["mean_r"]) / pr["sd_r"]
                if pr["sd_F"] > 0:
                    cell["z_F"] = (cell["mean_F"] - pr["mean_F"]) / se_F if se_F > 0 else 0.0
                    cell["sd_ratio_F"] = cell["sd_F"] / pr["sd_F"]
                    cell["bias_F_in_sd"] = (cell["mean_F"] - pr["mean_F"]) / pr["sd_F"]
                else:
                    cell["z_F"] = cell["sd_ratio_F"] = cell["bias_F_in_sd"] = None
                ok_r = abs(cell["z_r"]) <= Z_MAX and SD_LOW <= cell["sd_ratio_r"] <= SD_HIGH
                ok_F = True if cell["z_F"] is None else (abs(cell["z_F"]) <= Z_MAX and SD_LOW <= cell["sd_ratio_F"] <= SD_HIGH)
                cell["pass_r"], cell["pass_F"] = bool(ok_r), bool(ok_F)
                cell["one_sided_ok"] = bool(cell["mean_r"] - pr["mean_r"] <= Z_MAX * se_r and cell["mean_F"] <= Z_MAX * se_F + 1e-12)
                cells.append(cell)
    verdicts = []
    for n in N_GRID:
        for k in range(n + 1):
            big = next(x for x in cells if x["n"] == n and x["k"] == k and x["T"] == Tmax)
            small = next(x for x in cells if x["n"] == n and x["k"] == k and x["T"] == Tmin)
            if big["pass_r"] and big["pass_F"]:
                orig = "pass"
            else:
                shrink_r = abs(big["bias_r_in_sd"]) <= 0.5 * abs(small["bias_r_in_sd"]) or big["pass_r"]
                shrink_F = (big["pass_F"] or big["bias_F_in_sd"] is None
                            or abs(big["bias_F_in_sd"]) <= 0.5 * abs(small["bias_F_in_sd"]))
                orig = "regime not reached, direction consistent" if (shrink_r and shrink_F) else "inconsistent"
            if big["separated"]:
                amended = "separated: pass" if (big["pass_r"] and big["pass_F"]) else "separated: inconsistent"
            else:
                amended = ("not separated: one-sided check passed" if big["one_sided_ok"]
                           else "not separated: one-sided check failed")
            verdicts.append(dict(n=n, k=k, regime=big["regime"], kappa_at_Tmax=big["kappa"], original=orig,
                                 amended=amended))
    kinds = {v["original"] for v in verdicts}
    overall_orig = ("consistent with Theorem 1" if kinds == {"pass"} else
                    "inconsistent with Theorem 1 in at least one cell" if "inconsistent" in kinds else
                    "consistent in direction, first-order regime not reached in every cell")
    bad = [v for v in verdicts if v["amended"] in ("separated: inconsistent", "not separated: one-sided check failed")]
    n_sep = sum(1 for v in verdicts if v["amended"].startswith("separated"))
    overall_amended = (f"consistent: all {n_sep} separated cells pass and all {len(verdicts) - n_sep} others pass the "
                       f"one-sided check" if not bad else f"inconsistent in {len(bad)} of {len(verdicts)} cells")
    out = dict(script="approach_direct_test.py", arm=arm_name, master_seed=c.MASTER, preregistration="PREREGISTRATION.md",
               tau=tau, reps={str(k): v for k, v in reps.items()}, predictions=[preds[key] for key in sorted(preds)],
               separation=[seps[key] for key in sorted(seps)], cells=cells, verdicts=verdicts,
               overall_original_rule=overall_orig, overall_amended_rule=overall_amended,
               aggregate_over_uniform_law=aggregate, timing=sw.done(), versions=c.versions(), git_commit=c.git_commit())
    c.write_json(outdir / f"direct_test_{arm_name}.json", out)
    with open(outdir / f"direct_test_{arm_name}_ventures.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines_jsonl) + "\n")
    L = ["approach_direct_test.py. Pre-registered comparison C4 with Amendment 1 (PREREGISTRATION.md). A simulation, not a proof.",
         f"arm {arm_name}, tau = {tau}", "",
         "  n | k | regime | T | ventures | kappa | r: mean of sqrt(T)(r - r_inf) (se) [predicted] | sd [predicted] | z | sd ratio | "
         "F: mean (se) | sd [predicted] | z | sd ratio | share F < F_inf | pass r | pass F | one-sided"]
    for x in cells:
        fz = "n/a" if x["z_F"] is None else f"{x['z_F']:+.1f}"
        fs = "n/a" if x["sd_ratio_F"] is None else f"{x['sd_ratio_F']:.3f}"
        L.append(f"  {x['n']} | {x['k']} | {x['regime']} | {x['T']} | {x['ventures']} | {x['kappa']:.2f} | "
                 f"{x['mean_r']:+.4f} ({x['se_r']:.4f}) [{x['pred_mean_r']:+.4f}] | {x['sd_r']:.4f} [{x['pred_sd_r']:.4f}] | "
                 f"{x['z_r']:+.1f} | {x['sd_ratio_r']:.3f} | {x['mean_F']:+.4f} ({x['se_F']:.4f}) | {x['sd_F']:.4f} "
                 f"[{x['pred_sd_F']:.4f}] | {fz} | {fs} | {x['share_F_below_F_inf']:.3f} | {x['pass_r']} | {x['pass_F']} | "
                 f"{x['one_sided_ok']}")
    L += ["", "Nearest competitor of the binding constraint at the limit game, per profile:"]
    for (n, k), sp in sorted(seps.items()):
        t = sp["nearest"][0] if sp["nearest"] else None
        if t is None:
            continue
        what = ("collection " + str(t["support"]) if t.get("collection") else "the bound F <= 1" if t.get("cap")
                else f"{'group' if sp['capped'] else 'cut'} of type ({t['j']}, {t['l']})")
        L.append(f"  n = {n}, k = {k}: F_inf = {sp['F_inf']:.4f}, gap {t['gap']:.3e}, sd {t['sd']:.4f}, T_1 = {t['T_1']:.3e}: {what}")
    L += ["", f"Decision at T = {Tmax}. Original rule: |z| <= {Z_MAX} and sd ratio in [{SD_LOW}, {SD_HIGH}] in every cell. "
          f"Amended rule: the same for cells with kappa >= {KAPPA_MIN}, the one-sided check for the others."]
    for v in verdicts:
        L.append(f"  n = {v['n']}, k = {v['k']} ({v['regime']}, kappa {v['kappa_at_Tmax']:.2f}): original rule: {v['original']}; "
                 f"amended rule: {v['amended']}")
    L += [f"Overall, original rule: {overall_orig}.", f"Overall, amended rule: {overall_amended}.", "",
          "Mean of 1 - r under weights uniform on {1, 2} (weights C(n,k) 2^-n over k), against g(n) + b(n) T^(-1/2):",
          "  n | T | mean 1 - r (se) | g(n) | b(n) | g + b/sqrt(T) | sqrt(T) (mean - g) (se)"]
    for a in aggregate:
        L.append(f"  {a['n']} | {a['T']} | {a['mean_one_minus_r']:.5f} ({a['se']:.5f}) | {a['g']:.5f} | {a['b']:+.4f} | "
                 f"{a['first_order']:.5f} | {a['sqrtT_times_excess']:+.3f} ({a['se_sqrtT_times_excess']:.3f})")
    L += ["", f"Runtime {out['timing']['seconds']} s."]
    (outdir / f"direct_test_{arm_name}.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
