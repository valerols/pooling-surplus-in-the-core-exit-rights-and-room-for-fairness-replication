"""analyze_tightness_sim.py: read-only test of tightness′'s provisional form g(n) = Theta(1/n) on the stored simulation runs.

  python checks/analyze_tightness_sim.py            # seconds; writes results/tightness_sim_test.json, .txt and .png, and
                                              # results/tightness_sim_se.json (repetitions and standard errors)

No solver runs. It reads results/verify_tightness_light_pilot.jsonl (theta 10, 50), verify_tightness_light_core.jsonl
(theta 20 at n = 10, 15, 20; theta 100, 200; n = 10 to 25) and verify_tightness_light_ext.jsonl (theta 400 to 1600; n = 10 to
20). A cell that the core or ext file holds is read from there only ( the theta = 20 cells, 50, 50
and 30 ventures, come from the core file; the pilot's five ventures per cell, which are their first five, serve only
the check that reproduces the stored extension-run fit). Model: equal types,
Gaussian shocks N(0, 1), Gaussian noise sd 0.25 (read from the stored ventures), price gap 1, no storage, i.i.d. needs, F, Pi, L exact per instance.
r = F L / (2 Pi). n = 30 has only a 2-instance pilot at theta = 100, reported but excluded from g(n) (one theta value).

g(n) is the limit of 1 - r as theta -> infinity at fixed n. It is extrapolated with model A, 1 - r = g + b theta^-1/2,
which the extension run preferred out of sample over a power law to zero in every cell
(verify_tightness_light_ext_summary.txt). Variants: (i) theta in {100, 200} at every n; (ii) all theta >= 100; (iii) a
shared b across n = 15, 20, 25 (theta >= 100); robustness: without capped instances (2 Pi >= L), cell medians,
theta >= 200 (n <= 20), without n = 10, leave one n out, without the largest 1 - r per cell.
Test of Theta(1/n): slope of log g against log n (Theta(1/n) means -1), with a 90% bootstrap interval from
resampling instances within each (n, theta) cell. Seed [20261029, variant, replicate] via one generator per variant.
The bootstrap of each variant resamples only the cells that enter its fit, taken in the order of (n, theta), with the
ventures of a cell in the order of their rep. Before that date every variant drew for all cells of
the three files in file order from one seeded stream, so ventures added at sizes that enter no fit (n = 30, 40) moved the
intervals of the fitted sizes in the third digit. The guard "n <= 25" in main() keeps the fitted sizes to n <= 25.
The result files under results/ are written with Unix line endings on every system.
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results"
SEED = 20261029
REPS = 2000


def sig_decimals(se, digits=2):
    """Decimals that print `se` with `digits` significant digits (and the estimate beside it to the same decimal)."""
    import math
    d = digits - 1 - math.floor(math.log10(abs(se)))
    if abs(float(f"{se:.{d}f}")) >= 10.0 ** (digits - d):
        d -= 1
    return max(0, d)


def save(path, text):
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(text)


def load(superseded=False):
    """The stored ventures. A pilot cell that the core or ext file also holds is left out (superseded=False) or, with
    superseded=True, read from the pilot instead of those files (for the reproduction check of the extension fit)."""
    rows = []
    keys = lambda files: {(int(r["n"]), float(r["theta"])) for f in files for r in map(json.loads, open(RES / f))
                          if r.get("ok")}
    later = keys(("verify_tightness_light_core.jsonl", "verify_tightness_light_ext.jsonl")) & keys(("verify_tightness_light_pilot.jsonl",))
    for f in ("verify_tightness_light_pilot.jsonl", "verify_tightness_light_core.jsonl", "verify_tightness_light_ext.jsonl"):
        for r in map(json.loads, open(RES / f)):
            key = (int(r["n"]), float(r["theta"]))
            pilot_cell = f.endswith("pilot.jsonl")
            if key in later and (pilot_cell != superseded):
                continue
            if r.get("ok") and r.get("status", "completed") == "completed":
                rows.append(dict(src=f.split("_")[3].split(".")[0], n=int(r["n"]), theta=float(r["theta"]), rep=int(r["rep"]),
                                 sigma=float(r["sigma"]),
                                 r=float(r["r"]), capped=bool(r["capped"]), pic=float(r["Pi_over_c0T"]),
                                 check=abs(r["r"] - r["F"] * r["L"] / (2 * r["Pi"]))))
    return rows


def cells_of(rows):
    c = {}
    for x in rows:
        c.setdefault((x["n"], x["theta"]), []).append(x)
    return {k: sorted(c[k], key=lambda x: x["rep"]) for k in sorted(c)}


def fit_A(cells, ns, sel, stat="mean", shared=None):
    """Model A per n on the selected cells. Returns {n: (g, b)}. With shared = set of n, b is common to them."""
    out = {}
    def xy(n):
        X, Y = [], []
        for (nn, t), v in cells.items():
            if nn == n and sel(n, t) and len(v):
                y = np.array([1 - x["r"] for x in v])
                if stat == "mean":
                    X += [t ** -0.5] * len(y); Y += list(y)
                else:
                    X.append(t ** -0.5); Y.append(np.median(y))
        return np.array(X), np.array(Y)
    if shared:
        sh = sorted(shared)
        Xs, Ys, cols = [], [], []
        for i, n in enumerate(sh):
            X, Y = xy(n)
            D = np.zeros((len(X), len(sh) + 1)); D[:, i] = 1; D[:, -1] = X
            cols.append(D); Ys.append(Y)
        beta = np.linalg.lstsq(np.vstack(cols), np.concatenate(Ys), rcond=None)[0]
        for i, n in enumerate(sh):
            out[n] = (float(beta[i]), float(beta[-1]))
    for n in ns:
        if shared and n in shared:
            continue
        X, Y = xy(n)
        if len(set(X)) < 2:
            continue
        g, b = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)[0]
        out[n] = (float(g), float(b))
    return out


def slope(gs):
    ns = np.array(sorted(gs)); g = np.array([gs[n] for n in ns])
    if (g <= 0).any() or len(ns) < 2:
        return float("nan")
    return float(np.polyfit(np.log(ns), np.log(g), 1)[0])


def resample(cells, rng):
    return {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in cells.items()}


def variant(cells, ns, sel, part, stat="mean", shared=None):
    cells = {k: v for k, v in cells.items() if k[0] in ns and sel(*k)}
    base = fit_A(cells, ns, sel, stat, shared)
    gs = {n: base[n][0] for n in base}
    rng = np.random.default_rng([SEED, part])
    boot_s, boot_g, bad = [], {n: [] for n in gs}, 0
    for _ in range(REPS):
        f = fit_A(resample(cells, rng), ns, sel, stat, shared)
        gg = {n: f[n][0] for n in f}
        for n in gg:
            boot_g[n].append(gg[n])
        s = slope(gg)
        if np.isnan(s):
            bad += 1
        else:
            boot_s.append(s)
    ci = lambda a: [float(x) for x in np.percentile(a, [5, 95])]
    return dict(g={n: gs[n] for n in sorted(gs)}, b={n: base[n][1] for n in sorted(base)},
                g_ci={n: ci(boot_g[n]) for n in sorted(gs)}, ng={n: n * gs[n] for n in sorted(gs)},
                slope=slope(gs), slope_ci=ci(boot_s), slope_boot_dropped=bad, slope_boot_kept=len(boot_s))


def main():
    rows = load()
    global SIGMA
    sig = sorted({x["sigma"] for x in rows})
    if len(sig) != 1:
        raise SystemExit(f"the stored ventures have more than one noise level: {sig}")
    SIGMA = sig[0]
    out, L = {}, []
    assert max(x["check"] for x in rows) < 1e-9, "stored r differs from F L / (2 Pi)"
    cells = cells_of(rows)
    ns_all = sorted({n for n, _ in cells})
    ns = [n for n in ns_all if n <= 25 and len({t for (nn, t) in cells if nn == n and t >= 100}) >= 2]
    excluded = [n for n in ns_all if n not in ns]
    L += ["Tightness′ simulation test: g(n) = lim over theta of 1 - r, r = F L / (2 Pi). Simulation only, read only.",
          "Model: equal types, Gaussian shocks N(0,1), noise sd 0.25, gap 1, no storage, i.i.d. needs; exact F, Pi, L.",
          "n = 25 has theta = 100, 200 and 400 (400 added 29 Oct). n = 30 has only a 2-instance timing pilot at theta = 100: reported, not fitted.", ""]

    L.append(f"{'n':>3} {'theta':>6} {'src':>6} {'k':>3} {'capped':>6} {'mean 1-r':>9} {'median 1-r':>10}")
    tab = []
    for (n, t) in sorted(cells):
        v = np.array([1 - x["r"] for x in cells[(n, t)]])
        cap = sum(x["capped"] for x in cells[(n, t)])
        src = cells[(n, t)][0]["src"]
        tab.append(dict(n=n, theta=t, src=src, k=len(v), capped=int(cap), mean=float(v.mean()), median=float(np.median(v))))
        L.append(f"{n:3d} {t:6.0f} {src:>6} {len(v):3d} {cap:6d} {v.mean():9.4f} {np.median(v):10.4f}")
    out["cells"] = tab
    L.append("")
    out["excluded_from_g"] = {}
    for n in excluded:
        v = [x for (nn, t), c in cells.items() if nn == n for x in c]
        d = dict(instances=len(v), thetas=sorted({t for (nn, t) in cells if nn == n}),
                 mean_1mr=float(np.mean([1 - x["r"] for x in v])), mean_pi_over_c0T=float(np.mean([x["pic"] for x in v])),
                 reason="reported, excluded from g(n): one theta value")
        out["excluded_from_g"][n] = d
        L.append(f"n = {n}: {d['instances']} instances at theta {d['thetas']}, mean 1 - r {d['mean_1mr']:.4f}, mean "
                 f"Pi/(c0 T) {d['mean_pi_over_c0T']:.4f}; reported, excluded from g({n}): one theta value")
    if excluded:
        L.append("")

    rep = fit_A(cells_of(load(superseded=True)), ns, lambda n, t: t in (20, 50, 100, 200))
    out["reproduce_ext_fit"] = {n: rep[n] for n in rep}
    L.append("Check: model A on theta in {20, 50, 100, 200}, with the pilot's five ventures at theta 20, reproduces the stored extension-run fit "
             "(stored g = 0.2492, 0.1730, 0.1473 at n = 10, 15, 20): "
             + ", ".join(f"n={n}: g={rep[n][0]:.4f}" for n in sorted(rep)))
    L.append("")

    V = {}
    V["(i) theta in {100, 200}"] = variant(cells, ns, lambda n, t: t in (100, 200), 1)
    V["(ii) all theta >= 100"] = variant(cells, ns, lambda n, t: t >= 100, 2)
    V["(iii) shared b for n = 15, 20, 25, theta >= 100"] = variant(cells, ns, lambda n, t: t >= 100, 3,
                                                                    shared={15, 20, 25})
    nocap = cells_of([x for x in rows if not x["capped"]])
    V["(ii) without capped instances"] = variant(nocap, ns, lambda n, t: t >= 100, 4)
    V["(ii) on cell medians"] = variant(cells, ns, lambda n, t: t >= 100, 5, stat="median")
    V["theta >= 200, n <= 20"] = variant(cells, [10, 15, 20], lambda n, t: t >= 200 and n <= 20, 6)
    V["(ii) without n = 10"] = variant(cells, [15, 20, 25], lambda n, t: t >= 100 and n >= 15, 7)
    for i, drop in enumerate(ns):
        V[f"(ii) leave out n = {drop}"] = variant(cells, [n for n in ns if n != drop],
                                                  lambda n, t, d=drop: t >= 100 and n != d, 10 + i)
    trimmed = []
    for k, v in cells.items():
        worst = max(v, key=lambda x: 1 - x["r"])
        trimmed += [x for x in v if x is not worst]
    V["(ii) without the largest 1 - r per cell"] = variant(cells_of(trimmed), ns, lambda n, t: t >= 100, 20)
    out["variants"] = V
    L.append("g(n) by model A, 90% bootstrap interval; n g; slope of log g in log n (Theta(1/n) means -1)")
    for name, d in V.items():
        L.append(f"  {name}:")
        L.append("     " + "   ".join(f"n={n}: g={d['g'][n]:.4f} [{d['g_ci'][n][0]:.4f}, {d['g_ci'][n][1]:.4f}] "
                                      f"ng={d['ng'][n]:.2f}" for n in d["g"]))
        L.append(f"     slope {d['slope']:+.3f} [{d['slope_ci'][0]:+.3f}, {d['slope_ci'][1]:+.3f}]"
                 + (f"  ({d['slope_boot_dropped']} of {REPS} replicates had g <= 0 and were dropped)"
                    if d["slope_boot_dropped"] else ""))
    L.append("")

    L.append("Model-free view: mean 1 - r against n at fixed theta (not g), slope of log mean(1 - r) in log n")
    out["fixed_theta"] = {}
    rng = np.random.default_rng([SEED, 99])
    for t in (100.0, 200.0):
        nn = [n for n in ns if (n, t) in cells]
        m = {n: np.mean([1 - x["r"] for x in cells[(n, t)]]) for n in nn}
        s = slope(m)
        b = []
        for _ in range(REPS):
            mb = {n: np.mean([1 - x["r"] for x in np.array(cells[(n, t)], dtype=object)[rng.integers(0, len(cells[(n, t)]), len(cells[(n, t)]))]]) for n in nn}
            b.append(slope(mb))
        ci = [float(x) for x in np.percentile(b, [5, 95])]
        out["fixed_theta"][t] = dict(mean={n: float(m[n]) for n in nn}, slope=s, slope_ci=ci)
        L.append(f"  theta {t:.0f}: " + ", ".join(f"n={n}: {m[n]:.4f}" for n in nn) + f";  slope {s:+.3f} "
                 f"[{ci[0]:+.3f}, {ci[1]:+.3f}]")
    L.append("")
    L.append("Low-theta cells (the real-data regime, theta about 19 at 30 homes in IDEAL): mean 1 - r at theta 10 and 20:")
    for t in (10.0, 20.0):
        L.append("  theta {0:.0f}: ".format(t) + ", ".join(f"n={n}: {np.mean([1 - x['r'] for x in cells[(n, t)]]):.3f}"
                                                         for n in ns if (n, t) in cells))
    L += ["", f"seed {SEED}; {REPS} bootstrap replicates; read only, no solver runs."]
    save(RES / "tightness_sim_test.json", json.dumps(out, indent=1, default=float))
    save(RES / "tightness_sim_test.txt", "\n".join(L) + "\n")
    print("\n".join(L))

    rr = SIGMA ** 2
    kap = lambda n: 2 / (np.sqrt(1 + rr / (n - 1)) + np.sqrt(1 + rr / n))
    pis, zmax = {}, 0.0
    rngp = np.random.default_rng([SEED, 77])
    L.append("Proved theory in the same runs: E Pi / (c0 T) = kappa_(n-1) (prop:pi-limit(e)), pooled over theta >= 100")
    for n in ns:
        v = np.array([x["pic"] for (nn, t), c in cells.items() if nn == n and t >= 100 for x in c])
        bs = [rngp.choice(v, len(v)).mean() for _ in range(REPS)]
        lo, hi = np.percentile(bs, [5, 95])
        z = (v.mean() - kap(n)) / (v.std(ddof=1) / np.sqrt(len(v)))
        pis[n] = dict(k=int(len(v)), mean=float(v.mean()), ci=[float(lo), float(hi)], kappa=float(kap(n)), z=float(z))
        L.append(f"  n = {n}: {len(v)} ventures, mean Pi/(c0 T) {v.mean():.4f} [{lo:.4f}, {hi:.4f}], kappa_(n-1) "
                 f"{kap(n):.4f}, z {z:+.2f}")
    for (n, t), c in cells.items():
        if t >= 100 and n in ns:
            v = np.array([x["pic"] for x in c])
            zmax = max(zmax, abs(v.mean() - kap(n)) / (v.std(ddof=1) / np.sqrt(len(v))))
    L.append(f"  largest |z| over the {sum(1 for (n, t) in cells if t >= 100 and n in ns)} fitted cells with theta >= 100: {zmax:.2f}")
    out["pi_theory"] = dict(by_n=pis, max_abs_z_cells_theta_ge_100=float(zmax))
    save(RES / "tightness_sim_test.json", json.dumps(out, indent=1, default=float))
    save(RES / "tightness_sim_test.txt", "\n".join(L) + "\n")
    print("\n".join(L[-len(ns) - 2:]))

    sem = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    se_cells = [dict(n=n, theta=t, ventures=len(c), mean_1mr=float(np.mean([1 - x["r"] for x in c])),
                     se_1mr=sem([1 - x["r"] for x in c])) for (n, t), c in cells.items()]
    fit_counts = {n: dict(ventures=sum(len(c) for (nn, t), c in cells.items() if nn == n and t >= 100),
                          cells=sum(1 for (nn, t) in cells if nn == n and t >= 100),
                          thetas=sorted(t for (nn, t) in cells if nn == n and t >= 100)) for n in ns}
    low = {n: next(x for x in se_cells if x["n"] == n and x["theta"] == 20.0) for n in (10, 15, 20)}
    _d2 = V["(ii) all theta >= 100"]
    ng_rec = {n: dict(ng=float(n * _d2["g"][n]), ci90=[float(n * _d2["g_ci"][n][0]), float(n * _d2["g_ci"][n][1])],
                      ventures=fit_counts[n]["ventures"]) for n in ns}
    se_rec = dict(source="analyze_tightness_sim.py on verify_tightness_light_{pilot,core,ext}.jsonl (a cell the core or ext file "
                         "holds is read from there only)", cells=se_cells,
                  g_fit_counts=fit_counts, low_theta_20=low, n_times_g=ng_rec,
                  se_rule="mean: sample standard deviation / sqrt(ventures); g(n): the 90% bootstrap interval of "
                          "tightness_sim_test.json (2,000 replicates, seed [20261029, variant, replicate]); n g(n): n "
                          "times that interval")
    save(RES / "tightness_sim_se.json", json.dumps(se_rec, indent=1, default=float) + "\n")

    word = {10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive"}
    d2 = V["(ii) all theta >= 100"]
    d3 = V["(iii) shared b for n = 15, 20, 25, theta >= 100"]
    f2 = lambda x: f"{x:.2f}".replace("-", "$-$") if x < 0 else f"{x:.2f}"
    M = ["% generated by code/checks/analyze_tightness_sim.py -- do not edit by hand"]
    M.append(f"\\newcommand{{\\rsimnoisesd}}{{{SIGMA:g}}}")
    for n in ns:
        pts = sorted((t, np.mean([1 - x["r"] for x in v])) for (nn, t), v in cells.items() if nn == n and t >= 100)
        M.append(f"\\newcommand{{\\rsimpts{word[n]}}}{{" + " ".join(f"({t ** -0.5:.4f},{m:.4f})" for t, m in pts) + "}")
        g, b = d2["g"][n], d2["b"][n]
        M.append(f"\\newcommand{{\\rsimline{word[n]}}}{{(0,{g:.4f}) (0.1,{g + 0.1 * b:.4f})}}")
        M.append(f"\\newcommand{{\\rsimg{word[n]}}}{{{g:.3f}}}")
        M.append(f"\\newcommand{{\\rsimglo{word[n]}}}{{{d2['g_ci'][n][0]:.3f}}}")
        M.append(f"\\newcommand{{\\rsimghi{word[n]}}}{{{d2['g_ci'][n][1]:.3f}}}")
    M.append("\\newcommand{\\rsimgpts}{" + " ".join(
        f"({n},{d2['g'][n]:.4f}) -= (0,{d2['g'][n] - d2['g_ci'][n][0]:.4f}) += (0,{d2['g_ci'][n][1] - d2['g'][n]:.4f})"
        for n in ns) + "}")
    M.append(f"\\newcommand{{\\rsimref}}{{(10,{d2['g'][10]:.4f}) (25,{d2['g'][10] * 10 / 25:.4f})}}")
    M.append(f"\\newcommand{{\\rsimslope}}{{{f2(d2['slope'])}}}")
    M.append(f"\\newcommand{{\\rsimslopelo}}{{{f2(d2['slope_ci'][0])}}}")
    M.append(f"\\newcommand{{\\rsimslopehi}}{{{f2(d2['slope_ci'][1])}}}")
    M.append(f"\\newcommand{{\\rsimsharedslope}}{{{f2(d3['slope'])}}}")
    M.append(f"\\newcommand{{\\rsimsharedlo}}{{{f2(d3['slope_ci'][0])}}}")
    M.append(f"\\newcommand{{\\rsimsharedhi}}{{{f2(d3['slope_ci'][1])}}}")
    for tag, n in (("low", min(ns, key=lambda n: d2["ng"][n])), ("high", max(ns, key=lambda n: d2["ng"][n]))):
        assert abs(d2["ng"][n] - ng_rec[n]["ng"]) < 1e-12
        M.append(f"\\newcommand{{\\rsimng{tag}}}{{{ng_rec[n]['ng']:.2f}}}")
        M.append(f"\\newcommand{{\\rsimng{tag}lo}}{{{ng_rec[n]['ci90'][0]:.2f}}}")
        M.append(f"\\newcommand{{\\rsimng{tag}hi}}{{{ng_rec[n]['ci90'][1]:.2f}}}")
        M.append(f"\\newcommand{{\\rsimng{tag}n}}{{{n}}}")
        M.append(f"\\newcommand{{\\rsimng{tag}ventures}}{{{ng_rec[n]['ventures']}}}")
    contain = sum(1 for name, d in V.items() if name != "(ii) leave out n = 10" and d["slope_ci"][0] <= -1 <= d["slope_ci"][1])
    M.append(f"\\newcommand{{\\rsimcontain}}{{{contain}}}")
    M.append(f"\\newcommand{{\\rsimvariants}}{{{len(V) - 1}}}")
    lo_se = max(c["se_1mr"] for c in low.values())
    lo_dec = sig_decimals(lo_se)
    M.append(f"\\newcommand{{\\rsimlowtheta}}{{" + f"{min(c['mean_1mr'] for c in low.values()):.{lo_dec}f}" + "}")
    M.append(f"\\newcommand{{\\rsimlowthetahi}}{{" + f"{max(c['mean_1mr'] for c in low.values()):.{lo_dec}f}" + "}")
    M.append(f"\\newcommand{{\\rsimgventuresmin}}{{{min(c['ventures'] for c in fit_counts.values())}}}")
    M.append(f"\\newcommand{{\\rsimgventuresmax}}{{{max(c['ventures'] for c in fit_counts.values())}}}")
    for n in ns:
        M.append(f"\\newcommand{{\\rsimgventures{word[n]}}}{{{fit_counts[n]['ventures']}}}")
    M.append(f"\\newcommand{{\\rsimlowthetareps}}{{{min(c['ventures'] for c in low.values())}}}")
    M.append(f"\\newcommand{{\\rsimlowthetase}}{{{lo_se:.{lo_dec}f}}}")
    M.append("\\newcommand{\\rsimpipts}{" + " ".join(
        f"({n},{pis[n]['mean']:.4f}) -= (0,{pis[n]['mean'] - pis[n]['ci'][0]:.4f}) += (0,{pis[n]['ci'][1] - pis[n]['mean']:.4f})"
        for n in ns) + "}")
    M.append("\\newcommand{\\rsimkappa}{" + " ".join(f"({m},{kap(m):.5f})" for m in range(9, 27)) + "}")
    M.append(f"\\newcommand{{\\rsimpizmax}}{{{zmax:.1f}}}")
    M.append(f"\\newcommand{{\\rsimpicells}}{{{sum(1 for (n, t) in cells if t >= 100 and n in ns)}}}")
    M.append(f"\\newcommand{{\\rsimpimin}}{{{min(p['mean'] for p in pis.values()):.3f}}}")
    M.append(f"\\newcommand{{\\rsimpimax}}{{{max(p['mean'] for p in pis.values()):.3f}}}")
    (RES.parent / "theory" / "tightsim-data.tex").write_text("\n".join(M) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cols = {10: "#1f77b4", 15: "#ff7f0e", 20: "#2ca02c", 25: "#d62728"}
    d2 = V["(ii) all theta >= 100"]
    for n in ns:
        pts = sorted((t, np.mean([1 - x["r"] for x in v])) for (nn, t), v in cells.items() if nn == n)
        ax[0].plot([t ** -0.5 for t, _ in pts], [m for _, m in pts], "o", color=cols[n], label=f"n = {n}")
        g, b = d2["g"][n], d2["b"][n]
        xs = np.linspace(0, 0.1, 50)
        ax[0].plot(xs, g + b * xs, "-", color=cols[n], lw=1)
    ax[0].set_xlabel(r"$\theta^{-1/2}$"); ax[0].set_ylabel(r"mean $1-r$")
    ax[0].set_title(r"(a) $1-r$ against $\theta^{-1/2}$; lines: model A on $\theta\geq100$, intercept $= g(n)$",
                    fontsize=9)
    ax[0].set_xlim(0, 0.33); ax[0].legend(fontsize=8)
    for name, mk in (("(ii) all theta >= 100", "o"), ("(iii) shared b for n = 15, 20, 25, theta >= 100", "s"),
                     ("(i) theta in {100, 200}", "^")):
        d = V[name]; nn = np.array(sorted(d["g"])); g = np.array([d["g"][n] for n in nn])
        lo = np.array([d["g_ci"][n][0] for n in nn]); hi = np.array([d["g_ci"][n][1] for n in nn])
        ax[1].errorbar(nn * (1 + 0.01 * "o^s".index(mk)), g, yerr=[g - np.maximum(lo, 1e-3), hi - g], fmt=mk,
                       capsize=3, label=f"{name}: slope {d['slope']:+.2f} [{d['slope_ci'][0]:+.2f}, {d['slope_ci'][1]:+.2f}]")
    ref = np.array([10, 25]); g10 = V["(ii) all theta >= 100"]["g"][10]
    ax[1].plot(ref, g10 * 10 / ref, "k--", lw=1, label="slope -1 (Theta(1/n)) through n = 10")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xticks([10, 15, 20, 25]); ax[1].set_xticklabels(["10", "15", "20", "25"])
    ax[1].set_xlabel("n"); ax[1].set_ylabel("g(n), 90% bootstrap interval")
    ax[1].set_title("(b) g(n) on log scales", fontsize=9); ax[1].legend(fontsize=6.5)
    nn = np.array(ns); pm = np.array([pis[n]["mean"] for n in ns])
    ax[2].errorbar(nn, pm, yerr=[pm - np.array([pis[n]["ci"][0] for n in ns]), np.array([pis[n]["ci"][1] for n in ns]) - pm],
                   fmt="o", capsize=3, label=r"simulation, $\theta\geq100$ (90% bootstrap interval)")
    xs = np.arange(9, 27)
    ax[2].plot(xs, [kap(m) for m in xs], "k-", lw=1, label=r"theory: $\kappa_{n-1}$ (proved)")
    ax[2].set_ylim(0.9, 1.1); ax[2].set_xlabel("n"); ax[2].set_ylabel(r"mean $\Pi/(c_0T)$")
    ax[2].set_title(r"(c) pivotal surplus against its exact mean $c_0\kappa_{n-1}$", fontsize=9); ax[2].legend(fontsize=7)
    fig.suptitle("Tightness′ simulation test (stored runs, read only; no n = 30 run exists)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "tightness_sim_test.png", dpi=130)


if __name__ == "__main__":
    main()
