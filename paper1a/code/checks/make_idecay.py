r"""Double-counting decay figure of Appendix F.7 (Panel A): |I^-|/Pi against theta, one curve per n.

I^- = sum_{i in N-} M_i - M(N-), with M_i = V - v(N \ {i}) and M(Q) = V - v(N \ Q) (manuscript convention; here V is
the value without the community asset, game.V0). N+ = {i : p_i > x*_i}, the side the needs target favours over the
market split, N- its complement. Proposition 45 (prop:anchor-slack) bounds |I^-|/Pi by an explicit term of order
theta^{-1/2} + 1/t on its event.

Inputs: the committed r13 light records (results/verify_tightness_light_core.jsonl and verify_tightness_light_ext.jsonl), read from
git at a pinned commit, not from the working tree. Every venture is regenerated with sims/verify_tightness_light.draw and
checked against its stored V, Pi, L, market split and target (relative error <= 1e-9 of V). No solver is called.
Cells: n = 10, 15, 20 and theta = 100, 200, 400, 800, 1600 (n = 20: up to 800). The five-record cells theta = 10, 20,
50 are excluded.

Outputs: results/idecay/idecay.jsonl (one row per venture), results/idecay/summary.json, theory/idecay-data.tex
(pgfplots coordinates), and the record files of results/idecay/ (run_manifest.json, environment.json,
data_provenance.json, run_log.md). Deterministic: the instances are seeded as in the r13 runs, and the bootstrap uses the
fixed seed [20261105, n, theta] (cell intervals) and [20261105, n] (slopes), 2000 resamples.

Usage (from Research/paper1a/code):  python checks/make_idecay.py [--commit HEAD]
"""
import argparse, datetime, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parents[1]
PAPER = CODE.parent
REPO = PAPER.parent
OUT = PAPER / "results" / "idecay"
TEX = PAPER / "theory" / "idecay-data.tex"
SOURCES = ["paper1a/results/verify_tightness_light_core.jsonl", "paper1a/results/verify_tightness_light_ext.jsonl"]
NS = (10, 15, 20)
THETAS = (100, 200, 400, 800, 1600)
TOL_VAL = 1e-9
BOOT_SEED, BOOT_REPS = 20261105, 2000
REF_N, REF_THETA = 20, 100
NAMES = {10: "Ten", 15: "Fifteen", 20: "Twenty"}
OFFSET = {10: 0.92, 15: 1.0, 20: 1.08}
sys.path[:0] = [str(CODE), str(CODE / "sims")]


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def git_bytes(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True).stdout


def boot_ci(v, rng):
    v = np.asarray(v)
    meds = np.median(v[rng.integers(0, len(v), (BOOT_REPS, len(v)))], axis=1)
    return float(np.quantile(meds, 0.05)), float(np.quantile(meds, 0.95))


def slope_boot(cells, rng):
    """OLS slope of log median on log theta over the cells of one n; bootstrap over ventures within cells."""
    ths = sorted(cells)
    lx = np.log(ths)
    fit = lambda meds: float(np.polyfit(lx, np.log(meds), 1)[0])
    s = fit([np.median(cells[t]) for t in ths])
    bs = [fit([np.median(np.asarray(cells[t])[rng.integers(0, len(cells[t]), len(cells[t]))]) for t in ths])
          for _ in range(BOOT_REPS)]
    return s, float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="HEAD", help="commit whose records are read (default HEAD)")
    a = ap.parse_args()
    from verify_tightness_light import draw
    from nbcore import Game
    try:
        commit = git("rev-parse", a.commit).strip()
    except (subprocess.CalledProcessError, OSError):
        commit = None
    start, t0 = utc(), time.perf_counter()
    script_sha = sha(Path(__file__).read_bytes())
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out = OUT / "idecay.jsonl"
    rows_before = sum(1 for _ in open(rows_out)) if rows_out.exists() else 0
    inputs, rows, max_err = {}, [], 0.0
    for src in SOURCES:
        blob = git_bytes("show", f"{commit}:{src}") if commit else (REPO / src).read_bytes()
        inputs[src] = dict(sha256=sha(blob), bytes=len(blob), rows=sum(1 for l in blob.decode().splitlines() if l.strip()),
                           blob=git("rev-parse", f"{commit}:{src}").strip() if commit
                           else hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest())
        for line in blob.decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("ok") or r.get("status", "completed") != "completed":
                continue
            if r["n"] not in NS or r["theta"] not in THETAS:
                continue
            Z, w, T = draw(r["n"], r["theta"], r["rep"])
            game = Game(Z, g=1.0)
            xs, V, Pi = game.market_split(), game.V, game.pivotal_surplus()
            p = V * np.array(r["weights"]) / np.sum(r["weights"])
            L = float(np.abs(p - xs).sum())
            err = max(abs(V - r["V"]), abs(Pi - r["Pi"]), abs(L - r["L"]), float(np.abs(xs - np.array(r["market"])).max()),
                      float(np.abs(p - np.array(r["target"])).max())) / max(1.0, abs(r["V"]))
            if err > TOL_VAL or game.T != r["T_trade"]:
                raise RuntimeError(f"validation failed n={r['n']} theta={r['theta']} rep={r['rep']}: {err:.3e}")
            max_err = max(max_err, err)
            M = game.marginal_contributions()
            fav = (p - xs) > 1e-9 * V
            M_dis = game.V0 - game.value(fav)
            I_minus = float(M[~fav].sum() - M_dis)
            rows.append(dict(source_file=src, n=r["n"], theta=r["theta"], rep=r["rep"], seed=r["seed"], n_fav=int(fav.sum()),
                             I_minus_over_Pi=I_minus / Pi, abs_I_minus_over_Pi=abs(I_minus) / Pi, Pi=Pi, V=V,
                             validation_rel_error=err))
    rows.sort(key=lambda x: (x["n"], x["theta"], x["rep"]))
    with open(rows_out, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")

    cells = {}
    for x in rows:
        cells.setdefault((x["n"], x["theta"]), []).append(x["abs_I_minus_over_Pi"])
    summ = dict(cells=[], slopes={})
    for (n, th), v in sorted(cells.items()):
        lo, hi = boot_ci(v, np.random.default_rng([BOOT_SEED, n, th]))
        summ["cells"].append(dict(n=n, theta=th, records=len(v), median=float(np.median(v)), ci90=[lo, hi],
                                  share_negative=float(np.mean([x["I_minus_over_Pi"] < 0 for x in rows if (x["n"], x["theta"]) == (n, th)])),
                                  order_term=th ** -0.5 + 1 / n))
    for n in NS:
        s, lo, hi = slope_boot({th: v for (m, th), v in cells.items() if m == n}, np.random.default_rng([BOOT_SEED, n]))
        summ["slopes"][str(n)] = dict(slope=s, ci90=[lo, hi])
    ref_med = float(np.median(cells[(REF_N, REF_THETA)]))
    summ["reference"] = dict(slope=-0.5, through=dict(n=REF_N, theta=REF_THETA, median=ref_med))
    summ["max_validation_rel_error"] = max_err
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")

    M_ = ["% generated by code/checks/make_idecay.py -- do not edit by hand"]
    for n in NS:
        pts = " ".join(f"({c['theta'] * OFFSET[n]:.1f},{c['median']:.5f}) -= (0,{c['median'] - c['ci90'][0]:.5f}) += (0,{c['ci90'][1] - c['median']:.5f})"
                       for c in summ["cells"] if c["n"] == n)
        M_.append(f"\\newcommand{{\\idecay{NAMES[n]}}}{{{pts}}}")
        sl = summ["slopes"][str(n)]
        M_.append(f"\\newcommand{{\\idecayslope{NAMES[n]}}}{{${sl['slope']:.2f}$ (90\\% interval ${sl['ci90'][0]:.2f}$ to ${sl['ci90'][1]:.2f}$)}}")
    o = OFFSET[REF_N]
    M_.append(f"\\newcommand{{\\idecayref}}{{({REF_THETA * o:.1f},{ref_med:.5f}) ({1600 * o:.1f},{ref_med * (1600 / REF_THETA) ** -0.5:.5f})}}")
    nrec = {n: sum(c["records"] for c in summ["cells"] if c["n"] == n) for n in NS}
    M_.append(f"\\newcommand{{\\idecayrecords}}{{{sum(nrec.values())}}}")
    M_.append(f"\\newcommand{{\\idecaymincell}}{{{min(c['records'] for c in summ['cells'])}}}")
    M_.append(f"\\newcommand{{\\idecaymaxcell}}{{{max(c['records'] for c in summ['cells'])}}}")
    TEX.write_text("\n".join(M_) + "\n")

    dirty = [l[3:] for l in git("status", "--porcelain").splitlines()] if commit else []
    import numpy, scipy
    env = dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__, platform=platform.platform(),
               machine=platform.machine(), cpu_count=os.cpu_count(), threads=1, solver=None,
               note="No solver: values from closed forms (nbcore.Game.value, marginal_contributions, pivotal_surplus).")
    (OUT / "environment.json").write_text(json.dumps(env, indent=1) + "\n")
    prov = dict(commit=commit, inputs=inputs, generator="paper1a/code/sims/verify_tightness_light.py (draw), paper1a/code/nbcore.py (Game)",
                generator_sha256={p: sha((REPO / p).read_bytes()) for p in ["paper1a/code/sims/verify_tightness_light.py", "paper1a/code/nbcore.py"]},
                selection=dict(n=list(NS), theta=list(THETAS), status="ok and completed", excluded="theta = 10, 20, 50 (five records per cell)"),
                validation=f"each venture regenerated and checked against stored V, Pi, L, x*, p: max relative error {max_err:.2e}")
    (OUT / "data_provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    outputs = {str(p.relative_to(REPO)): sha(p.read_bytes()) for p in [rows_out, OUT / "summary.json", TEX]}
    end, dur = utc(), time.perf_counter() - t0
    man_path = OUT / "run_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else []
    man.append(dict(run_id=start.replace(":", "").replace("-", ""), start_utc=start, end_utc=end, duration_seconds=round(dur, 2),
                    command="python checks/make_idecay.py" + ("" if a.commit == "HEAD" else f" --commit {a.commit}"),
                    cwd="Research/paper1a/code", exit_status=0, rows_before=rows_before, rows_after=len(rows),
                    inputs_sha256={k: v["sha256"] for k, v in inputs.items()}, outputs_sha256=outputs, script_sha256=script_sha,
                    solver=None, threads=1, git_commit=commit, git_dirty=dirty, seed=None,
                    bootstrap_seed=[BOOT_SEED, "n", "theta"], deterministic=True, resumable=False))
    man_path.write_text(json.dumps(man, indent=1) + "\n")
    log = OUT / "run_log.md"
    head = "# Run log: double-counting decay (|I^-|/Pi)\n\n" if not log.exists() else ""
    at = commit[:12] if commit else "the files (no git checkout)"
    with open(log, "a") as f:
        f.write(head + f"- {start} to {end} ({dur:.1f} s): `python checks/make_idecay.py`, inputs at {at}, "
                f"{len(rows)} ventures, max validation error {max_err:.2e}, exit 0. Slopes: "
                + ", ".join(f"n = {n}: {summ['slopes'][str(n)]['slope']:.3f} [{summ['slopes'][str(n)]['ci90'][0]:.3f}, {summ['slopes'][str(n)]['ci90'][1]:.3f}]" for n in NS)
                + ".\n")
    print(json.dumps(dict(rows=len(rows), max_err=max_err, slopes=summ["slopes"], seconds=round(dur, 1)), indent=1))


if __name__ == "__main__":
    main()
