r"""repro.py: reproducibility records of the study of paper1a/results/many-levels/.

  python repro.py run explore|prereg0|prereg1|followup  runs that part from paper1a/code and records the run
  python repro.py record MODE START_UTC END_UTC EXIT   records a run that was started by hand
  python repro.py verdict      -> verdict.json and verdict.txt: the rule P1 to P3 of PREREGISTRATION.md, every cell
  python repro.py checkg       -> check_G.txt: the inequality of Proposition G in every saved cell
  python repro.py env          -> environment.json
  python repro.py provenance   -> data_provenance.json
Run from this folder. Nothing is random. The field "seconds" differs between runs, so the SHA-256 of a .jsonl file is
not expected to repeat, while verdict.json is, up to solver tolerances."""
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ROOT = PAPER.parent
CODE = PAPER / "code"
SCRIPTS = ["checks/levels_common.py", "checks/levels_explore.py", "checks/levels_prereg.py", "checks/levels_followup.py",
           "checks/welfare_common.py"]
PARTS = {
    "explore": (["checks/levels_explore.py"], ["explore.jsonl", "explore.txt"]),
    "prereg0": (["checks/levels_prereg.py", "0"], ["prereg_tau0.jsonl"]),
    "prereg1": (["checks/levels_prereg.py", "1"], ["prereg_tau1.jsonl"]),
    "followup": (["checks/levels_followup.py"], ["followup_D5.jsonl"]),
}


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def versions():
    import numpy
    import scipy
    return dict(python=platform.python_version(), os=platform.platform(), numpy=numpy.__version__,
                scipy=scipy.__version__, highs="bundled with scipy (scipy.optimize.linprog, method highs)")


def record(mode, start, end, status):
    cmd, outs = PARTS[mode]
    t = lambda s: datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    entry = dict(run_id=start.replace("-", "").replace(":", "") + "-" + mode, mode=mode,
                 command="python -W ignore " + " ".join(cmd), cwd="paper1a/code", start_utc=start, end_utc=end,
                 duration_seconds=(t(end) - t(start)).total_seconds(), exit_status=int(status),
                 seed="none (deterministic)", deterministic=True, versions=versions(), processes=1,
                 git=dict(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                          dirty=bool(git("status", "--porcelain"))),
                 inputs_sha256={s: sha(CODE / s) for s in SCRIPTS},
                 outputs_sha256={o: sha(HERE / o) for o in outs if (HERE / o).exists()})
    mf = HERE / "run_manifest.json"
    runs = json.loads(mf.read_text()) if mf.exists() else []
    runs.append(entry)
    mf.write_text(json.dumps(runs, indent=1) + "\n")
    with open(HERE / "run_log.md", "a") as fh:
        if fh.tell() == 0:
            fh.write("# Run log, the study of welfare, many needs levels\n")
        fh.write(f"\n## {start}\n\nRun id: {entry['run_id']}\n\nCommand (from paper1a/code):\n\n{entry['command']}\n\n"
                 f"Mode: {mode}; processes: 1; seed: none (deterministic)\nWall clock: {entry['duration_seconds']:.0f} s\n"
                 f"Exit status: {status}\nGit: {entry['git']['commit']}{' (dirty)' if entry['git']['dirty'] else ''}\n")
        for o, hsh in entry["outputs_sha256"].items():
            fh.write(f"Output: {o} SHA-256 {hsh}\n")


def run(mode):
    cmd, _ = PARTS[mode]
    start = now()
    res = subprocess.run([sys.executable, "-W", "ignore", *cmd], cwd=CODE)
    record(mode, start, now(), res.returncode)


def env():
    cpu = ""
    try:
        cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    d = dict(recorded_utc=now(), machine="Linux container (Linux container)", **versions(), cpu=cpu,
             cores=os.cpu_count(), git_commit=git("rev-parse", "HEAD"),
             git_branch=git("rev-parse", "--abbrev-ref", "HEAD"), dirty=bool(git("status", "--porcelain")),
             scripts_sha256={s: sha(CODE / s) for s in SCRIPTS},
             note="All runs of this record ran in a Linux container, 4 cores shared with other jobs.")
    (HERE / "environment.json").write_text(json.dumps(d, indent=1) + "\n")


def provenance():
    files = []
    for p in sorted(HERE.iterdir()):
        if p.name in ("data_provenance.json", "__pycache__"):
            continue
        e = dict(path="results/many-levels/" + p.name, sha256=sha(p), bytes=p.stat().st_size)
        if p.suffix == ".jsonl":
            e["records"] = sum(1 for _ in open(p))
        files.append(e)
    d = dict(recorded_utc=now(), git_commit=git("rev-parse", "HEAD"),
             external_inputs="none: every number is computed from closed forms and linear programs", files=files)
    (HERE / "data_provenance.json").write_text(json.dumps(d, indent=1) + "\n")


def verdict():
    import numpy as np
    rows = []
    for k in (0, 1):
        rows += [json.loads(l) for l in open(HERE / f"prereg_tau{k}.jsonl")]
    lines, fails = [], []
    pairs = {}
    for s in rows:
        key = (s["name"], s["tau"])
        if s["status"] != "ok":
            fails.append(f"cell {key} n={s['n']}: {s['status']}")
            lines.append(f"{s['name']} tau={s['tau']} n={s['n']}: {s['status']}")
            continue
        f = s["formula"]
        w = np.array(s["levels"])
        rho = np.array(s["sizes"]) / s["n"]
        hi = w > f["wbar"]
        upper_mean = float((rho * hi) @ w / (rho @ hi))
        alt_max = f["unit"] * (w.max() - w.min()) / (f["wbar"] * f["K"])
        alt_mean = f["unit"] * (upper_mean - w.min()) / (f["wbar"] * f["K"])
        width = (s["n_share_max_upper"] - s["n_share_min"]) / s["n_share_min"]
        c = dict(name=s["name"], tau=s["tau"], n=s["n"], t_min=s["t_min"], n_hi=int(round(s["n"] * (rho @ hi))),
                 a_min=s["n_share_min"], a_max_upper=s["n_share_max_upper"], formula=f["anchor"],
                 ratio=s["n_share_min"] / f["anchor"], width=width, alt_wmax=alt_max, alt_upper_mean=alt_mean,
                 n_share_market=s["n_share_market"], market_limit=f["market"], nF=s["nF"], budget_limit=f["budget"],
                 kelley_gap_anchor=s["kelley_gap_anchor"], kelley_gap_xhat=s["kelley_gap_xhat"])
        pairs.setdefault(key, []).append(c)
        lines.append(f"{c['name']} tau={c['tau']:<5} n={c['n']:3d} t={c['t_min']:3d} |N_hi|={c['n_hi']:3d} "
                     f"a_min={c['a_min']:9.5f} a_max<={c['a_max_upper']:9.5f} width={width:.2e} formula={c['formula']:9.5f} "
                     f"ratio={c['ratio']:.4f} | market {c['n_share_market']:7.4f} (lim {c['market_limit']:7.4f}) "
                     f"nF {c['nF']:7.4f} (lim {c['budget_limit']:7.4f})")
        if not width <= 0.002:
            fails.append(f"P3 width: {key} n={s['n']}: {width:.3e}")
    summary = []
    for key, cs in sorted(pairs.items()):
        cs.sort(key=lambda c: c["n"])
        errs = [abs(c["ratio"] - 1) for c in cs]
        p1 = all(errs[j + 1] < errs[j] for j in range(len(errs) - 1))
        R = 2 * cs[-1]["a_min"] - cs[-2]["a_min"]
        p2 = abs(R / cs[-1]["formula"] - 1) <= 0.03
        p3 = cs[-1]["width"] <= cs[0]["width"]
        summary.append(dict(name=key[0], tau=key[1], sizes=[c["n"] for c in cs], errors=errs, P1=p1, extrapolated=R,
                            formula=cs[-1]["formula"], extrapolated_over_formula=R / cs[-1]["formula"], P2=p2,
                            extrapolated_over_alt_wmax=R / cs[-1]["alt_wmax"],
                            extrapolated_over_alt_upper_mean=R / cs[-1]["alt_upper_mean"], P3_trend=p3))
        lines.append(f"pair {key[0]} tau={key[1]:<5}: errors {['%.4f' % e for e in errs]} P1={p1}; extrapolated {R:.5f} "
                     f"/ formula = {R / cs[-1]['formula']:.4f} P2={p2}; / w_max candidate = {R / cs[-1]['alt_wmax']:.4f}; "
                     f"/ upper-mean candidate = {R / cs[-1]['alt_upper_mean']:.4f}; P3 trend={p3}")
        for nm, ok in (("P1", p1), ("P2", p2), ("P3 trend", p3)):
            if not ok:
                fails.append(f"{nm}: {key}")
    if len(rows) != 20:
        fails.append(f"{len(rows)} cells of 20")
    v = "CONSISTENT" if not fails else "NOT CONSISTENT"
    lines.append(f"cells: {len(rows)} of 20. Verdict: {v}." + ("" if not fails else " Failing: " + "; ".join(fails)))
    (HERE / "verdict.txt").write_text("\n".join(lines) + "\n")
    (HERE / "verdict.json").write_text(json.dumps(dict(verdict=v, failures=fails, pairs=summary,
                                                       cells=[c for cs in pairs.values() for c in cs]), indent=1) + "\n")
    print("\n".join(lines))


def check_g():
    """Proposition G of the note, evaluated at the class-symmetric best anchor of largest welfare in every saved cell:
    |sum_i w_i (v_bar - r_i) - c_0 (w_tilde(S_t) - w_bar)| <= w_max c_0 [tau/t + (tau/(n-t) + eps_G + F)/(1 - F)],
    with eps_G replaced by its upper bound. Writes check_G.txt. A violation would mean a false step in Sections 2, 3."""
    import numpy as np
    rows = []
    for name in ("explore.jsonl", "prereg_tau0.jsonl", "prereg_tau1.jsonl", "followup_D5.jsonl"):
        if (HERE / name).exists():
            rows += [dict(json.loads(l), file=name) for l in open(HERE / name)]
    lines, worst, nfail = [], 0.0, 0
    for s in rows:
        if s["status"] != "ok":
            continue
        n, tau, t, F = s["n"], s["tau"], s["t_min"], s["F"]
        w = np.concatenate([np.full(m, a) for a, m in zip(s["levels"], s["sizes"])])
        h = lambda q: (q * np.sqrt(1 + tau) - np.sqrt(q * q + q * tau)) / np.sqrt(2 * np.pi)
        vbar = h(n) / n
        c0 = tau / (2 * np.sqrt(2 * np.pi))
        wbar = w.mean()
        S = w[:t]
        D0 = float(np.sum(S / wbar - 1))
        wt = float(np.sum(S * (S - wbar)) / np.sum(S - wbar))
        lhs = s["lin_term_sym"] * vbar
        target = c0 * (wt - wbar)
        epsG = tau / (2 * t) + tau / (2 * (n - t)) + c0 / (vbar * D0)
        bound = w.max() * c0 * (tau / t + (tau / (n - t) + epsG + F) / (1 - F))
        ok = abs(lhs - target) <= bound + 1e-6
        nfail += (not ok)
        worst = max(worst, abs(lhs - target) / bound)
        lines.append(f"{s['file']:18s} {s['name']:15s} tau={tau:<6.4f} n={n:4d} t={t:3d} lhs={lhs:.6f} target={target:.6f} "
                     f"|diff|={abs(lhs - target):.2e} bound={bound:.2e} {'ok' if ok else 'VIOLATED'}")
    lines.append(f"cells: {len(lines)}; violations: {nfail}; largest |diff|/bound: {worst:.3f}")
    (HERE / "check_G.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-6:]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1])
    elif a[0] == "record":
        record(*a[1:5])
    elif a[0] == "verdict":
        verdict()
    elif a[0] == "checkg":
        check_g()
    elif a[0] == "env":
        env()
    elif a[0] == "provenance":
        provenance()
