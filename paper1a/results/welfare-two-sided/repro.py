r"""repro.py: reproducibility records of the welfare rerun (paper1a/results/welfare-two-sided/).

  python repro.py run limit|pilot|small|prereg|large   runs the script of that part from paper1a/code and records the run
  python repro.py record MODE START_UTC END_UTC EXIT   records a run that was started by hand (used once, for the
                                                 pre-registered run, which was started before this file existed)
  python repro.py env          -> environment.json
  python repro.py provenance   -> data_provenance.json
  python repro.py verdict      -> verdict.json and verdict.txt: the decision rule D1 to D5 of PREREGISTRATION.md
Run from this folder. Seeds: the limit game draws nothing. The ventures use
numpy.random.default_rng([20261116, mode, n, theta, round(1000 tau), rep]) and write the seed into every record.
The runs are deterministic given the seeds, up to solver tolerances; the field "seconds" differs between runs, so
the SHA-256 of a .jsonl file is not expected to repeat, while verdict.json is."""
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
SCRIPTS = ["checks/welfare_common.py", "checks/welfare_limit_game.py", "checks/welfare_ventures.py"]
PARTS = {
    "limit": (["checks/welfare_limit_game.py"], ["limit_game.json", "limit_game.txt"]),
    "pilot": (["checks/welfare_ventures.py", "--pilot"], ["ventures_pilot.jsonl", "ventures_pilot_summary.json"]),
    "small": (["checks/welfare_ventures.py", "--small"], ["ventures_small.jsonl", "ventures_small_summary.json",
                                                           "ventures_small_output.txt"]),
    "prereg": (["checks/welfare_ventures.py", "--prereg"], ["ventures_prereg.jsonl", "ventures_prereg_summary.json",
                                                             "ventures_prereg_output.txt"]),
    "large": (["checks/welfare_ventures.py", "--large", "--procs", "8"],
              ["ventures_large.jsonl", "ventures_large_summary.json", "ventures_large_output.txt"]),
}


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def versions():
    import clarabel
    import cvxpy
    import numpy
    import scipy
    try:
        import highspy
        hv = getattr(highspy, "__version__", None)
    except ImportError:
        hv = None
    return dict(python=platform.python_version(), os=platform.platform(), numpy=numpy.__version__,
                scipy=scipy.__version__, cvxpy=cvxpy.__version__, clarabel=clarabel.__version__, highspy=hv,
                highs="bundled with scipy (scipy.optimize.linprog, method highs)")


def entry(mode, start, end, seconds, status, cmd):
    st = git("status", "--porcelain").splitlines()
    return dict(run_id=start.replace("-", "").replace(":", "") + "-" + mode, mode=mode, command=" ".join(cmd),
                cwd="paper1a/code", start_utc=start, end_utc=end, duration_seconds=seconds, exit_status=status,
                seed="none (deterministic)" if mode == "limit" else "master 20261116, per venture in each record",
                deterministic=True, versions=versions(), threads=1 if mode == "limit" else 3,
                processes=1 if mode == "limit" else 3,
                git=dict(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                         dirty=bool(st), modified_or_untracked=st),
                inputs_sha256={s: sha(CODE / s) for s in SCRIPTS},
                outputs_sha256={o: sha(HERE / o) for o in PARTS[mode][1] if (HERE / o).exists()})


def save(e):
    p = HERE / "run_manifest.json"
    runs = json.loads(p.read_text()) if p.exists() else []
    runs.append(e)
    p.write_text(json.dumps(runs, indent=1) + "\n")
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0:
            f.write("# Run log, welfare rerun (the two-sided welfare cost of exit rights)\n")
        f.write(f"\n## {e['start_utc']}\n\nRun id: {e['run_id']}\n\nCommand (from {e['cwd']}):\n\n{e['command']}\n\n"
                f"Mode: {e['mode']}; processes: {e['processes']}; seed: {e['seed']}\n"
                f"Wall clock: {e['duration_seconds']} s\nExit status: {e['exit_status']}\n"
                f"Git: {e['git']['commit']} ({'dirty' if e['git']['dirty'] else 'clean'})\n"
                + "".join(f"Output: {o} SHA-256 {h}\n" for o, h in e["outputs_sha256"].items()))


def run(mode):
    cmd = [sys.executable, "-W", "ignore"] + PARTS[mode][0]
    start, t0 = now(), time.time()
    res = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
    if mode in ("small", "prereg", "large"):
        (HERE / f"ventures_{mode}_output.txt").write_text(res.stdout + res.stderr)
    print(res.stdout[-3000:], res.stderr[-2000:])
    save(entry(mode, start, now(), round(time.time() - t0, 1), res.returncode, ["python", "-W", "ignore"] + PARTS[mode][0]))


def env():
    cpu = ram = None
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                cpu = l.split(":", 1)[1].strip()
                break
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal"):
                ram = l.split(":", 1)[1].strip()
                break
    except FileNotFoundError:
        cpu = platform.processor()
    st = git("status", "--porcelain").splitlines()
    out = dict(recorded_utc=now(), machine="Linux container (Linux container)", **versions(), cpu=cpu,
               cores=os.cpu_count(), ram=ram, git_commit=git("rev-parse", "HEAD"),
               git_branch=git("rev-parse", "--abbrev-ref", "HEAD"), dirty=bool(st), modified_and_untracked=st,
               scripts_sha256={s: sha(CODE / s) for s in SCRIPTS},
               note="All runs of this record ran in a Linux container, 4 cores shared with other jobs.")
    (HERE / "environment.json").write_text(json.dumps(out, indent=1) + "\n")


def provenance():
    files = []
    for f in sorted(HERE.iterdir()):
        if f.name in ("data_provenance.json",) or f.is_dir():
            continue
        rec = dict(path=f"results/welfare-two-sided/{f.name}", sha256=sha(f), bytes=f.stat().st_size)
        if f.suffix == ".jsonl":
            rec["records"] = sum(1 for _ in open(f))
        rec["source"] = {"limit_game": "welfare_limit_game.py", "ventures": "welfare_ventures.py",
                         "verdict": "repro.py verdict"}.get(f.name.split(".")[0].rsplit("_", 1)[0] if
                                                           f.name.startswith("ventures") else f.stem,
                                                           "written by hand or by repro.py")
        if f.name.startswith("ventures"):
            rec["source"] = "welfare_ventures.py"
        files.append(rec)
    out = dict(recorded_utc=now(), git_commit=git("rev-parse", "HEAD"),
               external_inputs="none: every number is simulated or computed from closed forms", files=files)
    (HERE / "data_provenance.json").write_text(json.dumps(out, indent=1) + "\n")


def verdict():
    import numpy as np
    recs = [json.loads(l) for l in open(HERE / "ventures_prereg.jsonl")]
    lines, res = [], {}
    failed = [(r["tau"], r["profile"], r["n"], r["theta"], r["rep"], c) for r in recs for c, ok in r["checks"].items() if not ok]
    napp = {}
    for r in recs:
        for c in r["checks"]:
            napp[c] = napp.get(c, 0) + 1
    res["D1"] = dict(ok=not failed, failed=failed, records=len(recs), evaluations_by_check=napp)
    d2 = [r for r in recs if r["n"] >= 12 and r["theta"] >= 100]
    low = [r for r in d2 if r["anchor_min_over_avg"] < 0.25 or r.get("share_anchor_convention")]
    res["D2"] = dict(ok=not low, records=len(d2), least=min(r["anchor_min_over_avg"] for r in d2), failing=len(low))
    cells = sorted({(r["tau"], r["profile"], r["n"], r["theta"]) for r in recs})

    def med(k, key):
        return float(np.median([key(r) for r in recs if (r["tau"], r["profile"], r["n"], r["theta"]) == k]))
    rm = lambda r: r["n_share_market"] / r["limit_n_share_market"]
    ra = lambda r: r["n_share_anchor"] / r["limit_n_share_anchor"]
    m3 = {k: med(k, rm) for k in cells if k[3] == 400}
    m4 = {k: med(k, ra) for k in cells if k[3] == 400}
    res["D3"] = dict(ok=all(0.7 <= v <= 1.3 for v in m3.values()), cells=len(m3), least=min(m3.values()), largest=max(m3.values()))
    res["D4"] = dict(ok=all(0.7 <= v <= 1.3 for v in m4.values()), cells=len(m4), least=min(m4.values()), largest=max(m4.values()))
    d5 = []
    for k in cells:
        if k[3] == 400:
            a = med(k, lambda r: abs(rm(r) - 1))
            b = med((k[0], k[1], k[2], 25), lambda r: abs(rm(r) - 1))
            d5.append(dict(tau=k[0], profile=k[1], n=k[2], at_400=a, at_25=b, ok=a <= b + 0.05))
    res["D5"] = dict(ok=all(d["ok"] for d in d5), triples=d5)
    res["verdict"] = "CONSISTENT" if all(res[d]["ok"] for d in ("D1", "D2", "D3", "D4", "D5")) else "NOT CONSISTENT"
    (HERE / "verdict.json").write_text(json.dumps(res, indent=1) + "\n")
    lines.append(f"D1 no failed check: {res['D1']['ok']} ({len(failed)} failures in {len(recs)} records; evaluations {napp})")
    lines.append(f"D2 least payoff of any best anchor over V/n >= 0.25 for n >= 12, theta >= 100: {res['D2']['ok']} "
                 f"(least {res['D2']['least']:.3f} in {len(d2)} records)")
    lines.append(f"D3 median ratio from the market split in [0.7, 1.3] at theta = 400: {res['D3']['ok']} "
                 f"(range {res['D3']['least']:.3f} to {res['D3']['largest']:.3f} over {len(m3)} cells)")
    lines.append(f"D4 median ratio from the best anchor in [0.7, 1.3] at theta = 400: {res['D4']['ok']} "
                 f"(range {res['D4']['least']:.3f} to {res['D4']['largest']:.3f} over {len(m4)} cells)")
    lines.append(f"D5 no drift away from the limit game as theta grows: {res['D5']['ok']} "
                 f"({sum(1 for d in d5 if d['ok'])} of {len(d5)} triples)")
    lines.append(f"Verdict: {res['verdict']}")
    (HERE / "verdict.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        run(a[1])
    elif a[:1] == ["record"]:
        s, e = a[2], a[3]
        f = lambda x: datetime.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ")
        save(entry(a[1], s, e, (f(e) - f(s)).total_seconds(), int(a[4]), ["python", "-W", "ignore"] + PARTS[a[1]][0]))
    elif a[:1] == ["env"]:
        env()
    elif a[:1] == ["provenance"]:
        provenance()
    elif a[:1] == ["verdict"]:
        verdict()
    else:
        print(__doc__)
