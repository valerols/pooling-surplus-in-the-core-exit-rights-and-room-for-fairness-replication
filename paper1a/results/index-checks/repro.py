r"""repro.py: reproducibility record for the quick exact checks of the index branch (index-axiomatization-recheck), copied to
the main branch.
  python3 paper1a/results/index-checks/repro.py run   (from the Research root)
runs the seven quick scripts once each, from paper1a/, saves their output to check_output.txt (one section per script)
and writes run_manifest.json (append-only, one start and one end entry per run), environment.json,
data_provenance.json and an entry in run_log.md. Every script uses exact rational arithmetic (fractions.Fraction) and
no random draws: seed null, deterministic, not resumable (one pass of under a minute in total).
Not run here, and documented in README.md: check_index_review_section15.py (about ten minutes, 900 random instances with
master seed 20261028) and check_index_lp_DRAFT.py (a floating-point draft, never executed)."""
import json, sys, os, platform, subprocess, hashlib, datetime, time, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
CHECKS = PAPER / "code" / "checks"; OUT = HERE / "check_output.txt"
SCRIPTS = ["check_index_exact.py", "check_index_subcore_exact.py", "check_index_target_exact.py", "check_index_depth_exact.py",
           "check_index_dm_core_exact.py", "check_index_replication_recheck_exact.py", "check_index_replication_review.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


def versions():
    return dict(python=platform.python_version(), os=platform.platform(),
                solver="none: exact rational arithmetic (fractions.Fraction), no LP solver")


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def run():
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cmd = f"{sys.executable} code/checks/<script> (cwd paper1a/), for each of {len(SCRIPTS)} scripts"
    start = dict(run_id=rid, event="start", command=cmd, start_utc=utc(), seed=None, deterministic=True, resumable=False,
                 threads=1, versions=versions(), git=gitinfo(),
                 script_sha256={s: sha(CHECKS / s) for s in SCRIPTS}, inputs_sha256={},
                 output_file="paper1a/results/index-checks/check_output.txt",
                 rows_before=sum(1 for _ in open(OUT)) if OUT.exists() else 0)
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(start) + "\n")
    results, chunks, worst = {}, [], 0
    t_all = time.time()
    for s in SCRIPTS:
        t0 = time.time()
        p = subprocess.run([sys.executable, f"code/checks/{s}"], cwd=PAPER, capture_output=True, text=True)
        dt = round(time.time() - t0, 1)
        out = p.stdout + p.stderr
        npass = len(re.findall(r"^PASS", out, re.M)); nfail = len(re.findall(r"^FAIL", out, re.M))
        results[s] = dict(exit_code=p.returncode, passes=npass, fails=nfail, seconds=dt,
                          all_passed=(p.returncode == 0 and nfail == 0 and "all checks passed" in out))
        worst = max(worst, p.returncode, 1 if nfail else 0)
        chunks.append(f"===== {s} (exit {p.returncode}, {npass} PASS, {nfail} FAIL, {dt} s) =====\n{out}")
    OUT.write_text("".join(chunks))
    dt = round(time.time() - t_all, 1)
    summary = {s: f"{r['passes']} PASS, {r['fails']} FAIL, {r['seconds']} s" for s, r in results.items()}
    end = dict(run_id=rid, event="end", command=cmd, start_utc=start["start_utc"], end_utc=utc(), duration_s=dt,
               exit_status="success" if worst == 0 else "failure", exit_code=worst, rows_before=start["rows_before"],
               rows_after=sum(1 for _ in open(OUT)), output_sha256=sha(OUT), inputs_sha256={}, result=results)
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(end) + "\n")
    cpu = None
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    json.dump(dict(recorded_utc=utc(), machine=platform.node(), **versions(), cpu=cpu, cores=os.cpu_count(),
                   git=gitinfo(), check_scripts_sha256={s: sha(CHECKS / s) for s in SCRIPTS},
                   note="Linux workspace on a desktop computer (the Cowork VM); exact rational arithmetic, single thread."),
              open(HERE / "environment.json", "w"), indent=1)
    json.dump(dict(recorded_utc=utc(), git_commit=gitinfo()["commit"],
                   data="none: every instance is written into the scripts (the index branch's exact examples); no random draws",
                   files=[dict(path=f"paper1a/code/checks/{s}", sha256=sha(CHECKS / s), bytes=(CHECKS / s).stat().st_size,
                               source="check script of the index branch index-axiomatization-recheck (28 Oct 2026), copied to the main branch 10 Nov 2026")
                          for s in SCRIPTS]),
              open(HERE / "data_provenance.json", "w"), indent=1)
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0: f.write("# Run log, quick exact checks of the index branch\n")
        f.write(f"\n## {start['start_utc']}\n\nRun id: {rid}\n\nCommand: `{cmd}` (repro.py run, from the Research root)\n\n"
                f"Seed: null (deterministic, no random draws, not resumable); threads: 1\nWall clock: {dt} s\n"
                f"Exit status: {end['exit_status']}\n"
                + "".join(f"- {s}: {v}\n" for s, v in summary.items())
                + f"Output: check_output.txt, SHA-256 {end['output_sha256']}\nGit: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    print(end["exit_status"], json.dumps(summary)); return worst


if __name__ == "__main__":
    sys.exit(run() if sys.argv[1:] == ["run"] else print(__doc__))
