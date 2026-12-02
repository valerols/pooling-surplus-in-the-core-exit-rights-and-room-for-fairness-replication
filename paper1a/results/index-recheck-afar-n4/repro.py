r"""repro.py: reproducibility record for the tie-free counterexample of the independent check of a working note, Lemma E (paper1a/code/checks/index_recheck_afar_n4.py).
  python3 paper1a/results/index-recheck-afar-n4/repro.py run   (from the Research root)
runs the check once, saves its output to check_output.txt and writes run_manifest.json (append-only, one start and
one end entry), environment.json, data_provenance.json and an entry in run_log.md. The check is deterministic
(master seed 20261110) and not resumable (one pass of under a minute)."""
import json, sys, os, platform, subprocess, hashlib, datetime, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
SCRIPT = PAPER / "code" / "checks" / "index_recheck_afar_n4.py"; OUT = HERE / "check_output.txt"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


def versions():
    import numpy, scipy
    return dict(python=platform.python_version(), os=platform.platform(), numpy=numpy.__version__, scipy=scipy.__version__,
                solver="HiGHS through scipy.optimize.linprog(method='highs')")


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def run():
    cmd = [sys.executable, str(SCRIPT.relative_to(ROOT))]
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    start = dict(run_id=rid, event="start", command=" ".join(cmd), start_utc=utc(), seed=20261110, deterministic=True,
                 resumable=False, threads=1, versions=versions(), git=gitinfo(), script_sha256=sha(SCRIPT),
                 inputs_sha256={}, output_file="paper1a/results/index-recheck-afar-n4/check_output.txt",
                 rows_before=sum(1 for _ in open(OUT)) if OUT.exists() else 0)
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(start) + "\n")
    t0 = time.time(); p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); dt = round(time.time() - t0, 1)
    OUT.write_text(p.stdout + p.stderr)
    end = dict(run_id=rid, event="end", command=start["command"], start_utc=start["start_utc"], end_utc=utc(), duration_s=dt,
               exit_status="success" if p.returncode == 0 else f"failure (exit {p.returncode})", exit_code=p.returncode,
               rows_before=start["rows_before"], rows_after=sum(1 for _ in open(OUT)), output_sha256=sha(OUT),
               inputs_sha256={}, result=p.stdout.strip().splitlines()[-1] if p.stdout.strip() else None)
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(end) + "\n")
    cpu = None
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    json.dump(dict(recorded_utc=utc(), machine=platform.node(), **versions(), cpu=cpu, cores=os.cpu_count(), **{"git": gitinfo()},
                   check_script_sha256=sha(SCRIPT),
                   note="Linux workspace on a desktop computer (the Cowork VM), where SciPy is installed; exact rational arithmetic, single thread."),
              open(HERE / "environment.json", "w"), indent=1)
    json.dump(dict(recorded_utc=utc(), git_commit=gitinfo()["commit"],
                   data="none: every instance is generated inside the script from the master seed 20261110",
                   files=[dict(path="paper1a/code/checks/index_recheck_afar_n4.py", sha256=sha(SCRIPT),
                               bytes=SCRIPT.stat().st_size, source="the check script (independent check of the index notes, 10 Nov 2026)")]),
              open(HERE / "data_provenance.json", "w"), indent=1)
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0: f.write("# Run log, tie-free A_far counterexample (independent check, Lemma E)\n")
        f.write(f"\n## {start['start_utc']}\n\nRun id: {rid}\n\nCommand: `{start['command']}` (from the Research root)\n\n"
                f"Seed: 20261110 (deterministic, not resumable); threads: 1\nWall clock: {dt} s\n"
                f"Exit status: {end['exit_status']}\nResult: {end['result']}\n"
                f"Output: check_output.txt, SHA-256 {end['output_sha256']}\nScript SHA-256: {start['script_sha256']}\n"
                f"Git: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    print(end["exit_status"], end["result"]); return p.returncode


if __name__ == "__main__":
    sys.exit(run() if sys.argv[1:] == ["run"] else print(__doc__))
