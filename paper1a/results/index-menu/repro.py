r"""repro.py: reproducibility record for the exact checks of the index final push (a working note).
  python3 paper1a/results/index-menu/repro.py run          (from the Research root; runs every part, about 1 hour)
  python3 paper1a/results/index-menu/repro.py run axioms_rep   (one part only; names below)
Each check script is run once; its output goes to check_output_<name>.txt here, and run_manifest.json (append-only,
one start and one end entry per run), environment.json, data_provenance.json and run_log.md are written. Every
check is deterministic (master seed 20261108, one stream per route, written in each script) and not resumable.
Exact rational arithmetic throughout; the float HiGHS solve in index_push_lib.F_lp_certified is a guide whose result is
certified exactly (or replaced by the exact simplex)."""
import json, sys, os, platform, subprocess, hashlib, datetime, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
CHECKS = PAPER / "code" / "checks"
RUNS = [
    ("values", "index_menu_values.py", []),
    ("axioms_base3", "index_menu_axioms.py", ["base3"]),
    ("axioms_base4", "index_menu_axioms.py", ["base4"]),
    ("axioms_base5", "index_menu_axioms.py", ["base5"]),
    ("axioms_n5", "index_menu_axioms.py", ["n5"]),
    ("axioms_n7", "index_menu_axioms.py", ["n7"]),
    ("axioms_rep", "index_menu_axioms.py", ["rep"]),
    ("merge", "index_menu_merge.py", []),
]
SEED = 20261108


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
    except Exception:
        return ""


def versions():
    out = dict(python=platform.python_version(), os=platform.platform(), solver="exact rational simplex (fractions.Fraction); "
               "HiGHS through scipy.optimize.linprog(method='highs') as a float guide, certified exactly")
    try:
        import numpy, scipy
        out.update(numpy=numpy.__version__, scipy=scipy.__version__)
    except Exception:
        out.update(numpy=None, scipy=None)
    return out


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def append_manifest(entry):
    with open(HERE / "run_manifest.json", "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def run_one(name, script, args):
    cmd = [sys.executable, str((CHECKS / script).relative_to(ROOT))] + args
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + name
    out = HERE / f"check_output_{name}.txt"
    rows_before = len(open(out).read().splitlines()) if out.exists() else 0
    start = dict(run_id=rid, event="start", command=" ".join(cmd), start_utc=utc(), seed=SEED, deterministic=True,
                 resumable=False, threads=1, versions=versions(), git=gitinfo(), script_sha256=sha(CHECKS / script),
                 lib_sha256=sha(CHECKS / "index_menu_lib.py") + " / index_push_lib.py " + sha(CHECKS / "index_push_lib.py"), inputs_sha256={}, output_file=str(out.relative_to(ROOT)),
                 rows_before=rows_before)
    append_manifest(start)
    t0 = time.time()
    with open(out, "w") as f:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    text = open(out).read()
    result = next((l[len("RESULT "):] for l in text.splitlines() if l.startswith("RESULT ")), None)
    end = dict(run_id=rid, event="end", command=" ".join(cmd), start_utc=start["start_utc"], end_utc=utc(),
               duration_s=round(time.time() - t0, 1), exit_status="success" if proc.returncode == 0 else "failure",
               exit_code=proc.returncode, rows_before=rows_before, rows_after=len(text.splitlines()),
               output_sha256=sha(out), inputs_sha256={}, result=(result[:2000] if result else None),
               all_checks_passed=("all checks passed" in text))
    append_manifest(end)
    with open(HERE / "run_log.md", "a") as f:
        f.write(f"\n## {start['start_utc']}  {name}\n\nRun id: {rid}\n\nCommand: `{' '.join(cmd)}` (from the Research root)\n\n"
                f"Seed: {SEED} (deterministic, not resumable); threads: 1\nWall clock: {end['duration_s']} s\n"
                f"Exit status: {end['exit_status']}; all checks passed: {end['all_checks_passed']}\n"
                f"Output: {out.name}, SHA-256 {end['output_sha256']}\nScript SHA-256: {start['script_sha256']}; lib SHA-256: {start['lib_sha256']}\n"
                f"Git: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    return end


def write_env_and_provenance():
    cpu = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except Exception:
        pass
    env = dict(recorded_utc=utc(), machine="Linux container (Linux container) of the the assistant session",
               cpu=cpu, cores=os.cpu_count(), git=gitinfo(), **versions(),
               note="Single-threaded exact arithmetic. The device VM on a desktop computer was about eight times slower for the "
                    "same scripts and is limited to three-minute calls, so the runs were made in a Linux container.")
    json.dump(env, open(HERE / "environment.json", "w"), indent=1, default=str)
    files = []
    for p in sorted(list(CHECKS.glob("index_menu_*.py")) + [CHECKS / "index_push_lib.py"]):
        files.append(dict(path=str(p.relative_to(ROOT)), sha256=sha(p), bytes=p.stat().st_size, source="check script (index_menu_*: menu of indices, 9 Nov 2026; index_push_lib: Index final push, 8 Nov 2026)"))
    for p in sorted((HERE.parent / "index-final-push" / "cache").glob("*.json")):
        files.append(dict(path=str(p.relative_to(ROOT)), sha256=sha(p), bytes=p.stat().st_size,
                          source="exact enumeration of the minimal balanced collections (read from the index final-push record)"))
    prov = dict(recorded_utc=utc(), git_commit=gitinfo()["commit"],
                data="none: every instance is generated inside the scripts from the master seed 20261108, or is one of the "
                     "branch's exact examples written in index_push_lib (branch_three, branch_four, branch_onedim)", files=files)
    json.dump(prov, open(HERE / "data_provenance.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        only = sys.argv[2] if len(sys.argv) > 2 else None
        if not (HERE / "run_log.md").exists():
            (HERE / "run_log.md").write_text("# Run log, menu of indices of room for need\n")
        for name, script, args in RUNS:
            if only and not name.startswith(only):
                continue
            e = run_one(name, script, args)
            print(name, e["exit_status"], e["duration_s"], "s; all checks passed:", e["all_checks_passed"])
        write_env_and_provenance()
    else:
        print(__doc__)
