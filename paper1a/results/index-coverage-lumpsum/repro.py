r"""repro.py: reproducibility record for the exact check that uniform coverage depends on lump-sum bookkeeping and the
claims budget does not (paper1a/code/checks/index_coverage_lumpsum.py).
  python3 paper1a/results/index-coverage-lumpsum/repro.py run   (from the Research root)
runs the check once from paper1a/, saves its output to check_output.txt and writes run_manifest.json (append-only,
one start and one end entry per run), environment.json, data_provenance.json and an entry in run_log.md. Exact
rational arithmetic (fractions.Fraction), no random draws: seed null, deterministic, not resumable (one pass of a
few seconds)."""
import json, sys, os, platform, subprocess, hashlib, datetime, time, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
CHECKS = PAPER / "code" / "checks"; OUT = HERE / "check_output.txt"
SCRIPT = "index_coverage_lumpsum.py"; LIBS = ["index_menu_lib.py", "index_push_lib.py"]
CACHE = sorted((PAPER / "results" / "index-final-push" / "cache").glob("minimal_balanced_n[23].json"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


def versions():
    return dict(python=platform.python_version(), os=platform.platform(),
                solver="none: exact rational arithmetic (fractions.Fraction); exact simplex and duality formula of index_push_lib.py")


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def inputs():
    d = {f"paper1a/code/checks/{s}": sha(CHECKS / s) for s in LIBS}
    d.update({str(c.relative_to(ROOT)).replace(os.sep, "/"): sha(c) for c in CACHE})
    return d


def run():
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cmd = f"{sys.executable} code/checks/{SCRIPT} (cwd paper1a/)"
    start = dict(run_id=rid, event="start", command=cmd, start_utc=utc(), seed=None, deterministic=True, resumable=False,
                 threads=1, versions=versions(), git=gitinfo(), script_sha256=sha(CHECKS / SCRIPT), inputs_sha256=inputs(),
                 output_file="paper1a/results/index-coverage-lumpsum/check_output.txt",
                 rows_before=sum(1 for _ in open(OUT)) if OUT.exists() else 0)
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(start) + "\n")
    t0 = time.time()
    p = subprocess.run([sys.executable, f"code/checks/{SCRIPT}"], cwd=PAPER, capture_output=True, text=True)
    dt = round(time.time() - t0, 1)
    out = p.stdout + p.stderr; OUT.write_text(out)
    npass = len(re.findall(r"^PASS", out, re.M)); nfail = len(re.findall(r"^FAIL", out, re.M))
    good = p.returncode == 0 and nfail == 0 and "all checks passed" in out
    end = dict(run_id=rid, event="end", command=cmd, start_utc=start["start_utc"], end_utc=utc(), duration_s=dt,
               exit_status="success" if good else "failure", exit_code=p.returncode, rows_before=start["rows_before"],
               rows_after=sum(1 for _ in open(OUT)), output_sha256=sha(OUT), inputs_sha256=start["inputs_sha256"],
               result=dict(passes=npass, fails=nfail))
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(end) + "\n")
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    json.dump(dict(recorded_utc=utc(), machine=platform.node(), **versions(), cpu=cpu, cores=os.cpu_count(),
                   git=gitinfo(), script_sha256=sha(CHECKS / SCRIPT),
                   note="Linux workspace on a desktop computer (the Cowork VM); exact rational arithmetic, single thread."),
              open(HERE / "environment.json", "w"), indent=1)
    json.dump(dict(recorded_utc=utc(), git_commit=gitinfo()["commit"],
                   data="none: the two ventures are written into the scripts (the street example of apps-street.tex through "
                        "index_menu_lib.street(), and the two-member example of Lemma G (G6)); no random draws",
                   files=[dict(path=f"paper1a/code/checks/{s}", sha256=sha(CHECKS / s), bytes=(CHECKS / s).stat().st_size,
                               source="check script" if s == SCRIPT else "library read by the check script")
                          for s in [SCRIPT] + LIBS]
                         + [dict(path=str(c.relative_to(ROOT)).replace(os.sep, "/"), sha256=sha(c), bytes=c.stat().st_size,
                                 source="cache of minimal balanced collections (record index-final-push), read by the duality formula")
                            for c in CACHE]),
              open(HERE / "data_provenance.json", "w"), indent=1)
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0: f.write("# Run log, uniform coverage and lump sums (exact check)\n")
        f.write(f"\n## {start['start_utc']}\n\nRun id: {rid}\n\nCommand: `{cmd}` (repro.py run, from the Research root)\n\n"
                f"Seed: null (deterministic, no random draws, not resumable); threads: 1\nWall clock: {dt} s\n"
                f"Exit status: {end['exit_status']}\nResult: {npass} PASS, {nfail} FAIL\n"
                f"Output: check_output.txt, SHA-256 {end['output_sha256']}\nScript SHA-256: {start['script_sha256']}\n"
                f"Git: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    print(end["exit_status"], f"{npass} PASS, {nfail} FAIL"); return 0 if good else 1


if __name__ == "__main__":
    sys.exit(run() if sys.argv[1:] == ["run"] else print(__doc__))
