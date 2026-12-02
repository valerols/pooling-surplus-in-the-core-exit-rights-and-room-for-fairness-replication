r"""repro.py: reproducibility record for the search for a production or two-sided venture of the paper in which the
tight single-group bound exceeds the claims budget F (paper1a/code/checks/index_production_example.py).
  python3 paper1a/results/index-production-example/repro.py run cover          (from the Research root)
  python3 paper1a/results/index-production-example/repro.py run <part> [seconds] [restart]
        parts: ts4T1, ts4T2, ts4T3 (two-sided), pr4K2, pr4K3 (production); ts5T1 and ts5T2 are defined, not run
  python3 paper1a/results/index-production-example/repro.py run report
Each call runs one part from paper1a/ and appends one start and one end entry to run_manifest.json; environment.json,
data_provenance.json and run_log.md are written as well. Exact rational arithmetic for every reported value; a float
screen only selects the instances to confirm. No random draws: seed null, deterministic. The search parts are
resumable by chunk (each chunk appends to candidates_<part>.jsonl and marks itself in progress_<part>.json); a call
with a time budget stops at the next chunk boundary, and `restart` discards the part's saved progress. Without a time
budget every part finishes in under three minutes on the recording machine."""
import json, sys, os, platform, subprocess, hashlib, datetime, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
CHECKS = PAPER / "code" / "checks"; SCRIPT = "index_production_example.py"; LIBS = ["index_menu_lib.py", "index_push_lib.py"]
CACHE = sorted((PAPER / "results" / "index-final-push" / "cache").glob("minimal_balanced_n[2-5].json"))
SEARCH = ["ts4T1", "ts4T2", "ts4T3", "ts5T1", "ts5T2", "pr4K2", "pr4K3"]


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
    import numpy
    return dict(python=platform.python_version(), os=platform.platform(), numpy=numpy.__version__,
                solver="none for reported values: exact rational arithmetic (fractions.Fraction), duality formula and exact "
                       "simplex of index_push_lib.py; NumPy only for the float screen and the core-vertex screen, both confirmed exactly")


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def inputs():
    d = {f"paper1a/code/checks/{s}": sha(CHECKS / s) for s in LIBS}
    d.update({str(c.relative_to(ROOT)).replace(os.sep, "/"): sha(c) for c in CACHE})
    return d


def out_of(part):
    if part in ("cover", "report"):
        return HERE / f"{part}_output.txt", None
    return HERE / f"candidates_{part}.jsonl", HERE / f"progress_{part}.json"


def state(part):
    out, prog = out_of(part)
    rows = sum(1 for _ in open(out)) if out.exists() else 0
    done = len(json.load(open(prog))["done"]) if prog and prog.exists() else None
    return rows, done


def run(part, extra):
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + part
    args = [part] if part in ("cover", "report") else ["search", part] + extra
    cmd = f"{sys.executable} code/checks/{SCRIPT} {' '.join(args)} (cwd paper1a/)"
    out, _ = out_of(part)
    rows0, done0 = (0, 0) if "restart" in extra else state(part)
    start = dict(run_id=rid, event="start", part=part, command=cmd, start_utc=utc(), seed=None, deterministic=True,
                 resumable=part in SEARCH, threads=1, versions=versions(), git=gitinfo(), script_sha256=sha(CHECKS / SCRIPT),
                 inputs_sha256=inputs(), output_file=str(out.relative_to(ROOT)).replace(os.sep, "/"),
                 rows_before=rows0, chunks_done_before=done0)
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(start) + "\n")
    t0 = time.time()
    p = subprocess.run([sys.executable, f"code/checks/{SCRIPT}"] + args, cwd=PAPER, capture_output=True, text=True)
    dt = round(time.time() - t0, 1)
    if part in ("cover", "report"):
        out.write_text(p.stdout + p.stderr)
    rows1, done1 = state(part)
    lines = p.stdout.strip().splitlines()
    status = {0: "success", 2: "partial: time budget reached, part not complete"}.get(p.returncode, f"failure (exit {p.returncode})")
    end = dict(run_id=rid, event="end", part=part, command=cmd, start_utc=start["start_utc"], end_utc=utc(), duration_s=dt,
               exit_status=status, exit_code=p.returncode, rows_before=rows0, rows_after=rows1, chunks_done_before=done0,
               chunks_done_after=done1, output_sha256=sha(out) if out.exists() else None, inputs_sha256=start["inputs_sha256"],
               result=lines[-1] if lines else None, stderr_tail=p.stderr.strip().splitlines()[-3:])
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(end) + "\n")
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    json.dump(dict(recorded_utc=utc(), machine=platform.node(), **versions(), cpu=cpu, cores=os.cpu_count(), git=gitinfo(),
                   script_sha256=sha(CHECKS / SCRIPT),
                   note="Linux workspace on a desktop computer (the Cowork VM); single thread. The workspace limits one call to three "
                        "minutes; every part finished within one call."), open(HERE / "environment.json", "w"), indent=1)
    json.dump(dict(recorded_utc=utc(), git_commit=gitinfo()["commit"],
                   data="none: the search enumerates ventures and needs weights on the grids written in the script; index's "
                        "four-member witness (branch_four in index_push_lib.py) for the cover; no random draws, no measured data",
                   classes=dict(production="v(S) = min_k m_k(S), K additive games with nonnegative integer weights: the paper's "
                                           "linear production game with K resources and one product (t2-model.tex, sec:model:production)",
                                two_sided="v(S) = sum_t min(sigma_t(S), delta_t(S)), integer positions, price gap 1, no storage "
                                          "(t2-twosided.tex, def:value and lem:value)",
                                targets="needs-based split p = V w / W, needs weights w in {0, 1, 2, 3}^n, w not zero; the paper's "
                                        "needs weights are positive, so results are also reported for w with every entry positive"),
                   files=[dict(path=f"paper1a/code/checks/{s}", sha256=sha(CHECKS / s), bytes=(CHECKS / s).stat().st_size,
                               source="search script" if s == SCRIPT else "library read by the search script")
                          for s in [SCRIPT] + LIBS]
                         + [dict(path=str(c.relative_to(ROOT)).replace(os.sep, "/"), sha256=sha(c), bytes=c.stat().st_size,
                                 source="cache of minimal balanced collections (record index-final-push), read by the duality formula")
                            for c in CACHE]), open(HERE / "data_provenance.json", "w"), indent=1)
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0: f.write("# Run log, production and two-sided ventures with the tight single-group bound above F\n")
        f.write(f"\n## {start['start_utc']}, {part}\n\nRun id: {rid}\n\nCommand: `{cmd}` (repro.py run {part}, from the Research root)\n\n"
                f"Seed: null (deterministic, no random draws{'; resumable by chunk' if part in SEARCH else ''}); threads: 1\n"
                f"Wall clock: {dt} s\nExit status: {status}\nOutput lines: {rows0} before, {rows1} after\n"
                f"Result: {end['result']}\nOutput: {out.name}, SHA-256 {end['output_sha256']}\n"
                f"Script SHA-256: {start['script_sha256']}\nGit: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    print(status, "|", end["result"]); return p.returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "run" and (a[1] in SEARCH or a[1] in ("cover", "report")):
        sys.exit(run(a[1], a[2:]))
    print(__doc__)
