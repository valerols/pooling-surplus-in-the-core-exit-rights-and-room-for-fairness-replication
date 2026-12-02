r"""repro.py: reproducibility record for the exact search behind the geometric figure of the index text
(paper1a/code/checks/index_fig_competitors.py).
  python3 paper1a/results/index-fig-competitors/repro.py run A [seconds] [restart]     (from the Research root)
  python3 paper1a/results/index-fig-competitors/repro.py run B [seconds] [restart]
  python3 paper1a/results/index-fig-competitors/repro.py run C [seconds] [restart]
  python3 paper1a/results/index-fig-competitors/repro.py run report
  python3 paper1a/results/index-fig-competitors/repro.py run example
Each call runs one stage of the search, the report (ranked candidates with their details) or the example script
(index_fig_competitors_example.py: every value and coordinate of the figure draft, and counts from the
recorded menu values) from paper1a/ and appends one start and one end entry to
run_manifest.json; environment.json, data_provenance.json and run_log.md are written as well. Exact rational
arithmetic, no random draws: seed null, deterministic. The search is resumable: a stage is cut into chunks (one per
singleton profile and value of v(12)), each chunk appends its candidates to candidates_<stage>.jsonl and is marked done
in progress_<stage>.json, and a later call continues with the next chunk. `seconds` is a time budget after which the
call stops at the next chunk boundary (default: none); `restart` discards the stage's saved progress. Without a time
budget stage A takes about 1 minute, stage B about 20 minutes and stage C about 1 minute on the recording machine."""
import json, sys, os, platform, subprocess, hashlib, datetime, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
CHECKS = PAPER / "code" / "checks"
SCRIPT = "index_fig_competitors.py"; EXAMPLE = "index_fig_competitors_example.py"; LIBS = ["index_menu_lib.py", "index_push_lib.py"]
MENU = PAPER / "results" / "index-menu" / "menu_values.jsonl"
DRAFT = PAPER / "theory" / "notes" / "index-fig-competitors-draft.tex"
CACHE = sorted((PAPER / "results" / "index-final-push" / "cache").glob("minimal_balanced_n3.json"))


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
    v = dict(python=platform.python_version(), os=platform.platform(),
             solver="none: exact rational arithmetic (fractions.Fraction); exact simplex and duality formula of index_push_lib.py")
    try:
        import numpy; v["numpy"] = numpy.__version__ + " (float screen for core vertices in the report only; confirmed exactly)"
    except Exception:
        v["numpy"] = None
    return v


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def inputs():
    d = {f"paper1a/code/checks/{s}": sha(CHECKS / s) for s in LIBS}
    d.update({str(c.relative_to(ROOT)).replace(os.sep, "/"): sha(c) for c in CACHE})
    d["paper1a/results/index-menu/menu_values.jsonl"] = sha(MENU)
    d[f"paper1a/code/checks/{EXAMPLE}"] = sha(CHECKS / EXAMPLE)
    d["a working note"] = sha(DRAFT)
    return d


def outputs():
    """SHA-256 of every output file present. For stage B the committed file is the gzip (written with mtime 0); the
    SHA-256 of its unpacked content is the one the manifest records for candidates_B.jsonl."""
    import gzip
    d = {}
    for f in sorted(HERE.glob("candidates_*")) + sorted(HERE.glob("progress_*.json")) + sorted(HERE.glob("*_output.txt")):
        d[f.name] = dict(sha256=sha(f), bytes=f.stat().st_size)
        if f.suffix == ".gz":
            raw = gzip.open(f, "rb").read()
            d[f.name].update(unpacked_sha256=hashlib.sha256(raw).hexdigest(), unpacked_bytes=len(raw),
                             unpacked_lines=raw.count(b"\n"))
    return d


def state(part):
    if part in ("report", "example"):
        out = HERE / f"{part}_output.txt"
        return dict(output_file=f"paper1a/results/index-fig-competitors/{part}_output.txt",
                    rows=sum(1 for _ in open(out)) if out.exists() else 0, chunks_done=None), out
    out = HERE / f"candidates_{part}.jsonl"; prog = HERE / f"progress_{part}.json"
    done = len(json.load(open(prog))["done"]) if prog.exists() else 0
    return dict(output_file=f"paper1a/results/index-fig-competitors/candidates_{part}.jsonl",
                rows=sum(1 for _ in open(out)) if out.exists() else 0, chunks_done=done), out


def run(part, extra):
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + part
    script = EXAMPLE if part == "example" else SCRIPT
    args = [] if part == "example" else ["report"] if part == "report" else ["search", part] + extra
    cmd = f"{sys.executable} code/checks/{script} {' '.join(args)}".strip() + " (cwd paper1a/)"
    if "restart" in extra:
        before = dict(state(part)[0], rows=0, chunks_done=0)
    else:
        before = state(part)[0]
    start = dict(run_id=rid, event="start", part=part, command=cmd, start_utc=utc(), seed=None, deterministic=True,
                 resumable=part in ("A", "B", "C"), threads=1, versions=versions(), git=gitinfo(),
                 script_sha256=sha(CHECKS / script), inputs_sha256=inputs(), output_file=before["output_file"],
                 rows_before=before["rows"], chunks_done_before=before["chunks_done"])
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(start) + "\n")
    t0 = time.time()
    p = subprocess.run([sys.executable, f"code/checks/{script}"] + args, cwd=PAPER, capture_output=True, text=True)
    dt = round(time.time() - t0, 1)
    if part in ("report", "example"):
        (HERE / f"{part}_output.txt").write_text(p.stdout + p.stderr)
    after, out = state(part)
    last = (p.stdout.strip().splitlines() or [""])[-1]
    status = {0: "success", 2: "partial: time budget reached, stage not complete"}.get(p.returncode, f"failure (exit {p.returncode})")
    tail = p.stdout.strip().splitlines()[-4:] if p.returncode == 0 and part in ("A", "B", "C") else [last]
    end = dict(run_id=rid, event="end", part=part, command=cmd, start_utc=start["start_utc"], end_utc=utc(), duration_s=dt,
               exit_status=status, exit_code=p.returncode, rows_before=before["rows"], rows_after=after["rows"],
               chunks_done_before=before["chunks_done"], chunks_done_after=after["chunks_done"],
               output_sha256=sha(out) if out.exists() else None, inputs_sha256=start["inputs_sha256"], result=tail,
               stderr_tail=p.stderr.strip().splitlines()[-3:])
    with open(HERE / "run_manifest.json", "a") as f: f.write(json.dumps(end) + "\n")
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    json.dump(dict(recorded_utc=utc(), machine=platform.node(), **versions(), cpu=cpu, cores=os.cpu_count(),
                   git=gitinfo(), script_sha256=sha(CHECKS / SCRIPT),
                   note="Linux workspace on a desktop computer (the Cowork VM); exact rational arithmetic, single thread. The "
                        "workspace limits one call to three minutes, so stage B was run in several calls with a time budget."),
              open(HERE / "environment.json", "w"), indent=1)
    json.dump(dict(recorded_utc=utc(), git_commit=gitinfo()["commit"],
                   data="none: the search enumerates three-member ventures and targets on the grids written in the script "
                        "(stages A, B, C); no random draws and no measured data",
                   search=dict(script=f"paper1a/code/checks/{SCRIPT}", script_sha256=sha(CHECKS / SCRIPT),
                               stages={"A": "V = 9; singletons 0; pairs v(12), v(13), v(23) integers 0..8; targets p > 0 in multiples "
                                            "of 1/4 with p(N) = 9; 9 chunks (one per v(12)); 433,755 pairs",
                                       "B": "V = 9; singletons in {0, 1, 2} in nondecreasing order (every venture of the grid is a "
                                            "relabelling of one searched); pairs integers 0..8; targets p > 0 in multiples of 1/4; "
                                            "90 chunks (10 singleton profiles times 9 values of v(12)); 4,337,550 pairs",
                                       "C": "V = 12; singletons 0; pairs integers 0..11; targets p > 0 in multiples of 1/2 with "
                                            "p(N) = 12; 12 chunks; 437,184 pairs"},
                               criteria="polygon core with 3 to 6 vertices; 0 < F < 1; F, A_far, D1, Lam pairwise at least 1/20 "
                                        "apart; denominators at most 20; unique farthest vertex (families four, three, far: see "
                                        "the script's docstring)"),
                   outputs=outputs(),
                   example=dict(script=f"paper1a/code/checks/{EXAMPLE}", script_sha256=sha(CHECKS / EXAMPLE),
                                venture="V = 9; v(C) = 1, v(AB) = 7, v(AC) = 3, other groups 0; p = (2, 3, 4)",
                                reads="paper1a/results/index-menu/menu_values.jsonl (counts by number of members) and "
                                      "a working note (every printed coordinate and the caption's "
                                      "statements about the core are checked against the exact values)",
                                draft_sha256=sha(DRAFT)),
                   files=[dict(path=f"paper1a/code/checks/{s}", sha256=sha(CHECKS / s), bytes=(CHECKS / s).stat().st_size,
                               source="search script" if s == SCRIPT else "example script" if s == EXAMPLE else "library read by the scripts")
                          for s in [SCRIPT, EXAMPLE] + LIBS]
                         + [dict(path="paper1a/results/index-menu/menu_values.jsonl", sha256=sha(MENU), bytes=MENU.stat().st_size,
                                 source="recorded menu values (record index-menu), read by the example script for the counts by number of members")]
                         + [dict(path=str(c.relative_to(ROOT)).replace(os.sep, "/"), sha256=sha(c), bytes=c.stat().st_size,
                                 source="cache of minimal balanced collections (record index-final-push), read by the duality formula")
                            for c in CACHE]),
              open(HERE / "data_provenance.json", "w"), indent=1)
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0: f.write("# Run log, exact search for the geometric figure of the index text\n")
        f.write(f"\n## {start['start_utc']}, {part}\n\nRun id: {rid}\n\nCommand: `{cmd}` (repro.py run {part}, from the Research root)\n\n"
                f"Seed: null (deterministic, no random draws; resumable by chunk); threads: 1\nWall clock: {dt} s\n"
                f"Exit status: {status}\nChunks done: {before['chunks_done']} before, {after['chunks_done']} after; "
                f"output lines: {before['rows']} before, {after['rows']} after\n"
                + "".join(f"- {l}\n" for l in tail)
                + f"Output: {before['output_file'].split('/')[-1]}, SHA-256 {end['output_sha256']}\n"
                f"Script SHA-256: {start['script_sha256']}\nGit: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    print(status, "|", last); return p.returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "run" and a[1] in ("A", "B", "C", "report", "example"):
        sys.exit(run(a[1], a[2:]))
    print(__doc__)
