r"""repro.py: reproducibility record for the data of the scatter figure of the index text
(paper1a/code/checks/index_fig_scatter.py).
  python3 paper1a/results/index-fig-scatter/repro.py run   (from the Research root)
runs the script once from paper1a/, saves its output to check_output.txt and writes run_manifest.json (append-only,
one start and one end entry per run), environment.json, data_provenance.json and an entry in run_log.md. The script
makes no new computation of any index: it reads the recorded menu values
(paper1a/results/index-menu/menu_values.jsonl, whose SHA-256 is in the manifest as an input) and writes
a working note and scatter_summary.json. No random draws here: seed null,
deterministic, not resumable (one pass of under a second). The values read were generated with master seed 20261108,
stream 21 (record index-menu)."""
import json, sys, os, platform, subprocess, hashlib, datetime, time, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]; ROOT = PAPER.parent
CHECKS = PAPER / "code" / "checks"; OUT = HERE / "check_output.txt"
SCRIPT = "index_fig_scatter.py"
MENU = PAPER / "results" / "index-menu" / "menu_values.jsonl"
DATA = PAPER / "theory" / "notes" / "index-fig-scatter-data.tex"; SUMMARY = HERE / "scatter_summary.json"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


def versions():
    return dict(python=platform.python_version(), os=platform.platform(),
                solver="none: the script reads recorded exact values (fractions.Fraction) and counts; standard library only")


def gitinfo():
    st = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    return dict(commit=git("rev-parse", "HEAD").strip(), branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                dirty=bool(st), modified_or_untracked=st)


def inputs():
    return {"paper1a/results/index-menu/menu_values.jsonl": sha(MENU)}


def run():
    rid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cmd = f"{sys.executable} code/checks/{SCRIPT} (cwd paper1a/)"
    start = dict(run_id=rid, event="start", command=cmd, start_utc=utc(), seed=None, deterministic=True, resumable=False,
                 threads=1, versions=versions(), git=gitinfo(), script_sha256=sha(CHECKS / SCRIPT), inputs_sha256=inputs(),
                 output_file="paper1a/results/index-fig-scatter/check_output.txt",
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
               result=dict(passes=npass, fails=nfail),
               outputs_sha256={"a working note": sha(DATA) if DATA.exists() else None,
                               "paper1a/results/index-fig-scatter/scatter_summary.json": sha(SUMMARY) if SUMMARY.exists() else None})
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
                   data="derived: the figure's data are the recorded menu values of record paper1a/results/index-menu/ "
                        "(six named examples and 1120 random ventures with three, four and five members, master seed "
                        "20261108, stream 21, exact values); no new index is computed and no measured data are used",
                   files=[dict(path="paper1a/results/index-menu/menu_values.jsonl", sha256=sha(MENU), bytes=MENU.stat().st_size,
                               lines=sum(1 for _ in open(MENU)), source="input: output of index_menu_values.py (record index-menu)"),
                          dict(path=f"paper1a/code/checks/{SCRIPT}", sha256=sha(CHECKS / SCRIPT), bytes=(CHECKS / SCRIPT).stat().st_size,
                               source="script that derives the figure's data"),
                          dict(path="a working note", sha256=sha(DATA), bytes=DATA.stat().st_size,
                               source="output: pgfplots coordinates and caption numbers, read by index-fig-scatter-draft.tex"),
                          dict(path="paper1a/results/index-fig-scatter/scatter_summary.json", sha256=sha(SUMMARY),
                               bytes=SUMMARY.stat().st_size, source="output: counts by panel and number of members")]),
              open(HERE / "data_provenance.json", "w"), indent=1)
    with open(HERE / "run_log.md", "a") as f:
        if f.tell() == 0: f.write("# Run log, data of the scatter figure of the index text\n")
        f.write(f"\n## {start['start_utc']}\n\nRun id: {rid}\n\nCommand: `{cmd}` (repro.py run, from the Research root)\n\n"
                f"Seed: null (deterministic, no random draws, not resumable); threads: 1\nWall clock: {dt} s\n"
                f"Exit status: {end['exit_status']}\nResult: {npass} PASS, {nfail} FAIL\n"
                f"Output: check_output.txt, SHA-256 {end['output_sha256']}\n"
                f"Data file: index-fig-scatter-data.tex, SHA-256 {end['outputs_sha256']['a working note']}\n"
                f"Input: menu_values.jsonl, SHA-256 {start['inputs_sha256']['paper1a/results/index-menu/menu_values.jsonl']}\nScript SHA-256: {start['script_sha256']}\n"
                f"Git: {start['git']['commit']} (dirty: {start['git']['dirty']})\n")
    print(end["exit_status"], f"{npass} PASS, {nfail} FAIL"); return 0 if good else 1


if __name__ == "__main__":
    sys.exit(run() if sys.argv[1:] == ["run"] else print(__doc__))
