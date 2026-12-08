"""Record of the tightness simulation behind the figure Figure R12 (fig:tightsim) of Paper 1A, and of its fits.

The figure (label Figure R12 (fig:tightsim), "How tight the pivotal bound becomes in simulation") rests on three saved output files of
code/sims/verify_tightness_light.py (pilot, core and extension), on the fits of code/checks/analyze_tightness_sim.py, and on the
proved values of code/checks/check_gn_closed_form.py. This folder records them. It moves and regenerates nothing.

Run from paper1a (one command per line):
    python results/tightness/repro.py verify      # half a minute; needs numpy
    python results/tightness/repro.py history     # half a minute; needs git and numpy
    python results/tightness/repro.py rerun       # prints the commands of a full rerun; runs nothing
    python results/tightness/repro.py record      # rebuilds the record files from the saved outputs

verify     checks the SHA-256 of every recorded file, fits the four limiting gaps again from the saved ventures and
           compares them with the macros of theory/tightsim-data.tex, and evaluates the closed form of Lemma 134 (lem:gn) again
           and compares it with the macros of theory/gn-data.tex. It then runs analyze_tightness_sim.py in a temporary
           folder on the committed output files and compares every line of its macro file with
           theory/tightsim-data.tex, bootstrap intervals included. Nothing in the repository is written. Exit status 1
           if anything differs.
history    history only. In an earlier version the paper printed intervals written by an earlier
           generator, whose bootstrap drew for every cell of the output files. This mode runs that generator (commit
           6a58dda) on the output files of commit 84c5610 and compares the result with theory/tightsim-data.tex as it
           was at that commit. It says nothing about the intervals printed now.
rerun      the simulation takes days and is not run from here. The command lines are documented in rerun().
record     writes data_provenance.json, gaps.json and environment.json, and appends one entry to run_manifest.json.
           Every field is read from a saved file, from the runner's source or from git. A field that the run did not
           save is written as "not recorded at the time of the run", with the nearest evidence.

Seeds. Each venture has the seed [20261012, 14, n, theta, rep], stored with its result, and is deterministic given it.
The runs are resumable: one line per finished venture, and a restart skips what is there. The fits are deterministic.
The bootstrap of analyze_tightness_sim.py uses the seed [20261029, variant] and 2,000 replicates, and resamples only the
cells that enter a fit, so it does not depend on other cells of the output files.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
RES, THEORY, CODE = PAPER / "results", PAPER / "theory", PAPER / "code"
NOT_RECORDED = "not recorded at the time of the run"
OLD_DATA, OLD_GENERATOR = "84c5610", "6a58dda"
SIZES = (10, 15, 20, 25)
WORD = {10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive"}
TAU = 0.25 ** 2

DATA = ["results/verify_tightness_light_pilot.jsonl", "results/verify_tightness_light_core.jsonl",
        "results/verify_tightness_light_ext.jsonl"]
SUMMARIES = [f"results/verify_tightness_light_{m}_summary.{e}" for m in ("pilot", "core", "ext") for e in ("json", "txt")]
ANALYSIS = ["results/tightness_sim_test.json", "results/tightness_sim_test.txt", "results/tightness_sim_test.png"]
PROVED = ["results/gn_closed_form.json", "results/gn_closed_form.txt"]
HEARTBEATS = ["results/verify_tightness_light_core_heartbeat.txt", "results/verify_tightness_light_ext_heartbeat.txt"]
TEXT = ["theory/tightsim-data.tex", "theory/gn-data.tex", "code/sims/verify_tightness_light.py", "code/sims/verify_tightness.py",
        "code/checks/analyze_tightness_sim.py", "code/checks/check_gn_closed_form.py"]


def utc(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(rel, text=False):
    """SHA-256 of a file. Files under results/ are hashed as they are (the repository converts no line endings
    there). Sources and .tex files are hashed with Unix line endings, so that the value is the same on every system."""
    p = PAPER / rel
    if not p.exists():
        return None
    b = p.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if text else b).hexdigest()


def git(*a):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        return subprocess.run(["git", *a], cwd=PAPER.parent, capture_output=True, text=True, check=True, env=env).stdout
    except Exception:
        return None


def write(name, obj):
    with open(HERE / name, "w", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1) + "\n")


def ventures():
    rows = []
    for rel in DATA:
        for line in (PAPER / rel).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r["_file"] = rel
                rows.append(r)
    return rows


def completed(r):
    return bool(r.get("ok")) and r.get("status", "completed") == "completed"


def fitted():
    """Model A of analyze_tightness_sim.py, variant (ii): least squares of 1 - r on theta^(-1/2) over the completed
    ventures with theta >= 100, one line per size. The intercept estimates g(n)."""
    out = {}
    rows = [r for r in ventures() if completed(r)]
    for n in SIZES:
        xy = [(float(r["theta"]) ** -0.5, 1.0 - float(r["r"])) for r in rows if r["n"] == n and r["theta"] >= 100]
        k = len(xy)
        mx, my = sum(x for x, _ in xy) / k, sum(y for _, y in xy) / k
        b = sum((x - mx) * (y - my) for x, y in xy) / sum((x - mx) ** 2 for x, _ in xy)
        out[n] = dict(g=my - b * mx, b=b, ventures=k, cells=len({r["theta"] for r in rows if r["n"] == n and r["theta"] >= 100}))
    return out


def proved(n, tau=TAU):
    """g(n) = 1 - E r_inf for needs weights drawn uniformly from {1, 2}, from the closed form of Lemma 134 (lem:gn).
    h is written without its factor 1/sqrt(2 pi), which cancels in every ratio. With k members of weight two:
    F_inf by part (b); the distance L between the market split h(n)/n and the needs-based split; the pivotal
    surplus Pi = n (h(n) - h(n-1)) - h(n); r_inf = F_inf L / (2 Pi). When all weights are equal the two splits
    coincide, L = 0 and r_inf = 0, the convention of check_gn_closed_form.py."""
    B = math.sqrt(1 + tau)
    h = lambda s: s * (B - math.sqrt(1 + tau / s)) if s > 0 else 0.0
    hn = h(n)
    Pi = n * (hn - h(n - 1)) - hn
    total = 0.0
    for k in range(1, n):
        psi, phi, pH = (hn - h(n - k)) / k, h(k) / k, 2 * hn / (n + k)
        F = 1.0 if pH <= psi else min(1.0, (psi - phi) / (pH - phi))
        L = 2 * hn * k * (n - k) / (n * (n + k))
        total += math.comb(n, k) / 2 ** n * F * L / (2 * Pi)
    return 1.0 - total


def macros(rel, prefix):
    text = (PAPER / rel).read_text()
    return {n: re.search(r"\\newcommand\{\\" + prefix + WORD[n] + r"\}\{([^}]*)\}", text).group(1) for n in SIZES}


def gaps():
    fit = fitted()
    ci = json.loads((RES / "tightness_sim_test.json").read_text())["variants"]["(ii) all theta >= 100"]["g_ci"]
    out = {}
    for n in SIZES:
        p = proved(n)
        lo, hi = ci[str(n)]
        out[n] = dict(fitted=fit[n]["g"], proved=p, fitted_minus_proved=fit[n]["g"] - p, fit_slope_b=fit[n]["b"],
                      ventures=fit[n]["ventures"], theta_values=fit[n]["cells"], fitted_interval_90=[lo, hi],
                      proved_inside_interval=bool(lo <= p <= hi))
    return out


def verify():
    bad = 0
    prov = json.loads((HERE / "data_provenance.json").read_text())
    for f in prov["files"]:
        now = sha(f["path"], f["hashed_as"] == "text, Unix line endings")
        if now is None and not f["in_git"]:
            print(f"absent  {f['path']} (only on the author's computer; not part of the committed evidence)")
        elif now != f["sha256"]:
            bad += 1
            print(f"DIFFERS {f['path']}")
        else:
            print(f"ok      {f['path']}" + ("" if f["in_git"] else "   (only on this computer; not committed evidence)"))
    G = gaps()
    mf, mp = macros("theory/tightsim-data.tex", "rsimg"), macros("theory/gn-data.tex", "gnClosed")
    print("\n  n   fitted  (paper)   proved  (paper)   fitted - proved   90% interval of the fitted gap")
    for n in SIZES:
        a, b = f"{G[n]['fitted']:.3f}", f"{G[n]['proved']:.3f}"
        okf, okp = a == mf[n], b == mp[n]
        bad += (not okf) + (not okp)
        print(f" {n:2d}   {a}   ({mf[n]}{'' if okf else ' DIFFERS'})   {b}   ({mp[n]}{'' if okp else ' DIFFERS'})"
              f"   {G[n]['fitted'] - G[n]['proved']:+.3f}             {G[n]['fitted_interval_90'][0]:.3f} to "
              f"{G[n]['fitted_interval_90'][1]:.3f}, proved value {'inside' if G[n]['proved_inside_interval'] else 'outside'}")
    stored = json.loads((HERE / "gaps.json").read_text())["gaps"]
    if any(abs(stored[str(n)][k] - G[n][k]) > 1e-9 for n in SIZES for k in ("fitted", "proved")):
        bad += 1
        print("gaps.json DIFFERS from the values computed now")
    print()
    try:
        bad += not compare((THEORY / "tightsim-data.tex").read_text().splitlines(), generate(),
                           "theory/tightsim-data.tex, all macros and intervals, from the committed outputs")
    except Exception as e:
        bad += 1
        print(f"the generator could not be run ({e!r}); the intervals were not checked")
    print("\nverify:", "passed" if not bad else f"{bad} difference(s)")
    return 1 if bad else 0


def generate(data=None, generator=None):
    """Runs analyze_tightness_sim.py on the three output files in a temporary folder and returns the lines of its macro
    file. data and generator name a commit, and None means the files of the working tree."""
    def blob(commit, rel):
        return subprocess.run(["git", "show", f"{commit}:paper1a/{rel}"], cwd=PAPER.parent, capture_output=True,
                              env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"), check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for d in ("code/checks", "results", "theory"):
            (t / d).mkdir(parents=True)
        for rel in DATA:
            (t / rel).write_bytes(blob(data, rel) if data else (PAPER / rel).read_bytes())
        gen = "code/checks/analyze_tightness_sim.py"
        (t / gen).write_bytes(blob(generator, gen) if generator else (PAPER / gen).read_bytes())
        r = subprocess.run([sys.executable, gen], cwd=t, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                           env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
        out = t / "theory/tightsim-data.tex"
        if not out.exists():
            raise RuntimeError("the generator wrote no macro file: " + r.stderr.strip().splitlines()[-1])
        if r.returncode:
            print("  note: the generator stopped after writing the macro file ("
                  + r.stderr.strip().splitlines()[-1] + "); the diagnostic plot was not drawn")
        return out.read_text().splitlines()


def compare(old, new, what):
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    for a, b in diff:
        print("  expected:", a[:150], "\n  now:     ", b[:150])
    same = not diff and len(old) == len(new)
    print(what + ":", "reproduced line for line" if same else f"{len(diff)} line(s) differ")
    return same


def history():
    then = subprocess.run(["git", "show", f"{OLD_DATA}:paper1a/theory/tightsim-data.tex"], cwd=PAPER.parent,
                          capture_output=True, text=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
                          check=True).stdout.splitlines()
    ok = compare(then, generate(OLD_DATA, OLD_GENERATOR),
                 f"history: theory/tightsim-data.tex of commit {OLD_DATA}, from the generator of {OLD_GENERATOR}")
    return 0 if ok else 1


def rerun():
    print("""A full rerun takes days and is not started from here. From paper1a\\code\\sims, one command per line:
    python verify_tightness_light.py --pilot 10
    python verify_tightness_light.py --core 10 --n 10 15 20 25 --theta 100 200
    python verify_tightness_light.py --ext 10 --n 10 15 20 25 --theta 400 800 1600
The runner appends to results\\verify_tightness_light_<mode>.jsonl and skips the ventures already there, so a rerun from
the start needs the three files moved away first. The number of worker processes (10 above) does not change any
result. It is the count shown by the one saved progress file. The command lines actually typed were not recorded.
Then, from paper1a:
    python code/checks/analyze_tightness_sim.py          (fits, results/tightness_sim_test.*, theory/tightsim-data.tex)
    python code/checks/check_gn_closed_form.py     (proved values, results/gn_closed_form.*, theory/gn-data.tex)""")
    return 0


def grid():
    """The planned ventures per cell, read from the runner's source."""
    src = (CODE / "sims" / "verify_tightness_light.py").read_text()
    seeds = eval(re.search(r"^SEEDS = (\{.*\})", src, re.M).group(1))
    ext_seeds = eval(re.search(r"^EXT_SEEDS = (\{.*\})", src, re.M).group(1))
    pilot = eval(re.search(r"^PILOT = (dict\(.*\))", src, re.M).group(1))
    assert "SEED, TAG, SIGMA = 20261012, 14, 0.25" in src, "the runner's seed line changed"
    return seeds, ext_seeds, pilot


def cells_table():
    seeds, ext_seeds, pilot = grid()
    plan = {"results/verify_tightness_light_pilot.jsonl": lambda n, th: pilot["seeds"],
            "results/verify_tightness_light_core.jsonl": lambda n, th: seeds[n],
            "results/verify_tightness_light_ext.jsonl": lambda n, th: ext_seeds[n]}
    acc = {}
    for r in ventures():
        c = acc.setdefault((r["_file"], r["n"], r["theta"]), dict(records=0, reps=set(), done=set(), check=0,
                                                                  seconds=0.0, oracle=set(), fcheck=set()))
        c["records"] += 1
        c["reps"].add(r["rep"])
        if completed(r):
            c["done"].add(r["rep"])
            c["check"] += r.get("F_exact") is True
        c["seconds"] += float(r.get("seconds") or 0)
        c["oracle"].add(str(r.get("oracle", "field absent")))
        c["fcheck"].add(str(r.get("F_check")))
    out = []
    for (f, n, th), c in sorted(acc.items()):
        out.append(dict(file=f, n=n, theta=th, planned=plan[f](n, th), records=c["records"], completed=len(c["done"]),
                        failed=len(c["reps"] - c["done"]), passed_final_check=c["check"],
                        in_figure=bool(n <= 25 and th >= 100), used_for_g=bool(n <= 25 and th >= 100),
                        used_for_the_low_theta_sentence=bool(n <= 20 and th == 20), worker_hours=round(c["seconds"] / 3600, 3),
                        oracle=sorted(c["oracle"]), second_check=sorted(c["fcheck"])))
    return out


def commits(rel):
    out = git("log", "--follow", "--format=%h %ad %s", "--date=iso-strict", "--", f"paper1a/{rel}")
    return [l for l in (out or "").splitlines() if l.strip()]


def heartbeat(rel):
    p = PAPER / rel
    if not p.exists():
        return dict(path=rel, present=False)
    L = [l for l in p.read_text(errors="replace").splitlines() if l.startswith("[heartbeat")]
    cells = sorted({m.group(0) for l in L for m in [re.search(r"n=\d+ theta=\d+", l)] if m})
    return dict(path=rel, present=True, in_git=False,
                note="exists only on the author's computer; ignored by git and not part of the committed evidence",
                lines=len(L), first_line=L[0][:160] if L else None,
                last_line=L[-1][:160] if L else None, cells_named=cells,
                clock="the runner's local time, day and month only, no year and no time zone")


def changed():
    """Recorded files whose content differs from the commit, line endings aside, and new files of this folder."""
    listed = set(DATA + SUMMARIES + ANALYSIS + PROVED + TEXT)
    out = []
    for l in (git("diff", "--ignore-cr-at-eol", "--numstat", "--", "paper1a") or "").splitlines():
        add, rem, path = l.split("\t")
        if (add, rem) != ("0", "0") and path.replace("paper1a/", "", 1) in listed:
            out.append(path)
    new = (git("ls-files", "--others", "--exclude-standard", "--", "paper1a/results/tightness") or "").split()
    return sorted(out + new)


def record():
    t0 = time.time()
    rows = ventures()
    files = []
    for rel in DATA + SUMMARIES + ANALYSIS + PROVED:
        h = commits(rel)
        files.append(dict(path=rel, role="output", sha256=sha(rel), bytes=(PAPER / rel).stat().st_size,
                          hashed_as="bytes as stored", in_git=True,
                          rows=sum(1 for r in rows if r["_file"] == rel) if rel in DATA else None,
                          first_commit=h[-1] if h else None, last_commit=h[0] if h else None))
    for rel in HEARTBEATS:
        if (PAPER / rel).exists():
            files.append(dict(path=rel, role="progress log", sha256=sha(rel), bytes=(PAPER / rel).stat().st_size,
                              hashed_as="bytes as stored", in_git=False, rows=None, first_commit=None, last_commit=None,
                              note="exists only on the author's computer; ignored by git and not part of the "
                                   "committed evidence"))
    for rel in TEXT:
        h = commits(rel)
        files.append(dict(path=rel, role="macros" if rel.endswith(".tex") else "script", sha256=sha(rel, True),
                          bytes=None, hashed_as="text, Unix line endings", in_git=True, rows=None,
                          first_commit=h[-1] if h else None, last_commit=h[0] if h else None))
    cells = cells_table()
    prov = dict(recorded_utc=utc(), data="Simulated only: no household or external data. Equal-type Gaussian model of "
                "verify_tightness_light.py: z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, 0.25^2), price gap 1, no storage, "
                "needs weights i.i.d. uniform on {1, 2}, T = round(theta n^1.5) markets.",
                seeds=dict(master=20261012, tag=14, venture="[20261012, 14, n, theta, rep], stored with each result",
                           bootstrap_of_the_fits="[20261029, variant], 2,000 replicates (analyze_tightness_sim.py)",
                           closed_form_check="20261102 (check_gn_closed_form.py, its Monte Carlo check only)"),
                files=files, cells=cells)
    write("data_provenance.json", prov)
    G = gaps()
    write("gaps.json", dict(what="Limiting gap g(n) = lim over theta of 1 - r, r = F L / (2 Pi), at four sizes. fitted: "
                            "intercept of 1 - r = g + b theta^(-1/2) over the saved ventures with theta >= 100 "
                            "(analyze_tightness_sim.py, variant (ii)). proved: the closed form of Lemma lem:gn with noise "
                            "variance 1/16 and needs weights uniform on {1, 2} (check_gn_closed_form.py).",
                            gaps={str(n): G[n] for n in SIZES},
                            paper_macros=dict(fitted=macros("theory/tightsim-data.tex", "rsimg"),
                                              proved=macros("theory/gn-data.tex", "gnClosed"))))
    env = dict(recorded_utc=utc(), python=platform.python_version(), os=platform.platform(), machine=platform.node(),
               cores=os.cpu_count(), git=dict(commit=(git("rev-parse", "HEAD") or "").strip(),
                                              branch=(git("rev-parse", "--abbrev-ref", "HEAD") or "").strip()),
               note="Environment of this record step only (hashes, fits, closed form; standard library). The simulation "
                    "ran on the author's computers in October 2026, and its environment was " + NOT_RECORDED[:12] + ". "
                    "See run_manifest.json.")
    write("environment.json", env)

    def run_entry(rel, mode, command_form):
        mine = [r for r in rows if r["_file"] == rel]
        h = commits(rel)
        return dict(
            output=rel, mode=mode,
            command=dict(value=NOT_RECORDED, nearest_evidence=f"the usage line in the docstring of "
                         f"code/sims/verify_tightness_light.py: {command_form}"),
            start_utc=dict(value=NOT_RECORDED, nearest_evidence=f"first commit that holds the file: {h[-1] if h else None}"),
            end_utc=dict(value=NOT_RECORDED, nearest_evidence=f"last commit that changed the file: {h[0] if h else None}"),
            duration=dict(value=NOT_RECORDED, nearest_evidence=f"sum of the field 'seconds' over the {len(mine)} records: "
                          f"{sum(float(r.get('seconds') or 0) for r in mine) / 3600:.2f} hours of one worker process"),
            exit_status=dict(value=NOT_RECORDED, nearest_evidence="every record has ok = true and status = completed"
                             if all(completed(r) for r in mine) else "some records are not completed; see cells"),
            rows_before=dict(value=NOT_RECORDED, nearest_evidence="the file is append-only; its commits are in history"),
            rows_after=len(mine), history=h,
            seed="[20261012, 14, n, theta, rep] per venture, stored in each record", deterministic=True, resumable=True,
            solver=dict(name="HiGHS through highspy (code/nbcore.py), one thread per worker; exhaustive table or LP "
                        "branch and bound above (fields 'oracle' and 'F_check' of the records, listed per cell in "
                        "data_provenance.json)",
                        version=dict(value=NOT_RECORDED, nearest_evidence="a comment in verify_tightness_light.py names "
                                     "HiGHS 1.15.1; the records store no version")),
            threads=dict(value=NOT_RECORDED, nearest_evidence="the runner sets one thread per worker process; the number "
                         "of workers is typed on the command line and was not saved"),
            machine=dict(value=NOT_RECORDED, nearest_evidence="commit messages of the history above"),
            git_commit_at_run=dict(value=NOT_RECORDED, nearest_evidence="the commits of the history above"))

    M = HERE / "run_manifest.json"
    man = json.loads(M.read_text()) if M.exists() else dict(events=[])
    man["events"] = [e for e in man["events"] if e.get("event") != "reconstructed"]
    man["events"].insert(0, dict(
        event="reconstructed", reconstructed_utc=utc(),
        note="The runner kept no manifest. This entry is rebuilt from the saved records, the runner's source, the "
             "progress files and git history. A field that was not saved says so and names the nearest evidence.",
        runs=[run_entry(DATA[0], "--pilot", "python verify_tightness_light.py --pilot [workers]"),
              run_entry(DATA[1], "--core", "python verify_tightness_light.py --core [workers] [--n ...] [--theta ...]"),
              run_entry(DATA[2], "--ext", "python verify_tightness_light.py --ext [workers] [--n ...] [--theta ...]")],
        progress_files=[heartbeat(h) for h in HEARTBEATS],
        intervals=dict(printed_since="2026-11-11", note="The bootstrap of analyze_tightness_sim.py resamples only the cells "
                       "that enter a fit, in a fixed order, so the printed intervals follow from the committed output "
                       "files alone. 'repro.py verify' regenerates them and compares every line.",
                       history=f"In an earlier version the paper printed intervals written (commit "
                               f"{OLD_DATA}) by the generator of commit {OLD_GENERATOR}, whose bootstrap drew for every "
                               "cell of the files. 'repro.py history' reproduces that file.")))
    man["events"].append(dict(event="record", step="hashes, fits and closed form", command="python results/tightness/repro.py record",
                              cwd="paper1a", start_utc=utc(t0), end_utc=utc(), duration_seconds=round(time.time() - t0, 1),
                              exit_status=0, seed=None, deterministic=True, resumable=False, solver=None, threads=1,
                              inputs={f["path"]: f["sha256"] for f in files if f["role"] != "macros"},
                              outputs=["results/tightness/data_provenance.json", "results/tightness/gaps.json",
                                       "results/tightness/environment.json"],
                              versions=dict(python=platform.python_version(), os=platform.platform()),
                              git=dict(commit=env["git"]["commit"], branch=env["git"]["branch"],
                                       files_that_differ_from_the_commit=changed())))
    write("run_manifest.json", man)
    print("record written:", ", ".join(["data_provenance.json", "gaps.json", "environment.json", "run_manifest.json"]))
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("verify", "history", "rerun", "record"):
        print(__doc__)
        sys.exit(2)
    sys.exit(dict(verify=verify, history=history, rerun=rerun, record=record)[mode]())
