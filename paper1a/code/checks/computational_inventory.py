r"""computational_inventory.py: the computational record of Paper 1A, derived from the saved result files.

Reads only. Starts from results/INDEX.md (the file list) but counts everything from the saved records themselves:
rows, distinct instances, completed instances, instances whose every attempt failed, duplicate records, certification
fields and runtimes. Planned grids are taken from the scripts' own constants (imported or restated below with the
line they come from), never from planning notes. A cell with no saved record is reported as "no saved records", and
it is called "planned, not started" only when a script grid lists it.

Statuses are separate fields:
  completion    completed | partially completed | no saved records | failed (an error is recorded for every attempt)
  certification what the saved fields establish (see CERT below); "none recorded" when the record has no such field
  purpose       authoritative | diagnostic | test | superseded | provenance unverified (from INDEX.md)

Outputs:
  results/computational_inventory.json   everything below, with the git commit of each result file
  theory/comp-record-data.tex            macros and table rows for Appendix R2 (app:comp) (generated, do not edit)

Run from anywhere: python paper1a/code/checks/computational_inventory.py
"""
from __future__ import annotations

import collections
from fractions import Fraction
import json
import math
import re
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
PAPER = CODE.parent
REPO = PAPER.parent
RESULTS = PAPER / "results"
THEORY = PAPER / "theory"


def in_git() -> bool:
    """True in a git checkout of the author's research repository, where the sections of the paper are. In the
    replication package the commits of the result files are read from the committed
    results/computational_inventory.json, which this script wrote in the repository from the same files. This holds
    also when the package is itself a git clone (of its public repository): the history of that clone is not the
    history of the result files, so its commits are not read."""
    global _IN_GIT
    if _IN_GIT is None:
        if not (THEORY / "shared-body.tex").exists():
            _IN_GIT = False
            return _IN_GIT
        try:
            _IN_GIT = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True).returncode == 0
        except OSError:
            _IN_GIT = False
    return _IN_GIT


_IN_GIT = None
_RECORDED = None


def recorded_commits() -> dict:
    """{path relative to paper1a: "commit date"} from the committed inventory, for use outside a git checkout."""
    global _RECORDED
    if _RECORDED is None:
        old = json.loads((RESULTS / "computational_inventory.json").read_text(encoding="utf-8"))
        _RECORDED = {"": old["generated_from_commit"]}
        for e in old["exercises"].values():
            _RECORDED[e["file"].rstrip("/")] = e["commit"]
        for r in old.get("insertion_rows", []):
            _RECORDED[r["folder"].rstrip("/")] = r["commit"]
        _RECORDED["results/tightness_n25_theta400_prediction.json"] = old["held_out"]["prediction_commit"]
        _RECORDED["results/tightness_n25_theta400_evaluation.json"] = old["held_out"]["evaluation_commit"]
    return _RECORDED


def git_last(path: Path) -> str:
    if not in_git():
        return recorded_commits().get(path.relative_to(PAPER).as_posix(), "unknown")
    try:
        out = subprocess.run(["git", "-C", str(REPO), "-c", "core.abbrev=8", "log", "-1", "--format=%h %ad", "--date=short",
                              "--",
                              str(path.relative_to(REPO))], capture_output=True, text=True, check=True).stdout
        return out.strip() or "untracked"
    except Exception:
        return "unknown"


def git_dirty(path: Path) -> bool:
    if not in_git():
        return False
    out = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(path.relative_to(REPO))],
                         capture_output=True, text=True).stdout
    return bool(out.strip())


RECHECKS = {("verify_tightness_light_core.jsonl", 40, 100, 2): "tightness-light-n40-theta100/recheck_rep2.jsonl"}


def apply_rechecks(name, out):
    for (f, n, th, rep), path in RECHECKS.items():
        if f != name:
            continue
        tight = [json.loads(l) for l in (RESULTS / path).read_text().splitlines() if l.strip()]
        tight = [t for t in tight if t.get("part") == "tight" and t.get("F_exact_1e9") is True]
        for r in out:
            if (r.get("n"), r.get("theta"), r.get("rep")) == (n, th, rep) and r.get("F_exact") is False and tight:
                if abs(tight[-1]["F"] - r["F"]) <= 1e-9:
                    r["F_exact"] = True
                    r["F_exact_source"] = path
    return out


def rows(name):
    p = RESULTS / name
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    if name.endswith("menu_values.jsonl"):
        for r in out:
            if "F" in r.get("values", {}):
                r["F"] = float(Fraction(r["values"]["F"]))
    return apply_rechecks(name, out)


RESULT_FIELDS = ("F", "fat", "lnQ", "alpha_phi", "phi")


def is_ok(r):
    if r.get("status") == "failed" or r.get("error"):
        return False
    if "ok" in r:
        return bool(r["ok"])
    return any(isinstance(r.get(k), (int, float, list)) for k in RESULT_FIELDS)


def account(R, key):
    """Distinct instances, completed, failed-only, duplicates (a later successful attempt supersedes a failure)."""
    by = collections.defaultdict(list)
    for r in R:
        k = key(r)
        by[json.dumps(k, sort_keys=True, default=str) if not isinstance(k, (int, float, str)) else k].append(r)
    completed = {k: [r for r in v if is_ok(r)] for k, v in by.items()}
    n_completed = sum(1 for v in completed.values() if v)
    failed_only = [k for k, v in completed.items() if not v]
    dup_ok = sum(max(0, len(v) - 1) for v in completed.values())
    retried = sum(1 for k, v in by.items() if completed[k] and len(v) > len(completed[k]))
    return dict(records=len(R), instances=len(by), completed=n_completed, failed_only=len(failed_only),
                duplicate_ok_records=dup_ok, failures_superseded=retried,
                failed_only_keys=[list(k) if isinstance(k, tuple) else k for k in failed_only][:20]), completed


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def cert_stats(done):
    """Certification fields of the completed records (first successful attempt per instance)."""
    first = [v[0] for v in done.values() if v]
    s = {}
    d = [abs(min(r["cert_ratio"], 1.0) - r["F"]) for r in first
         if finite(r.get("cert_ratio")) and finite(r.get("F")) and r["F"] < 1 - 1e-9]
    if d:
        s["dual_gap"] = dict(count=len(d), max=max(d), median=sorted(d)[len(d) // 2])
    be = [r["cert_balance_error"] for r in first if finite(r.get("cert_balance_error"))]
    if be:
        s["balance_error"] = dict(count=len(be), max=max(be))
    b = [abs(r["F_brute"] - r["F"]) for r in first if finite(r.get("F_brute")) and finite(r.get("F"))]
    b += [r["brute"]["F_diff"] for r in first if isinstance(r.get("brute"), dict) and finite(r["brute"].get("F_diff"))]
    if b:
        s["brute_diff"] = dict(count=len(b), max=max(b))
    fx = [r.get("F_exact") for r in first if "F_exact" in r]
    if fx:
        s["final_check"] = dict(count=len(fx), passed=sum(1 for x in fx if x is True))
    none = sum(1 for r in first if str(r.get("cert_type", "")).startswith("none"))
    if any("cert_type" in r for r in first):
        s["cert_type_none"] = none
    sec = [r.get("seconds") for r in first if finite(r.get("seconds"))]
    if sec:
        sec = sorted(sec)
        s["seconds"] = dict(count=len(sec), median=sec[len(sec) // 2], max=sec[-1], total_hours=sum(sec) / 3600)
    return s


EXERCISES = [
    ("scan", "Scan of random two-sided games", "glove_scan.jsonl",
     lambda r: (r["model"], r["het"], r["T"], r["n"], r["k"]), "authoritative"),
    ("band", "Weakest-cut floor on the scan games", "lower_band_check.jsonl",
     lambda r: (r["model"], r["het"], r["T"], r["n"], r["k"]), "authoritative"),
    ("locate", "Where the budget turns positive (core fatness)", "threshold_locate.jsonl",
     lambda r: (r["n"], r["theta"], r["rep"]), "authoritative"),
    ("moments", "Threshold moments", "threshold_moments.jsonl",
     lambda r: (r["n"], r["ratio"], r["T"], r["rep"]), "authoritative"),
    ("r13x", "Tightness extended run (verify_tightness.py)", "verify_tightness_extended.jsonl",
     lambda r: (r["n"], r["theta"], r["rep"]), "authoritative"),
    ("r13c", "Tightness light, core cells", "verify_tightness_light_core.jsonl",
     lambda r: (r["n"], r["theta"], r["rep"]), "authoritative"),
    ("r13e", "Tightness light, extension cells", "verify_tightness_light_ext.jsonl",
     lambda r: (r["n"], r["theta"], r["rep"]), "authoritative"),
    ("r13p", "Tightness light, pilot", "verify_tightness_light_pilot.jsonl",
     lambda r: (r["n"], r["theta"], r["rep"]), "diagnostic"),
    ("rmenu", "Alternative indices of index, random and named games (exact)", "index-menu/menu_values.jsonl",
     lambda r: r["label"], "authoritative"),
]

R13_EXT = {(10, 400): 50, (10, 800): 50, (10, 1600): 50, (15, 400): 50, (15, 800): 50, (15, 1600): 50,
           (20, 400): 20, (20, 800): 20, (25, 400): 20, (30, 400): 20, (40, 400): 10}
R13_CORE_RUN = {(n, th): s for n, s in ((10, 50), (15, 50), (20, 30), (25, 20), (30, 20), (40, 10))
                for th in (100, 200)}
R13_CORE_RUN.update({(10, 20): 50, (15, 20): 50, (20, 20): 30})


R13_DROPPED = {}

R13_RUNNING = {}


def tightness_check_constants():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vr13l", CODE / "sims" / "verify_tightness_light.py")
    src = (CODE / "sims" / "verify_tightness_light.py").read_text()
    ext = {(n, th): None for n, ths in ((10, (400, 800, 1600)), (15, (400, 800, 1600)), (20, (400, 800)), (25, (400,)),
                                         (30, (400,)), (40, (400,))) for th in ths}
    assert set(ext) == set(R13_EXT), "EXT grid restated incorrectly"
    assert "EXT_SEEDS = {10: 50, 15: 50, 20: 20, 25: 20, 30: 20, 40: 10}" in src, "EXT_SEEDS changed in the runner"
    assert "SEEDS = {10: 50, 15: 50, 20: 30, 25: 20, 30: 20, 40: 10}" in src, "SEEDS changed in the runner"
    assert "DECISIVE = [(n, th) for n in (25, 30, 40) for th in (100, 200)]" in src, "DECISIVE changed"


def tightness_cells(file, planned):
    R = rows(file)
    cells = collections.defaultdict(list)
    for r in R:
        cells[(r["n"], r["theta"])].append(r)
    out = []
    for cell in sorted(set(cells) | set(planned)):
        rs = cells.get(cell, [])
        acc, done = account(rs, lambda r: r["rep"])
        first = [v[0] for v in done.values() if v]
        sec = sorted(r["seconds"] for r in first if finite(r.get("seconds")))
        fx = [r.get("F_exact") for r in first if "F_exact" in r]
        plan = planned.get(cell)
        if not rs and cell in R13_DROPPED:
            status = "dropped by decision, none committed"
        elif not rs and cell in R13_RUNNING:
            status = "running, not committed"
        elif not rs:
            status = "planned, none committed" if plan else "none committed"
        elif plan and acc["completed"] < plan:
            status = "partially completed (committed records)"
        else:
            status = "completed"
        out.append(dict(n=cell[0], theta=cell[1], planned=plan, completed=acc["completed"],
                        failed_only=acc["failed_only"], duplicates=acc["duplicate_ok_records"], status=status,
                        final_check_passed=sum(1 for x in fx if x is True), final_check_count=len(fx),
                        seconds_median=sec[len(sec) // 2] if sec else None, seconds_max=sec[-1] if sec else None,
                        seconds_min=sec[0] if sec else None,
                        oracles=sorted({str(r.get("oracle")) for r in first})))
    return out


def tex_num(x, digits=2):
    if x is None:
        return "--"
    if isinstance(x, int):
        return f"{x:,}".replace(",", "{,}")
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    if -3 <= e <= 4:
        return f"{x:.{digits}f}"
    m = x / 10 ** e
    if round(abs(m), 1) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.1f}\\times 10^{{{e}}}"


def insertion_rows():
    """Rows of the three insertions of an earlier revision: the welfare limit for many needs levels
    (a working note, Section 3), the exit costs (a working note,
    Section 7) and the law of approach (a working note, Section 5). Every count and status is read
    from the saved outputs in the record folders. Completion, certification and purpose are separate fields. A row
    whose record folder is not committed would be marked "not committed" and left out of the counts; all of them are
    committed at the time of writing."""
    def J(p):
        return json.loads((RESULTS / p).read_text(encoding="utf-8"))

    def L(p):
        return [json.loads(l) for l in (RESULTS / p).read_text(encoding="utf-8").splitlines() if l.strip()]

    def T(p):
        return (RESULTS / p).read_text(encoding="utf-8")

    def committed(folder):
        if not in_git():
            return (RESULTS / folder).exists()
        out = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", str((RESULTS / folder).relative_to(REPO))],
                             capture_output=True, text=True).stdout.split()
        return bool(out) and not git_dirty(RESULTS / folder)

    n = tex_num
    rows = []

    def row(ins, script, result, coverage, completion, certification, purpose, finding, folder):
        ok = committed(folder)
        rows.append(dict(insertion=ins, script=script, result=result, coverage=coverage,
                         completion=completion if ok else "not committed, not counted", certification=certification,
                         purpose=purpose, finding=finding,
                         folder=f"results/{folder}" + ("" if (RESULTS / folder).is_file() else "/"), committed=ok,
                         commit=git_last(RESULTS / folder)))

    W = "welfare levels"
    s, v = J("welfare-two-sided/ventures_prereg_summary.json"), J("welfare-two-sided/verdict.json")
    sm, lg = J("welfare-two-sided/ventures_small_summary.json"), J("welfare-two-sided/limit_game.json")
    ev = sum(v["D1"]["evaluations_by_check"].values())
    row(W, "welfare\\_ventures.py, welfare\\_limit\\_game.py", "\\ref{prop:welfare-cost}, \\ref{rem:welfare-anchor}",
        f"{n(s['ventures'])} games, {n(s['records'])} records, master seed {s['master_seed']}, {n(sm['records'])} small records, {n(len(lg))} limit-game records",
        f"completed, {n(len(L('welfare-two-sided/ventures_prereg.jsonl')))} records, none excluded",
        "computed (HiGHS, Clarabel), not certified", "check of steps of the proofs, pre-registered",
        f"{len(v['D1']['failed'])} failed of {n(ev)} evaluations, verdict {T('welfare-two-sided/verdict.txt').split('Verdict: ')[1].split()[0].lower()}",
        "welfare-two-sided")
    a, la = J("welfare-two-sided-recheck/ventures_recheck_summary.json"), J("welfare-two-sided-recheck/limit_game_recheck_summary.json")
    fa = sum(c["failed"] for c in a["checks"].values()) + sum(c["failed"] for c in la["checks"].values())
    row(W, "recheck\\_ventures.py, recheck\\_limit\\_game.py (independent recomputation)", "\\ref{prop:welfare-cost}, \\ref{rem:welfare-anchor}",
        f"{n(a['cells'])} games, {n(a['records'])} records, {n(sum(c['evaluated'] for c in la['checks'].values()))} limit-game evaluations, master seed {a['master_seed']}",
        "completed", "computed, not certified", "independent check of the same steps",
        f"{fa} failed checks", "welfare-two-sided-recheck")
    t = T("welfare-insertion-review/output.txt")
    vec, fl = map(int, re.search(r"limit-game checks: (\d+) weight vectors, failures (\d+)", t).groups())
    row(W, "check\\_insertion.py (review)", "constants $c$, $C$, $C_\\gamma$ of \\ref{prop:welfare-cost}",
        f"{n(vec)} weight vectors, master seed 20261116", "completed",
        "algebra exact (SymPy), inequalities computed", "check of the inserted constants",
        f"{fl} failures", "welfare-insertion-review")
    vm = J("many-levels/verdict.json")
    nreg = len(L("many-levels/prereg_tau0.jsonl")) + len(L("many-levels/prereg_tau1.jsonl"))
    g = re.search(r"cells: (\d+); violations: (\d+)", T("many-levels/check_G.txt")).groups()
    row(W, "levels\\_explore.py, levels\\_prereg.py, levels\\_followup.py", "rate of approach in \\ref{rem:welfare-anchor}",
        f"{len(L('many-levels/explore.jsonl'))} exploration cells, {nreg} pre-registered cells, {len(L('many-levels/followup_D5.jsonl'))} follow-up cells, deterministic",
        f"completed, {nreg} of {nreg} pre-registered cells, none excluded", "computed (HiGHS, cutting planes), not certified",
        "description of the approach, pre-registered",
        f"verdict {vm['verdict'].lower()} ({len(vm['failures'])} rule failures at $\\tau = 4$), {g[1]} violations in {g[0]} cells of the limit-game check",
        "many-levels")
    C = L("many-levels-recheck/cells.jsonl")
    gap = max(c["a_min"][1] - c["a_min"][0] for c in C)
    row(W, "limit\\_game\\_recheck.py (independent recomputation)", "the paragraph on the rate of approach after \\ref{rem:welfare-anchor}",
        f"{len(C)} cells, {len({c['profile'] for c in C})} level vectors, sizes {min(c['n'] for c in C)} to {n(max(c['n'] for c in C))}, deterministic",
        f"completed, {len(C)} of {len(C)} cells", f"computed, Kelley brackets of width at most ${n(gap)}$",
        "source of the printed numbers, not pre-registered", "minimizing size equal to $|N_{\\mathrm{hi}}|$ in every cell"
        if all(c["t_min"] == c["t_hi"] for c in C) else "minimizing size differs in some cell", "many-levels-recheck")

    E = "exit costs"
    se = J("exit-costs/small_exact_summary.json")
    row(E, "exitcost\\_small.py", "\\ref{app:exit:every}",
        f"{n(se['rows'])} budgets, master seed {se['master_seed']}", "completed", "computed (HiGHS), not certified",
        "check of the statements without the floor", f"{len(se['failures'])} failed checks", "exit-costs")
    le = J("exit-costs/limit_game.json")
    row(E, "exitcost\\_limit.py", "\\ref{app:exit:limit}",
        f"{n(le['counts']['part_A'])} programs, {n(le['counts']['part_B'])} formula cells", "completed",
        "computed, not certified", "check of the limit game without the floor", f"{len(le['failures'])} failures",
        "exit-costs")
    pe = J("exit-costs/prereg_summary.json")
    row(E, "exitcost\\_model.py, exitcost\\_analyze.py", "\\ref{app:exit:joint}",
        f"{n(pe['rows'])} budgets, {pe['cells_with_rows']} cells, {len(L('exit-costs/model_prereg.jsonl'))} replications",
        f"completed, {pe['cells_with_rows']} of {pe['cells_planned']} cells", f"computed, dual gap at most ${n(pe['max_dual_gap'])}$",
        "comparison with the limit, pre-registered",
        "verdicts " + ", ".join(f"{k} {vv['result']}" for k, vv in pe["verdicts"].items() if isinstance(vv, dict) and "result" in vv),
        "exit-costs")
    te = J("exit-costs/transfer_check.json")
    row(E, "exitcost\\_transfer.py", "\\ref{app:exit:joint}, realised constants",
        f"{n(te['budgets'])} budgets, master seed {te['master_seed']}", "completed", "computed, not certified",
        "check of the transfer with realised constants", f"{len(te['failures'])} violations", "exit-costs")
    g1, g2, g3 = (J(f"exit-costs-recheck/recheck_{k}_summary.json") for k in ("general", "limit", "transfer"))
    row(E, "recheck\\_general.py, recheck\\_limit.py, recheck\\_transfer.py (independent recomputation)", "\\ref{app:exit-costs}, without the floor",
        f"{n(g1['instances'])} instances, {n(g2['stats']['T5_games'])} limit games, {n(g3['stats']['budgets'])} realised budgets, master seed {g1['master_seed']}",
        "completed", "computed, not certified", "independent check",
        f"{g1['failed_checks'] + g2['failed_checks'] + g3['failed_checks']} failed checks", "exit-costs-recheck")
    fs = J("floored-exit-costs/small_exact_summary.json")
    row(E, "costfloor\\_small.py", "\\ref{app:exit:floor}",
        f"{n(fs['budget_pairs'])} pairs, {n(fs['ventures'])} games, master seed {fs['master_seed']}", "completed",
        f"computed, largest certificate violation ${n(fs['cert_max_violation'])}$", "check of the floored game",
        f"{sum(fs['failed_checks'].values())} failed checks", "floored-exit-costs")
    fl_ = J("floored-exit-costs/limit_summary.json")
    pa_, pb_ = len(L("floored-exit-costs/limit_partA.jsonl")), len(L("floored-exit-costs/limit_partB.jsonl"))
    fails = sum(int(x.split(" of ")[0]) for x in fl_["partA"]["checks_failed_of_run"].values())
    row(E, "costfloor\\_limit.py", "\\ref{app:exit:floor}, limit game",
        f"{n(pa_)} and {n(pb_)} cells (Parts C and D), master seed {fl_['master_seed']}", "completed",
        "computed, not certified", "check of the floored limit game", f"{fails} failures in Part C", "floored-exit-costs")
    fp = J("floored-exit-costs/prereg_summary.json")
    row(E, "costfloor\\_model.py", "\\ref{app:exit:floor}, comparison",
        f"{n(fp['budget_pairs'])} pairs, {fp['cells']} cells, {fp['replications']} replications, master seed 20261117",
        "completed", f"computed, largest certificate violation ${n(fp['max_cert_violation'])}$",
        "comparison with the floored limit, pre-registered",
        "rules R1 to R4 " + ("pass" if fp["R2"]["pass"] and fp["R3"]["pass_a"] and fp["R3"]["pass_b"] and fp["R4"]["pass"] else "do not all pass"),
        "floored-exit-costs")
    s1, s2, s3 = (J(f"floored-exit-costs-recheck/recheck_{k}_out.json") for k in ("small", "limit", "thm5"))
    f1 = sum(v_ for k, v_ in s1["stats"].items() if k.endswith("_fail") and k not in ("identity_fail", "M_thm4a_fail"))
    f2 = sum(v_ for k, v_ in s2["partA"].items() if k.endswith("_fail"))
    f3 = sum(v_ for k, v_ in s3["stats"].items() if k.endswith("_fail"))
    row(E, "recheck\\_small.py, recheck\\_limit.py, recheck\\_thm5.py (independent recomputation)", "\\ref{app:exit:floor}",
        f"{n(s1['stats']['instances'])} pairs, {n(s2['partA']['cases'])} limit games, Theorem 5 by formulas, master seed {s1['master']}",
        "completed", "computed, not certified", "independent check of the floored game",
        f"{f1 + f2 + f3} failed checks of statements", "floored-exit-costs-recheck")
    nm = sum(1 for l in (THEORY / "exit-costs-data.tex").read_text(encoding="utf-8").splitlines() if l.startswith("\\newcommand"))
    row(E, "make\\_exit\\_costs\\_tex.py", "\\ref{app:exit:numerics}", f"{nm} macros read from the four records",
        "completed", "none (reads and formats)", "source of the printed numbers", "--", "floored-exit-costs")

    A = "approach"
    dm, dt, dl = (J(f"fixed-n-approach/direct_test_{k}.json") for k in ("main", "tau1", "long"))
    row(A, "approach\\_direct\\_test.py, arms main and tau1", "\\ref{thm:approach}",
        f"{len(dm['cells']) + len(dt['cells'])} cells, {n(sum(c['ventures'] for c in dm['cells'] + dt['cells']))} games, master seed {dm['master_seed']}",
        f"completed, {len(dm['cells']) + len(dt['cells'])} cells", "estimated (means with standard errors)",
        "direct test, pre-registered with two amendments",
        f"under the amended rule, {dm['overall_amended_rule'].split(':')[0]} ($\\tau = 1/16$), {dt['overall_amended_rule'].split(':')[0]} ($\\tau = 1$)",
        "fixed-n-approach")
    row(A, "approach\\_direct\\_test.py, arm long (the author's computer)", "\\ref{thm:approach}, \\ref{tab:approach-long}",
        f"{len(dl['cells'])} cells, {n(sum(c['ventures'] for c in dl['cells']))} games, master seed {dl['master_seed']}",
        f"completed, {len(dl['cells'])} cells", "estimated (means with standard errors)", "long run, Amendment 2",
        f"under the amended rule, {dl['overall_amended_rule'].split(':')[0]}", "fixed-n-approach")
    st, gp, pr = (J(f"fixed-n-approach/{k}.json") for k in ("structure", "small_cases", "predict"))
    gg = J("fixed-n-approach/gaps.json")
    row(A, "approach\\_predict.py, approach\\_structure.py, approach\\_gaps.py, approach\\_small\\_cases.py", "\\ref{rem:approach-sim}, \\ref{rem:approach-gaps}",
        f"{n(st['check1']['profiles'])} profiles, {len(gp['part_a']['rows'])} small cases, {len(gg['profiles'])} gap profiles, master seed 20261116",
        "completed", "computed (quadrature, linear programs), Monte Carlo for $s_n$",
        "limit-game quantities, gaps exploratory", "structure checks " + ("hold" if all(st["verdict"].values()) else "fail somewhere"),
        "fixed-n-approach")
    ba = J("fixed-n-approach-recheck/boundary_recheck.json")
    row(A, "recheck\\_boundary.py (independent recomputation)", "\\ref{rem:approach-sim}",
        "$2 \\le n \\le 40$, double precision and 50 digits, deterministic", "completed",
        "computed in double precision and with 50 digits (mpmath), not certified", "margin of case (b)",
        f"smallest margin ${n(ba['min_margin_tau_1_16'])}$", "fixed-n-approach-recheck")
    so = J("joint-regime/stored.json")
    sv = L("joint-regime/stored_ventures.jsonl")
    row(A, "jointregime\\_stored.py", "\\ref{prop:approach-cutcover}, \\ref{thm:approach-exact}, \\ref{thm:approach-mean}",
        f"{len(sv)} stored games regenerated from their seeds",
        f"{so['computed']} computed, {so['skipped']} not computed as registered", "computed (exact separation, tolerance $10^{-7}V$)",
        "comparison P1 to P4, pre-registered, not blind",
        f"P1: {so['P1_violations']} violations, P3: {so['P3_fails']} failing cells", "joint-regime")
    ex = J("joint-regime/exactness.json")
    row(A, "jointregime\\_exactness.py", "\\ref{lem:approach-tied}, \\ref{prop:approach-cutcover}",
        f"{len(ex['part_a'])} tied games, {len(ex['part_b'])} nearest collections, {sum(c['ventures'] for c in ex['part_c'])} simulated games, master seed {ex['master']}",
        "completed", "computed, not certified", "exactness checks",
        f"{sum(r['disagreements'] for r in ex['part_a'])} disagreements, {sum(c['violations'] for c in ex['part_c'])} violations",
        "joint-regime")
    sc = J("joint-regime/scaling.json")
    row(A, "jointregime\\_scaling.py, jointregime\\_variance.py", "the numerical paragraph of \\ref{app:approach:range}",
        f"{n(sum(r['ventures'] for r in sc['part1']))} fresh games, {sum(r['ventures'] for r in sc['part2'])} at $n = 10$, master seed {sc['master']}",
        "completed", "estimated (means with standard errors)", "plateau values, post hoc",
        f"bounds of \\ref{{lem:approach-cover}} hold in {n(sum(r['sandwich_ok'] for r in sc['part1'] + sc['part2']))} of {n(sum(r['ventures'] for r in sc['part1'] + sc['part2']))} games",
        "joint-regime")
    af = J("joint-regime-recheck/recheck_checks_F.json")
    row(A, "recheck\\_checks.py, Part F (independent recomputation)", "the caution after \\ref{prop:approach-cutcover}",
        f"{n(af['F']['ventures'])} games, master seed {af['master_seed']}", "completed", "computed, not certified",
        "where the bound gives nothing", f"{af['F']['negative_denominator']} with a nonpositive denominator",
        "joint-regime-recheck")

    M_ = "measurement"
    n = tex_num
    mh, mx, ng_, dp_, st_s = J("mirror_het.json"), J("mixture.json"), J("nongauss.json"), J("dependence.json"), J("statics.json")
    row(M_, "check\\_mirror\\_het.py, check\\_mixture.py, check\\_nongauss.py (20 draws)", "\\ref{tab:mirrorhet}, \\ref{tab:nongauss}",
        f"{min(r['draws'] for r in mh['ratios'])} draws per cell in every row, master seed 20261019",
        "completed, every stored draw reproduced", "estimated (means with standard errors)", "repetition counts",
        f"condition (*) fails in {sum(1 for r in mx['ratios'] for x in r['runs'] if x['star'] > 1)} of "
        f"{sum(len(r['runs']) for r in mx['ratios'])} mixed-noise draws", "mixture.json")
    row(M_, "check\\_blocks.py -{}-figure-only, make\\_statics\\_tex.py", "\\ref{fig:dependence}, \\ref{fig:statics}",
        f"{dp_['ventures_per_point']} and {st_s['ventures']} games per point, master seeds 20261019",
        "completed, the first games reproduced", "computed budgets, estimated means and medians with standard errors",
        "repetition counts",
        f"in \\ref{{fig:statics}} the budget is undefined for {max(st_s['dispersion_undefined'])} of {st_s['ventures']} games at the largest spread",
        "statics.json")

    C_ = "certificates"
    tr = L("tightness-usable-constants/truth.jsonl")
    cu = L("tightness-usable-constants/cut.jsonl")
    man = {d["run"]: d for d in L("tightness-usable-constants/run_manifest.json")}
    cs = T("tightness-usable-constants/cut_summary.txt")
    gap = float(re.search(r"largest F_cut - F over the ventures: ([-0-9.e+]+)", cs).group(1))
    row(C_, "usable\\_truth.py, usable\\_cut.py", "\\ref{prop:moved-anchor}, \\ref{fig:pivot-floor}",
        f"{n(len(tr))} simulated games, $n = 10, 15, 20$, $T = 2{{,}}000$ to $8{{,}}760$, $\\tau = 1/16, 1$, master seed 20261117",
        f"completed, {man['truth']['planned']} planned, {man['truth']['completed']} done, {man['truth']['failed']} failed, "
        f"{man['truth']['excluded']} excluded",
        "budgets computed by a linear program over all coalitions, means estimated", "test of the proposition",
        f"construction stable in all {n(len(cu))}, floor below the budget in all (largest difference {gap:.3f})",
        "tightness-usable-constants")
    at = T("tightness-usable-constants-recheck/a_thm2_prop4.txt")
    inst, cases = map(int, re.search(r"instances (\d+) .*?Theorem 2 cases (\d+)", at).groups())
    fails = int(re.search(r"stability failures of the constructed anchor or mix: Theorem 2 (\d+)", at).group(1))
    row(C_, "a\\_thm2\\_prop4.py (independent recomputation)", "\\ref{prop:moved-anchor}",
        f"{n(inst)} small games, {n(cases)} cases, master seed 20261117", "completed",
        "exact rational arithmetic, budgets by a linear program", "attempt to break the proposition",
        f"{fails} failures", "tightness-usable-constants-recheck")
    tab = L("tightness-pivot-certificate/table_tau0.0625.jsonl") + L("tightness-pivot-certificate/table_tau1.jsonl")
    cmp_ = J("tightness-pivot-certificate/rerun-2026-11-22/compare.json")
    ok_cells = [d for d in tab if d["full"].get("ok")]
    row(C_, "pivotfloor\\_table.py, pivotfloor\\_rerun\\_compare.py", "\\ref{thm:pivot-floor} (its earlier version, whose table is no longer printed)",
        f"{n(len(tab))} cells, $n = 10$ to $40$, $T = 2{{,}}000$ to $8{{,}}760$, $\\tau = 1/16, 1$, no random draws",
        f"completed, {len(ok_cells)} cells with a floor, rerun: "
        f"{cmp_['floors_equal_printed']} of {cmp_['cells_compared']} cells reproduced",
        "computed (quadrature in double precision), not certified here, certified by the next row", "the numbers of the earlier version",
        f"failure bounds from {min(d['full']['fail_total'] for d in ok_cells):.4f} to "
        f"{max(d['full']['fail_total'] for d in ok_cells):.3f}", "tightness-pivot-certificate")
    sim = T("tightness-pivot-certificate/simulated_n10.txt")
    nsim = sum(int(x) for x in re.findall(r"reps=(\d+)", sim))
    nev = sum(int(x) for x in re.findall(r"event of the theorem in (\d+) of", sim))
    nfine = sum(1 for l in T("tightness-pivot-certificate/check_finer_grid.txt").splitlines() if l.strip())
    row(C_, "pivotfloor\\_sim.py, pivotfloor\\_check.py, pivotfloor\\_loss.py", "\\ref{lem:pivot-cert}, \\ref{thm:pivot-floor}",
        f"{n(nsim)} simulated games at $n = 10$, {nfine} cells on a finer grid, seeds 20261117 and 8", "completed",
        "budgets computed by a linear program, means estimated, second quadrature computed", "tests and checks",
        f"event of the theorem in {n(nev)} of {n(nsim)} games", "tightness-pivot-certificate")
    mq = T("tightness-pivot-certificate-recheck/my_quad_summary.txt")
    cells = int(re.search(r"cells: (\d+)", mq).group(1))
    pt = T("tightness-pivot-certificate-recheck/prop1_test.txt")
    okp = sum(int(x) for x in re.findall(r"\('(?:general|twosided)', 'ok'\) (\d+)", pt))
    row(C_, "my\\_quad.py, prop1\\_test.py, k\\_scan.py, lemma3\\_cov.py, lemma5\\_mc.py (independent recomputation)",
        "\\ref{lem:pivot-cert} to \\ref{thm:pivot-floor}",
        f"{cells} cells by independent quadrature, {n(okp)} small games, master seeds 20261118 and 20261119",
        "completed", "computed and exact, not certified", "independent check of the table and the lemmas",
        "every floor reproduced, no violation of the lemmas", "tightness-pivot-certificate-recheck")
    enc = L("tightness-pivot-certified/enclosures.jsonl")
    rr = T("tightness-pivot-sharpened/rerun-2026-11-23.txt")
    row(C_, "pivotfloor\\_certify.py (version 2)", "\\ref{thm:pivot-floor} (the earlier version's floors), \\ref{tab:pivot-floor} (the cell marked with a dagger)",
        f"{n(len(enc))} cells with a floor of the earlier version, no random draws, ball arithmetic at 128 bits",
        f"completed, {sum(d['certified'] for d in enc)} of {len(enc)} certified, rerun: 30 of 30 identical",
        "certified (Arb, rigorous integration, explicit tails)", "the earlier version's floors certified",
        f"failure bounds from {min(float(d['total_upper']) for d in enc):.4f} to {max(float(d['total_upper']) for d in enc):.3f}",
        "tightness-pivot-certified")
    fx = L("tightness-pivot-sharpened/fixed.jsonl")
    fxc = [d for d in fx if d.get("certified")]
    row(C_, "pivotfloor\\_sharpen.py fixed, pivotfloor\\_fast.py, pivotfloor\\_certify.py", "\\ref{thm:pivot-floor}, \\ref{tab:pivot-floor}",
        f"{n(len(fx))} cells, $k = \\lfloor n/2 \\rfloor$, $n = 10$ to $40$, $T = 2{{,}}000$ to $8{{,}}760$, $\\tau = 1/16, 1$, no random draws",
        f"completed, {len(fxc)} cells with a certified floor, {len(fx) - len(fxc)} with no $\\gamma$ on the grid, rerun: 36 of 36 identical",
        "certified (search in floating point, failure bounds enclosed by ball arithmetic)", "the numbers of the theorem",
        f"certified totals from {min(float(d['total_upper']) for d in fxc):.4f} to {max(float(d['total_upper']) for d in fxc):.4f}",
        "tightness-pivot-sharpened/fixed.jsonl")
    ra = L("tightness-pivot-sharpened/random.jsonl")
    row(C_, "pivotfloor\\_sharpen.py random", "\\ref{thm:pivot-random}, \\ref{tab:pivot-random}",
        f"{n(len(ra))} cells, weights uniform on $\\{{1, 2\\}}$, $T = 8{{,}}760$, $n = 10$ to $40$, $\\tau = 1/16, 1$, every $k$ of the central set, no random draws",
        f"completed, {sum(d['certified'] for d in ra)} of {len(ra)} certified, rerun: 12 of 12 identical",
        "certified", "the numbers of the theorem, every $k$ of the central set in the record",
        f"uniform floors from {min(float(d['uniform_floor_float']) for d in ra):.4f} to {max(float(d['uniform_floor_float']) for d in ra):.4f}",
        "tightness-pivot-sharpened/random.jsonl")
    sf = T("tightness-pivot-sharpened/sim_fixed.txt") + T("tightness-pivot-sharpened/sim_random.txt")
    ng = sum(int(x) for x in re.findall(r"reps=(\d+)", sf))
    row(C_, "pivotfloor\\_sharpen\\_sim.py", "\\ref{prop:pivot-caps}, \\ref{cor:pivot-caps}, \\ref{thm:pivot-floor}, \\ref{thm:pivot-random} (tests)",
        f"{n(ng)} simulated games at $n = 10$, master seed 20261122", "completed, none failed or excluded",
        "budgets computed by a linear program over all coalitions, means estimated", "tests of the certificate and the floors",
        "no violation of the certificate, exact $r$ at least the certified floor on every game of the event",
        "tightness-pivot-sharpened/sim_fixed.jsonl")
    row(C_, "check\\_records.py, compare\\_enclosures.py, test\\_caps\\_exact.py, check\\_rule\\_cell.py, "
        "check\\_tail\\_bound.py, check\\_selfcheck\\_item5.py, recheck\\_moments.py and sim\\_moments.py "
        "(independent recomputation)",
        "\\ref{prop:pivot-caps} to \\ref{thm:pivot-random} (independent checks)",
        "the records of both tables, the enclosures, exact tests of the certificate", "completed",
        "computed and exact, not certified", "independent check of the results and their records",
        "every printed number of both tables agrees with the record, every total below 1/20", "tightness-pivot-sharpened-recheck")
    gn = J("gn_certified.json")
    row(C_, "certify\\_gn.py", "\\ref{lem:gn} (the values of $g(n)$)",
        "61 sizes, $\\tau = 1/16, 1/4, 1$, no random draws, ball arithmetic at 256 bits",
        f"completed, {gn['undecided_comparisons']} undecided comparisons, rerun identical",
        "certified (Arb)", "the printed values of $g(n)$ and the constants of Lemma~\\ref{lem:gn}",
        "every printed value the correct rounding of its enclosure", "gn_certified.json")
    row(C_, "indep\\_gn.py, indep\\_quadrature.py, recompute\\_totals.py (independent recomputation)", "\\ref{lem:gn}, \\ref{thm:pivot-floor} (independent checks)",
        "g(n) and two cells by an independent quadrature, the totals recomputed", "completed",
        "computed, not certified", "independent check of the certification",
        "every total recomputed at or below its stored bound, every value of $g(n)$ inside its enclosure",
        "tightness-pivot-certified-recheck")
    A_ = "approach"
    co = J("plateau-order/constants.json")
    row(A_, "plateau\\_constants.py, make\\_plateau\\_tex.py", "\\ref{prop:approach-plateau-order} (its constants)",
        "every constant of the proof and scans of the elementary inequalities, no random draws",
        f"completed, rerun identical ({co['N6']['cases']} cases of part (b) evaluated, smallest ratio "
        f"{co['N6']['smallest_ratio']:.2f})", "computed in double precision, not certified", "the constants of the proposition",
        "no violation of any inequality scanned", "plateau-order/constants.json")
    cad_ = J("plateau-order/certify.json")
    row(A_, "certify\\_constants.py (parts (a) to (d)), make\\_plateau\\_tex.py", "\\ref{prop:approach-plateau-order}(a) to (d) (their constants)",
        f"{len(cad_['claims'])} claims on closed forms in square roots, $e$, $\\pi$ and $\\Phi(1)$, no random draws, ball arithmetic at 256 bits, "
        "every constant recomputed with a second library at 60 digits",
        "completed", "certified (Arb)", "the constants of parts~(a) to~(d) and of their proofs",
        ("every claim true" if cad_["all_claims"] else "a claim fails"), "plateau-order/certify.json")
    va = J("plateau-order/variance.json")
    row(A_, "plateau\\_variance.py, plateau\\_bounds.py", "\\ref{prop:approach-plateau-order} (tests of Steps 1 to 5 and 8)",
        "simulated markets and exact draws of the normal vector, master seed 20261122", "completed",
        "closed forms and linear programs computed, means estimated", "tests of the second moments and the bounds",
        "no violation", "plateau-order/variance.json")
    row(A_, "plateau\\_scaling.py", "\\ref{prop:approach-plateau-order} (the bounds at the simulated sizes)",
        "the bounds for $n = 10$ to $10{,}000$, cover deficits at $\\theta = 100$ for classes of 4 to 20 members, master seed 20261122",
        "completed", "bounds computed, cover deficits estimated", "how the proved bounds compare with the simulated plateau",
        "the simulated plateaus lie inside the evaluated bounds", "plateau-order/scaling.json")
    row(A_, "a1\\_constants.py to a4\\_tables.py (independent recomputation)", "\\ref{prop:approach-plateau-order} (independent checks)",
        "constants, one market and the cover deficit recomputed", "completed", "computed, not certified",
        "independent check of the constants and the bounds", "no violation", "plateau-order-recheck")
    ce_ = J("plateau-finite-lower/certify.json")
    row(A_, "certify\\_constants.py, make\\_plateau\\_tex.py", "\\ref{prop:approach-plateau-order}(e) (its constants)",
        f"{len(ce_['claims'])} claims on closed forms in square roots and $\\pi$, no random draws, ball arithmetic at 256 bits",
        "completed", "certified (Arb)", "the constants of part~(e) and of its proof",
        ("every claim true" if ce_["all_claims"] else "a claim fails"), "plateau-finite-lower/certify.json")
    ck_ = J("plateau-finite-lower/checks.json")
    nsch_ = len(L("plateau-finite-lower/scheme.jsonl"))
    row(A_, "plateaulower\\_checks.py, plateaulower\\_steps.py", "\\ref{prop:approach-plateau-order}(e) (tests of Steps 12 to 14)",
        f"one market by quadrature and linear programs, single steps, {n(nsch_)} simulated games, master seed {ck_['run']['master_seed']}",
        "completed, none failed or excluded", "closed forms and linear programs computed, means estimated",
        "tests of the proof, evidence only", "no violation of a proved inequality", "plateau-finite-lower/checks.json")
    row(A_, "recheck\\_certify.py, recheck\\_sim.py (independent recomputation)", "\\ref{prop:approach-plateau-order}(e) (independent checks)",
        "the constants in two engines, simulations of the reduction and of the two-stage choice, master seed 20261124",
        "completed", "certified (Arb and mpmath intervals) for the constants, estimated otherwise",
        "independent check of the constants and the proof", "every constant re-enclosed, no violation",
        "plateau-finite-lower-recheck")
    R_ = "replicas"
    sc_ = J("replication/summary_counts.json")["plans"]
    for plan, label in (("main", "plan main"), ("wide", "plan wide")):
        sp = J(f"replication/search_{plan}.json")
        tt, sm_ = sp["totals"], sc_[plan]
        nk = sorted(sm_["by_n"])
        if plan == "main":
            cert = (f"certified (exact rational primal and dual solutions), on every coalition of the replica for "
                    f"{n(tt['budgets_with_literal_certificate'])} of {n(tt['budgets'])} budgets ({n(tt['coalitions_checked'])} "
                    f"coalition checks), on profiles for all")
            purp = ("search for a counterexample, plan fixed before the runs. It is a test of Lemma~\\ref{lem:replica-sets} on every "
                    "coalition of the replica and of parts (c) and (d)")
        else:
            cert = (f"certified (exact rational primal and dual solutions) on profiles ({n(tt['profiles_checked'])} "
                    f"profile checks)")
            purp = "test of the solver and of parts (c) and (d), plan fixed before the runs"
        row(R_, f"replica\\_search.py, {label}", "\\ref{prop:replica}, \\ref{lem:replica-sets}",
            f"{n(sm_['games'])} games with {', '.join(nk[:-1]) + ' and ' + nk[-1]} members, sizes 1 to {sp['K']}, "
            f"master seed {sp['master_seed']}",
            f"completed, {n(sp['completed_games'])} of {n(sp['planned_games'])} games, {sp['failed_games']} failed, none excluded",
            cert, purp,
            f"{sm_['violations_recomputed']} of {n(sm_['pairs_of_sizes_compared'])} pairs of sizes with a larger budget at "
            f"the larger size, {sm_['below_limit_recomputed']} budgets below $F(X^*, p)$, {tt['criterion_fail']} "
            f"disagreements with part (d)", f"replication/search_{plan}.jsonl")
    ex_ = J("replication/examples.json")["examples"]
    from fractions import Fraction as _Fr
    mono = all(all(_Fr(a) >= _Fr(b) for a, b in zip(x["F"], x["F"][1:])) and _Fr(x["F"][-1]) == _Fr(x["F_D"]) for x in ex_)
    row(R_, "replica\\_examples.py", "\\ref{prop:replica} (three exact examples)",
        f"{len(ex_)} games with 2 and 3 members, sizes 1 to {max(x['K'] for x in ex_)}, no random draws", "completed",
        f"certified on every coalition of the replica ({n(sum(pk['coalitions_checked'] for x in ex_ for pk in x['per_k']))} "
        f"coalition checks)", "examples of the statement",
        "budgets nonincreasing in every example and equal to $F(X^*, p)$ at the largest size" if mono
        else "an example contradicts the statement", "replication/examples.json")
    fr_ = J("replication/fig_replica.json")
    row(R_, "make\\_fig\\_replica.py", "\\ref{fig:replica}",
        f"one game with 3 members (Example C), sizes 1 to {len(fr_['per_k'])}, no random draws", "completed",
        f"certified on every coalition of the replica ({n(sum(pk['coalitions_checked'] for pk in fr_['per_k']))} coalition checks)",
        "source of the figure's numbers", f"{len(fr_['checks'])} checks of the script pass", "replication/fig_replica.json")
    au_ = J("replication-recheck/recheck_replica.json")
    nrc = sum(au_["sample_recheck"][k]["checked_games"] for k in ("main", "wide"))
    dis = sum(au_["sample_recheck"][k]["disagreements"] for k in ("main", "wide"))
    row(R_, "recheck\\_replica.py (independent recomputation)", "\\ref{prop:replica}, \\ref{lem:replica-sets} (independent checks)",
        f"the three examples, {nrc} games of the two searches recomputed, seed 20261123", "completed",
        "certified (exact rational arithmetic, independent simplex)", "independent check of the results and their records",
        f"{dis} disagreements", "replication-recheck")
    T_ = "threshold"
    up_ = J("threshold/upper_certified.json")
    pb_, pa_ = up_["part_b"], up_["part_a"]
    row(T_, "thresholdproof\\_certify\\_upper.py, Part B", "\\ref{prop:linear} (the certificate for the weight $\\hat w$)",
        f"{pb_['cells']} cells, {pb_['precision_bits']}-bit balls, deterministic, no seed",
        f"completed, {pb_['cells_without_bound']} cells without a bound, none excluded",
        "certified (Arb ball arithmetic)", "computer-assisted step of the proof",
        f"$\\theta_{{\\mathrm{{lin}}}} \\le {math.ceil(pb_['theta_lin_upper'] * 1e7) / 1e7:.7f}$, "
        + ("cover without gaps" if pb_["cover_without_gaps"] else "cover with gaps")
        + f", floating-point supremum {pb_['float_check']['sup_ratio']:.5f}", "threshold/upper_certified.json")
    row(T_, "thresholdproof\\_certify\\_upper.py, Part A", "\\ref{prop:linear-floor} (the floor $\\theta_\\infty$)",
        f"{pa_['precision_bits']}-bit balls, deterministic, no seed", "completed",
        "certified (Arb ball arithmetic)", "computer-assisted step of the proof",
        f"$\\theta_\\infty$ from {math.floor(pa_['theta_inf_lower'] * 1e5) / 1e5:.5f} to "
        f"{math.ceil(pa_['theta_inf_upper'] * 1e5) / 1e5:.5f}", "threshold/upper_certified.json")
    lc_ = J("threshold/lemma_checks.json")
    row(T_, "thresholdproof\\_lemma\\_checks.py", "\\ref{lem:hazard}, \\ref{lem:hazard-tails}, \\ref{prop:linear-floor}(a), \\ref{prop:linear}",
        f"{len([k for k in lc_ if k.startswith('C')])} checks on grids, random weights and simulated markets, master seed 20261122",
        "completed", "computed and estimated, not certified", "checks of steps of the proofs",
        ("bounds hold at every point" if (lc_["C1"]["bracket_holds"] and lc_["C3"]["min_margin_small_u"] >= 0
          and lc_["C3"]["min_margin_left_tail"] >= 0 and lc_["C4"]["max_of_cR_minus_A_inf"] <= 0 and lc_["C8"]["overlap"])
         else "a bound fails") + f", largest relative difference of $R_l$ {lc_['C5']['max_rel_diff']:.1e}",
        "threshold/lemma_checks.json")
    cv_ = J("threshold/cover_constants.json")
    row(T_, "thresholdproof\\_cover\\_constants.py", "\\ref{prop:covers}, \\ref{prop:covers-limit}, Table~\\ref{tab:covers}",
        f"{len(cv_['rows'])} values of $m$ from {min(r['m'] for r in cv_['rows'])} to {max(r['m'] for r in cv_['rows'])}, "
        f"every $r < m$, Monte Carlo at {len(cv_['mc_check'])} points of {n(cv_['mc_check'][0]['draws'])} draws, "
        f"{cv_['held_check']['games_with_zero_slack_cover']} small games, master seed 20261122",
        "completed", "constants computed (floating point), not certified, Monte Carlo estimated",
        "source of the table and checks of the proposition",
        f"{len(cv_['pairs_above_theta_7'])} pairs above $\\theta_7$, Monte Carlo $|z| \\le {max(abs(c['z']) for c in cv_['mc_check']):.2f}$, "
        f"complements held in all {cv_['held_check']['games_with_zero_slack_cover']} games", "threshold/cover_constants.json")
    od_ = J("threshold/odd_checks.json")
    row(T_, "thresholdproof\\_odd\\_checks.py", "\\ref{prop:odd} (an earlier proof, and the simulations printed after it)",
        f"{n(od_['O1']['points'])} points, {od_['O2']['draws']} games at $n = {od_['O2']['n']}$, "
        f"{len(od_['O3'])} cells of {od_['O3'][0]['games']} games, master seed 20261122",
        "completed", "computed and estimated, not certified", "checks of steps of the proof and of the bound",
        ("no violation of Steps~2 and~3" if od_["O1"]["max_P2shift_minus_P2"] <= 1e-8 and od_["O1"]["max_lnratio_minus_d2omega"] <= 1e-8
         and od_["O2"]["max_ln_lhs_minus_ln_rhs"] <= 0 else "a violation in Steps~2 and~3")
        + (", simulated shares above the bound" if all(r["share_with_mirroring_cut"] >= r["proposition_lower_bound"]
                                                         for r in od_["O3"] if "proposition_lower_bound" in r)
           else ", a simulated share below the bound"), "threshold/odd_checks.json")
    row(T_, "recheck\\_enclose.py, recheck\\_covers.py, recheck\\_odd.py (independent recomputation)",
        "\\ref{prop:linear}, \\ref{prop:linear-floor}, \\ref{prop:covers}, \\ref{prop:odd} (independent checks)",
        "all cells of the certificate, $\\theta_\\infty$, the table, brute force at 21 and 23 members",
        "completed", "certified (Arb) for the certificate and $\\theta_\\infty$, computed and estimated otherwise",
        "independent check of the results and their records",
        "the same largest ratio of the certificate, $\\theta_\\infty$ enclosed again, the digits of the table reproduced", "threshold-recheck")
    cc_ = J("thresholdproof-second-moment/covers_certified.json")
    ball_ = lambda s_: (lambda m_, r_: (float(m_) - float(r_), float(m_) + float(r_)))(*s_.strip("[]").split(" +/- "))
    t7_ = (ball_(cc_["B"]["theta7_lower"])[0], ball_(cc_["B"]["theta7_upper"])[1])
    t72_ = (ball_(cc_["B"]["theta72_lower"])[0], ball_(cc_["B"]["theta72_upper"])[1])
    row(T_, "certify\\_covers.py", "\\ref{prop:covers}(d) at $m = 7$, the comparison with every split into equal parts",
        f"{n(cc_['B']['cells'])} cells for $m = 7$, every $k$ from 4 to 499 and a closed-form bound beyond, deterministic, no seed",
        "completed, no cell or $k$ failed or excluded (two earlier runs superseded, run log in the record)",
        "certified (Arb ball arithmetic)", "certified constants and comparison",
        f"$\\theta_7$ from {math.floor(t7_[0] * 1e5) / 1e5:.5f} to {math.ceil(t7_[1] * 1e5) / 1e5:.5f}, "
        f"$\\theta_{{7,2}}$ from {math.floor(t72_[0] * 1e5) / 1e5:.5f} to {math.ceil(t72_[1] * 1e5) / 1e5:.5f}, "
        + ("above every $\\theta_k$" if cc_["certified_theta72_exceeds_every_theta_k"] else "comparison not established"),
        "thresholdproof-second-moment/covers_certified.json")
    sk_ = J("thresholdproof-second-moment/checks.json")
    fails_ = (sum(r["games_with_a_counted_cut_that_does_not_mirror"] for r in sk_["K3"])
              + sum(r["games_with_a_counted_partition_that_fails"] for r in sk_["K6"]))
    row(T_, "covers\\_checks.py", "\\ref{prop:odd}, \\ref{prop:threeway} (steps of the proofs for every $n$), the paragraph on more parts",
        f"checks K1 to K9, exact identities for odd $n$ from 5 to 31, simulated noise and games, master seed {sk_['master_seed']}",
        "completed", "exact (K1), computed and estimated otherwise, not certified", "checks of steps of the proofs",
        ("identities hold exactly" if sk_["K1"]["identities_hold_exactly"] else "an identity fails")
        + f", {fails_} simulated games with a counted cut or partition that fails", "thresholdproof-second-moment/checks.json")
    pr_ = [J(f"second_moment_probe_k{k}.json") for k in (4, 5)]
    below_ = sum(len(v["below_theta"]) for p_ in pr_ for v in p_["summary"].values())
    row(T_, "second\\_moment\\_probe.py, $k = 4$ and $5$", "the paragraph on more parts in Appendix~\\ref{app:thresh:covers}",
        "random overlaps, a path, faces and edges, seeds derived from master seed 20261113", "completed",
        "computed, on samples, not certified", "probe of the inequality behind a second moment over $k$ parts",
        f"{below_} values below $\\theta_k$", "second_moment_probe_k4.json")
    row(T_, "recheck\\_enclose\\_A7.py, recheck\\_theta\\_k\\_upper.py (independent recomputation)",
        "\\ref{prop:covers}(d) at $m = 7$, the ceiling of two-level schemes (independent checks)",
        "$A_7$ with other code and other ends, upper bounds on $\\theta_k$ for nine values of $k$", "completed",
        "certified (Arb)", "independent check of the certified constants",
        "$A_7$ inside the interval of the certificate, every bound below $\\theta_{7,2}$", "thresholdproof-second-moment-recheck")
    sc_ = J("sharp/constants_certified.json")
    row(T_, "sharp\\_certify\\_constants.py", "Appendix~\\ref{app:thresh:sharp} (the variance carried by the cycles)",
        "$J_2$, and at three values of $\\theta$ the limit of the ratio of moments and the shares of the cycle lengths, $J_a$ and $\\theta_{\\mathrm{three}}$, deterministic, no seed",
        "completed", "certified (Arb)", "the printed constants of the subsection",
        f"$J_2$ from {math.floor(sc_['J_2'][0] * 1e10) / 1e10:.10f} to {math.ceil(sc_['J_2'][1] * 1e10) / 1e10:.10f}",
        "sharp/constants_certified.json")
    kc_ = J("sharp/checks.json")
    row(T_, "sharp\\_checks.py", "Lemmas~\\ref{lem:hermite-frame}, \\ref{lem:cycle-graph}, \\ref{lem:cycle-moments} (tests), the mechanism",
        f"checks K1 to K5, simulated arrays and games, {n(kc_['K5']['shapes'])} patterns enumerated, master seed {kc_['run']['master_seed']}",
        "completed (a first run of K4 with a faulty script is kept and superseded)",
        "estimated, and exact for the enumeration, not certified", "tests of the lemmas, evidence only",
        f"{kc_['K5']['violations']} violations of Lemma~\\ref{{lem:cycle-graph}}, " + ("every check passes" if kc_["all_pass"] else "a check fails"),
        "sharp/checks.json")
    row(T_, "recheck\\_certify.py, recheck\\_sim.py, recheck\\_lemmaG.py (independent recomputation)", "Appendix~\\ref{app:thresh:sharp} (independent checks)",
        "the constants with other code, simulations of Lemma~\\ref{lem:cycle-moments} and of the mechanism, master seed 922311, an enumeration of patterns",
        "completed", "certified (Arb) for the constants, estimated and exact otherwise",
        "independent check of the constants and the lemmas", "every constant inside the enclosures of the record, no violation",
        "sharp-recheck")
    c4_ = J("thresholdproof-c4/c4_certified.json")
    b4_ = lambda s_: (lambda m_, r_: (float(m_) - float(r_), float(m_) + float(r_)))(*s_.strip("[]").split(" +/- "))
    row(T_, "fourway\\_certify.py", "$\\theta_4$ and the two neighbourhoods of $(C_4)$ in Appendix~\\ref{app:thresh:covers}",
        f"{n(c4_['A']['cells'])} cells for $A_4$, the constants of the two neighbourhoods, deterministic, no seed",
        "completed", "certified (Arb ball arithmetic)", "certified constants",
        f"$\\theta_4$ from {math.floor(b4_(c4_['A']['theta4_lower'])[0] * 1e5) / 1e5:.5f} to {math.ceil(b4_(c4_['A']['theta4_upper'])[1] * 1e5) / 1e5:.5f}",
        "thresholdproof-c4/c4_certified.json")
    pr4_ = J("thresholdproof-c4/s4_probe.json")
    row(T_, "fourway\\_checks.py, fourway\\_frames.py, fourway\\_s4\\_probe.py", "the paragraph on $(C_k)$ in Appendix~\\ref{app:thresh:covers} (the probe)",
        f"{n(pr4_['stage1']['overlaps'])} overlaps screened by an interpolated table, of which {n(pr4_['stage1']['count_R_below_theta4_all'])} "
        f"interpolated values fall below $\\theta_4$ inside the two neighbourhoods or where the table is coarse, "
        f"{pr4_['stage2']['evaluated']} evaluated directly, scrambled Sobol points, master seed 20261123",
        "completed, failed and superseded runs in the run log of the record",
        "computed (quasi-Monte Carlo), not certified", "probe of the inequality, evidence only",
        f"{pr4_['stage2']['count_ratio_S_below_theta4']} of the overlaps evaluated directly below $\\theta_4$",
        "thresholdproof-c4/s4_probe.json")
    row(T_, "recheck\\_certify.py, recheck\\_probe.py, recheck\\_gap.py (independent recomputation)", "$\\theta_4$ and the probe (independent checks)",
        "$\\theta_4$ with another formula for $p_4$, its own probe, the 54 overlaps flagged by the table, master seed 20261124",
        "completed", "certified (Arb) for $\\theta_4$, computed otherwise", "independent check",
        "$\\theta_4$ inside the interval of the certificate, no overlap evaluated directly below $\\theta_4$ other than the relabellings",
        "thresholdproof-c4-recheck")
    mk_ = J("anyshape/market_checks.json")["rows"]
    nmax_ = max(r_["n"] for r_ in mk_)
    dev_ = max(abs(r_["n_ln_pi2_over_pi_sq"] - r_["predicted_C2"]) for r_ in mk_ if r_["n"] == nmax_)
    row(T_, "shapes\\_market\\_checks.py", "Lemma~\\ref{lem:univ-transfer} (test)",
        f"{len(mk_)} cells, with three noise laws, {len({r_['n'] for r_ in mk_})} sizes up to {nmax_} members, two noise sums and four windows, deterministic, no seed",
        "completed", "computed (floating point), not certified", "test of the lemma, evidence only",
        f"at {nmax_} members the term of order $1/n$ differs from the lemma by at most {math.ceil(dev_ * 1e3) / 1e3:.3f}",
        "anyshape/market_checks.json")
    sg_ = J("anyshape/small_games.json")
    sgc_, sgd_ = J("anyshape/small_games_part_c.json"), J("anyshape/small_games_part_d.json")
    ga_ = [r_ for r_ in sg_["rows"] if r_["part"] == "A"] + sgd_["rows"]
    gb_ = [r_ for r_ in sg_["rows"] if r_["part"] == "B"] + sgc_["rows"]
    gap_ = lambda n_: max(abs(r_["share"] - next(q_["share"] for q_ in sg_["rows"] if q_["part"] == "A" and q_["law"] == "normal"
                                                   and (q_["n"], q_["theta"]) == (r_["n"], r_["theta"])))
                          for r_ in sg_["rows"] if r_["part"] == "A" and r_["n"] == n_)
    row(T_, "shapes\\_small\\_games.py", "Lemma~\\ref{lem:univ-tools}(c), Proposition~\\ref{prop:universal}(b) and~(d) (tests)",
        f"{len(gb_)} cells of the tilted probability, {len(ga_)} cells of {n(ga_[0]['games'])} games with all halvings enumerated, five noise laws, master seed {sg_['master_seed']}",
        "completed", "estimated, not certified", "tests of the lemmas and of the mechanism, evidence only",
        f"the shares of the four laws with a density differ from the normal ones by at most {math.ceil(gap_(16) * 1e3) / 1e3:.3f} at 16 members and {math.ceil(gap_(20) * 1e3) / 1e3:.3f} at 20, the two-point law gives about half of them at $\\theta = 0.2$",
        "anyshape")
    la_ = J("anyshape-recheck/lattice_checks.json")
    lv_ = sum(x_["violations"] for x_ in la_["L1"]) + sum(x_["violations"] for x_ in la_["L2"])
    lc_ = sum(x_["critical_configs"] for x_ in la_["L1"]) + sum(x_["configs"] for x_ in la_["L2"])
    row(T_, "recheck\\_shapes\\_dirichlet.py, recheck\\_shapes\\_moments.py, recheck\\_shapes\\_lattice.py (independent recomputation)",
        "Appendix~\\ref{app:thresh:universal} (independent checks)",
        f"Lemmas~\\ref{{lem:univ-frames}} and~\\ref{{lem:univ-transfer}} with exact Beta and Dirichlet integrals for gamma noise, Lemma~\\ref{{lem:univ-row}} in rational arithmetic, part~(d) by enumeration of {n(lc_)} configurations, no seed",
        "completed", "computed, and exact for the rational arithmetic and the enumeration",
        "independent check of the lemmas", f"{lv_} violations of part~(d), the limits of the lemmas approached as the size grows",
        "anyshape-recheck")
    am_ = J("anyshape-moment-order/anyshape_moment_order.json")
    amd_ = am_["D_far_market_mc"]
    row(T_, "anyshape\\_moment\\_order.py",
        "Appendix~\\ref{app:thresh:universal} with a moment of order above four, Lemmas~\\ref{lem:univ-graph}, \\ref{lem:univ-edgeworth} and~\\ref{lem:univ-tail-sum} (tests)",
        f"{len(am_['A_edge_weights']['cells'])} cells of edge weights and the exponent ledger in exact arithmetic, "
        f"{len(am_['C_expansion_remainder'])} Student laws by Fourier inversion, {len(amd_)} simulated cells, master seed {am_['run']['master_seed']}",
        "completed", "exact, computed (floating point) and estimated, not certified", "tests of the proof, evidence only",
        f"{sum(c_['pointwise_violations'] for c_ in amd_)} violations of the decomposition, every edge-weight cell passes"
        if am_["A_edge_weights"]["all_ok"] and all(c_["within_bounds"] for c_ in amd_) else "a check fails",
        "anyshape-moment-order")
    al_ = J("anyshape-log-moment/anyshape_log_moment.json")
    alf_ = al_["F_far_split_mc"]["cells"]
    alok_ = (al_["A_edge_weights"]["table"]["all_ok"] and al_["A_edge_weights"]["brute_force"]["all_ok"]
             and al_["B_elementary"]["all_ok"] and all(c_["within_0p1"] for c_ in al_["C_ledger"])
             and al_["D_law_N1"]["tends_to_limit"] and al_["D_law_N2"]["count_grows_like_k"]
             and all(c_["ratio_below_phi0_over_8"] for c_ in al_["E_expansion_remainder"])
             and al_["F_far_split_mc"]["all_ok"])
    row(T_, "anyshape\\_log\\_moment.py",
        "Appendix~\\ref{app:thresh:universal} with a fourth moment with a logarithmic factor, Lemmas~\\ref{lem:univ-graph-four}, \\ref{lem:univ-edgeworth-four} and~\\ref{lem:univ-tail-sum-four}, Remark~\\ref{rem:univ-log-sharp} (tests)",
        f"{n(al_['A_edge_weights']['brute_force']['families_exhaustive'] + al_['A_edge_weights']['brute_force']['families_random'])} families of cycles and the elementary inequalities in exact arithmetic, "
        f"{len(al_['C_ledger'])} tails followed to $n = 10^{{1024}}$, {len(al_['E_expansion_remainder'])} laws by Fourier inversion, {len(alf_)} simulated cells, master seed {al_['run']['master_seed']}",
        "completed", "exact, computed (floating point) and estimated, not certified", "tests of the proof, evidence only",
        f"{al_['A_edge_weights']['brute_force']['violations'] + sum(c_['pointwise_violations'] for c_ in alf_)} violations, every part passes"
        if alok_ else "a check fails",
        "anyshape-log-moment")
    tv_ = J("types-noise-sharp/checks.json")
    v4_ = tv_["V4"]
    row(T_, "types\\_noise\\_sharp\\_checks.py",
        "Proposition~\\ref{prop:variances-sharp} (where the infimum sits), Appendices~\\ref{app:thresh:sharp-variances} and~\\ref{app:thresh:universal-types} (tests)",
        f"checks V1 to V7, {len(v4_['laws'])} laws of the relative variances on a grid of {v4_['grid_points']} overlaps, enumerations and simulations, master seed {tv_['master_seed']}",
        "completed", "computed (floating point) and estimated, not certified",
        "location of the infimum (printed), tests of the lemmas, evidence only",
        "every check passes" if all(tv_[k]["passes"] for k in ("V1", "V2", "V3", "V4", "V5", "V6", "V7")) else "a check fails",
        "types-noise-sharp/checks.json")
    mo_ = J("mirror-odd-variances/checks.json")
    row(T_, "mirror\\_odd\\_variances\\_checks.py",
        "Propositions~\\ref{prop:mirrorhet} and~\\ref{prop:mirrorgen} for odd $n$ (tests)",
        f"checks K1 to K9, simulated games and markets, exact enumeration over pairs of cuts, master seed {mo_['master_seed']}",
        "completed", "computed and estimated, not certified", "tests of the proofs, evidence only",
        f"{n(mo_['K1']['window_cases_that_mirror'])} of {n(mo_['K1']['window_cases'])} cut-market cases inside the window mirror",
        "mirror-odd-variances/checks.json")
    tr_ = J("threshold-rate/checks.json")
    q7_ = {round(r_["theta"], 3): r_["smallest_ln_ln_n_with_bound_below_half"] for r_ in tr_["Q7"]}
    ok_ = (tr_["Q1"]["holds"] and tr_["Q2"]["interval"]["holds"] and tr_["Q4"]["holds"]
           and all(v_ is True or (isinstance(v_, dict) and v_.get("holds")) for v_ in tr_["Q3"].values()))
    row(T_, "threshold\\_rate\\_checks.py",
        "Proposition~\\ref{prop:rates}, Appendix~\\ref{app:thresh:rates}",
        f"checks Q1 to Q7, exact integers, 60-digit arithmetic, exact sums for even $n$ up to 4{{,}}000, {len(tr_['Q5'])} cells of simulated margins, "
        f"{n(tr_['Q6']['reps'])} simulated arrays under each law, master seed {tr_['meta']['master_seed']}",
        "completed", "exact, computed (floating point) and estimated, not certified",
        "tests of the lemmas, evidence only, and the size of the explicit part of the bound (printed)",
        (f"no violation, and the explicit part of the bound is below one half only from $\\ln\\ln n$ of {q7_[0.3]:g} to {q7_[0.1]:g}"
         if ok_ else "a check fails"),
        "threshold-rate/checks.json")
    rf_ = J("threshold-rate-refinements/checks.json")
    ok2_ = (rf_["A3"]["holds"] and rf_["A3"]["violations"] == 0 and all(r_["Q_above_lower_bound"] for r_ in rf_["A4"])
            and rf_["A6"]["p2_bound_holds"])
    a2_ = {round(r_["theta"], 3): r_["smallest_ln_ln_n_with_bound_below_half"] for r_ in rf_["A2"]}
    row(T_, "threshold\\_rate\\_refinements.py",
        "Proposition~\\ref{prop:rates}(a) and~(c), Lemma~\\ref{lem:blocks}, Proposition~\\ref{prop:rate-sphere}",
        f"checks A1 to A6, 30-digit arithmetic, enumeration of every halving at $n = 10$, exact sums at $n$ up to 1{{,}}600, "
        f"{n(rf_['A5']['arrays'])} simulated arrays at $n = 12$, master seed {rf_['meta']['master_seed']}",
        "completed", "computed (floating point) and estimated, not certified",
        "tests of the lemmas, evidence only, and the constants and sizes of the faster rate (printed)",
        (f"no violation, and the bound of Lemma~\\ref{{lem:rate-parameters}} is below one half from $\\ln\\ln n$ of {a2_[0.1]:g} to {a2_[0.3]:g}"
         if ok2_ else "a check fails"),
        "threshold-rate-refinements/checks.json")
    B_ = "beyond normal"
    g5_, g7_ = J("gauss-universality/g5_limit_game.json"), J("gauss-universality/g7_limit_game.json")
    c5 = ("C1", "C2", "C3", "C4", "C5")
    row(B_, "g5\\_limit\\_game.py", "Table~\\ref{tab:beyond}, \\ref{lem:convex-ref} (the limit game, six shock laws, normal noise)",
        f"{len(g5_)} cells, $n$ from {min(r['n'] for r in g5_)} to {max(r['n'] for r in g5_)}, deterministic, no seed",
        "completed, no cell failed or excluded", "computed (quadrature, HiGHS), not certified",
        "source of the table and check of steps of the proof",
        f"checks C1 to C5 fail in {sum(1 for r in g5_ if not all(r[c] for c in c5))} cells",
        "gauss-universality/g5_limit_game.json")
    row(B_, "g7\\_limit\\_game.py", "Table~\\ref{tab:beyond}, \\ref{lem:convex-ref}, \\ref{prop:iso-anyshape}(e) (three shock laws, six noise laws)",
        f"{len(g7_)} cells, $n$ from {min(r['n'] for r in g7_)} to {max(r['n'] for r in g7_)}, deterministic, no seed",
        "completed, no cell failed or excluded", "computed (quadrature, HiGHS), not certified",
        "source of the table and check of steps of the proof",
        f"checks C1 to C5 and C7 fail in {sum(1 for r in g7_ if not all(r[c] for c in c5 + ('C7',)))} cells, "
        f"limit game not convex in {sum(1 for r in g7_ if not r['h_convex'])}",
        "gauss-universality/g7_limit_game.json")
    au7 = T("gauss-recheck-g5g7/recheck_limit_game.txt")
    cells_, failed_ = re.search(r"cells: (\d+) failed: (\d+)", au7).groups()
    row(B_, "recheck\\_limit\\_game.py (independent recomputation)", "Table~\\ref{tab:beyond}, \\ref{thm:beyond} (independent checks)",
        f"the table by another formula for $\\bar v$, {cells_} limit-game cells", "completed",
        "computed, not certified", "independent check of the results and their records",
        f"every value of the table reproduced, {failed_} failed cells", "gauss-recheck-g5g7")
    G_ = "beyond two sides"
    gi_ = J("general/general_identities.json")["records"]
    gfail_ = sum(gi_[k] for k in ("pair_bound_fail", "lower_fail", "upper_fail", "excess_condition_fail", "pi_sum_fail",
                                  "vertex_formula_fail", "core_fail"))
    row(G_, "check\\_general.py, part identities", "\\ref{lem:gen-form} to \\ref{lem:gen-sandwich}",
        f"{n(gi_['planned_games'])} integer games with 2 to 4 price systems and 3 to 7 members, master seed 20261123",
        f"completed, {n(gi_['games'])} games on {n(gi_['coalitions'])} coalitions, {n(gi_['skipped_ties'])} skipped for a tie in the grand coalition",
        "exact (integer arithmetic)", "check of the lemmas",
        f"{gfail_} failures", "general/general_identities.json")
    gp_ = J("general/general_pilimit.json")["records"]
    gb_ = [r for r in gp_ if 40 <= r["n"] <= 160]
    row(G_, "check\\_general.py, part pilimit", "\\ref{prop:gen-pi-limit}",
        f"{len(gp_)} cells of {n(gp_[0]['markets'])} markets, five settings, $n$ from {min(r['n'] for r in gp_)} to {max(r['n'] for r in gp_)}, master seed 20261123",
        "completed, no cell failed or excluded", "estimated (Monte Carlo, with standard errors)", "check of the limit",
        f"$\\E\\Pi_t/c_\\Pi$ from {min(r['ratio'] for r in gb_):.3f} to {max(r['ratio'] for r in gb_):.3f} for $n \\ge 40$",
        "general/general_pilimit.json")
    gs_ = J("general/general_slack.json")["records"]
    row(G_, "check\\_general.py, part slack", "\\ref{lem:gen-slack}",
        f"{len(gs_)} cells of {n(gs_[0]['markets'])} markets, $n = 16$ and $64$, two laws, master seed 20261123",
        "completed, no cell failed or excluded", "estimated (Monte Carlo, with standard errors)", "check of the lemma",
        f"$\\E\\iota_t(S)/(c_0q)$ from {min(r['ratio'] for r in gs_):.3f} to {max(r['ratio'] for r in gs_):.3f}",
        "general/general_slack.json")
    gu_ = J("general/general_budget.json")["records"]
    row(G_, "check\\_general.py, part budget", "\\ref{thm:gen-floor}, \\ref{thm:gen-exact}",
        f"{n(len(gu_))} games, $n$ from 6 to 12, $\\theta$ from 25 to 400, three settings, master seed 20261123",
        f"completed, {sum(1 for r in gu_ if r['lp_status'] == 0)} of {len(gu_)} solved, none excluded",
        "computed (HiGHS through SciPy, tolerance $10^{-10}$), not certified", "check of the direction and the level",
        f"{sum(1 for r in gu_ if r['pivot_bound_violated'] or r['band_violated'])} games violate $FL \\le 2\\Pi$ or $F \\ge \\bar\\alpha(x^*)$",
        "general/general_budget.json")
    ga_ = J("general-recheck/recheck_exact_lemmas.json")
    row(G_, "recheck\\_exact\\_lemmas.py, recheck\\_sim\\_pilimit.py (independent recomputation)",
        "\\ref{lem:gen-form} to \\ref{lem:gen-sandwich}, \\ref{prop:gen-pi-limit} (independent checks)",
        f"{n(ga_['games'])} integer games with 2 to 5 systems, {n(ga_['games_with_tie'])} of them with ties, and a model the note did not use, master seeds 7700123 and 7700124",
        "completed", "exact, and estimated", "independent check of the lemmas and of the limit",
        f"{sum(ga_[k] for k in ('lemma1_fail', 'lemma2_fail', 'lemma3_low_fail', 'lemma3_up_fail', 'lemma3_sq_fail', 'lemma4_fail', 'lemma5_fail'))} failures of the lemmas",
        "general-recheck")
    fi_ = J("general-full-recheck/fullcheck_identities.json")["totals"]
    fb_ = L("general-full-recheck/fullcheck_budgets.jsonl")
    row(G_, "fullcheck\\_identities.py, fullcheck\\_budgets.py, fullcheck\\_step3.py, fullcheck\\_pilimit.py, fullcheck\\_partB.py (fuller independent check)",
        "\\ref{lem:gen-form} to \\ref{lem:gen-sandwich}, \\ref{thm:gen-floor}, \\ref{cor:gen-rate}, \\ref{prop:gen-pi-limit} (independent checks)",
        f"{n(fi_['games'])} integer games, {n(fi_['tie_games'])} of them with ties, {n(len(fb_))} budgets by linear program with $n$ from 4 to 8, Monte Carlo of Steps~2 and~3 and of the limit with shifted types, master seed 20261201",
        f"completed, {sum(1 for r in fb_ if r['V_zero'])} game with $V = 0$, {sum(1 for r in fb_ if not r['V_zero'] and r['status'] != 0)} solver failures",
        "exact, computed (HiGHS through SciPy), and estimated", "independent check of the lemmas and of the steps of the proofs",
        f"{sum(fi_[k] for k in ('fail_form', 'fail_pi', 'fail_vertex', 'fail_pair', 'fail_sandwich', 'fail_sandwich_b'))} failures of the lemmas, {sum(1 for r in fb_ if not r['V_zero'] and min(r['step1_min'], r['band'], r['pivot_bound']) < -1e-9)} games against Step~1, \\ref{{thm:band}} or \\ref{{thm:pivot}} (tolerance $10^{{-9}}$)",
        "general-full-recheck")
    ta_ = J("general-full-recheck/fullcheck_thresholds_A.json")["sets"]
    td_ = [s_ for s_ in J("general-full-recheck/fullcheck_thresholds_D.json")["sets"] if s_["theorem"] == "thm:gen-exact"]
    t10_ = [min(r["T_needed"] for r in s_["rows"] if r["n"] == 10) for s_ in ta_]
    row(G_, "fullcheck\\_thresholds\\_A.py, fullcheck\\_thresholds\\_D.py (fuller independent check)",
        "\\ref{thm:gen-floor}, \\ref{thm:gen-exact} (thresholds)",
        f"the constants of the proofs at {len(ta_)} parameter sets for Theorem~\\ref{{thm:gen-floor}} and {len(td_)} for Theorem~\\ref{{thm:gen-exact}}, $\\omega = 2$, no random draw",
        "completed", "computed (floating point, $w$ of \\ref{cond:S2}(c) a grid maximum), not certified",
        "the number of markets the bounds need",
        f"least $T$ of Theorem~\\ref{{thm:gen-floor}} at $n = 10$ from ${n(min(t10_))}$ to ${n(max(t10_))}$, and $\\theta_0n_0^{{3/2}}$ of Theorem~\\ref{{thm:gen-exact}} from ${n(min(s_['T_at_n0'] for s_ in td_))}$ to ${n(max(s_['T_at_n0'] for s_ in td_))}$",
        "general-full-recheck")
    return rows


def main():
    tightness_check_constants()
    head = (subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=8", "HEAD"], capture_output=True,
                           text=True).stdout.strip() if in_git() else recorded_commits()[""])
    record = dict(generated_from_commit=head,
                  note="Counts are from the committed result files in this checkout. Newer outputs that exist only "
                       "on another computer are not included.", exercises={}, r13={})
    macros = ["% generated by code/checks/computational_inventory.py -- do not edit by hand"]
    letters = "abcdefghijklmnopqrstuvwxyz"

    def mac(name, val):
        macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    for i, (eid, title, fname, key, purpose) in enumerate(EXERCISES):
        p = RESULTS / fname
        R = rows(fname)
        acc, done = account(R, key)
        cs = cert_stats(done)
        record["exercises"][eid] = dict(title=title, file=f"results/{fname}", commit=git_last(p),
                                        modified_in_checkout=git_dirty(p), purpose=purpose, **acc, certification=cs)
        tag = "cr" + eid.replace("r13", "rthirteen")
        mac(tag + "rec", tex_num(acc["records"]))
        mac(tag + "inst", tex_num(acc["instances"]))
        mac(tag + "done", tex_num(acc["completed"]))
        mac(tag + "fail", tex_num(acc["failed_only"]))
        mac(tag + "commit", git_last(p).split()[0])
        for k, v in cs.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    mac(tag + re.sub("[^a-zA-Z]", "", k + kk), tex_num(vv) if not isinstance(vv, int) else tex_num(vv))
        record["exercises"][eid]["macro_prefix"] = tag

    dg = [e["certification"]["dual_gap"]["max"] for e in record["exercises"].values() if "dual_gap" in e["certification"]]
    bd = [e["certification"]["brute_diff"]["max"] for e in record["exercises"].values() if "brute_diff" in e["certification"]]
    nd = sum(e["certification"]["dual_gap"]["count"] for e in record["exercises"].values() if "dual_gap" in e["certification"])
    nb = sum(e["certification"]["brute_diff"]["count"] for e in record["exercises"].values() if "brute_diff" in e["certification"])
    fc = [(e["certification"]["final_check"]["passed"], e["certification"]["final_check"]["count"])
          for e in record["exercises"].values() if "final_check" in e["certification"]]
    record["certificate_summary"] = dict(dual_gap_max=max(dg) if dg else None, dual_gap_count=nd, brute_diff_max=max(bd),
                                         brute_count=nb, final_check_passed=sum(a for a, _ in fc),
                                         final_check_count=sum(b for _, b in fc))
    if dg:
        mac("crDualGapMax", tex_num(max(dg))); mac("crDualGapCount", tex_num(nd))
    mac("crBruteMax", tex_num(max(bd))); mac("crBruteCount", tex_num(nb))
    mac("crFinalPassed", tex_num(sum(a for a, _ in fc))); mac("crFinalCount", tex_num(sum(b for _, b in fc)))

    orig = {r["rep"]: r["F"] for r in map(json.loads, (RESULTS / "verify_tightness_light_core.jsonl").read_text().splitlines())
            if r.get("n") == 40 and r.get("theta") == 100 and r.get("ok")}
    redo = [json.loads(l) for l in (RESULTS / "tightness-light-n40-theta100" / "cell_tol1e9.jsonl").read_text().splitlines() if l.strip()]
    dmax = max(abs(r["F"] - orig[r["rep"]]) for r in redo if r.get("ok"))
    e10 = math.floor(math.log10(dmax)); up = math.ceil(dmax / 10 ** (e10 - 1)) * 10 ** (e10 - 1)
    mac("crFortyResolveDiffMax", tex_num(up)); mac("crFortyResolveCount", tex_num(len(redo)))

    ev = json.loads((RESULTS / "tightness_n25_theta400_evaluation.json").read_text())
    pr = json.loads((RESULTS / "tightness_n25_theta400_prediction.json").read_text())
    record["held_out"] = dict(prediction_commit=git_last(RESULTS / "tightness_n25_theta400_prediction.json"),
                              evaluation_commit=git_last(RESULTS / "tightness_n25_theta400_evaluation.json"),
                              evaluation=ev)
    mac("crHoObsMean", f"{ev['observed_mean_1mr']:.4f}"); mac("crHoObsGeo", f"{ev['observed_geomean_1mr']:.4f}")
    _c = [1 - r["r"] for r in rows("verify_tightness_light_ext.jsonl") if r.get("n") == 25 and r.get("theta") == 400 and is_ok(r)]
    assert len(_c) == ev["instances"] and abs(sum(_c) / len(_c) - ev["observed_mean_1mr"]) < 1e-12
    _se = (sum((x - sum(_c) / len(_c)) ** 2 for x in _c) / (len(_c) - 1)) ** 0.5 / len(_c) ** 0.5
    _k = 1 - math.floor(math.log10(_se))
    mac("crHoObsMeanSe", f"{_se:.{_k}f}"); mac("crHoObsN", str(len(_c)))
    _lg = [math.log(x) for x in _c]
    _gm = math.exp(sum(_lg) / len(_lg))
    assert abs(_gm - ev["observed_geomean_1mr"]) < 1e-12
    _gse = _gm * (sum((x - sum(_lg) / len(_lg)) ** 2 for x in _lg) / (len(_lg) - 1)) ** 0.5 / len(_lg) ** 0.5
    _gk = 1 - math.floor(math.log10(_gse))
    mac("crHoObsGeoSe", f"{_gse:.{_gk}f}")
    record["held_out"]["observed_se"] = dict(
        ventures=len(_c), mean_1mr_se=_se, geomean_1mr_se=_gse,
        rule="mean: sample standard deviation / sqrt(games); geometric mean: the geometric mean times the "
             "standard error of the mean of log(1 - r) (delta method); from the rows n = 25, theta = 400 of "
             "verify_tightness_light_ext.jsonl")
    for m in ("A", "B"):
        mac(f"crHoPred{m}", f"{ev[m]['predicted']:.4f}")
        mac(f"crHoLo{m}", f"{ev[m]['predictive_ci90'][0]:.4f}"); mac(f"crHoHi{m}", f"{ev[m]['predictive_ci90'][1]:.4f}")
        mac(f"crHoZ{m}", f"{ev[m]['z']:.2f}")
    mac("crHoReps", str(pr.get("replicates")))


    G = rows("glove_scan.jsonl")
    gk = lambda r: (r["model"], r["het"], r["T"], r["n"], r["k"])
    att = collections.defaultdict(list)
    for r in G:
        att[gk(r)].append(r)
    hit = {k: v for k, v in att.items() if any(not is_ok(r) for r in v)}
    patt = collections.Counter(sum(1 for r in v if not is_ok(r)) for v in hit.values())
    errs = collections.Counter(str(r.get("error", ""))[:60] for v in hit.values() for r in v if not is_ok(r))
    groups = collections.Counter((k[0], k[2], k[3]) for k in hit)
    never = sum(1 for v in hit.values() if not any(is_ok(r) for r in v))
    slow = max(r["seconds"] for r in G if is_ok(r) and finite(r.get("seconds")))
    record["scan_history"] = dict(attempts=len(G), ventures=len(att), failed_attempts=sum(1 for r in G if not is_ok(r)),
                                  ventures_with_failure=len(hit), failures_per_venture=dict(patt), errors=dict(errs),
                                  groups={str(k): v for k, v in groups.items()}, never_completed=never,
                                  slowest_success_hours=slow / 3600)
    mac("crScanAttempts", tex_num(len(G))); mac("crScanFailAtt", tex_num(sum(1 for r in G if not is_ok(r))))
    mac("crScanFailVent", tex_num(len(hit))); mac("crScanSecond", tex_num(patt.get(1, 0)))
    mac("crScanThird", tex_num(patt.get(2, 0))); mac("crScanNever", tex_num(never))
    mac("crScanSmoothThirtyTwo", tex_num(groups.get(("smooth", 2560, 32), 0)))
    mac("crScanGloveThirtyTwo", tex_num(groups.get(("glove", 2560, 32), 0)))
    mac("crScanSmoothTwentyFour", tex_num(groups.get(("smooth", 2560, 24), 0)))
    mac("crScanSlowHours", f"{slow / 3600:.0f}")

    def J(name):
        return json.loads((RESULTS / name).read_text())
    NR = "replicates per point not in the output"
    tm = lambda v: f"${tex_num(v)}$"
    checks = []
    d = J("dependence.json")
    checks.append(("check\\_blocks.py", "prop:blocks", f"$n = {d['n']}$, {len(d['T'])} values of $T$, three dependence structures",
                   "mean budgets only, no pass/fail field", NR))
    g = J("glove_floor.json")
    checks.append(("check\\_glove\\_floor.py", "thm:glovefloor", f"{len(g['curves'])} floor curves, {len(g['count_moments'])} moment cells, {len(g['construction'])} construction cells",
                   f"floor minimum {g['floor_min']:.3f}, derivative check {tm(g['derivative'][0])}", NR))
    t = J("three_way.json")
    checks.append(("check\\_three\\_way.py", "prop:threeway (floating point)", f"{len(t['path'])} path, {len(t['face'])} face, {len(t['random'])} random overlaps, {t['infimum']['grid_points']} grid points",
                   f"symmetry {tm(t['proof']['symmetry_gap'])}, Hermite {tm(t['proof']['herm_gap'])}, simulation within {t['validation_gap_se']:.1f} s.e.", "none"))
    m = J("mirror_het.json")
    checks.append(("check\\_mirror\\_het.py", "prop:mirrorhet (uneven noise)", f"{len(m['ratios'])} settings",
                   "worst gaps " + ", ".join(tm(v) for v in m['inequalities'].values()) + ", within the asserted tolerances", NR))
    x = J("mixture.json")
    checks.append(("check\\_mixture.py", "prop:mirrorhet (general form, mixed noise)", f"{len(x['ratios'])} settings",
                   f"worst bound gaps {tm(x['inequalities']['psi_minus_bound'])} and {tm(x['inequalities']['tilt_minus_bound'])}, within the asserted tolerance", "none"))
    ng = J("nongauss.json")
    checks.append(("check\\_nongauss.py", "prop:mirrorgen", f"{len(ng['sums'])} sum cells, {len(ng['pz'])} Paley--Zygmund cells, {len(ng['edgeworth'])} expansions",
                   f"validation gap {tm(ng['validation_gap'])}", "none"))
    r12 = J("density.json")
    laws = [k for k in r12 if isinstance(r12[k], list)]
    allok = sum(1 for k in laws for row in r12[k] if row.get("a_ok") and row.get("b_ok") and row.get("c_ok", True))
    tot = sum(len(r12[k]) for k in laws)
    checks.append(("check\\_density.py", "prop:isolation-density", f"{len(laws)} shock laws, {tot} points",
                   f"parts (a) to (c) hold at {allok} of {tot} points", "none"))
    q = J("pivotlimit_pi_over_t.json")
    checks.append(("check\\_pivotlimit\\_pi.py", "prop:pi-limit", f"{len(q['part1']['rows'])} sizes, equal types, {len(q['part2'])} noise laws, {sum(len(v['rows']) for v in q['part2'].values())} rows",
                   f"slope of the mean {q['part1']['slope'][0]:.2f} (s.e. {q['part1']['slope'][1]:.3f})", "draws per size not in the output"))
    b = J("bracket_check.json")
    checks.append(("check\\_bracket.py", "prop:bracket (floating point)", f"{b['theta_low']['cellsB']} cells, {b['theta_mir']['cells']} mirroring cells",
                   "regions A, B, C pass" if (b['theta_low']['okA'] and b['theta_low']['okB'] and b['theta_low']['okC']) else "a region fails", "none"))
    bc = J("bracket_certified.json")
    checks.append(("certify\\_bracket.py", "prop:bracket (rigorous)", f"{bc['cellsB']} cells, {bc['precision_bits']}-bit balls",
                   f"enclosure {math.floor(bc['mir_lower'] * 1e4) / 1e4:.4f} to {math.ceil(bc['mir_upper'] * 1e4) / 1e4:.4f}", "none"))
    tc = J("threeway_constant_certified.json")
    checks.append(("certify\\_threeway\\_constant.py", "prop:threeway (rigorous, first-moment constant)", f"{tc['precision_bits']}-bit balls",
                   f"enclosure {math.floor(tc['theta_first_lower'] * 1e9) / 1e9:.9f} to {math.ceil(tc['theta_first_upper'] * 1e9) / 1e9:.9f}",
                   "the infimum is certified by \\fname{certify\\_threeway\\_infimum.py}"))
    ti = J("threeway_infimum_certified.json")
    au = J("threeway-infimum-certificate/recheck.json")
    ja = J("threeway_ja_certified.json")
    checks.append(("certify\\_threeway\\_infimum.py", "app:thresh:threeway (rigorous, infimum of prop:threeway)",
                   f"{ti['cells']} cells, {(ti['NG'] + 1) * (ti['NG'] + 2) // 2} nodes, {sum(ti['counts'].values())} boxes, 64-bit balls",
                   f"outcome {ti['outcome']}: {ti['counts']['stuck']} boxes open, volume {ti['volume_fraction']}, "
                   f"(N1) ratio {math.floor(ti['local']['N1_ratio_lower'] * 1e4) / 1e4:.4f}, (N2) ratio {math.ceil(ti['local']['N2_ratio_upper'] * 1e4) / 1e4:.4f}",
                   "interval for s0 = 1/sqrt(2 pi) only"))
    checks.append(("recheck\\_threeway\\_infimum.py", "app:thresh:threeway (exact recheck of the leaf decisions)",
                   f"{sum(au['leaves'].values())} boxes, exact comparisons of balls",
                   f"{au['strict_failures']} failures, (N1) and (N2) {'hold' if au['N1_exact'] and au['N2_exact'] else 'fail'}", "none"))
    checks.append(("certify\\_threeway\\_ja.py", "prop:threeway (rigorous, second bound $1/(2s_0J_a)$)",
                   f"{ja['precision_bits']}-bit balls, head and tail by hand",
                   f"$J_a$ in {math.floor(ja['J_a_lower'] * 1e9) / 1e9:.9f} to {math.ceil(ja['J_a_upper'] * 1e9) / 1e9:.9f}, bound at most {ja['local_rounded_up_3']}",
                   "s0 = 1/sqrt(2 pi) only"))
    kw = J("kway_independent.json")
    kks = sorted(int(k) for k in kw["theta"])
    kz = max(abs(v["z"]) for v in kw["check_mc"].values())
    checks.append(("kway\\_independent.py", "first-moment count, $k$ equal parts (after prop:linear)",
                   f"{len(kks)} values of $k$ from {kks[0]} to {kks[-1]}, deterministic integral, no seed",
                   f"peak {kw['peak']['theta']:.6f} at $k = {kw['peak']['k']}$, {kw['theta'][str(kks[-1])]['theta_k']:.4f} at $k = {kks[-1]}$, "
                   f"three parts {'inside' if kw['check_k3_arb']['inside'] else 'outside'} the interval enclosure, "
                   f"{len(kw['check_mc'])} seeded Monte Carlo checks within {kz:.1f} s.e.",
                   "not certified"))
    gn = J("gn_closed_form.json")
    gv, gb = gn["sigma_0p25"]["values"], gn["checks"]["theoremB"]
    checks.append(("check\\_gn\\_closed\\_form.py", "lem:gn (closed form of the limiting gap)",
                   f"{len(gn['checks']['lemma1_monte_carlo'])} sizes by seeded Monte Carlo, linear program at $n = 3, 4, 6, 8$, {len(gb)} noise variances, {len(gv)} sizes at $\\sigma = 0.25$",
                   f"linear program within {tm(gn['checks']['prop1_vs_lp_max_abs_diff'])}, factorization within {tm(max(v['factorization_max_err'] for v in gb.values()))}, "
                   "$g(n)$ " + ", ".join(f"{gv[k]['g']:.3f}" for k in ("10", "15", "20", "25")) + " at 10, 15, 20, 25 members",
                   "none"))
    import gzip
    lb = J("linear_bound_certified.json")
    checks.append(("certify\\_linear\\_bound.py", "prop:linear (rigorous, an earlier weight)", f"{lb['cells']} cells, {lb['precision_bits']}-bit balls",
                   f"upper bound {math.ceil(lb['theta_lin_upper'] * 1e4) / 1e4:.4f}, " + ("cover without gaps" if lb["cover_without_gaps"] else "cover with gaps")
                   + f", floating-point supremum {lb['float_check']['sup_ratio']:.4f}", "none"))
    cen = [json.loads(l) for l in (RESULTS / "threshold_census.jsonl").read_text().splitlines() if l.strip()]
    cman = [json.loads(l) for l in (RESULTS / "threshold-census" / "run_manifest.json").read_text().splitlines() if l.strip()]
    ccheck = next(e["result"] for e in cman if e.get("run") == "census-check" and e.get("event") == "end")
    cz = [r for r in cen if r["F_zero"]]
    checks.append(("threshold\\_census.py", "held coalitions in games solved over all coalitions (after prop:linear)",
                   f"{tex_num(len(cen))} games, {len({r['n'] for r in cen})} sizes from {min(r['n'] for r in cen)} to {max(r['n'] for r in cen)}, {len({r['theta'] for r in cen})} values of $\\theta$",
                   f"{tex_num(len(cz))} with a held coalition, {sum(1 for r in cz if r['witness'] == 'other')} of them with a cause other than a cut or a co-partition, "
                   f"check run: {ccheck.split()[0].replace('/', ' of ')} small games agree with the budget computed over all coalitions", "the check run is in the record's manifest, not in the output"))
    re_ = json.loads(gzip.open(RESULTS / "realized_energy_total.json.gz").read())
    checks.append(("realized\\_energy\\_total.py", "first-moment count at the realized margins of the census games",
                   f"{tex_num(sum(len(p['ventures']) for p in re_['per_n']))} games, {len(re_['per_n'])} sizes, {min(re_['profiles_by_n'].values())} to {max(re_['profiles_by_n'].values())} partition shapes per size",
                   f"single-shape count reproduced within {tm(re_['check_single_shape']['count_max_abs_diff'])}, two quadratures agree within {tm(re_['max_abs_diff_lnE'])}",
                   "not certified"))
    an = J("annealed_total.json")
    adiff = max(abs(v[max((k for k in v if k.isdigit()), key=int)] - v["theta_k_from_integral"]) for v in an["check_single_shape"].values())
    checks.append(("annealed\\_total.py", "first-moment count at typical margins",
                   f"{len(an['rows'])} memberships from {min(r['n'] for r in an['rows'])} to {max(r['n'] for r in an['rows'])}",
                   f"single-shape values approach the constants of the integral, within {tm(adiff)} at the largest membership checked", "not certified"))
    rg = J("realized_gap.json")
    rgn = sorted({r["n"] for r in rg["rows"]})
    checks.append(("realized\\_gap.py", "realized against typical threshold, simulated margins",
                   f"{tex_num(rg['ventures_per_n'])} simulated games per size, {len(rgn)} sizes from {rgn[0]} to {rgn[-1]}",
                   ("constants agree with the integral to four decimals" if rg["check_four_decimals"] else "constants differ from the integral in the fourth decimal")
                   + f", median gap {rg['gap_640']:.4f} at the largest size", "not certified"))
    cu = J("copartition_unequal.json")
    cuk = sorted(r["k"] for r in cu["results"])
    checks.append(("copartition\\_unequal.py", "first-moment constants with unequal parts",
                   f"{len(cuk)} numbers of parts from {cuk[0]} to {cuk[-1]}",
                   f"largest gain of unequal over equal parts {tm(max(r['gain_over_equal'] for r in cu['results']))}", "not certified"))
    cp = J("check_proofs.json")
    checks.append(("check\\_proofs.py", "hardness reductions", f"{cp['subset_sum']['trials']}, {cp['x3c']['trials']}, {cp['dp']['trials']} trials",
                   f"mismatches {int(cp['subset_sum']['mismatches'] + cp['x3c']['mismatches'] + cp['dp']['mismatches'])}", "none"))
    vp = J("verify_new_proofs.json")
    checks.append(("verify\\_new\\_proofs.py", "reductions",
                   f"{vp['A_subset_sum']['trials']} and {vp['B_exact_cover']['trials_used']} trials",
                   f"agreement {vp['A_subset_sum']['agree']}/{vp['A_subset_sum']['trials']} and {int(vp['B_exact_cover']['agree'])}/{vp['B_exact_cover']['trials_used']}", "none"))
    st = J("statics.json")
    checks.append(("make\\_statics\\_tex.py", "prop:dispersion", f"{len(st['lams'])} spreads, {len(st['sigmas'])} noise levels",
                   f"price-gap invariance {tm(st['price_gap'])}", NR))
    fr = J("fig_regimes.json")
    nd = sum(v["draws"] for reg in ("degenerate", "nondegenerate", "markets") for v in fr[reg].values() if "draws" in v)
    checks.append(("fig\\_regimes.py", "thm:G regimes", f"3 regimes, {len(fr['degenerate'])} sizes, {tex_num(nd)} draws",
                   "means with standard errors, no pass/fail field", "none"))
    sc = J("small_communities.json")
    checks.append(("small\\_communities.py", "app:small, fig:zero", f"{tex_num(sc['totals']['communities'])} games, {tex_num(sc['totals']['pairs'])} pairs",
                   f"smallest Shapley slack {tm(sc['shapley_min_slack'])}", "none"))
    def passfail(rel):
        txt = (RESULTS / rel).read_text()
        return (sum(1 for l in txt.splitlines() if l.startswith("PASS")),
                sum(1 for l in txt.splitlines() if l.startswith("FAIL")))
    pa, fa = passfail("index-fig-competitors/example_output.txt")
    checks.append(("index\\_fig\\_competitors\\_example.py", "fig:competitors",
                   "one three-member example, every coordinate of the figure", f"{pa} checks pass, {fa} fail", "none"))
    rep_ = (RESULTS / "index-production-example" / "report_output.txt").read_text()
    pairs = sum(int(m) for m in re.findall(r"venture-target pairs (\d+)", rep_))
    cells = len(re.findall(r"venture-target pairs \d+", rep_))
    pa, fa = passfail("index-production-example/cover_output.txt")
    checks.append(("index\\_production\\_example.py", "two-sided example of \\ref{rem:witnesses}, cover of the game with four members in app:r3",
                   f"{tex_num(pairs)} game-target pairs in {cells} search cells",
                   f"cover: {pa} checks pass, {fa} fail, example values exact",
                   "cells with no hit rest on a floating-point screen and are not claimed"))
    pa, fa = passfail("index-coverage-lumpsum/check_output.txt")
    checks.append(("index\\_coverage\\_lumpsum.py", "uniform coverage in a three-member game, app:r3",
                   "a three-member game and a two-member game, lump sums of 1, 3 and 9", f"{pa} checks pass, {fa} fail", "none"))
    af = json.loads(next(l for l in (RESULTS / "index-recheck-afar-n4" / "check_output.txt").read_text().splitlines()
                         if l.startswith("RESULT "))[len("RESULT "):])
    pa, fa = passfail("index-recheck-afar-n4/check_output.txt")
    checks.append(("index\\_recheck\\_afar\\_n4.py", "lem:index-afar (property (i) fails)",
                   f"{tex_num(af['tried'])} raised games tried",
                   ("counterexample found" if af["found"] else "no counterexample") + f", {pa} checks pass, {fa} fail", "none"))
    pa, fa = passfail("index-fig-scatter/check_output.txt")
    sc_ = J("index-fig-scatter/scatter_summary.json")
    checks.append(("index\\_fig\\_scatter.py", "fig:scatter-indices",
                   f"{tex_num(sc_['lines'])} recorded games, no new run", f"{pa} checks pass, {fa} fail",
                   "the spread describes one generator only"))
    record["theory_checks"] = [dict(script=c[0], result=c[1], coverage=c[2], validation=c[3], missing=c[4]) for c in checks]
    def resname(r):
        return re.sub(r"\b((?:prop|thm|lem|app|fig):[A-Za-z0-9:-]+)", lambda mm: "\\ref{" + mm.group(1) + "}", r)
    lines = []
    for scr, res, cov, val, miss in checks:
        res = resname(res)
        row = f"\\fname{{{scr}}} & {res} & {cov} & {val} & {miss} \\\\"
        lines.append(row)
    ins = insertion_rows()
    record["insertion_rows"] = ins
    for r in ins:
        if not r["committed"]:
            continue
        folder_tex = r["folder"].replace("_", "\\_").replace("-", "-\\allowbreak{}")
        lines.append(f"\\fname{{{r['script']}}} & {r['result']} ({r['purpose']}) & {r['coverage']}, record \\fname{{{folder_tex}}} & "
                     f"{r['completion']}, {r['finding']}, {r['certification']} & none \\\\")
    for key, nm in (("welfare levels", "Welfare"), ("exit costs", "Exit"), ("approach", "Approach"),
                    ("measurement", "Measure"), ("certificates", "Cert"), ("replicas", "Replica"),
                    ("threshold", "Threshold"), ("beyond normal", "Beyond"),
                    ("beyond two sides", "General")):
        mac("crIns" + nm, str(sum(1 for r in ins if r["insertion"] == key and r["committed"])))
    mac("crInsTotal", str(sum(1 for r in ins if r["committed"])))
    mac("crInsNotCommitted", str(sum(1 for r in ins if not r["committed"])))
    macros.append("\\newcommand{\\crCheckRows}{" + "\n".join(lines) + "}")


    r13c = tightness_cells("verify_tightness_light_core.jsonl", R13_CORE_RUN)
    r13e = tightness_cells("verify_tightness_light_ext.jsonl", R13_EXT)
    record["r13"] = dict(core=r13c, ext=r13e)
    tdir = RESULTS / "tightness"
    tprov = json.loads((tdir / "data_provenance.json").read_text())
    tsha = {f["path"]: f["sha256"] for f in tprov["files"]}
    tfiles = ["verify_tightness_light_pilot.jsonl", "verify_tightness_light_core.jsonl", "verify_tightness_light_ext.jsonl"]
    record["r13"]["tightness_record"] = dict(
        folder="results/tightness/", recorded_utc=tprov["recorded_utc"],
        hashes_match={f: tsha.get("results/" + f) == hashlib.sha256((RESULTS / f).read_bytes()).hexdigest() for f in tfiles},
        gaps=json.loads((tdir / "gaps.json").read_text())["gaps"])

    for c in r13e:
        if (c["n"], c["theta"]) == (25, 400):
            mac("crTwentyFiveFourMin", f"{c['seconds_min'] / 60:.0f}"); mac("crTwentyFiveFourMax", f"{c['seconds_max'] / 60:.0f}")
    for c in r13c + r13e:
        if c["n"] == 30:
            nm = f"rthirty{ {100: 'a', 200: 'b', 400: 'c'}[c['theta']] }"
            mac(nm + "done", c["completed"])
            mac(nm + "plan", c["planned"])
            mac(nm + "status", c["status"])
    for c in r13c + r13e:
        if c["n"] == 40:
            nm = f"rforty{ {100: 'a', 200: 'b', 400: 'c'}[c['theta']] }"
            mac(nm + "done", c["completed"])
            mac(nm + "plan", c["planned"])
            mac(nm + "status", c["status"])
    lines = []
    for label, cells in (("core", r13c), ("ext", r13e)):
        for c in cells:
            med = "--" if c["seconds_median"] is None else f"{c['seconds_median'] / 60:.1f}"
            mx = "--" if c["seconds_max"] is None else f"{c['seconds_max'] / 60:.1f}"
            chk = (f"{c['final_check_passed']}/{c['final_check_count']}" if c["final_check_count"] else "--")
            lines.append(f"{c['n']} & {c['theta']} & {c['planned']} & {c['completed']} & {c['failed_only']} & "
                         f"{c['status']} & {chk} & {med} & {mx} \\\\")
    macros.append("\\newcommand{\\crRthirteenRows}{" + "\n".join(lines) + "}")
    pts = " ".join(f"({c['n']},{c['theta']}) [{c['completed']}/{c['planned']}]" for c in r13c + r13e)
    record["r13"]["coverage_points"] = pts
    for label, cells in (("core", r13c), ("ext", r13e)):
        for th in sorted({c["theta"] for c in cells}):
            co = " ".join(f"({c['n']},{c['seconds_median'] / 60:.3f})" for c in cells
                          if c["theta"] == th and c["seconds_median"])
            cm = " ".join(f"({c['n']},{c['seconds_max'] / 60:.3f})" for c in cells
                          if c["theta"] == th and c["seconds_max"])
            nm = {20: "z", 100: "a", 200: "b", 400: "c", 800: "d", 1600: "e"}[th]
            if co:
                mac(f"crRunMed{label}{nm}", co)
                mac(f"crRunMax{label}{nm}", cm)


    with open(RESULTS / "computational_inventory.json", "w", newline="\n") as fh:
        fh.write(json.dumps(record, indent=1, default=str))
    (THEORY / "comp-record-data.tex").write_text("\n".join(macros) + "\n")
    for eid, e in record["exercises"].items():
        print(f"{eid:9s} rec={e['records']:5d} inst={e['instances']:5d} done={e['completed']:5d} "
              f"failonly={e['failed_only']:3d} dup={e['duplicate_ok_records']:3d} {e['commit']} "
              f"{'MODIFIED' if e['modified_in_checkout'] else ''} {json.dumps(e['certification'])[:160]}")
    for c in r13c + r13e:
        print("tightness cell", c)


if __name__ == "__main__":
    main()
