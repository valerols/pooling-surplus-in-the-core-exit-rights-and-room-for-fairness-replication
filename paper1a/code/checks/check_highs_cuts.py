r"""Recheck stored exact budgets for the HiGHS cut bug.

HiGHS 1.15.1 returned wrong optima, certified "Optimal" with gap 0, for the separation MIP with a size row
|S| = k: invalid cuts at the root node (verify_tightness pilot, see paper1a\theory\notes\the working notes). The budgets in
the paper come from needs_budget, constraint generation with the same MIP without the size row. A missed blocking
group would make a stored F too high, never too low, because the certificate E/D is always a valid upper bound.

This script recomputes stored budgets with an oracle that cannot err and compares.
  n <= 20  EnumOracle: the separation problem solved by enumerating all 2^n - 2 groups (exact by construction).
  n > 20   cross-check: needs_budget again with presolve off, then the final anchor and mix are checked by three more
           separation runs (presolve on, and presolve off with random seeds 1 and 2) and by local search. This is
           evidence, not a proof.

Run from paper1a\code:
    python checks/check_highs_cuts.py --synthetic [workers]   random-venture scan (n <= 16), threshold location
                                                              (no data needed)
    python checks/check_highs_cuts.py --measured [workers]    IDEAL (calib.jsonl) and Ausgrid, London
                                                              (calib_sets.jsonl); needs Datasets\ on a desktop computer
    python checks/check_highs_cuts.py --measured --nmax 20    only the exact part (n <= 20), much faster
    python checks/check_highs_cuts.py --report                tables from the files below
    Splitting the work between machines: --only glove locate ideal sets (kinds), --glove-n 4 6 8 (sizes of the
    scan), --out NAME (writes check_highs_cuts_NAME.jsonl; the report reads every check_highs_cuts_*.jsonl)
Output: results\check_highs_cuts_<part>.jsonl (one line per instance, resumable) and results\check_highs_cuts.txt.
Only group-level numbers are written; no household identifiers.
The kinds risk (the risk-sharing villages) and townsend (the Thai kin groups) are a companion paper's
(border move M24): the companion's folder-risk-sharing/code/checks/check_highs_cuts.py, a copy of this script with those two kinds and
a companion paper's own library. Their stored rows in results/check_highs_cuts_windows.jsonl stay here as the record of the run.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import threading
import traceback
import multiprocessing as mp
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "apps"))
RESULTS = CODE.parent / "results"
DATASETS = CODE.parent.parent / "Datasets"
TOL = 1e-7


class EnumOracle:
    """Drop-in replacement for nbcore.ExactOracle: maximize gamma v(S) - c(S) over proper groups by enumeration.
    gamma must be proportional to the game's market weights g (as in needs_budget and threshold_locate)."""

    def __init__(self, game, time_limit=None):
        from nbcore import all_masks
        self.game = game
        self.M = all_masks(game.n).astype(np.float64)
        chunk = max(256, int(2e7 // max(game.T, 1)))
        self.vals = np.concatenate([game.values(self.M[a:a + chunk]) for a in range(0, len(self.M), chunk)])
        self.calls, self.seconds = 0, 0.0
        self.h = None

    def maximize(self, gamma, c, start_mask=None):
        t0 = time.perf_counter()
        g = self.game.g
        gam = np.broadcast_to(np.asarray(gamma, float), g.shape)
        s = gam / g
        if np.ptp(s) > 1e-12 * max(1.0, abs(s).max()):
            raise ValueError("EnumOracle needs gamma proportional to g")
        obj = s[0] * self.vals - self.M @ np.asarray(c, float)
        j = int(np.argmax(obj))
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return self.M[j] > 0.5, float(obj[j]), float(obj[j])


def cross_check(game, w, seed, p=None, time_limit=None):
    """n > 20: recompute F with presolve off, then test the final anchor and mix with independent separations."""
    from nbcore import ExactOracle, needs_budget, local_search, objective
    tl = 600.0 if time_limit is None else float(time_limit)
    o = ExactOracle(game, time_limit=tl)
    o.h.setOptionValue("presolve", "off")
    r = needs_budget(game, w, oracle=o, seed=seed, p=p)
    y = r.mix - (1 - r.beta) * r.p
    worst = -np.inf
    configs = [("on", 0), ("off", 1), ("off", 2)]
    for pre, rs in configs:
        o2 = ExactOracle(game, time_limit=tl)
        o2.h.setOptionValue("presolve", pre)
        o2.h.setOptionValue("random_seed", rs)
        for gam, c in ((r.beta * game.g, y), (game.g, r.mix)):
            _, val, _ = o2.maximize(gam, c)
            worst = max(worst, val / game.V)
    n = game.n
    eye = np.eye(n, dtype=bool)
    rng = np.random.default_rng(seed)
    starts = [~eye[i] for i in range(n)] + [eye[i] for i in range(n)] + \
        [rng.random(n) < rng.uniform(0.2, 0.9) for _ in range(20)]
    for gam, c in ((r.beta * game.g, y), (game.g, r.mix)):
        for val, m in local_search(game, gam, c, starts)[:5]:
            worst = max(worst, objective(game, gam, c, m) / game.V)
    return r.F, worst


def exact_F(game, w, seed, p=None):
    from nbcore import needs_budget
    return needs_budget(game, w, oracle=EnumOracle(game), seed=seed, p=p).F


def check_game(game, w, seed, F_stored, nmax=20, p=None, time_limit=None):
    if game.V <= 1e-12:
        return dict(method="V = 0", F_new=0.0, diff=abs(F_stored))
    if game.n <= nmax:
        F = exact_F(game, w, seed, p)
        return dict(method="enumeration", F_new=F, diff=F_stored - F)
    F, worst = cross_check(game, w, seed, p, time_limit=time_limit)
    return dict(method="cross-check", F_new=F, diff=F_stored - F, worst_violation_over_V=worst)


def tasks_glove():
    best = {}
    for line in open(RESULTS / "glove_scan.jsonl"):
        r = json.loads(line)
        if r.get("ok") and r["n"] <= 16:
            best[(r["model"], r["het"], r["T"], r["n"], r["k"])] = r
    return [dict(kind="glove", key=list(key), F=r["F"]) for key, r in best.items()]


def run_glove(t):
    (model, het, T, n, k), F_stored = t["key"], t["F"]
    from glove_scan import instance
    from nbcore import Game
    game = Game(instance(model, het, T, n, k), g=1.0)
    out = check_game(game, np.ones(n), k, F_stored)
    return dict(n=n, F_stored=F_stored, **out)


def tasks_locate():
    R = [json.loads(l) for l in open(RESULTS / "threshold_locate.jsonl")]
    return [dict(kind="locate", key=[r["n"], r["theta"], r["rep"]], fat=r["fat"], flat=r["flat"]) for r in R if "fat" in r]


def run_locate(t):
    (n, theta, rep), fat_stored, flat_stored = t["key"], t["fat"], t["flat"]
    import threshold_locate as tl
    game, seed, T = tl.venture(n, theta, rep)
    tl.ExactOracle = EnumOracle
    fat, rounds, cuts, unc = tl.fatness(game)
    return dict(n=n, fat_stored=fat_stored, fat_new=fat,
                flat_stored=flat_stored, flat_new=bool(fat <= tl.TOL), diff=fat_stored - fat, method="enumeration")


NMAX = 20
TIME_LIMIT = 600.0
FAILED_ONLY = False
HEARTBEAT = 600


def tasks_measured():
    out = []
    for line in open(RESULTS / "calib.jsonl"):
        r = json.loads(line)
        if r.get("ok", True) and "F" in r and (NMAX >= 50 or r["n"] <= NMAX):
            out.append(dict(kind="ideal", key=[r["scenario"], r["n"], r["k"]], F=r["F"], V=r["V"],
                            V0=r.get("V0"), nmax=min(NMAX, 20), time_limit=TIME_LIMIT))
    for line in open(RESULTS / "calib_sets.jsonl"):
        r = json.loads(line)
        if r.get("ok") and (NMAX >= 50 or r["n"] <= NMAX):
            out.append(dict(kind="sets", key=[r["dataset"], r["n"], r["k"]], F=r["F"], V=r["V"],
                            nmax=min(NMAX, 20), time_limit=TIME_LIMIT))
    return out


_CACHE = {}


def run_measured(t):
    kind, (name, n, k), F_stored, nmax = t["kind"], t["key"], t["F"], t["nmax"]
    from nbcore import Game
    if kind == "ideal":
        import run_calib as rc
        ix, pros, Z, g, w, bonus, D = rc.build(name, n, k)
        game = Game(Z, g=g, bonus=bonus)
    else:
        import run_calib_sets as rcs
        if name not in _CACHE:
            _CACHE[name] = rcs.load(name)
        Zall, wall, ids = _CACHE[name]
        ix = rcs.draw(name, Zall.shape[0], n, k)
        Z, w = Zall[ix].copy(), wall[ix].copy()
        game = Game(Z, g=1.0)
    V_stored = t["V"]
    V_err = abs(game.V - V_stored)
    if V_err > 1e-9 * abs(V_stored) + 1e-12:
        raise ValueError(f"rebuilt V {game.V!r} != stored V {V_stored!r} (V0 {t.get('V0')!r}), "
                         f"rel diff {V_err / max(abs(V_stored), 1e-300):.2e}")
    out = check_game(game, w, k, F_stored, nmax=nmax, time_limit=t.get("time_limit"))
    return dict(n=game.n, F_stored=F_stored, V_rel_diff=V_err / max(abs(V_stored), 1e-300), **out)


SOURCE = {"glove": "glove_scan", "locate": "threshold_locate", "ideal": "ideal", "sets": "calib_sets"}


def _dispatch(t):
    fn = {"glove": run_glove, "locate": run_locate, "ideal": run_measured, "sets": run_measured}[t["kind"]]
    t0 = time.perf_counter()
    try:
        rec = fn(t)
        rec["ok"] = True
    except Exception as e:
        rec = dict(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))
    rec.update(source=SOURCE[t["kind"]], key=t["key"], seconds=time.perf_counter() - t0)
    return rec


def run(part, tasks, workers):
    path = RESULTS / f"check_highs_cuts_{part}.jsonl"
    done, failed = set(), set()
    for pf in RESULTS.glob("check_highs_cuts_*.jsonl"):
        for line in open(pf):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            kk = json.dumps([r["source"], r["key"]])
            if r.get("ok"):
                done.add(kk)
            else:
                failed.add(kk)
    failed -= done
    todo = [t for t in tasks if json.dumps([SOURCE[t["kind"]], t["key"]]) not in done]
    claim = None
    if FAILED_ONLY:
        claim = RESULTS / f"check_highs_cuts_{part}.claimed.json"
        taken = set()
        for cp in RESULTS.glob("check_highs_cuts_*.claimed.json"):
            if cp != claim:
                taken |= set(json.load(open(cp)))
        todo = [t for t in todo if json.dumps([SOURCE[t["kind"]], t["key"]]) in failed
                and json.dumps([SOURCE[t["kind"]], t["key"]]) not in taken]
        if todo:
            json.dump([json.dumps([SOURCE[t["kind"]], t["key"]]) for t in todo], open(claim, "w"))
    todo.sort(key=lambda t: -(t["key"][3] if t["kind"] == "glove" else 0))
    print(f"{part}: {len(todo)} instances to check ({len(tasks) - len(todo)} already done), {workers} workers",
          flush=True)
    if not todo:
        return
    t0 = time.time()
    state = dict(done=0)

    def beat():
        while True:
            time.sleep(HEARTBEAT)
            kids = mp.active_children()
            cpu = ""
            try:
                import psutil
                cpu = "  cpu-s per worker " + " ".join(
                    f"{sum(psutil.Process(k.pid).cpu_times()[:2]):.0f}" for k in kids)
            except Exception:
                pass
            msg = (f"[heartbeat {part} {time.strftime('%d %b %H:%M')}] {(time.time() - t0) / 60:.0f} min elapsed, "
                   f"{state['done']}/{len(todo)} finished, {len(kids)} workers alive{cpu}")
            print(msg, flush=True)
            with open(RESULTS / f"check_highs_cuts_heartbeat_{part}.txt", "a") as hf:
                hf.write(msg + "\n")

    threading.Thread(target=beat, daemon=True).start()
    with mp.Pool(workers) as pool, open(path, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(_dispatch, todo), 1):
            state["done"] = i
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or not rec.get("ok") or abs(rec.get("diff", 0)) > TOL:
                print(f"[{i}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {rec['source']} {rec['key']} "
                      + (f"diff {rec['diff']:+.2e} ({rec['method']})" if rec.get("ok") else f"FAILED {rec['error']}"),
                      flush=True)
    if claim is not None:
        claim.unlink(missing_ok=True)


def report():
    lines = ["Recheck of stored exact budgets for the HiGHS cut bug. diff = stored - recomputed (positive: stored too "
             "high). Exact for n <= 20 (enumeration oracle); cross-check above.", ""]
    out = {}
    for path in sorted(RESULTS.glob("check_highs_cuts_*.jsonl")):
        R = [json.loads(l) for l in open(path)]
        for src in sorted({r["source"] for r in R}):
            S = [r for r in R if r["source"] == src]
            ok = [r for r in S if r.get("ok")]
            for method in sorted({r["method"] for r in ok}):
                M = [r for r in ok if r["method"] == method]
                d = np.array([r["diff"] for r in M])
                bad = [r for r in M if abs(r["diff"]) > TOL]
                row = dict(source=src, method=method, checked=len(M), failed_runs=len({json.dumps(r["key"]) for r in S if not r.get("ok")} - {json.dumps(r["key"]) for r in ok}),
                           changed=len(bad), max_abs_diff=float(np.abs(d).max()) if len(d) else 0.0,
                           max_stored_minus_new=float(d.max()) if len(d) else 0.0,
                           sizes=sorted({r["n"] for r in M}))
                if src == "threshold_locate":
                    row["flat_flag_changed"] = sum(r["flat_stored"] != r["flat_new"] for r in M)
                if method == "cross-check":
                    row["worst_violation_over_V"] = max(r["worst_violation_over_V"] for r in M)
                out[f"{src}|{method}"] = row
                lines.append(f"{src:17s} {method:42s} checked {len(M):5d}  failed {row['failed_runs']:3d}  changed "
                             f"{len(bad):4d}  max |diff| {row['max_abs_diff']:.1e}  max (stored - new) "
                             f"{row['max_stored_minus_new']:+.1e}  n {row['sizes']}"
                             + (f"  flat flag changed {row['flat_flag_changed']}" if "flat_flag_changed" in row else "")
                             + (f"  worst violation/V {row['worst_violation_over_V']:.1e}" if "worst_violation_over_V" in row else ""))
                for r in bad[:10]:
                    lines.append(f"      {r['key']}: stored {r.get('F_stored', r.get('fat_stored')):.6f} "
                                 f"new {r.get('F_new', r.get('fat_new')):.6f}")
    bad_runs, good_runs = {}, set()
    for path in sorted(RESULTS.glob("check_highs_cuts_*.jsonl")):
        for l in open(path):
            r = json.loads(l)
            kk = json.dumps([r["source"], r["key"]])
            if r.get("ok"):
                good_runs.add(kk)
            else:
                bad_runs[kk] = str(r.get("error"))[:100]
    for kk, err in bad_runs.items():
        if kk not in good_runs:
            lines.append(f"NOT CHECKED (no successful run): {kk}  {err}")
    (RESULTS / "check_highs_cuts.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "check_highs_cuts.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    global NMAX, TIME_LIMIT, FAILED_ONLY
    args = sys.argv[1:]
    num, skip = [], False
    for a in args:
        if a.startswith("--"):
            skip = a in ("--nmax", "--glove-n", "--time-limit")
        elif a.isdigit() and not skip:
            num.append(a)
    workers = int(num[0]) if num else max(1, (os.cpu_count() or 2) - 1)
    if "--nmax" in args:
        NMAX = int(args[args.index("--nmax") + 1])
    if "--time-limit" in args:
        v = args[args.index("--time-limit") + 1]
        TIME_LIMIT = float("inf") if v.lower() in ("inf", "none") else float(v)
    FAILED_ONLY = "--failed-only" in args
    def listarg(flag):
        if flag not in args:
            return None
        i, out = args.index(flag) + 1, []
        while i < len(args) and not args[i].startswith("--"):
            out.append(args[i])
            i += 1
        return out

    only = listarg("--only")
    glove_n = [int(x) for x in listarg("--glove-n") or []]
    label = (listarg("--out") or [None])[0]
    tasks = []
    if "--synthetic" in args:
        tasks += tasks_glove() + tasks_locate()
    if "--measured" in args:
        tasks += tasks_measured()
    if only:
        tasks = [t for t in tasks if t["kind"] in only]
    if glove_n:
        tasks = [t for t in tasks if t["kind"] != "glove" or t["key"][3] in glove_n]
    if tasks:
        part = label or ("measured" if "--measured" in args else "synthetic")
        run(part, tasks, workers)
    report()


if __name__ == "__main__":
    mp.freeze_support()
    main()
