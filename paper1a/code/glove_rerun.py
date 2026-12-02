r"""glove_rerun.py: rerun the instances of glove_scan.py that failed (usually the separation MIP hit its time limit).

Reads results\glove_scan.jsonl, collects the (model, het, T, n, k) whose every record failed, solves them again with a
longer time limit per separation problem, and appends the new records to the same file. glove_scan_summary.py uses
the successful records, so a retried instance counts once it succeeds.

Run from Research\paper1a\code, after glove_scan.py has finished:
    python glove_rerun.py                    time limit 7200 s, all cores but one
    python glove_rerun.py 8 --time-limit 14400
    python glove_rerun.py --fresh            the same for a replacing run of glove_scan.py --fresh: it reruns the
                                             failures in glove_scan.new.jsonl and moves it over glove_scan.jsonl once
                                             every planned instance succeeded
Each session is documented in the sidecar glove_scan.run.json (or glove_scan.new.run.json), see runmeta.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
import multiprocessing as mp

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import glove_scan


def _init(limit, run_id=None):
    glove_scan._init_worker(run_id, limit)


def main():
    limit = float(glove_scan.arg_value("--time-limit") or 7200)
    pos = [a for a in sys.argv[1:] if a.isdigit() and sys.argv[sys.argv.index(a) - 1] != "--time-limit"]
    workers = int(pos[0]) if pos else max(1, (os.cpu_count() or 2) - 1)
    import runmeta
    record, fresh = glove_scan.OUT, "--fresh" in sys.argv
    out = runmeta.fresh_path(record) if fresh else record
    ok, failed = set(), set()
    for line in open(out):
        try:
            r = json.loads(line)
        except Exception:
            continue
        key = (r["model"], r["het"], r["T"], r["n"], r["k"])
        (ok if r.get("ok") else failed).add(key)
    todo = sorted(failed - ok, key=lambda t: (-t[3], -t[2]))
    print(f"{len(todo)} failed instances to rerun with a time limit of {limit:.0f} s per separation problem, "
          f"{workers} workers", flush=True)
    if not todo:
        return
    meta = runmeta.start(__file__, glove_scan.VERSION, master_seed=glove_scan.SEED,
                         seeds="as glove_scan.py (each line's 'seed')", repetitions={"retried": len(todo)},
                         settings={"time_limit_seconds": limit, "workers": workers, "fresh": fresh},
                         output=out.name)
    t0, done = time.time(), 0
    with mp.get_context("spawn").Pool(min(workers, len(todo)), initializer=_init,
                                      initargs=(limit, meta["run_id"])) as pool, open(out, "a", newline="\n") as f:
        for rec in pool.imap_unordered(glove_scan.task, todo, chunksize=1):
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            done += 1
            msg = (f"F={rec['F']:.4f} bound={rec['bound_L']:.3f} piv={rec['piv']} {rec['seconds']:.0f}s"
                   if rec.get("ok") else "FAILED " + rec.get("error", "")[:80])
            print(f"[{done}/{len(todo)} {(time.time() - t0) / 60:5.1f} min] {rec['model']:6s} het={rec['het']} "
                  f"T={rec['T']:4d} n={rec['n']:2d} k={rec['k']:2d} {msg}", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.0f} min")
    planned = [(m, h, T, n, k) for m in glove_scan.MODELS for h in glove_scan.HETS for T in glove_scan.TS
               for n in glove_scan.NS for k in range(glove_scan.REPS[n])]
    runmeta.close_session(out, record, meta, planned, glove_scan.KEY, fresh)


if __name__ == "__main__":
    main()
