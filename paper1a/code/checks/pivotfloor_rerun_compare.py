"""Compare a rerun of pivotfloor_table.py with the stored table of the pivot floor.

The stored table (results/tightness-pivot-certificate/table_tau0.0625.jsonl and table_tau1.jsonl) was written by the the study
session. The rerun was made with the same, unchanged script in a scratch copy outside the
repository and its two files were copied into results/tightness-pivot-certificate/rerun-2026-11-22/. This script compares
the two cell by cell: gamma (full bound and part (i)), rho, the failure bounds, the floor, and the printed floor
(rounded down to two decimals). It writes compare.json and compare.txt into the rerun folder, with the run's
documentation (runmeta.py) under "run".

Usage (from paper1a/code/checks):  python pivotfloor_rerun_compare.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "tightness-pivot-certificate"
RERUN = RES / "rerun-2026-11-22"
VERSION = 1


def load(p):
    with open(p, encoding="utf-8") as f:
        return {(d["tau"], d["n"], d["T"]): d for d in (json.loads(l) for l in f if l.strip())}


def printed(r):
    return math.floor(r * 100 + 1e-12) / 100


def main():
    sys.path.insert(0, str(HERE.parent))
    import runmeta
    meta = runmeta.start(__file__, VERSION, settings={"compares": "stored table against the rerun"})
    old, new = {}, {}
    for t in ("0.0625", "1"):
        old.update(load(RES / f"table_tau{t}.jsonl"))
        new.update(load(RERUN / f"table_tau{t}.jsonl"))
    keys = sorted(old)
    assert sorted(new) == keys, "the rerun does not hold the same cells"
    diff = {"gamma": 0.0, "gamma_part_i": 0.0, "rho": 0.0, "fail_total": 0.0, "floor": 0.0}
    lines, equal_printed, same_ok = [], 0, 0
    for k in keys:
        a, b = old[k], new[k]
        fa, fb = a["full"], b["full"]
        d = {"gamma": abs((fa.get("gamma") or 0) - (fb.get("gamma") or 0)),
             "gamma_part_i": abs((a["part_i"].get("gamma") or 0) - (b["part_i"].get("gamma") or 0)),
             "rho": abs(a["rho"] - b["rho"]),
             "fail_total": abs((fa.get("fail_total") or 0) - (fb.get("fail_total") or 0)),
             "floor": abs(fa.get("r", 0) - fb.get("r", 0))}
        for x in diff:
            diff[x] = max(diff[x], d[x])
        same_ok += bool(fa.get("ok")) == bool(fb.get("ok"))
        equal_printed += printed(fa.get("r", 0)) == printed(fb.get("r", 0))
        lines.append(f"tau={k[0]:<6} n={k[1]:>2} T={k[2]:>4}: floor stored {fa.get('r', 0):.6f} rerun {fb.get('r', 0):.6f}; "
                     f"gamma {fa.get('gamma') or 0:.3f} / {fb.get('gamma') or 0:.3f}; rho {a['rho']:.6f} / {b['rho']:.6f}; "
                     f"total {fa.get('fail_total') or 0:.6f} / {fb.get('fail_total') or 0:.6f}")
    out = {"cells_compared": len(keys), "same_verdict_floor_or_none": same_ok, "floors_equal_printed": equal_printed,
           "max_abs_gamma_diff": diff["gamma"], "max_abs_gamma_part_i_diff": diff["gamma_part_i"],
           "max_abs_rho_diff": diff["rho"], "max_abs_fail_total_diff": diff["fail_total"],
           "max_abs_floor_diff": diff["floor"]}
    head = [f"Rerun of pivotfloor_table.py against the stored table: {len(keys)} cells, the same verdict (floor or none) in "
            f"{same_ok}, the same printed floor (two decimals, rounded down) in {equal_printed}.",
            "Largest absolute differences: " + ", ".join(f"{x} {v:.3e}" for x, v in diff.items()), ""]
    (RERUN / "compare.txt").write_text("\n".join(head + lines) + "\n", encoding="utf-8", newline="\n")
    out["run"] = runmeta.public(runmeta.finish(meta))
    runmeta.write_json(RERUN / "compare.json", out)
    print("\n".join(head))


if __name__ == "__main__":
    main()
