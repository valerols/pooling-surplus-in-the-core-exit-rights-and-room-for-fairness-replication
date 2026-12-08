"""Many needs levels: a follow-up to the pre-registered comparison. NOT pre-registered.

Written after the pre-registered run, whose rule P2 failed in the pair (D5, tau = 4) at the sizes 30 and 60
(extrapolated value 0.968 of the formula, tolerance 0.03). This script computes the same statistic a_min (n times the
smallest share over the best anchors) for D5 at tau = 4 and at the larger sizes n = 90 and 120, without the bracket
on the largest share (with_bounds=False), to see whether the gap is an effect of the small sizes.
Deterministic. Run from paper1a/code:  python checks/levels_followup.py     (several minutes, about 4 GB of memory)
Writes ../results/many-levels/followup_D5.jsonl.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levels_common as M  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "many-levels"


def main():
    with open(OUT / "followup_D5.jsonl", "w") as fh:
        for n in (90, 120):
            t0 = time.time()
            s = M.cell([5.0, 4.0, 3.0, 2.0, 1.0], [n // 5] * 5, 4.0, with_bounds=False)
            s.update(name="D5", seconds=time.time() - t0)
            fh.write(json.dumps(s) + "\n")
            fh.flush()
            print(n, s["status"], s["n_share_min"], s["formula"]["anchor"], s["n_share_min"] / s["formula"]["anchor"],
                  f"{s['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
