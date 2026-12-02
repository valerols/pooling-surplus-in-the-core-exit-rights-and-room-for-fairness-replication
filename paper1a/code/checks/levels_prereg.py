"""Many needs levels: the pre-registered comparison of the limit formula with the limit game.

Cells, statistics and the decision rule: paper1a/results/many-levels/PREREGISTRATION.md. Deterministic.
Run from paper1a/code:  python checks/levels_prereg.py 0   and   python checks/levels_prereg.py 1
(the argument is the index of the noise variance in TAUS; each takes several minutes). Each writes
../results/many-levels/prereg_tau<index>.jsonl. The verdict is computed by repro.py in the record folder.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levels_common as M  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "many-levels"
TAUS = [0.25, 4.0]
VECTORS = [
    ("A3", [3.0, 2.4, 1.0], [1, 2, 3], [60, 120, 240]),
    ("B3", [5.0, 1.2, 1.0], [1, 2, 2], [60, 120, 240]),
    ("C4", [3.0, 2.2, 1.4, 1.0], [2, 1, 1, 2], [48, 96]),
    ("D5", [5.0, 4.0, 3.0, 2.0, 1.0], [1, 1, 1, 1, 1], [30, 60]),
]


def main():
    k = int(sys.argv[1])
    tau = TAUS[k]
    with open(OUT / f"prereg_tau{k}.jsonl", "w") as fh:
        for name, lv, parts, ns in VECTORS:
            for n in ns:
                assert n % sum(parts) == 0
                sizes = [n * p // sum(parts) for p in parts]
                t0 = time.time()
                try:
                    s = M.cell(lv, sizes, tau)
                except Exception as exc:
                    s = dict(levels=lv, sizes=sizes, n=n, tau=tau, status="error: " + repr(exc))
                s.update(name=name, seconds=time.time() - t0)
                fh.write(json.dumps(s) + "\n")
                fh.flush()
                print(name, n, tau, s["status"], s.get("n_share_min"), s.get("n_share_max_upper"),
                      s.get("formula", {}).get("anchor"), f"{s['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
