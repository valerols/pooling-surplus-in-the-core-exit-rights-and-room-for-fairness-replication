"""Many needs levels: exploration of the limit game for three and four needs levels.

Run from paper1a/code:  python checks/levels_explore.py     (about 20 minutes. Resumable: cells already in explore.jsonl
are kept, so a run that was cut is completed by running the script again.)
Writes ../results/many-levels/explore.jsonl and explore.txt. Every cell is printed. See levels_common.py.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levels_common as M  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "many-levels"
VECTORS = [
    ("two-equal", [2.0, 1.0], [1, 1], [24, 48, 96, 192, 384]),
    ("three-thirds", [2.0, 1.5, 1.0], [1, 1, 1], [24, 48, 96, 192]),
    ("three-skew", [4.0, 2.0, 1.0], [1, 2, 3], [24, 48, 96, 192]),
    ("three-two-high", [3.0, 2.5, 1.0], [1, 1, 2], [24, 48, 96, 192]),
    ("four-quarters", [4.0, 3.0, 2.0, 1.0], [1, 1, 1, 1], [24, 48, 96]),
    ("four-skew", [5.0, 2.0, 1.5, 1.0], [1, 3, 2, 2], [24, 48, 96]),
]
TAUS = [1.0 / 16.0, 1.0]


def line(s):
    f = s["formula"]
    if s["status"] != "ok":
        return f"tau={s['tau']:<6.4f} {s['name']:15s} n={s['n']:4d} F=1"
    return (f"tau={s['tau']:<6.4f} {s['name']:15s} n={s['n']:4d} t={s['t_min']:3d} nF={s['nF']:7.3f} (lim {f['budget']:7.3f}) "
            f"n*share(x*)={s['n_share_market']:7.3f} (lim {f['market']:7.3f}) "
            f"n*share(r*) min={s['n_share_min']:8.4f} max<={s['n_share_max_upper']:8.4f} (lim {f['anchor']:7.3f}) "
            f"ratio={s['n_share_min'] / f['anchor']:.4f} [{s['seconds']:.0f}s]")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "explore.jsonl"
    done = {}
    if path.exists():
        for l in open(path):
            s = json.loads(l)
            done[(s["name"], s["n"], s["tau"])] = s
    with open(path, "a") as fh:
        for tau in TAUS:
            for name, lv, parts, ns in VECTORS:
                for n in ns:
                    if (name, n, tau) in done:
                        continue
                    sizes = [n * p // sum(parts) for p in parts]
                    t0 = time.time()
                    s = M.cell(lv, sizes, tau)
                    s.update(name=name, seconds=time.time() - t0)
                    fh.write(json.dumps(s) + "\n")
                    fh.flush()
                    done[(name, n, tau)] = s
                    print(line(s), flush=True)
    lines = [line(done[(name, n, tau)]) for tau in TAUS for name, lv, parts, ns in VECTORS for n in ns]
    (OUT / "explore.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
