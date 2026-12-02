r"""recheck_tightness_rep.py: rerun one instance of the tightness light protocol and store the residuals of the final check.

Why. verify_tightness_light.py solves F with the separation tolerance of nbcore.needs_budget (tol = 1e-7 V; the LP branch
and bound stops at stop_rel = 1e-7 V) and then re-separates the final duals at the stricter level 1e-9 V. It stores
only the verdict F_exact, not the residuals. In the core cell n = 40, theta = 100, rep 2 failed that check
(F_exact false), so the size of the violation is unknown. This script stores it.

What it does, for one (n, theta, rep), with the instance drawn exactly as in verify_tightness_light.draw:
  part "run"   the original settings (tol 1e-7, stop_rel 1e-7), then the final re-separation of both families with
               the residuals va / V (core family) and vm / V (mix family), the sizes of the groups found, and the
               verdict at 1e-9 V and at 1e-7 V;
  part "tight" (with --tight) F again at tol = stop_rel = 1e-9, with the same re-separation, and |F - F_tight|.
The branch and bound runs on `workers` processes (nbbb_par.ParLPBBOracle, as in the runner), no time limit, no node
limit. Each part is appended to the output file as soon as it ends, with UTC times, versions and the git state.

Run from paper1a\code\sims (one case, all parts in sequence):
    python recheck_tightness_rep.py --n 40 --theta 100 --rep 2 --workers 12 --tight
Output: ..\..\results\tightness-light-n40-theta100\recheck_rep2.jsonl (or --out PATH).
Deterministic instance (seed [20261012, 14, n, theta, rep]); the order of rounds inside the branch and bound is not
reproducible (the workers race), but F is fixed up to the tolerance of the part.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
LIB = CODE.parents[1] / "lib"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
import verify_tightness_light as vr


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_state():
    def g(*a):
        try:
            return subprocess.run(["git", *a], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    st = [l for l in (g("status", "--porcelain") or "").splitlines() if l.strip()]
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(st),
            "modified_or_untracked": st}


def versions():
    v = {"python": platform.python_version(), "os": platform.platform(), "machine": platform.node(),
         "cores": os.cpu_count()}
    for m in ("numpy", "scipy", "highspy"):
        try:
            v[m] = getattr(__import__(m), "__version__", None)
        except Exception:
            v[m] = None
    try:
        import highspy
        h = highspy.Highs()
        v["highs"] = f"{h.versionMajor()}.{h.versionMinor()}.{h.versionPatch()}"
    except Exception:
        v["highs"] = None
    return v


def _close(o):
    """Shut the worker pool down; a failure here can no longer lose a finished result."""
    try:
        o.close()
    except Exception as e:
        print(f"warning: oracle shutdown failed: {type(e).__name__}: {e}", flush=True)


def part(name, n, theta, rep, workers, tol, stop_rel, out):
    from nbcore import Game, needs_budget
    import nbbb_par
    Z, w, T = vr.draw(n, theta, rep)
    game = Game(Z, g=1.0)
    V = game.V
    t0, start = time.perf_counter(), utc()
    o = nbbb_par.ParLPBBOracle(game, workers=workers, label=f"recheck n={n} theta={theta} rep={rep} {name}",
                               time_limit=float("inf"), node_limit=10 ** 15, stop_rel=stop_rel)
    try:
        r = needs_budget(game, w, tol=tol, oracle=o, seed=rep)
        t1 = time.perf_counter()
        y = r.mix - (1 - r.beta) * r.p
        ma, va, ba = o.maximize(r.beta, y)
        mm, vm, bm = o.maximize(1.0, r.mix)
        t2 = time.perf_counter()
    except BaseException:
        _close(o)
        raise
    rec = dict(part=name, n=n, theta=theta, rep=rep, seed=[vr.SEED, vr.TAG, n, theta, rep], T=T, V=V,
               tol_rel=tol, stop_rel=stop_rel, workers=workers, F=r.F, beta=r.beta, rounds=r.rounds,
               exact_calls=r.exact_calls, seconds_F=t1 - t0, seconds_check=t2 - t1,
               va_over_V=va / V, vm_over_V=vm / V, bound_a_over_V=ba / V, bound_m_over_V=bm / V,
               group_a_size=int(np.asarray(ma).sum()), group_m_size=int(np.asarray(mm).sum()),
               F_exact_1e9=bool(va <= 1e-9 * V and vm <= 1e-9 * V),
               within_run_tol=bool(va <= tol * V and vm <= tol * V),
               start_utc=start, end_utc=utc(), versions=versions(), git=git_state(),
               script_sha256=sha(__file__), runner_sha256=sha(HERE / "verify_tightness_light.py"),
               nbbb_par_sha256=sha(LIB / "nbbb_par.py"), nbbb_sha256=sha(LIB / "nbbb.py"),
               nbcore_sha256=sha(LIB / "nbcore.py"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    _close(o)
    print(f"[{name}] F={r.F:.10f} va/V={va / V:.3e} vm/V={vm / V:.3e} F_exact(1e-9)={rec['F_exact_1e9']} "
          f"within tol={rec['within_run_tol']} {(t2 - t0) / 60:.1f} min", flush=True)
    return rec


def main():
    a = sys.argv[1:]

    def arg(k, d=None):
        return a[a.index(k) + 1] if k in a else d
    n, theta, rep = int(arg("--n", 40)), int(arg("--theta", 100)), int(arg("--rep", 2))
    workers = int(arg("--workers", os.cpu_count() or 2))
    out = Path(arg("--out", str(CODE.parent / "results" / "tightness-light-n40-theta100" / f"recheck_rep{rep}.jsonl")))
    print(f"recheck n={n} theta={theta} rep={rep}, {workers} workers, output {out}", flush=True)
    r1 = part("run", n, theta, rep, workers, 1e-7, 1e-7, out)
    if "--tight" in a:
        r2 = part("tight", n, theta, rep, workers, 1e-9, 1e-9, out)
        print(f"|F - F_tight| = {abs(r1['F'] - r2['F']):.3e}", flush=True)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
