r"""glove_scan.py: where does the needs budget F track its upper bound? (Conjecture conj:F of Paper 1)

For random ventures of T markets and n members it computes, exactly:
  F         the needs budget with equal needs weights (constraint generation, nbcore.needs_budget)
  Pi, V     the pivotal surplus and the value of the venture
  L         sum_i |p_i - x*_i|, the distance of the needs-based split p from the market split x*
  dist      min over stable splits r of sum_i |p_i - r_i| (constraint generation, at most L)
  bound_L   min(1, 2 Pi / L)      the bound of Theorem pivot, the one in the conjecture
  bound_d   min(1, 2 Pi / dist)   the sharper bound of Theorem pivot(b)
  piv       the number of markets in which some member is pivotal (the "directions" for transfers)
  F_P       glove model only: the sum-of-cores lower bound min(1, 2 / (2 rho + 1))

Two models, both with persistent member types q_i ~ U(-1/2, 1/2) and a market level a_t:
  glove    a member owns one unit of supply in market t with probability clip(a_t + het q_i, 0, 1), a_t ~ U(0, 1),
           and one unit of demand otherwise (positions +1 / -1, a lattice model)
  smooth   position a_t + 2 het q_i + N(0, 1), a_t ~ N(0, 1) (a density, the setting of Proposition 26(b) (prop:lower(b)))
The grid crosses het in {0.6, 0.9}, T in {40, 160, 640, 2560} and n in {4, 6, 8, 12, 16, 24, 32}. The question is
whether F / bound stays away from 0 as n grows once piv is large relative to n.

Each instance is solved by one worker process (HiGHS on one thread). Results are appended to
paper1a\results\glove_scan.jsonl at once; a restarted run skips what is done. Ctrl+C stops it safely.
Run from Research\paper1a\code (nbcore.py is in the same folder):
    python glove_scan.py --test          tiny grid, about a minute, to results\glove_scan_test.jsonl
    python glove_scan.py --plan          print the plan and a time estimate, solve nothing
    python glove_scan.py                 the whole grid, all cores but one
    python glove_scan.py 8               eight workers
    python glove_scan.py --model glove   one model only
    python glove_scan.py --maxn 16       skip the larger communities (a first pass of a few minutes)
    python glove_scan.py --fresh         a new documented run that replaces the record: it writes glove_scan.new.jsonl
                                         (a restart resumes it) and moves it over glove_scan.jsonl once every
                                         instance succeeded; glove_rerun.py --fresh reruns its failures
Seeds: master seed SEED = 20261012; venture (model, het, T, n, k) uses default_rng([SEED, model index, 100 het, T, n,
k]) and constraint generation uses seed k; both are in each line ("seed"). HiGHS runs on one thread per process.
Then:
    python glove_scan_summary.py         tables to results\glove_scan_summary.txt and glove_scan_summary.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
import multiprocessing as mp
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = PAPER / "results" / "glove_scan.jsonl"
SEED = 20261012
MODELS = ("glove", "smooth")
HETS = (0.6, 0.9)
TS = (40, 160, 640, 2560)
NS = (4, 6, 8, 12, 16, 24, 32)
REPS = {4: 20, 6: 20, 8: 20, 12: 20, 16: 16, 24: 12, 32: 12}
TIME_LIMIT = 1800.0
VERSION = 2
RUN_ID = None


def _init_worker(run_id, time_limit):
    global RUN_ID, TIME_LIMIT
    RUN_ID, TIME_LIMIT = run_id, float(time_limit)


def arg_value(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def guess_seconds(n, T):
    """Rough CPU seconds per instance, scaled from the calibration (n = 30, T = 4000: about 220 s for F)."""
    return 0.2 + 2.0 * 220.0 * (n / 30.0) ** 3 * (T / 4000.0)


def instance_seed(model, het, T, n, k):
    """The seed of one venture, derived from the master seed SEED (written into every record line)."""
    return [SEED, MODELS.index(model), int(round(100 * het)), T, n, k]


def instance(model, het, T, n, k):
    rng = np.random.default_rng(instance_seed(model, het, T, n, k))
    q = rng.uniform(-0.5, 0.5, n)
    if model == "glove":
        a = rng.uniform(0.0, 1.0, T)
        prob = np.clip(a[None, :] + het * q[:, None], 0.0, 1.0)
        Z = np.where(rng.uniform(size=(n, T)) < prob, 1.0, -1.0)
    else:
        a = rng.normal(0.0, 1.0, T)
        Z = a[None, :] + 2.0 * het * q[:, None] + rng.normal(0.0, 1.0, (n, T))
    return Z


def pivotal_by_market(game):
    s, d = game.pos.sum(0), game.neg.sum(0)
    e = np.abs(s - d)
    return np.where(s > d, np.maximum(game.pos - e, 0).sum(0),
                    np.where(d > s, np.maximum(game.neg - e, 0).sum(0), s))


def dist_to_core(game, p, oracle, tol=1e-7, max_rounds=2000):
    """Min sum_i |p_i - r_i| over the core, by constraint generation on the groups S with r(S) >= v(S)."""
    from scipy.optimize import linprog
    from nbcore import local_search, objective
    n, V = game.n, game.V
    eye = np.eye(n, dtype=bool)
    cuts = {}
    for i in range(n):
        for m in (eye[i], ~eye[i]):
            if 0 < m.sum() < n:
                cuts[m.tobytes()] = m.copy()
    vals = {}

    def v_of(m):
        key = m.tobytes()
        if key not in vals:
            vals[key] = game.value(m)
        return vals[key]

    rng = np.random.default_rng(0)
    pool = []
    for _ in range(max_rounds):
        masks = list(cuts.values())
        A = [np.r_[-m.astype(float), np.zeros(n)] for m in masks]
        b = [-v_of(m) for m in masks]
        I = np.eye(n)
        A += [np.r_[I[i], -I[i]] for i in range(n)]
        b += list(p)
        A += [np.r_[-I[i], -I[i]] for i in range(n)]
        b += list(-p)
        res = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=np.array(A) / V, b_ub=np.array(b) / V,
                      A_eq=np.r_[np.ones(n), np.zeros(n)][None, :] / V, b_eq=[1.0],
                      bounds=[(None, None)] * n + [(0, None)] * n, method="highs")
        if res.status != 0:
            raise RuntimeError("distance LP failed: " + res.message)
        r = res.x[:n]
        starts = [~eye[i] for i in range(n)] + [eye[i] for i in range(n)] + pool[-2 * n:] + \
                 [rng.random(n) < rng.uniform(0.3, 0.95) for _ in range(6)]
        cand = local_search(game, game.g, r, starts)
        new = 0
        for val, m in cand[: max(4, n // 2)]:
            if val > tol * V and m.tobytes() not in cuts:
                cuts[m.tobytes()] = m.copy(); pool.append(m.copy()); new += 1
        if new == 0:
            m, _, bound = oracle.maximize(game.g, r, start_mask=cand[0][1] if cand else None)
            val = objective(game, game.g, r, m)
            if val > tol * V and m.tobytes() not in cuts:
                cuts[m.tobytes()] = m.copy(); pool.append(m.copy()); new += 1
            elif bound > 10 * tol * V:
                raise RuntimeError(f"distance separation bound {bound} with incumbent {val}")
        if new == 0:
            return float(res.fun)
    raise RuntimeError("distance: too many rounds")


def sum_of_cores_bound(Z, p):
    """Glove model: F >= min(1, 2 / (2 rho + 1)), rho = min ||phi||_inf subject to D phi = g (0 if infeasible)."""
    from scipy.optimize import linprog
    sup = Z > 0
    n, T = sup.shape
    s = sup.sum(0)
    bal = 2 * s == n
    if bal.sum() == 0:
        return 0.0, 0.0
    short_sup = 2 * s < n
    xU = (np.where(short_sup[None, :], sup, ~sup) & (~bal)[None, :]).sum(1).astype(float)
    c0 = xU + 0.5 * bal.sum()
    g = p - c0
    D = np.where(sup[:, bal], 1.0, -1.0)
    m = D.shape[1]
    A = np.vstack([np.c_[np.eye(m), -np.ones(m)], np.c_[-np.eye(m), -np.ones(m)]])
    r = linprog(np.r_[np.zeros(m), 1.0], A_ub=A, b_ub=np.zeros(2 * m), A_eq=np.c_[D, np.zeros(n)], b_eq=g,
                bounds=[(None, None)] * m + [(0, None)], method="highs")
    if r.status != 0:
        return 0.0, float("inf")
    rho = float(r.x[-1])
    return min(1.0, 2.0 / (2.0 * rho + 1.0)), rho


def task(args):
    model, het, T, n, k = args
    from nbcore import Game, ExactOracle, needs_budget, needs_budget_bruteforce
    t0 = time.perf_counter()
    rec = dict(model=model, het=het, T=T, n=n, k=k, seed=instance_seed(model, het, T, n, k), run_id=RUN_ID)
    try:
        Z = instance(model, het, T, n, k)
        game = Game(Z, g=1.0)
        V = game.V
        w = np.ones(n)
        p = V * w / n
        oracle = ExactOracle(game, time_limit=TIME_LIMIT)
        r = needs_budget(game, w, oracle=oracle, seed=k)
        pit = pivotal_by_market(game)
        Pi = float(pit.sum())
        xs = game.market_split()
        L = float(np.abs(p - xs).sum())
        dist = dist_to_core(game, p, oracle) if Pi > 0 and L > 1e-12 * V else L
        rec.update(T_trade=int(game.T), V=V, Pi=Pi, L=L, dist=dist, F=r.F,
                   bound_L=(min(1.0, 2 * Pi / L) if L > 1e-12 * V else 1.0),
                   bound_d=(min(1.0, 2 * Pi / dist) if dist > 1e-12 * V else 1.0),
                   piv=int((pit > 1e-12).sum()), cuts=r.cuts, exact_calls=oracle.calls,
                   cert_type=r.certificate.get("type"))
        if model == "glove":
            rec["F_P"], rec["rho"] = sum_of_cores_bound(Z, p)
            rec["balanced"] = int((2 * (Z > 0).sum(0) == n).sum())
        if n <= 10:
            rec["F_brute"] = needs_budget_bruteforce(game, w)
        rec["seconds"], rec["ok"] = time.perf_counter() - t0, True
    except Exception as e:
        rec.update(ok=False, error=repr(e), trace=traceback.format_exc(), seconds=time.perf_counter() - t0)
    return rec


KEY = lambda r: (r["model"], r["het"], r["T"], r["n"], r["k"])


def main():
    global OUT
    import runmeta
    models, hets, Ts, Ns, reps = MODELS, HETS, TS, NS, dict(REPS)
    if "--test" in sys.argv:
        OUT = PAPER / "results" / "glove_scan_test.jsonl"
        Ts, Ns, reps = (40, 160), (4, 6, 8), {4: 2, 6: 2, 8: 2}
    record, fresh = OUT, "--fresh" in sys.argv
    if fresh:
        OUT = runmeta.fresh_path(record)
    if arg_value("--model"):
        models = tuple(arg_value("--model").split(","))
    if arg_value("--maxn"):
        Ns = tuple(n for n in Ns if n <= int(arg_value("--maxn")))
    pos = [a for a in sys.argv[1:] if a.isdigit() and sys.argv[sys.argv.index(a) - 1] not in ("--maxn", "--time-limit")]
    workers = int(pos[0]) if pos else max(1, (os.cpu_count() or 2) - 1)

    done = set()
    if OUT.exists():
        for line in open(OUT):
            try:
                z = json.loads(line)
                if z.get("ok"):
                    done.add((z["model"], z["het"], z["T"], z["n"], z["k"]))
            except Exception:
                pass
    planned = [(m, h, T, n, k) for m in models for h in hets for T in Ts for n in Ns for k in range(reps[n])]
    todo = [t for t in planned if t not in done]
    todo.sort(key=lambda t: -guess_seconds(t[3], t[2]))
    cpu = sum(guess_seconds(t[3], t[2]) for t in todo)
    longest = max((guess_seconds(t[3], t[2]) for t in todo), default=0.0)
    print(f"{len(done)} instances done, {len(todo)} to do with {workers} workers; rough estimate "
          f"{cpu / 3600:.1f} CPU hours, about {max(cpu / workers, longest) / 3600:.1f} hours "
          f"(glove instances with many balanced markets can take longer)", flush=True)
    if "--plan" in sys.argv or (not todo and not fresh):
        return
    OUT.parent.mkdir(exist_ok=True)
    tl = float(arg_value("--time-limit") or TIME_LIMIT)
    meta = runmeta.start(__file__, VERSION, master_seed=SEED,
                         seeds="venture: default_rng([SEED, model index, round(100 het), T, n, k]); constraint "
                               "generation: seed k (each line's 'seed' holds the venture seed)",
                         repetitions={"models": list(models), "het": list(hets), "T": list(Ts),
                                      "reps_by_n": {str(n): reps[n] for n in Ns}, "planned": len(planned)},
                         settings={**runmeta.NBCORE_SETTINGS,
                                   "time_limit_seconds": tl, "brute_force_check": "n <= 10",
                                   "workers": workers, "fresh": fresh}, output=OUT.name)
    t0, finished = time.time(), 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(meta["run_id"], tl), maxtasksperchild=20) as pool, \
            open(OUT, "a", newline="\n") as f:
        for rec in pool.imap_unordered(task, todo, chunksize=1):
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            finished += 1
            el = time.time() - t0
            if rec.get("ok"):
                ratio = rec["F"] / rec["bound_L"] if rec["bound_L"] > 0 else float("nan")
                chk = f" brute={rec['F_brute']:.4f}" if "F_brute" in rec else ""
                fp = f" F_P={rec['F_P']:.3f}" if "F_P" in rec else ""
                msg = (f"F={rec['F']:.4f}{chk}{fp} bound={rec['bound_L']:.3f} F/bound={ratio:.3f} "
                       f"piv={rec['piv']} {rec['seconds']:.0f}s")
            else:
                msg = "FAILED " + rec.get("error", "")
            print(f"[{finished}/{len(todo)} {el / 60:5.1f} min] {rec['model']:6s} het={rec['het']} "
                  f"T={rec['T']:4d} n={rec['n']:2d} k={rec['k']:2d} {msg}", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.0f} min; results in {OUT}")
    runmeta.close_session(OUT, record, meta, planned, KEY, fresh)


if __name__ == "__main__":
    main()
