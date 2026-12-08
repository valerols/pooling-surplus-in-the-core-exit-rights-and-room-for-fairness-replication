r"""verify_tightness_light.py: light simulation diagnostic of tightness, F L / (2 Pi) -> 1, in the equal-type Gaussian model.
A simulation. It can make tightness more or less plausible and it proves or refutes nothing.

Revised rules: the primary question is tightness': F L / (2 Pi) = 1 - c/n + o(1/n), i.e. g(n) = lim_theta [1 - r] = c/n + o(1/n);
a fixed-n plateau of r below 1 is not evidence against the conjecture. See decide().

Setting (as in verify_tightness.py): identical members, z_it = a_t + eps_it, shocks a_t ~ N(0, 1) (balance point 0,
f(a*) = 1/sqrt(2 pi)), noise eps_it ~ N(0, sigma^2) with sigma = 0.25, price gap 1, no storage, needs w_i i.i.d.
uniform on {1, 2} (MAD = 1/3), T = round(theta n^1.5). The random streams use the tag 14 (verify_tightness.py uses 13), so
the instances are new. Per instance, exact: F (needs_budget, exact separation MIP, presolve off), Pi, L, V, the market
split and the target. Then r = F L / (2 Pi), nF, C* = f0 sigma^2 / (vbar MAD), C*_i = f0 sigma^2 n T / L and
Pi / (c0 T). Nothing else is computed: no adversarial cut search, no size profile, no mirroring cuts.

Exactness checks (not part of the diagnostic): a second separation with presolve on (every instance), and brute-force
enumeration of all groups at n = 10 (pilot only). --crosscheck recomputes a few instances of verify_tightness_pilot.jsonl
(tag 13) and compares them with the stored records (read only).

Modes (one worker process per instance, HiGHS on one thread; each finished instance is appended at once to
results\verify_tightness_light_<mode>.jsonl; a restarted run skips what is done):
    --pilot   n = 10, 15, 20, theta = 10, 20, 50, 5 seeds per cell (tests the pipeline; cannot trigger the rules)
    --core    n = 10..40, theta = 10, 20, 50, 100, 200, seeds 50/50/30/20/20/10 for n = 10/15/20/25/30/40
    --full    the core plus the cells in EXTRA (empty until approved)
Run from paper1a\code\sims:
    python verify_tightness_light.py --pilot [workers]
    python verify_tightness_light.py --core [workers] [--n 25 30] [--theta 50 100] [--seeds 5] [--time-limit 600]
    python verify_tightness_light.py --ext [workers] [--n 10 15 20 25 30 40] [--theta 400 800 1600]   higher theta at small n -> results\verify_tightness_light_ext.jsonl
    python verify_tightness_light.py --plan --core [workers]        grid and time estimate, solve nothing
    python verify_tightness_light.py --core 12 --n 40 --theta 100 --time-limit inf --tol 1e-9 --out PATH
                                                              separation tolerance and B&B stop level 1e-9 V (default 1e-7 V,
                                                              used by every run in earlier versions), rows to PATH, no summary
Cases with n > 22 (the LP branch and bound, nbbb.py) run ONE AT A TIME by default, each on all `workers` processes (nbbb_par.py), so a power cut
loses at most the case in progress; the finished cases are on disk. --instance-parallel restores the old scheme (one case per worker, many in flight).
    python verify_tightness_light.py --summary --core               tables only, from the existing jsonl (the summary of core and full
                                                              also reads the pilot jsonl, read only, for cells at theta = 20, 50
                                                              that the core file has not solved; each record carries its source)
    python verify_tightness_light.py --crosscheck [workers]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
import multiprocessing as mp
import threading
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
import verify_tightness as base

RESULTS = CODE.parent / "results"
SEED, TAG, SIGMA = 20261012, 14, 0.25
S_A = 1.0
TABLE_MAX_N = 22
EXT = [(n, th) for n, ths in ((10, (400, 800, 1600)), (15, (400, 800, 1600)), (20, (400, 800)), (25, (400,)),
                             (30, (400,)), (40, (400,)))
       for th in ths]
EXT_SEEDS = {10: 50, 15: 50, 20: 20, 25: 20, 30: 20, 40: 10}
CORE_N = (10, 15, 20, 25, 30, 40)
CORE_TH = (10, 20, 50, 100, 200)
SEEDS = {10: 50, 15: 50, 20: 30, 25: 20, 30: 20, 40: 10}
PILOT = dict(n=(10, 15, 20), theta=(10, 20, 50), seeds=5)
EXTRA: list = []
DECISIVE = [(n, th) for n in (25, 30, 40) for th in (100, 200)]
VERSION = 2
RUN_ID = None
KEYS = ["F", "Pi", "L", "V", "r", "nF", "nF_over_Cstar", "nF_over_Cplug", "Pi_over_c0T"]
MIN_COMPLETION, MIN_K = 0.90, 5


def data_file(mode):
    return RESULTS / f"verify_tightness_light_{mode}.jsonl"


def draw(n, theta, rep):
    rng = np.random.default_rng([SEED, TAG, n, theta, rep])
    T = int(round(theta * n ** 1.5))
    a = rng.normal(0.0, S_A, T)
    Z = a[None, :] + rng.normal(0.0, SIGMA, (n, T))
    w = rng.choice([1.0, 2.0], n)
    return Z, w, T


def solve(Z, w, rep, tl, check, extra=False):
    """Exact F, Pi, L, V, x*, p for one realisation; returns a dict. check in {'none', 'second', 'brute'}."""
    from nbcore import Game, ExactOracle, needs_budget, needs_budget_bruteforce
    n = Z.shape[0]
    game = Game(Z, g=1.0)
    xs = game.market_split()
    V, Pi = game.V, game.pivotal_surplus()
    p = V * w / w.sum()
    L = float(np.abs(p - xs).sum())
    kind = os.environ.get("NB_ORACLE") or ("table" if n <= TABLE_MAX_N else "bb")
    tol = float(os.environ.get("NB_TOL", "1e-7"))
    exhaustive = kind in ("table", "bb")
    if kind == "table":
        from nbfast import TableOracle
        oracle = TableOracle(game)
    elif kind == "bb":
        from nbbb import LPBBOracle
        oracle = LPBBOracle(game, time_limit=tl, node_limit=int(float(os.environ.get("NB_NODE_CAP", 1e12))),
                            stop_rel=tol)
        oracle.heartbeat = 0.0
    else:
        oracle = ExactOracle(game, time_limit=tl)
        oracle.h.setOptionValue("presolve", "off")
    t1 = time.perf_counter()
    r = needs_budget(game, w, tol=tol, oracle=oracle, seed=rep)
    out = dict(tol_rel=tol, oracle=kind, bb_nodes=getattr(oracle, 'nodes', None), T_trade=game.T, V=V, Pi=Pi, L=L, F=r.F, seconds_F=time.perf_counter() - t1, rounds=r.rounds,
               exact_calls=r.exact_calls, weights=w.tolist(), market=xs.tolist(), target=p.tolist())
    if check in ("second", "brute"):
        y = r.mix - (1 - r.beta) * r.p
        tol = 1e-9 * V
        if exhaustive:
            o2 = oracle
            if kind == "table":
                out.update(table_build_seconds=oracle.build)
        else:
            o2 = ExactOracle(game, time_limit=tl)
        _, va, _ = o2.maximize(r.beta, y)
        _, vm, _ = o2.maximize(1.0, r.mix)
        out.update(F_check=f"second separation, {kind}" if exhaustive else "second MIP, presolve on",
                   F_exact=bool(va <= tol and vm <= tol))
    if check == "brute":
        Fb = needs_budget_bruteforce(game, w)
        out["brute"] = dict(F=Fb, F_diff=abs(Fb - r.F))
    return out


HEARTBEAT = float(os.environ.get("NB_HEARTBEAT", 600))
_INFLIGHT = None


def _init(inflight):
    global _INFLIGHT
    _INFLIGHT = inflight


def task(args):
    n, theta, rep, tl, check = args
    t0 = time.perf_counter()
    if _INFLIGHT is not None:
        _INFLIGHT[os.getpid()] = (f"n={n} theta={theta} rep={rep}", time.time())
    rec = dict(n=n, theta=theta, sigma=SIGMA, rep=rep, seed=[SEED, TAG, n, theta, rep], tag=TAG)
    try:
        Z, w, T = draw(n, theta, rep)
        k = base.constants(SIGMA)
        rec.update(T=T, **solve(Z, w, rep, tl, check))
        F, Pi, L, V = rec["F"], rec["Pi"], rec["L"], rec["V"]
        rec.update(r=F * L / (2 * Pi) if Pi > 0 else float("nan"), capped=bool(2 * Pi >= L), nF=n * F,
                   Cstar=k["f0"] * SIGMA ** 2 / ((V / (n * T)) * base.MAD),
                   Cplug=k["f0"] * SIGMA ** 2 * n * T / L, Pi_over_c0T=Pi / (k["c0"] * T), vbar_hat=V / (n * T))
        rec["nF_over_Cstar"] = rec["nF"] / rec["Cstar"]
        rec["nF_over_Cplug"] = rec["nF"] / rec["Cplug"]
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc(limit=3)
    rec["seconds"] = time.perf_counter() - t0
    rec["status"] = "completed" if rec["ok"] else "failed"
    if _INFLIGHT is not None:
        _INFLIGHT.pop(os.getpid(), None)
    return rec


def grid(mode, ns=None, ths=None, seeds=None, tl=600.0):
    if mode == "pilot":
        cells = [(n, th, PILOT["seeds"]) for n in PILOT["n"] for th in PILOT["theta"]]
    elif mode == "ext":
        cells = [(n, th, EXT_SEEDS[n]) for n, th in EXT]
    else:
        cells = [(n, th, SEEDS[n]) for n in CORE_N for th in CORE_TH]
        if mode == "full":
            cells += list(EXTRA)
    if ns:
        cells = [c for c in cells if c[0] in ns]
    if ths:
        cells = [c for c in cells if c[1] in ths]
    tasks = []
    for n, th, sd in cells:
        for rep in range(seeds if seeds else sd):
            check = "brute" if (mode == "pilot" and n == 10) else "second"
            tasks.append((n, th, rep, tl, check))
    return tasks


def auto_workers(ntasks, nmax):
    """Number of worker processes from the free resources: idle logical cores (75% of them, one worker per busy physical core
    at most), free RAM (table oracle about 1 GB per worker at n = 25, 0.5 GB otherwise), and the number of instances."""
    logical = os.cpu_count() or 2
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or max(1, logical // 2)
        idle = logical * (1 - psutil.cpu_percent(interval=2.0) / 100)
        free_gb = psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        physical, idle, free_gb = max(1, logical // 2), logical / 2, 8.0
    per_gb = 1.5 if nmax >= 24 else 0.5
    w = min(int(idle * 0.75), physical, int(free_gb * 0.7 / per_gb), ntasks)
    return max(1, w)


def _model(n, th):
    tt = max(20.0, (0.230 + 0.0065 * n) * th * n ** 1.5)
    return math.exp(-4.93 + 0.205 * n + 0.43 * math.log(tt)) * 5 / 3


def estimate(t):
    """Seconds per instance. Up to TABLE_MAX_N: the runtime model fitted in verify_tightness.py (exact F plus the second
    separation). Above it (LP branch and bound) that model is about 80 times too low, so the measured n = 25 core run is
    used instead: median 4,134 s at theta 100 and 8,335 s at theta 200 on 12 workers, about 41.5 s per unit of theta.
    Other n above the table are scaled from n = 25 by the old model's ratio, a rough guess (n = 30 has no measurement:
    time one or two instances before planning a cell)."""
    n, th = t[0], t[1]
    if n <= TABLE_MAX_N:
        return _model(n, th)
    return 41.5 * th * _model(n, th) / _model(25, th)


def done_keys(paths):
    out = set()
    for path in paths:
        if path.exists():
            for line in open(path):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("ok"):
                    out.add((r["n"], r["theta"], r["rep"]))
    return out


def uses_bb(n):
    """True when solve() will use the LP branch and bound for this n (same rule as in solve())."""
    return (os.environ.get("NB_ORACLE") or ("table" if n <= TABLE_MAX_N else "bb")) == "bb"


def run_serial(cases, workers, path):
    """The cases one after another, each on `workers` processes inside the branch and bound (nbbb_par.ParLPBBOracle). Every finished
    case is appended and flushed at once, so a power cut loses only the case in progress. The progress line (heartbeat) of the running
    case is printed and appended to <data file>_heartbeat.txt every HEARTBEAT seconds."""
    import nbbb
    import nbbb_par
    real = nbbb.LPBBOracle
    hb_path = path.with_name(path.stem + "_heartbeat.txt")
    t0 = time.time()
    with open(path, "a") as f:
        for i, t in enumerate(cases, 1):
            n, theta, rep, tl, check = t
            label = f"n={n} theta={theta} rep={rep}"
            made = []

            def factory(game, **kw):
                o = nbbb_par.ParLPBBOracle(game, workers=workers, hb_path=hb_path, label=label, hb_every=HEARTBEAT, **kw)
                made.append(o)
                return o
            nbbb.LPBBOracle = factory
            try:
                rec = task(t)
            finally:
                nbbb.LPBBOracle = real
            rec["bb_parallel_workers"] = workers
            rec["run_id"] = RUN_ID
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
            msg = (f"F={rec['F']:.4f} r={rec['r']:.3f} " if rec.get("ok") else f"FAILED {rec.get('error')} ")
            line = f"[{i}/{len(cases)}, {(time.time() - t0) / 60:.1f} min] {label} {msg}{rec['seconds'] / 60:.1f} min"
            print(line, flush=True)
            with open(hb_path, "a") as hf:
                hf.write(line + "\n")
            for o in made:
                try:
                    o.close()
                except Exception as e:
                    print(f"warning: oracle shutdown failed: {e}", flush=True)


def run(tasks, workers, path, also=(), serial_bb=True):
    done = done_keys([path, *also])
    todo = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    todo.sort(key=lambda t: (0 if (t[0], t[1]) in DECISIVE else 1, -t[0] * t[1]))
    print(f"{len(todo)} instances to solve ({len(tasks) - len(todo)} already done), {workers} workers", flush=True)
    path.parent.mkdir(exist_ok=True)
    if serial_bb:
        big = [t for t in todo if uses_bb(t[0])]
        if big:
            print(f"{len(big)} branch-and-bound cases run one at a time on {workers} processes each", flush=True)
            run_serial(big, workers, path)
            todo = [t for t in todo if t not in big]
    if not todo:
        return
    t0 = time.time()
    hb_path = path.with_name(path.stem + "_heartbeat.txt")
    state = dict(done=0, stop=False)
    mgr = mp.Manager()
    inflight = mgr.dict()
    with mp.Pool(workers, initializer=_init, initargs=(inflight,)) as pool, open(path, "a") as f:
        def beat():
            """Every HEARTBEAT seconds: elapsed, instances finished, workers alive, and the instances in flight with their age.
            A worker that died while holding an instance is flagged LOST: the pool would wait for it forever."""
            while not state["stop"]:
                for _ in range(int(max(HEARTBEAT, 1))):
                    if state["stop"]:
                        return
                    time.sleep(1)
                try:
                    alive = [p.pid for p in pool._pool if p.is_alive()]
                    now = time.time()
                    cur = dict(inflight)
                    ages = sorted(((now - t, lab, pid) for pid, (lab, t) in cur.items()), reverse=True)
                    lost = [lab for _a, lab, pid in ages if pid not in alive]
                    msg = (f"[heartbeat {time.strftime('%d %b %H:%M')}] {(now - t0) / 60:.0f} min elapsed, "
                           f"{state['done']}/{len(todo)} finished, {len(alive)} of {workers} workers alive, "
                           f"{len(cur)} instances running")
                    if ages:
                        msg += "; oldest " + ", ".join(f"{lab} {a / 60:.0f} min" for a, lab, _p in ages[:3])
                    if lost:
                        msg += "; LOST (worker died, restart the run): " + ", ".join(lost)
                    print(msg, flush=True)
                    with open(hb_path, "a") as hf:
                        hf.write(msg + "\n")
                except Exception as e:
                    print(f"[heartbeat error] {e!r}", flush=True)
        threading.Thread(target=beat, daemon=True).start()
        for i, rec in enumerate(pool.imap_unordered(task, todo), 1):
            state["done"] = i
            rec["run_id"] = RUN_ID
            f.write(json.dumps(rec) + "\n")
            f.flush()
            msg = (f"F={rec['F']:.4f} r={rec['r']:.3f} " if rec.get("ok") else f"FAILED {rec.get('error')} ")
            print(f"[{i}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] n={rec['n']} theta={rec['theta']} "
                  f"rep={rec['rep']} {msg}{rec['seconds']:.1f}s", flush=True)
    state["stop"] = True


def load(mode):
    """Records of the mode's file; for each (n, theta, rep) the completed record if any, else the last failed one."""
    best = {}
    path = data_file(mode)
    if path.exists():
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = (r["n"], r["theta"], r["rep"])
            if r.get("ok") or k not in best:
                best[k] = r
    return list(best.values())


def planned(mode):
    return {(n, th): sd for n, th, sd in ([(n, th, PILOT["seeds"]) for n in PILOT["n"] for th in PILOT["theta"]]
                                          if mode == "pilot" else
                                          [(n, th, SEEDS[n]) for n in CORE_N for th in CORE_TH]
                                          + (list(EXTRA) if mode == "full" else []))}


GTHETAS = (20, 50, 100, 200)


def _gap_fit(S):
    """OLS of 1 - r on theta^-1/2 over the records S: (intercept g, slope b, standard errors), or None."""
    S = [r for r in S if r["theta"] in GTHETAS and np.isfinite(r["r"])]
    if len({r["theta"] for r in S}) < 2:
        return None
    x = np.array([r["theta"] for r in S], float) ** -0.5
    y = np.array([1 - r["r"] for r in S])
    beta, se = base.ols(x, y)
    return beta, se, x, y


def fit(S, rng, B=2000):
    """Per n, cells with theta in {20, 50, 100, 200}: 1 - r = g + b theta^-1/2 (instances, classical standard errors,
    90% bootstrap intervals resampling within theta cells) and log(1 - r) = alpha + slope log theta (instances with
    r < 1). Extrapolations are labelled as such."""
    S = [r for r in S if r["theta"] in GTHETAS and np.isfinite(r["r"])]
    ths = sorted({r["theta"] for r in S})
    if len(ths) < 2:
        return None
    th = np.array([r["theta"] for r in S], float)
    idx = [np.flatnonzero(th == t) for t in ths]
    out = dict(instances=len(S), thetas=ths, r_ge_1=int(sum(r["r"] >= 1 for r in S)))
    x, y = th ** -0.5, np.array([1 - r["r"] for r in S])
    beta, se = base.ols(x, y)
    bs = np.array([base.ols(x[ix], y[ix])[0] for ix in
                   (np.concatenate([g[rng.integers(0, len(g), len(g))] for g in idx]) for _ in range(B))])
    ci = lambda k: [float(np.percentile(bs[:, k], 5)), float(np.percentile(bs[:, k], 95))]
    out["sqrt"] = dict(g=float(beta[0]), g_se=float(se[0]), g_ci_boot=ci(0), g_ci_normal=[float(beta[0] - 1.645 * se[0]), float(beta[0] + 1.645 * se[0])],
                       b=float(beta[1]), b_se=float(se[1]), b_ci_boot=ci(1), b_ci_normal=[float(beta[1] - 1.645 * se[1]), float(beta[1] + 1.645 * se[1])])
    pos = y > 0
    if pos.sum() > 2 and len(set(th[pos])) > 1:
        bl, sl = base.ols(np.log(th[pos]), np.log(y[pos]))
        out["log"] = dict(alpha=float(bl[0]), alpha_se=float(sl[0]), slope=float(bl[1]), slope_se=float(sl[1]),
                          slope_ci_normal=[float(bl[1] - 1.645 * sl[1]), float(bl[1] + 1.645 * sl[1])], instances=int(pos.sum()))
    g, b = out["sqrt"]["g"], out["sqrt"]["b"]
    b0 = float((x * y).sum() / (x * x).sum())
    out["extrapolation"] = dict(r_at_500=1 - g - b / math.sqrt(500), r_at_1000=1 - g - b / math.sqrt(1000),
                                b_through_origin=b0, theta_for_r09_if_g0=(b0 / 0.1) ** 2 if b0 > 0 else float("nan"),
                                limiting_r_if_g_positive=(1 - g) if g > 0 else None)
    return out


def nfit(by_n, fits, rng, B=2000):
    """Across n: log g_hat(n) = alpha - beta log n over the n with g_hat > 0; n g_hat(n); n g_hat(n) = c + d / n.
    Intervals: 90% t interval on the second-stage OLS, and a 90% bootstrap that redraws instances within (n, theta) cells,
    refits every g_hat(n) and then beta (replicates with fewer than 3 positive g_hat are discarded and counted)."""
    from scipy.stats import t as tdist
    ns = [n for n in sorted(fits) if fits[n]["sqrt"]["g"] > 0]
    out = dict(ns_used=ns, n_g={str(n): n * fits[n]["sqrt"]["g"] for n in sorted(fits)},
               n_g_ci_boot={str(n): [n * fits[n]["sqrt"]["g_ci_boot"][0], n * fits[n]["sqrt"]["g_ci_boot"][1]] for n in sorted(fits)})
    if len(ns) < 3:
        out["beta"] = None
        return out
    X = np.log(np.array(ns, float))
    Y = np.log(np.array([fits[n]["sqrt"]["g"] for n in ns]))
    bt, se = base.ols(X, Y)
    q = tdist.ppf(0.95, len(ns) - 2)
    out["alpha"], out["beta"], out["beta_se"] = float(bt[0]), float(-bt[1]), float(se[1])
    out["beta_ci_t"] = [float(-bt[1] - q * se[1]), float(-bt[1] + q * se[1])]
    cells = {n: [np.flatnonzero(np.array([(r["theta"]) for r in by_n[n]]) == t) for t in sorted({r["theta"] for r in by_n[n]})]
             for n in by_n}
    betas, dropped = [], 0
    for _ in range(B):
        gs = {}
        for n in by_n:
            ix = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in cells[n]])
            rs = [by_n[n][i] for i in ix]
            f = _gap_fit(rs)
            if f is not None:
                gs[n] = f[0][0]
        use = [n for n in sorted(gs) if gs[n] > 0]
        if len(use) < 3:
            dropped += 1
            continue
        betas.append(-base.ols(np.log(np.array(use, float)), np.log(np.array([gs[n] for n in use])))[0][1])
    if betas:
        out["beta_ci_boot"] = [float(np.percentile(betas, 5)), float(np.percentile(betas, 95))]
    out["bootstrap_valid"] = len(betas)
    out["bootstrap_discarded"] = dropped
    ng = np.array([n * fits[n]["sqrt"]["g"] for n in ns])
    c, se2 = base.ols(1.0 / np.array(ns, float), ng)
    out["ng_vs_inv_n"] = dict(c=float(c[0]), c_se=float(se2[0]), d=float(c[1]), d_se=float(se2[1]))
    return out


def summary(mode):
    recs = load(mode)
    rng = np.random.default_rng([SEED, TAG, 99])
    plan = planned(mode)
    for r in recs:
        r["source"] = mode
    if mode in ("core", "full"):
        have = {(r["n"], r["theta"]) for r in recs if r.get("ok")}
        for r in load("pilot"):
            if r.get("ok") and r["theta"] in (20, 50) and (r["n"], r["theta"]) not in have:
                r["source"] = "pilot"
                recs.append(r)
                plan[(r["n"], r["theta"])] = PILOT["seeds"]
    cells = {}
    for r in recs:
        cells.setdefault((r["n"], r["theta"]), []).append(r)
    cell_rows, stat = [], {}
    for (n, th) in sorted(plan):
        rs = cells.get((n, th), [])
        ok = [r for r in rs if r.get("ok")]
        tgt = plan[(n, th)]
        cell_rows.append(dict(n=n, theta=th, source=("pilot" if any(r["source"] == "pilot" for r in rs) else mode), planned=tgt, attempted=len(rs), completed=len(ok), failed=len(rs) - len(ok),
                              completion=len(ok) / tgt if tgt else float("nan"),
                              share_2Pi_ge_L=float(np.mean([r["capped"] for r in ok])) if ok else float("nan"),
                              share_F0=float(np.mean([r["F"] == 0 for r in ok])) if ok else float("nan"),
                              median_seconds=float(np.median([r["seconds"] for r in ok])) if ok else float("nan"),
                              F_exact_share=float(np.mean([r.get("F_exact", True) for r in ok])) if ok else float("nan")))
        if ok:
            stat[(n, th)] = {k: base.stats([r[k] for r in ok], rng) for k in KEYS}
    crow = {(r["n"], r["theta"]): r for r in cell_rows}
    adequate = {c for c in stat if crow[c]["completion"] >= MIN_COMPLETION and stat[c]["r"]["k"] >= MIN_K}
    fits, by_n = {}, {}
    for n in sorted({c[0] for c in plan}):
        S = [r for r in recs if r.get("ok") and r["n"] == n and (n, r["theta"]) in adequate and r["theta"] in GTHETAS]
        f = fit(S, rng) if S else None
        if f:
            f["sources"] = {str(t): ("pilot" if any(r["source"] == "pilot" for r in S if r["theta"] == t) else mode) for t in f["thetas"]}
            fits[n], by_n[n] = f, S
    nf = nfit(by_n, fits, rng)
    out = dict(mode=mode, cells=cell_rows, stats={f"{n}|{th}": v for (n, th), v in stat.items()}, fits=fits, across_n=nf,
               seed_tag=TAG, sigma=SIGMA)
    out["decision"] = decide(mode, cell_rows, stat, adequate, fits, nf)
    (RESULTS / f"verify_tightness_light_{mode}_summary.json").write_text(json.dumps(out, indent=1))
    txt = render(mode, out, cell_rows, stat, fits, nf)
    (RESULTS / f"verify_tightness_light_{mode}_summary.txt").write_text(txt)
    print(txt)


def decide(mode, cell_rows, stat, adequate, fits, nf):
    """Revised rules, for tightness': F L / (2 Pi) = 1 - c/n + o(1/n), i.e. g(n) = lim_theta [1 - r] = c/n + o(1/n).
    A plateau of r below 1 at fixed n is NOT evidence against the conjecture (the limit is joint in n and theta).
    EVIDENCE AGAINST requires ALL of: (1) levels off: 90% CI of beta below 0.25; (2) the gap is bounded away from zero;
    (3) n g_hat grows materially. As worded, (1) beta CI upper < 0.25 and (2) beta CI lower > 0.25 cannot both hold, so
    condition 2 is read as: the lower end of the 90% bootstrap CI of g_hat(n) is above 0 for every n. The literal reading is
    printed as beta_ci_lower_above_0p25_literal_condition_2.
    Order: INCONCLUSIVE (completion of the decisive cells) -> AGAINST -> density' REVISION -> SUPPORTS -> INCONCLUSIVE.
    Operational definitions (the protocol gives none): 'stable' = max/min of n g_hat(n) <= 1.5; 'levels off' = the
    90% CI of beta lies below 0.25; 'bounded away from 0' = CI lower end above 0.25; 'cannot distinguish beta = 1 from
    beta < 1' = the CI reaches down to 0.5 or below; 'grows materially' = n g_hat at the largest n at least 1.5 times
    that at the smallest n. Each condition is reported, so the label can be read again under other definitions."""
    if mode == "pilot":
        return dict(label="NOT APPLICABLE (pilot: it cannot trigger the accept or reject rules)", rules={})
    dec = [r for r in cell_rows if (r["n"], r["theta"]) in DECISIVE]
    comp_dec = sum(r["completed"] for r in dec) / max(1, sum(r["planned"] for r in dec))
    med = lambda c, k: stat[c][k]["median"]
    ns = sorted(fits)
    rules = dict(completion_decisive_cells=comp_dec, decisive_cells=[list(c) for c in DECISIVE])
    rises = {}
    for n in ns:
        cs = sorted(c for c in adequate if c[0] == n and c[1] in GTHETAS)
        rises[n] = med(cs[-1], "r") - med(cs[0], "r") if len(cs) >= 2 else float("nan")
    rise_all = bool(rises) and all(np.isfinite(v) and v > 0 for v in rises.values())
    big = sorted(c for c in adequate if c[1] >= 100)
    pi_ok = bool(big) and all(0.9 <= med(c, "Pi_over_c0T") <= 1.1 for c in big)
    ng = {n: n * fits[n]["sqrt"]["g"] for n in ns}
    pos = [v for v in ng.values() if v > 0]
    stable = len(pos) == len(ng) and bool(pos) and max(pos) / min(pos) <= 1.5
    grows = len(ns) >= 2 and ng[ns[0]] > 0 and ng[ns[-1]] >= 1.5 * ng[ns[0]]
    beta, ci = nf.get("beta"), nf.get("beta_ci_boot") or nf.get("beta_ci_t")
    ci_t = nf.get("beta_ci_t")
    rules.update(median_r_rise_by_n=rises, r_rises_every_n=rise_all, Pi_over_c0T_in_range_theta_ge_100=pi_ok,
                 n_g_hat=ng, n_g_stable=stable, n_g_grows_materially=grows, beta=beta, beta_ci_bootstrap=nf.get("beta_ci_boot"),
                 beta_ci_t=ci_t)
    if beta is None:
        rules["note"] = "fewer than three n with a positive g_hat: beta not estimable"
        ci = None
    contains1 = bool(ci) and ci[0] <= 1 <= ci[1]
    levels_off = bool(ci) and ci[1] < 0.25
    slower = bool(ci) and ci[1] < 1 and ci[0] > 0.25
    cannot = bool(ci) and ci[0] <= 0.5
    rules.update(beta_ci_contains_1=contains1, g_levels_off=levels_off, beta_ci_lower_above_0p25_literal_condition_2=slower,
                 beta_ci_reaches_0p5_or_below=cannot)
    g_lo = {n: fits[n]["sqrt"]["g_ci_boot"][0] for n in ns}
    gap_positive = bool(ns) and all(v > 0 for v in g_lo.values())
    rules.update(g_ci_lower_end_by_n=g_lo, g_bounded_away_from_zero=gap_positive)
    against = levels_off and gap_positive and grows
    pi_trend = False
    if ns:
        cs = sorted(c for c in adequate if c[0] == ns[-1] and c[1] >= 20)
        if len(cs) >= 2:
            pi_trend = abs(med(cs[-1], "Pi_over_c0T") - 1) < abs(med(cs[0], "Pi_over_c0T") - 1)
    r12 = rise_all and bool(big) and (not pi_ok) and (not pi_trend)
    rules["Pi_ratio_trends_to_1_largest_n"] = pi_trend
    supports = stable and contains1 and rise_all and pi_ok and not cannot
    if comp_dec < MIN_COMPLETION:
        label = "INCONCLUSIVE (fewer than 90% of the decisive-cell instances completed)"
    elif against:
        label = "EVIDENCE AGAINST tightness AND tightness'"
    elif r12:
        label = "Density' NEEDS REVISION"
    elif supports:
        label = "SUPPORTS tightness'"
    else:
        label = "INCONCLUSIVE (the data cannot distinguish beta = 1 from beta < 1, or the rules conflict)"
    out = dict(label=label, rules=rules)
    if label.startswith("SUPPORTS"):
        out["caveat"] = ("The tested form is the runner's c/n + o(1/n) at finite theta. The evidence is numerical only, "
                         "and this form is not adopted in the paper.")
    return out


def render(mode, out, cell_rows, stat, fits, nf):
    L = [f"verify_tightness_light: mode {mode}. Simulation only: it makes tightness more or less plausible and proves or refutes "
         f"nothing.", f"Equal-type Gaussian model, sigma = {SIGMA}, tau = 1, seed tag {TAG}. F, Pi, L, V exact per instance.",
         "", "Table 1. Completion, shares and runtime per cell",
         " n  theta  source planned done fail  compl  share(2Pi>=L)  share(F=0)  F second-MIP-ok  median s"]
    for r in cell_rows:
        L.append(f"{r['n']:>3} {r['theta']:>5} {r['source']:>7} {r['planned']:>7} {r['completed']:>4} {r['failed']:>4} {r['completion']:>6.2f}"
                 f" {r['share_2Pi_ge_L']:>14.2f} {r['share_F0']:>11.2f} {r['F_exact_share']:>15.2f} {r['median_seconds']:>9.1f}")
    for k in KEYS:
        L += ["", f"Table. {k}: mean, median [90% bootstrap CI of the median, 2000 resamples], sd, 5%, 95%, k",
              " n  theta       mean     median      CI_lo      CI_hi         sd        p05        p95    k"]
        for (n, th), v in sorted(stat.items()):
            s = v[k]
            L.append(f"{n:>3} {th:>5} {s['mean']:>10.4g} {s['median']:>10.4g} {s['median_ci'][0]:>10.4g} "
                     f"{s['median_ci'][1]:>10.4g} {s['sd']:>10.4g} {s['p05']:>10.4g} {s['p95']:>10.4g} {s['k']:>4}")
    L += ["", "Per-n fits over theta in {20, 50, 100, 200} (adequately completed cells): 1 - r = g + b theta^-1/2, and "
          "log(1 - r) = alpha + slope log theta. SE classical; CI 90% bootstrap within theta cells."]
    for n, f in sorted(fits.items()):
        s = f["sqrt"]
        L += [f"n={n}: {f['instances']} instances, thetas {f['thetas']} from {f['sources']}, r>=1 in {f['r_ge_1']}",
              f"   g_hat={s['g']:.4f} (se {s['g_se']:.4f}, CI [{s['g_ci_boot'][0]:.4f}, {s['g_ci_boot'][1]:.4f}])  "
              f"b_hat={s['b']:.4f} (se {s['b_se']:.4f}, CI [{s['b_ci_boot'][0]:.4f}, {s['b_ci_boot'][1]:.4f}])  "
              f"n*g_hat={n * s['g']:.3f} (CI [{n * s['g_ci_boot'][0]:.3f}, {n * s['g_ci_boot'][1]:.3f}])"]
        if "log" in f:
            g = f["log"]
            L.append(f"   log-theta slope={g['slope']:.3f} (se {g['slope_se']:.3f}); slope -1/2 is consistent with a theta^-1/2 error")
        e = f["extrapolation"]
        L.append(f"   EXTRAPOLATION, not a result: r(500)={e['r_at_500']:.3f}, r(1000)={e['r_at_1000']:.3f}, theta for r>=0.9 "
                 f"if g=0: {e['theta_for_r09_if_g0']:.0f}, limiting r if g>0: {e['limiting_r_if_g_positive']}")
    L += ["", "Across n: log g_hat(n) = alpha - beta log n; n g_hat(n)"]
    L.append("   n*g_hat: " + ", ".join(f"{n}: {v:.3f}" for n, v in nf["n_g"].items()))
    if nf.get("beta") is not None:
        L.append(f"   beta={nf['beta']:.3f} (se {nf['beta_se']:.3f}); 90% CI t [{nf['beta_ci_t'][0]:.3f}, {nf['beta_ci_t'][1]:.3f}]"
                 + (f"; bootstrap [{nf['beta_ci_boot'][0]:.3f}, {nf['beta_ci_boot'][1]:.3f}] ({nf['bootstrap_valid']} valid, "
                    f"{nf['bootstrap_discarded']} discarded)" if "beta_ci_boot" in nf else ""))
        d = nf["ng_vs_inv_n"]
        L.append(f"   n g_hat = c + d/n: c={d['c']:.3f} (se {d['c_se']:.3f}), d={d['d']:.3f} (se {d['d_se']:.3f})")
    else:
        L.append("   fewer than three n with a positive g_hat: beta not estimated")
    L += ["", "Decision: " + out["decision"]["label"]]
    if out["decision"].get("caveat"):
        L.append("   Caveat: " + out["decision"]["caveat"])
    for k, v in out["decision"]["rules"].items():
        L.append(f"   {k}: {v}")
    return "\n".join(L)


def summary_ext(B=2000):
    """Read only. Per n: instances of core, pilot and ext (sigma 0.25, tag 14), theta >= 20. Model A: 1 - r = g + b theta^-1/2
    (positive limit g). Model B: log(1 - r) = alpha + s log theta (power law, limit 0). Both are fitted on theta <= 200 only and
    asked to predict the cells at theta > 200 (out of sample): A against the observed mean of 1 - r, B against its geometric
    mean, each with a 90% bootstrap interval over instances. Also in-sample fits on all theta and the residual comparison."""
    recs = {}
    for mode in ("core", "pilot", "ext"):
        for r in load(mode):
            if r.get("ok") and r.get("sigma") == SIGMA and r["theta"] >= 20 and r["r"] < 1:
                recs.setdefault((r["n"], r["theta"], r["rep"]), r)
    L = ["verify_tightness_light --ext: out-of-sample test of the two theta-models of 1 - r. Simulation only.",
         "Model A: 1 - r = g + b theta^-1/2 (positive limit). Model B: log(1 - r) = alpha + s log theta (power law, limit 0).",
         "Fitted on theta <= 200 (core and pilot), predicting theta > 200 (ext). Observed: mean of 1 - r (for A) and geometric mean (for B), 90% bootstrap CI.", ""]
    out = {}
    for n in sorted({k[0] for k in recs}):
        R = [(k[1], 1.0 - r["r"]) for k, r in recs.items() if k[0] == n]
        th, y = np.array([x[0] for x in R], float), np.array([x[1] for x in R])
        lo = th <= 200
        if len(set(th[lo])) < 2 or not (~lo).any():
            continue
        def fitA(m):
            X = np.c_[np.ones(m.sum()), th[m] ** -0.5]; c = np.linalg.lstsq(X, y[m], rcond=None)[0]; return c
        def fitB(m):
            X = np.c_[np.ones(m.sum()), np.log(th[m])]; c = np.linalg.lstsq(X, np.log(y[m]), rcond=None)[0]; return c
        cA, cB = fitA(lo), fitB(lo)
        rng = np.random.default_rng([SEED, 57, n])
        L.append(f"n = {n}: instances {len(y)}; fitted on theta <= 200 ({int(lo.sum())} instances, thetas {sorted(set(int(x) for x in th[lo]))})")
        L.append(f"   model A: g = {cA[0]:.4f}, b = {cA[1]:.3f};   model B: alpha = {cB[0]:.3f}, s = {cB[1]:.3f}")
        cells = {}
        for t in sorted(set(th[~lo])):
            yy = y[th == t]; predA = cA[0] + cA[1] * t ** -0.5; predB = float(np.exp(cB[0] + cB[1] * np.log(t)))
            bm = np.array([rng.choice(yy, len(yy)).mean() for _ in range(B)]); bg = np.array([np.exp(np.log(rng.choice(yy, len(yy))).mean()) for _ in range(B)])
            mean, gm = float(yy.mean()), float(np.exp(np.log(yy).mean()))
            zA = (predA - mean) / bm.std(); zB = (predB - gm) / bg.std()
            cells[int(t)] = dict(k=len(yy), observed_mean=mean, observed_mean_ci=[float(np.quantile(bm, .05)), float(np.quantile(bm, .95))], predA=predA, zA=float(zA),
                                 observed_geomean=gm, observed_geomean_ci=[float(np.quantile(bg, .05)), float(np.quantile(bg, .95))], predB=predB, zB=float(zB))
            L.append(f"   theta {int(t):>5} (k={len(yy):>3}): observed mean 1-r {mean:.4f} [{np.quantile(bm, .05):.4f}, {np.quantile(bm, .95):.4f}], A predicts {predA:.4f} (z {zA:+.1f});"
                     f" geometric mean {gm:.4f} [{np.quantile(bg, .05):.4f}, {np.quantile(bg, .95):.4f}], B predicts {predB:.4f} (z {zB:+.1f});  closer: {'A' if abs(zA) < abs(zB) else 'B'}")
        al = np.ones_like(th, bool); cA2, cB2 = fitA(al), fitB(al)
        rssA = float(((y - (cA2[0] + cA2[1] * th ** -0.5)) ** 2).sum()); rssB = float(((y - np.exp(cB2[0] + cB2[1] * np.log(th))) ** 2).sum())
        L.append(f"   all theta, in sample: A g = {cA2[0]:.4f} b = {cA2[1]:.3f}; B s = {cB2[1]:.3f}; residual sum of squares of 1-r in levels: A {rssA:.4f}, B {rssB:.4f} (lower is better; both have two parameters)")
        out[str(n)] = dict(fit_le_200=dict(A=cA.tolist(), B=cB.tolist()), cells=cells, all_theta=dict(A=cA2.tolist(), B=cB2.tolist(), rssA=rssA, rssB=rssB))
        L.append("")
    json.dump(out, open(RESULTS / "verify_tightness_light_ext_summary.json", "w"), indent=1)
    open(RESULTS / "verify_tightness_light_ext_summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return out


def crosscheck_task(args):
    n, theta, rep, tl, rec = args
    Z, w, T = base.draw(n, theta, 0, rep)
    s = solve(Z, w, rep, tl, "none")
    return dict(n=n, theta=theta, rep=rep, dF=abs(s["F"] - rec["F"]), dPi=abs(s["Pi"] - rec["Pi"]), dL=abs(s["L"] - rec["L"]),
                dV=abs(s["V"] - rec["V"]), F_new=s["F"], F_old=rec["F"])


def crosscheck(workers):
    old = RESULTS / "verify_tightness_pilot.jsonl"
    keep = []
    for line in open(old):
        r = json.loads(line)
        if r.get("ok") and r["sigma"] == SIGMA and r["n"] in (10, 15, 20) and r["theta"] in (10, 20) and r["rep"] < 2:
            keep.append((r["n"], r["theta"], r["rep"], 600.0, r))
    with mp.Pool(workers) as pool:
        res = pool.map(crosscheck_task, keep)
    for r in res:
        print(r)
    print(f"{len(res)} stored instances recomputed; max |dF|={max(r['dF'] for r in res):.2e}, max |dPi|={max(r['dPi'] for r in res):.2e}, "
          f"max |dL|={max(r['dL'] for r in res):.2e}, max |dV|={max(r['dV'] for r in res):.2e}")
    return res


def main():
    args = sys.argv[1:]
    mode = next((m for m in ("pilot", "core", "full", "ext") if f"--{m}" in args), None)
    if mode is None and "--crosscheck" not in args:
        print(__doc__)
        return
    flags = ("--n", "--theta", "--seeds", "--time-limit", "--tol", "--out")
    num = [a for i, a in enumerate(args) if a.isdigit() and not any(f in args[:i] for f in flags)]
    workers = int(num[0]) if num else None


    def listarg(flag):
        if flag not in args:
            return None
        i, out = args.index(flag) + 1, []
        while i < len(args) and not args[i].startswith("--"):
            out.append(args[i])
            i += 1
        return out

    if "--crosscheck" in args:
        return crosscheck(workers)
    ns, ths = listarg("--n"), listarg("--theta")
    tolarg, outarg = listarg("--tol"), listarg("--out")
    if tolarg:
        os.environ["NB_TOL"] = str(float(tolarg[0]))
    path = Path(outarg[0]).resolve() if outarg else data_file(mode)
    seeds, tl = listarg("--seeds"), listarg("--time-limit")
    tl = float("inf") if tl and tl[0] in ("inf", "none") else (float(tl[0]) if tl else 600.0)
    if "--summary" in args:
        return summary_ext() if mode == "ext" else summary(mode)
    tasks = grid(mode, [int(x) for x in ns] if ns else None, [int(x) for x in ths] if ths else None,
                 int(seeds[0]) if seeds else None, tl)
    serial_bb = "--instance-parallel" not in args
    if workers is None:
        workers = auto_workers(len(tasks) if not serial_bb else max(len(tasks), 64), max((t[0] for t in tasks), default=10))
        print(f"workers chosen from free resources: {workers}")
    if "--plan" in args:
        tot = sum(estimate(t) for t in tasks)
        print(f"{mode}: {len(tasks)} instances, about {tot / 3600:.1f} CPU-hours by the runtime model, about "
              f"{2 * tot / 3600 / workers:.1f} hours on {workers} workers with a safety factor of 2")
        return
    import runmeta
    global RUN_ID
    meta = runmeta.start(__file__, VERSION, master_seed=SEED,
                         seeds=f"instance (n, theta, rep): numpy default_rng([{SEED}, {TAG}, n, theta, rep]); the "
                               "line's field seed", repetitions={f"n={n} theta={th}": sum(1 for t in tasks if t[:2] == (n, th))
                                                                  for n, th in dict.fromkeys(t[:2] for t in tasks)},
                         settings=dict(mode=mode, sigma=SIGMA, time_limit=tl, tol_rel=float(os.environ.get("NB_TOL", "1e-7")),
                                       oracle=f"table (exhaustive, nbfast.py) for n <= {TABLE_MAX_N}, else LP branch and "
                                              "bound (nbbb.py); a second separation with presolve on checks every instance",
                                       workers=workers, **runmeta.NBCORE_SETTINGS))
    RUN_ID = meta["run_id"]
    run(tasks, workers, path, also=([data_file("core")] if mode == "full" and not outarg else []), serial_bb=serial_bb)
    runmeta.close_session(path, path, meta, [(t[0], t[1], t[2]) for t in tasks],
                          lambda r: (r["n"], r["theta"], r["rep"]), fresh=False)
    if outarg:
        return
    summary_ext() if mode == "ext" else summary(mode)


if __name__ == "__main__":
    mp.freeze_support()
    main()
