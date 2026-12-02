r"""pilot_oracles.py: pilot of the faster exact separations on a few instances of verify_tightness_light (tag 14). Writes nothing but the screen.
    python pilot_oracles.py 20 100 0  22 100 1  ...   [--call-limit S] [--instance-limit S] [--heartbeat S]
    Defaults: no time limit (give --call-limit S and/or --instance-limit S to set one), a progress line every 60 s. An instance that hits a limit is reported
    as LIMIT and the next one starts.             triples n theta rep; runs the LP branch and bound (nbbb) ...
    add --ref to also run the exhaustive table (nbfast, n <= 25) and print |dF|; add --mip to also run the HiGHS MIP (slow)"""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import verify_tightness_light as v
from nbcore import Game, needs_budget, ExactOracle
from nbfast import TableOracle
from nbbb import LPBBOracle

def opt(flag, default):
    a = sys.argv[1:]
    return float(a[a.index(flag) + 1]) if flag in a else default

def run(name, game, w, rep, oracle):
    t = time.perf_counter(); r = needs_budget(game, w, oracle=oracle, seed=rep); dt = time.perf_counter() - t
    y = r.mix - (1 - r.beta) * r.p
    _, va, _ = oracle.maximize(r.beta, y); _, vm, _ = oracle.maximize(1.0, r.mix)
    ok = va <= 1e-9 * game.V and vm <= 1e-9 * game.V
    print(f"  {name:6s} F={r.F!r} rounds={r.rounds} cuts={r.cuts} exact_calls={oracle.calls} time={dt:.1f}s second_separation_ok={ok}"
          + (f" nodes={oracle.nodes}" if hasattr(oracle, 'nodes') else ""), flush=True)
    return r.F

if __name__ == "__main__":
    argv = sys.argv[1:]; vals = {argv[i + 1] for i, x in enumerate(argv[:-1]) if x in ("--call-limit", "--instance-limit", "--heartbeat")}
    a = [x for x in argv if not x.startswith("--") and x not in vals]; flags = [x for x in argv if x.startswith("--")]
    CALL, INST, BEAT = opt("--call-limit", float("inf")), opt("--instance-limit", float("inf")), opt("--heartbeat", 60.0)
    for n, th, rep in zip(a[0::3], a[1::3], a[2::3]):
        n, th, rep = int(n), int(th), int(rep)
        Z, w, T = v.draw(n, th, rep); game = Game(Z, g=1.0)
        print(f"n={n} theta={th} rep={rep} T_trade={game.T}", flush=True)
        bb = LPBBOracle(game, time_limit=CALL); bb.heartbeat = BEAT; bb.deadline = time.perf_counter() + INST
        try:
            F = {"bb": run("bb", game, w, rep, bb)}
        except RuntimeError as e:
            print(f"  LIMIT: {e} (calls done {bb.calls}, nodes {bb.nodes}); skipping the references for this instance", flush=True); continue
        if "--ref" in flags and n <= 25: F["table"] = run("table", game, w, rep, TableOracle(game))
        if "--mip" in flags:
            o = ExactOracle(game, time_limit=3600.0); o.h.setOptionValue("presolve", "off"); F["mip"] = run("mip", game, w, rep, o)
        if len(F) > 1: print("  max |dF| =", max(abs(F["bb"] - x) for k, x in F.items() if k != "bb"))
