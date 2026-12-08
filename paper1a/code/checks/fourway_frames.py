r"""fourway_frames.py: floating-point table of J_max(sigma) = sup over frames V of J(V diag(sigma) V^T), k = 4.
Numerical evidence only (note a working note, Section 5). For each ordered triple sigma on a grid, J is evaluated at
structured frames (the halving frame H, the frame D = (halving, edge, opposite edge), the frame C = (vertex, edge,
their cross product)), each with the six assignments of sigma to the axes, and at N_RAND random rotations; a
Nelder-Mead search in the rotation vector then starts from the best one (optional, --nm ITER).
Estimator: fourway_lib.J_of_K with 2^M Sobol points (common random numbers) on the coarse kappa grid KC.
Seeds: random frames from default_rng([20261123, 3, index of sigma]).
Run: python checks/fourway_frames.py GRID M NM PROCS [TAG]   (GRID: comma list of singular values; TAG: output name)
Out: ../results/thresholdproof-c4/TAG.json (default jmax_table.json). Prints a heartbeat line every minute (runmeta.Heartbeat).
"""
import itertools, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import fourway_lib as L
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runmeta

KC = np.concatenate([np.geomspace(1e-4, 0.05, 10), np.linspace(0.05, 1.6, 40)[1:], np.linspace(1.6, 5.5, 24)[1:]])
N_RAND = 6


def frames():
    H = np.eye(3)
    h, e12, e34 = np.array([1., 0, 0]), np.array([0, 1., 1.]) / math.sqrt(2), np.array([0, 1., -1.]) / math.sqrt(2)
    D = np.column_stack([h, e12, e34])
    v = np.ones(3) / math.sqrt(3)
    C = np.column_stack([v, e34, np.cross(v, e34)])
    return {"H": H, "D": D, "C": C}


def J_frame(sig, V, m):
    return L.J_of_K((V * sig) @ V.T, m=m, kgrid=KC)


def work(args):
    idx, sig, m, nm = args
    sig = np.array(sig, float)
    t0 = time.time()
    rng = np.random.default_rng([L.MASTER_SEED, 3, idx])
    cands = []
    for name, F in frames().items():
        for perm in itertools.permutations(range(3)):
            s = sig[list(perm)]
            if any(np.allclose(s, c[2]) and name == c[0] for c in cands):
                continue
            cands.append((name, list(perm), s, F))
    res = []
    for name, perm, s, F in cands:
        res.append((J_frame(s, F, m), name, perm, F))
    for r in range(N_RAND):
        Rm = L.rot(rng.normal(size=3) * 1.5)
        res.append((J_frame(sig, Rm, m), "rand%d" % r, [0, 1, 2], Rm))
    res.sort(key=lambda x: -x[0])
    best = res[0]
    out = {"sigma": list(map(float, sig)), "structured": [(float(r[0]), r[1], r[2]) for r in res],
           "J_best_struct": float(best[0]), "best_name": best[1], "best_perm": best[2]}
    if nm > 0 and len(set(np.round(sig, 9))) > 1:
        F0 = best[3]; s0 = sig[best[2]] if not best[1].startswith("rand") else sig
        f = lambda x: -J_frame(s0, F0 @ L.rot(x), m)
        o = minimize(f, np.zeros(3), method="Nelder-Mead",
                     options={"maxiter": nm, "initial_simplex": 0.25 * np.vstack([np.zeros(3), np.eye(3)]), "xatol": 1e-2, "fatol": 1e-4})
        out["J_nm"] = float(-o.fun); out["nm_x"] = list(map(float, o.x)); out["nm_evals"] = int(o.nfev)
    out["J_max"] = max(out["J_best_struct"], out.get("J_nm", -1e9))
    out["seconds"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    grid = [float(x) for x in sys.argv[1].split(",")]
    m, nm, procs = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    tag = sys.argv[5] if len(sys.argv) > 5 else "jmax_table"
    trip = [s for s in itertools.product(grid, repeat=3) if s[0] >= s[1] >= s[2] and s[0] > 0]
    L.lnp4(KC)
    t0 = time.time()
    rows = []
    with runmeta.Heartbeat(len(trip), label="J_max table") as hb, Pool(procs) as p:
        for r in p.imap(work, [(i, s, m, nm) for i, s in enumerate(trip)], chunksize=1):
            rows.append(r); hb.tick()
    out = {"grid": grid, "m": m, "nm": nm, "kappa_grid": [len(KC), float(KC[0]), float(KC[-1])], "seed": [L.MASTER_SEED, 3],
           "rows": rows, "seconds": round(time.time() - t0, 1), "J41": L.J41}
    dest = Path(__file__).resolve().parents[2] / "results" / "thresholdproof-c4" / (tag + ".json")
    dest.write_text(json.dumps(out, indent=0))
    for r in rows:
        print(r["sigma"], "Jmax=%.4f" % r["J_max"], r["best_name"], r["best_perm"], "nm=%s" % r.get("J_nm"), r["seconds"])
