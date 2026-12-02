r"""recheck_gap.py: the overlaps of the author's Stage 1 (fourway_s4_probe.py, seed [20261123, 6, 1], 60,000 random
overlaps and the structured pool) that lie outside both proved neighbourhoods (off-mass > 0.00177 and
0.13 < |K|_F < 0.6) and whose interpolated ratio is below theta_4. The author's record does not list them; they are
regenerated here with the author's generator (read-only import) and evaluated with the independent checker's estimator
(recheck_lib.py) at 2^19 points (R_C), and the 8 of smallest interpolated ratio also by the frame search
(recheck_probe.frames_J). Computed, no rigorous error control.
Run: python3 recheck_gap.py PROCS      Out: recheck_gap.json
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code" / "checks")); sys.path.insert(0, str(HERE.parents[1] / "code"))
import fourway_s4_probe as P, fourway_lib as L
sys.path.insert(0, str(HERE))
import recheck_lib as A, recheck_probe as AP


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    interp, tab = P.load_table()
    rng = np.random.default_rng([L.MASTER_SEED, 6, 1])
    pool_mu = [(n, m) for n, m in P.structured_pool] + [("random %d" % i, P.rand_mu(rng)) for i in range(60000)]
    sel = []
    counts = {"rows": 0, "skipped_Jhat_zero": 0, "below": 0, "below_in_N": 0, "below_in_I": 0, "below_gap": 0, "gap": 0}
    for name, mu in pool_mu:
        sv, I, Jh = P.stats(mu, interp)
        m = P.offmass(mu); kf = float(np.linalg.norm(L.K_of_mu(mu)))
        if Jh <= 1e-9:
            counts["skipped_Jhat_zero"] += 1; continue
        counts["rows"] += 1
        R = I / (L.S0 * Jh)
        gap = (m > 0.00177) and (0.13 < kf < 0.6)
        counts["gap"] += gap
        if R < L.THETA4:
            counts["below"] += 1
            if m <= 0.0017: counts["below_in_N"] += 1
            elif kf <= 0.13: counts["below_in_I"] += 1
            elif gap:
                counts["below_gap"] += 1; sel.append((name, mu, R, kf, m))
    print(counts, flush=True)
    sel.sort(key=lambda x: x[2])
    with Pool(procs) as pool:
        rc = pool.map(AP.RC, [(mu, 19) for (n, mu, R, kf, m) in sel], chunksize=1)
        fr = pool.map(AP.frames_J, [(mu, 100 + i) for i, (n, mu, R, kf, m) in enumerate(sel[:8])], chunksize=1)
    rows = []
    for j, ((n, mu, R, kf, m), r) in enumerate(zip(sel, rc)):
        row = {"name": n, "R_interpolated": R, "K_F": kf, "offmass": m, "R_C_19": r["R_C"], "sv": r["sv"], "I": r["I"]}
        if j < 8:
            row.update({"R_S_19": fr[j]["R_S_19"], "best_frame": fr[j]["best_frame"]})
        rows.append(row)
    out = {"counts": counts, "evaluated_R_C": len(rows), "evaluated_frames": min(8, len(rows)),
           "min_R_C": min(r["R_C_19"] for r in rows),
           "min_R_S_of_8_smallest_interpolated": min(r["R_S_19"] for r in rows if "R_S_19" in r), "rows": rows,
           "seconds": round(time.time() - t0)}
    json.dump(out, open(HERE / "recheck_gap.json", "w"), indent=1)
    print({k: out[k] for k in ("evaluated_R_C", "min_R_C", "min_R_S_of_8_smallest_interpolated", "seconds")})


if __name__ == "__main__":
    main()
