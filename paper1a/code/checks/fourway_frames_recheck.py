r"""fourway_frames_recheck.py: for the rows of results/thresholdproof-c4/jmax_table.json where the Nelder-Mead search improved most on
the structured frames (at 2^14 Sobol points), re-evaluate J at the frame found by the search and at every structured
frame with 2^17 points on the full kappa grid. It tells whether the improvement is a property of J or of the sample.
Floating point, evidence only. Run: python checks/fourway_frames_recheck.py N_ROWS PROCS
Out: ../results/thresholdproof-c4/jmax_recheck.json
"""
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import fourway_lib as L
import fourway_frames as FR

OUT = Path(__file__).resolve().parents[2] / "results" / "thresholdproof-c4"


def work(r):
    sig = np.array(r["sigma"])
    F = FR.frames()
    best = (-1, None)
    for name, Fm in F.items():
        for perm in itertools.permutations(range(3)):
            J = L.J_of_K((Fm * sig[list(perm)]) @ Fm.T, m=17)
            if J > best[0]:
                best = (J, name + str(list(perm)))
    name, perm = r["best_name"], r["best_perm"]
    F0 = F[name] if name in F else None
    Jnm = None
    if F0 is not None:
        V = F0 @ L.rot(np.array(r["nm_x"]))
        Jnm = L.J_of_K((V * sig[perm]) @ V.T, m=17)
    return {"sigma": r["sigma"], "table_struct_2^14": r["J_best_struct"], "table_nm_2^14": r["J_nm"],
            "struct_best_2^17": best[0], "struct_best_frame": best[1], "nm_frame_2^17": Jnm}


if __name__ == "__main__":
    n, procs = int(sys.argv[1]), int(sys.argv[2])
    t = json.load(open(OUT / "jmax_table.json"))
    rows = [r for r in t["rows"] if r.get("J_nm") is not None and r["best_name"] in ("H", "D", "C")]
    rows.sort(key=lambda r: -(r["J_nm"] - r["J_best_struct"]))
    L.lnp4(L.KGRID)
    with Pool(procs) as p:
        res = p.map(work, rows[:n], chunksize=1)
    for x in res:
        print(x)
    json.dump({"rows": res, "sobol_points": 2 ** 17}, open(OUT / "jmax_recheck.json", "w"), indent=1)
