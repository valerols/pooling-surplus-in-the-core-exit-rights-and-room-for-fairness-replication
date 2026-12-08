r"""threeway_infimum_break.py: an attempt to break the three majorants of psi3 before they are relied on
(Phase 1, step 3 of results/certificate-families/PREREG-threeway-infimum.md). Floating point, not a certificate.

At each overlap and each of twelve kappas (geometric from 0.02 to 4) the majorants H, W and L of Lemmas 2 to 4 are
and Hc, the Hermite majorant without angles
(threeway_infimum_lib.majorant_Hc, added on 11 November after the pre-registration and logged as a deviation), are
compared with psi3 = ln(p2/p3^2) computed directly (threeway_infimum_lib.p2_direct, 32 nodes per piece). Where a gap
majorant - psi3 is below 1e-3, and at every 20th point, p2 is recomputed with 48 nodes. A violation is
psi3 - majorant > 1e-5 at both orders.
Overlaps (seeds default_rng([20261111, 22, part])):
  part 0-5  Dirichlet mixtures of the six relabellings, concentrations 0.02, 0.05, 0.1, 0.3, 1, 3 (1,000 each);
  part 6    the nine facets mu_ab = 0: mixtures of the four relabellings that avoid the cell (150 each);
  part 7    near a relabelling: (1 - e) P + e (a Dirichlet mixture), e log-uniform on [1e-4, 1e-1] (1,000);
  no seed   the fifteen segments between two relabellings, 80 points each, geometric toward both ends from 1e-4;
            the nine of them that join relabellings of opposite parity are the partitions sharing one part (s1 = 1),
            and they get 60 more points each, uniform in the interior.
Run: python checks/threeway_infimum_break.py [processes]     Out: ../results/threeway_infimum_break.json
"""
import json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import threeway_infimum_lib as L

ROOT = Path(__file__).resolve().parents[2]
KAP = np.geomspace(0.02, 4, 12)
TOL = 1e-5


def overlaps():
    out = []
    for part, a in enumerate((0.02, 0.05, 0.1, 0.3, 1, 3)):
        rng = np.random.default_rng([20261111, 22, part])
        for _ in range(1000):
            out.append((f"dirichlet{a}", sum(w * P for w, P in zip(rng.dirichlet(np.full(6, a)), L.PERMS))))
    rng = np.random.default_rng([20261111, 22, 6])
    for a in range(3):
        for b in range(3):
            ok = [P for P in L.PERMS if P[a, b] == 0]
            for _ in range(150):
                out.append((f"facet{a}{b}", sum(w * P for w, P in zip(rng.dirichlet(np.full(len(ok), 0.7)), ok))))
    rng = np.random.default_rng([20261111, 22, 7])
    for _ in range(1000):
        e = 10 ** rng.uniform(-4, -1); P0 = L.PERMS[rng.integers(6)]
        out.append(("near", (1 - e) * P0 + e * sum(w * P for w, P in zip(rng.dirichlet(np.full(6, 0.5)), L.PERMS))))
    half = np.geomspace(1e-4, 0.5, 40)
    for i in range(6):
        for j in range(i + 1, 6):
            for e in np.concatenate([half, 1 - half]):
                out.append((f"segment{i}{j}", (1 - e) * L.PERMS[i] + e * L.PERMS[j]))
            if L.PARITY[i] != L.PARITY[j]:
                for e in np.linspace(0.01, 0.99, 60):
                    out.append((f"sharedpart{i}{j}", (1 - e) * L.PERMS[i] + e * L.PERMS[j]))
    return out


TAB = None


def work(arg):
    idx, name, mu = arg
    K = L.K_of(mu); s = np.linalg.svd(K, compute_uv=False); s1, s2 = min(float(s[0]), 1.0), min(float(s[1]), 1.0)
    H, W, Lk = L.majorants(TAB, s1, s2); Hc = L.majorant_Hc(TAB, s1, s2)
    rows = []
    for i, k in enumerate(KAP):
        p3 = TAB["p3"][i]
        p2 = L.p2_direct(k, K, 32); psi = math.log(max(p2, 1e-300)) - 2 * math.log(p3)
        gaps = [float(H[i] - psi), float(W[i] - psi), float(Lk[i] - psi) if np.isfinite(Lk[i]) else None, float(Hc[i] - psi)]
        gmin = min(g for g in gaps if g is not None)
        psi48 = None
        if gmin < 1e-3 or (idx * 12 + i) % 20 == 0:
            p2b = L.p2_direct(k, K, 48); psi48 = math.log(max(p2b, 1e-300)) - 2 * math.log(p3)
        rows.append((float(k), psi, psi48, gaps))
    return idx, name, s1, s2, L.offmass(mu), rows


def init():
    global TAB
    TAB = L.add_moments(L.tables(KAP, nth=241, n=200))
    assert all(np.isfinite(v).all() for v in TAB.values())


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    ov = overlaps(); t0 = time.time()
    with Pool(nproc, initializer=init) as pool:
        res = pool.map(work, [(i, n, m) for i, (n, m) in enumerate(ov)], chunksize=50)
    names = ["H", "W", "L", "Hc"]
    smallest = {n: dict(gap=math.inf) for n in names}; viol = []; disc = 0.0; ndisc = 0; cmp = 0; fam = {}
    for idx, name, s1, s2, om, rows in res:
        f = fam.setdefault(name.rstrip("0123456789."), dict(overlaps=0, min_gap=math.inf)); f["overlaps"] += 1
        for k, psi, psi48, gaps in rows:
            if psi48 is not None:
                disc = max(disc, abs(psi48 - psi)); ndisc += 1
            for n, g in zip(names, gaps):
                if g is None:
                    continue
                cmp += 1; f["min_gap"] = min(f["min_gap"], g)
                if g < smallest[n]["gap"]:
                    smallest[n] = dict(gap=g, family=name, kappa=k, s1=s1, s2=s2, offmass=om, psi3=psi)
                if g < -TOL and psi48 is not None and (g + psi - psi48) < -TOL:
                    viol.append(dict(majorant=n, gap=g, gap48=g + psi - psi48, family=name, kappa=k, s1=s1, s2=s2,
                                     offmass=om, overlap=ov[idx][1].tolist()))
    out = dict(overlaps=len(ov), kappas=KAP.tolist(), comparisons=cmp, tolerance=TOL, violations=viol,
               smallest_gap=smallest, families=fam, recomputed_at_48_nodes=ndisc, largest_change_32_to_48=disc,
               seconds=round(time.time() - t0, 1))
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "threeway_infimum_break.json", "w", newline="\n") as fh:
        json.dump(out, fh, indent=1); fh.write("\n")
    print(f"{len(ov)} overlaps, {cmp} comparisons, {len(viol)} violations; smallest gaps "
          + ", ".join(f"{n} {smallest[n]['gap']:.3e}" for n in names) + f"; 32 vs 48 nodes {disc:.1e} ({ndisc} points); "
          f"{out['seconds']} s")


if __name__ == "__main__":
    main()
