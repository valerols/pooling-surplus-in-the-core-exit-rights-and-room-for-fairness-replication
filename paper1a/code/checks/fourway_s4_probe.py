r"""fourway_s4_probe.py: a floating-point probe of the inequality (S_4) of a working note,
    ln 4 . J_4^max(sigma) <= J_{4,1} I_4^min(sigma),
from the side of the overlaps: (S_4) holds iff I(mu) / (s0 J_4^max(sigma(K(mu)))) >= theta_4 for every overlap mu.
Numerical evidence only.

Stage 1 (screen). J_4^max is read from the table results/thresholdproof-c4/jmax_table.json (fourway_frames.py) by trilinear
interpolation in the variables u_i = sqrt(1 - sigma_i), in which J is close to linear near sigma_i = 1. The ratio
R(mu) = I(mu)/(s0 Jhat(sigma(mu))) is evaluated on N_RANDOM random overlaps and on structured families:
  F1  share s parts, the rest uniform;          F2  share two parts, the other two with correlation rho;
  B22 share a halving, correlations (r1, r2) inside the two halves, and correlation h < 1 of the halving itself;
  C13 share one part with weight w, a 3 x 3 block (1 - e) I + e (cyclic shifts);
  LAT the Latin family mu = sum_g w_g P_g/4 over the four translations of Z_2 x Z_2;
  MIX mixtures t X + (1 - t) Y of two of the above or of a relabelling and one of the above.
Near independence the interpolation is poor (J is quadratic in sigma there, and the table has no node between 0 and
0.4), so the ranking of Stage 1 is restricted to overlaps with |K|_F >= KF_MIN = 0.6; N_MID overlaps with |K|_F in
[0.13, 0.6] are evaluated in Stage 2 directly.
Stage 2 (exact singular values). For the N_WORST overlaps of smallest R with off-mass above m_max and |K|_F >= KF_MIN,
for N_MID random overlaps with |K|_F in [0.13, 0.6], and for a fixed list of named overlaps, J_4^max(sigma(mu)) is searched over the
structured frames of fourway_frames.py at the exact singular values, and J_4(mu) itself is evaluated, both with 2^16
Sobol points on the full kappa grid.
Seeds: default_rng([20261123, 6, stage]).
Run: python checks/fourway_s4_probe.py N_RANDOM N_WORST PROCS [TABLE_TAG]
Out: ../results/thresholdproof-c4/s4_probe.json (s4_probe_TABLE_TAG.json when a table other than jmax_table is named)
"""
import itertools, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import fourway_lib as L
import fourway_frames as FR
import runmeta

OUT = Path(__file__).resolve().parents[2] / "results" / "thresholdproof-c4"
PERMS = [np.eye(4)[list(p)] for p in itertools.permutations(range(4))]
KF_MIN = 0.6
N_MID = 12
M_MAX = 0.0017
R_0 = 0.13


def load_table(tag="jmax_table"):
    d = json.load(open(OUT / (tag + ".json")))
    g = d["grid"]
    idx = {v: i for i, v in enumerate(g)}
    T = np.zeros((len(g),) * 3)
    for r in d["rows"]:
        i, j, k = (idx[v] for v in r["sigma"])
        for p in itertools.permutations((i, j, k)):
            T[p] = r["J_max"]
    u = np.sqrt(1 - np.array(g))
    o = np.argsort(u)
    T = T[np.ix_(o, o, o)]
    return RegularGridInterpolator((u[o],) * 3, T), d


def offmass(mu):
    return 1 - max(float((P * mu).sum()) for P in PERMS)


def rand_mu(rng):
    c = rng.random()
    if c < 0.45:
        n = int(rng.integers(2, 12)); w = rng.dirichlet(np.full(n, rng.choice([0.1, 0.3, 1.0])))
        return sum(wi * PERMS[i] for wi, i in zip(w, rng.integers(0, 24, size=n))) / 4
    if c < 0.8:
        A = rng.random((4, 4)) ** rng.choice([1, 3, 6, 12])
        for _ in range(400):
            A /= A.sum(1, keepdims=True); A /= A.sum(0, keepdims=True)
        return A / 4
    X = structured_pool[rng.integers(len(structured_pool))][1]
    Y = rand_mu(rng) if rng.random() < 0.5 else structured_pool[rng.integers(len(structured_pool))][1]
    t = rng.random() ** 3
    return (1 - t) * X + t * Y


def build_structured():
    out = []
    for s in (1, 2):
        mu = np.zeros((4, 4))
        for a in range(s):
            mu[a, a] = 0.25
        mu[s:, s:] = 0.25 / (4 - s)
        out.append(("F1 s=%d" % s, mu))
    for rho in [0.0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]:
        mu = np.zeros((4, 4)); mu[0, 0] = mu[1, 1] = 0.25
        mu[2:, 2:] = np.array([[1 + rho, 1 - rho], [1 - rho, 1 + rho]]) / 8
        out.append(("F2 rho=%g" % rho, mu))
    vals = [0.0, 0.3, 0.6, 0.9, 0.98]
    for h in [1.0, 0.95, 0.8, 0.5]:
        for r1 in vals:
            for r2 in vals:
                if r2 > r1 or max(r1, r2) > (1 + h) / 2 + 1e-12:
                    continue
                Kd = np.diag([h, r1, r2])
                F = FR.frames()["D"]
                mu = L.mu_of_K(F @ Kd @ F.T)
                if mu.min() > -1e-12:
                    out.append(("B22 h=%g r=(%g,%g)" % (h, r1, r2), np.clip(mu, 0, None)))
    cyc = (np.roll(np.eye(3), 1, axis=1) + np.roll(np.eye(3), 2, axis=1)) / 2
    for w in [1.0, 0.95, 0.8, 0.5]:
        for e in [0.0, 0.02, 0.1, 0.3, 2 / 3]:
            M = np.zeros((4, 4)); M[0, 0] = 1
            M[1:, 1:] = (1 - e) * np.eye(3) + e * cyc
            mu = (w * M + (1 - w) * np.ones((4, 4)) / 4) / 4
            out.append(("C13 w=%g e=%g" % (w, e), mu))
    for w in itertools.product([0.0, 0.02, 0.1, 0.25], repeat=3):
        if sum(w) <= 0.75 and sum(w) > 0:
            ww = [1 - sum(w)] + list(w)
            Kd = np.diag([ww[0] + ww[1] - ww[2] - ww[3], ww[0] - ww[1] + ww[2] - ww[3], ww[0] - ww[1] - ww[2] + ww[3]])
            out.append(("LAT w=%s" % (list(w),), np.clip(L.mu_of_K(Kd), 0, None)))
    base = list(out)
    rel = np.eye(4) / 4
    for name, mu in base:
        for t in [0.5, 0.8, 0.95, 0.99]:
            out.append(("MIX %g relabelling + %g [%s]" % (t, 1 - t, name), t * rel + (1 - t) * mu))
    return out


structured_pool = build_structured()


def stats(mu, interp):
    K = L.K_of_mu(mu)
    sv = np.clip(np.linalg.svd(K, compute_uv=False), 0, 1)
    I = L.I_of_mu(mu)
    Jh = float(interp(np.sqrt(1 - sv))[0])
    return sv, I, Jh


def exact(args):
    name, mu = args
    mu = np.array(mu)
    K = L.K_of_mu(mu)
    sv = np.clip(np.linalg.svd(K, compute_uv=False), 0, 1)
    best = (-1, None)
    for fname, F in FR.frames().items():
        for perm in itertools.permutations(range(3)):
            s = sv[list(perm)]
            J = L.J_of_K((F * s) @ F.T, m=16)
            if J > best[0]:
                best = (J, fname + str(list(perm)))
    Jmu = L.J_of_K(K, m=16)
    Jabs = max(L.J_of_K(FR_abs(K), m=16), L.J_of_K(FR_abs(K.T), m=16))
    I = L.I_of_mu(mu)
    return {"name": name, "mu": np.round(mu, 6).tolist(), "sv": sv.tolist(), "I": I, "offmass": offmass(mu),
            "K_F": float(np.linalg.norm(K)), "J_mu": Jmu, "J_abs": Jabs, "J_max_structured": best[0], "frame": best[1],
            "ratio_C": I / (L.S0 * Jmu), "ratio_S": I / (L.S0 * max(best[0], Jabs, Jmu))}


def FR_abs(K):
    w, V = np.linalg.eigh(K.T @ K)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


if __name__ == "__main__":
    nrand, nworst, procs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    tag = sys.argv[4] if len(sys.argv) > 4 else "jmax_table"
    interp, tab = load_table(tag)
    rng = np.random.default_rng([L.MASTER_SEED, 6, 1])
    pool_mu = [(n, m) for n, m in structured_pool] + [("random %d" % i, rand_mu(rng)) for i in range(nrand)]
    rows = []
    for name, mu in pool_mu:
        sv, I, Jh = stats(mu, interp)
        m = offmass(mu); kf = float(np.linalg.norm(L.K_of_mu(mu)))
        if Jh <= 1e-9:
            continue
        rows.append((I / (L.S0 * Jh), name, mu, sv, I, Jh, m, kf))
    R = np.array([r[0] for r in rows])
    outside = np.array([(r[6] > M_MAX) and (r[7] >= KF_MIN) for r in rows])
    mid = [i for i, r in enumerate(rows) if R_0 < r[7] < KF_MIN][:N_MID]
    for i, r in enumerate(rows):
        assert abs(r[2].sum() - 1) < 1e-9 and np.abs(r[2].sum(0) - 0.25).max() < 1e-9 and r[2].min() >= 0, r[1]
    order = np.argsort(R)
    summ = {"overlaps": len(rows), "structured": len(structured_pool), "random": nrand,
            "ranked_offmass_above_mmax_and_KF_above_0.6": int(outside.sum()),
            "smallest_R_all": float(R.min()), "smallest_R_outside": float(R[outside].min()),
            "count_R_below_theta4_all": int((R < L.THETA4).sum()),
            "count_R_below_theta4_outside": int((R[outside] < L.THETA4).sum()),
            "quantiles_R_outside": {q: float(np.quantile(R[outside], q)) for q in (0.001, 0.01, 0.1, 0.5)}}
    print("stage 1:", json.dumps(summ), flush=True)
    worst = [i for i in order if outside[i]][:nworst]
    named = [("share one part", structured_pool[0][1]), ("share two parts", structured_pool[1][1])] + \
            [(n, m) for n, m in structured_pool if n.startswith("F2") or n.startswith("B22 h=1 ")]
    jobs = named + [(rows[i][1], rows[i][2]) for i in worst] + [("mid " + rows[i][1], rows[i][2]) for i in mid]
    L.lnp4(L.KGRID)
    ex = []
    with runmeta.Heartbeat(len(jobs), label="S_4 probe, stage 2") as hb, Pool(procs) as p:
        for e in p.imap(exact, [(n, np.asarray(m).tolist()) for n, m in jobs], chunksize=1):
            ex.append(e); hb.tick()
    for e in ex:
        print("%-44s sv=%s m=%.4f I=%.4f J(mu)=%.4f Jmax=%.4f (%s) ratio_C=%.4f ratio_S=%.4f" % (
            e["name"][:44], np.round(e["sv"], 3).tolist(), e["offmass"], e["I"], e["J_mu"], max(e["J_max_structured"], e["J_abs"]),
            e["frame"], e["ratio_C"], e["ratio_S"]), flush=True)
    rs = [e["ratio_S"] for e in ex if e["offmass"] > M_MAX]
    rs_mid = [e["ratio_S"] for e in ex if e["name"].startswith("mid ")]
    summ2 = {"evaluated": len(ex), "smallest_ratio_S": min(rs), "smallest_ratio_C": min(e["ratio_C"] for e in ex),
             "theta4": L.THETA4, "smallest_ratio_S_mid": min(rs_mid) if rs_mid else None, "count_ratio_S_below_theta4": int(sum(r < L.THETA4 for r in rs))}
    print("stage 2:", json.dumps(summ2))
    json.dump({"table": {"grid": tab["grid"], "m": tab["m"], "nm": tab["nm"]}, "n_random": nrand, "seed": [L.MASTER_SEED, 6],
               "stage1": summ, "stage1_worst": [{"name": rows[i][1], "R": rows[i][0], "sv": rows[i][3].tolist(),
                                                 "I": rows[i][4], "Jhat": rows[i][5], "offmass": rows[i][6]} for i in worst],
               "stage2": summ2, "stage2_rows": ex, "seconds": round(time.time() - t0, 1)}, open(OUT / ("s4_probe.json" if tag == "jmax_table" else "s4_probe_" + tag + ".json"), "w"), indent=0)
