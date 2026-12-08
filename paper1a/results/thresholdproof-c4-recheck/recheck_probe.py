r"""recheck_probe.py: the independent checker's own probe of (C_4) and (S_4) for the independent check of a working note. Numerical evidence
only (computed, no rigorous error control): a failed search for a violation is evidence, never proof.

Stage 0 (deterministic, exact in floating point): on random overlaps, the independent checker's bound m <= (3/2)(1 - sigma_3^2)
(recheck, item on Section 6) and the note's Proposition N(a), N(b), and the rate bound of Proposition I.
Stage 1 ((C_4)): R_C(mu) = I_4(mu)/(s0 J_4(mu)) on N random overlaps of five families, J at 2^16 points.
Stage 2: the 16 smallest R_C with off-mass > 0.00177 and |K|_F > 0.13, re-evaluated at 2^19 points, and a local
random search (moves along P - P', P and P' permutation matrices) from the 4 smallest, then re-evaluated at 2^19.
Stage 3 ((S_4), necessary condition): for 17 overlaps (6 named, the 6 smallest of Stage 2, the 4 of the local search, 2 with |K|_F in (0.13, 0.6)), the largest J over
|K|, |K^T|, 6 axis assignments of 4 structured frames, 10 random frames and a 12-step local search over frames (2^16),
the best frame re-evaluated at 2^19; R_S = I_4(mu)/(s0 Jmax_found) >= the true I^min/(s0 J^max) is NOT implied, but
R_S < theta_4 would show (S_4) false (since I^min <= I_4(mu) and J^max >= J at any frame).
Stage 4: corners, J_4(u u^T) and J_4(I - u u^T) over 100 directions u (2^16), best re-evaluated at 2^19.
Seeds: default_rng([20261124, stage, i]); the J sample default_rng([20261124, 1, m]).
Run: python3 recheck_probe.py N PROCS      Out: recheck_probe.json next to this script.
"""
import itertools, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import recheck_lib as A

OUT = Path(__file__).resolve().parent
PERMS = [np.eye(4)[list(p)] for p in itertools.permutations(range(4))]
MMAX, R0 = 0.00177, 0.13


def rot(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def sinkhorn(Am):
    for _ in range(500):
        Am = Am / Am.sum(1, keepdims=True); Am = Am / Am.sum(0, keepdims=True)
    return Am / 4


def face(rng):
    """A structured face: shared part with a random 3 x 3 block, two shared parts with a random 2 x 2 block, a shared
    halving with random 2 x 2 blocks, or a Latin mixture."""
    t = rng.integers(4)
    M = np.zeros((4, 4))
    if t == 0:
        M[0, 0] = 1; M[1:, 1:] = sinkhorn(rng.random((3, 3)) ** rng.choice([1, 4, 10])) * 4
    elif t == 1:
        M[0, 0] = M[1, 1] = 1; r = rng.random(); M[2:, 2:] = [[r, 1 - r], [1 - r, r]]
    elif t == 2:
        r1, r2 = rng.random(2); M[:2, :2] = [[r1, 1 - r1], [1 - r1, r1]]; M[2:, 2:] = [[r2, 1 - r2], [1 - r2, r2]]
    else:
        lat = [np.eye(4)[[0, 1, 2, 3]], np.eye(4)[[1, 0, 3, 2]], np.eye(4)[[2, 3, 0, 1]], np.eye(4)[[3, 2, 1, 0]]]
        w = rng.dirichlet(np.full(4, 0.3)); M = sum(wi * P for wi, P in zip(w, lat))
    p = rng.permutation(4); q = rng.permutation(4)
    return M[p][:, q] / 4


def rand_mu(rng):
    while True:
        mu = _rand_mu(rng)
        if mu.min() >= -1e-12 and np.allclose(mu.sum(0), .25, atol=1e-10) and np.allclose(mu.sum(1), .25, atol=1e-10):
            return np.clip(mu, 0, None)


def _rand_mu(rng):
    u = rng.random()
    if u < 0.3:
        n = int(rng.integers(2, 10)); w = rng.dirichlet(np.full(n, rng.choice([0.1, 0.5, 1.0])))
        return sum(wi * PERMS[i] for wi, i in zip(w, rng.integers(0, 24, n))) / 4
    if u < 0.5:
        return sinkhorn(rng.random((4, 4)) ** rng.choice([1, 3, 8, 16]))
    if u < 0.8:
        X = face(rng); t = rng.random() ** 2
        Y = PERMS[rng.integers(24)] / 4 if rng.random() < 0.5 else rand_mu(rng)
        return (1 - t) * X + t * Y
    return face(rng)


def stats(mu):
    K = A.K_of_mu(mu)
    sv = np.linalg.svd(K, compute_uv=False)
    return K, sv, A.I_of_mu(mu), A.offmass(mu), float(np.linalg.norm(K))


def RC(args):
    mu, m = args
    mu = np.asarray(mu)
    K, sv, I, om, kf = stats(mu)
    J = A.J_of_K(K, m)
    return {"I": I, "J": J, "R_C": I / (A.S0 * J) if J > 0 else float("inf"), "offmass": om, "K_F": kf,
            "sv": sv.tolist(), "mu": np.round(mu, 8).tolist()}


def local_search(args):
    mu, seed, steps = args
    rng = np.random.default_rng([20261124, 5, seed])
    mu = np.asarray(mu); best = RC((mu, 16))
    for it in range(steps):
        P1, P2 = PERMS[rng.integers(24)], PERMS[rng.integers(24)]
        D = (P1 - P2) / 4
        eps = rng.choice([0.002, 0.01, 0.03])
        neg = D < 0
        emax = np.min(mu[neg] / -D[neg]) if neg.any() else 1.0
        e = min(eps, emax)
        if e <= 0:
            continue
        cand = mu + e * D
        r = RC((cand, 16))
        if r["offmass"] > MMAX and r["K_F"] > R0 and r["R_C"] < best["R_C"]:
            best, mu = r, cand
    return best


def frames_J(args):
    mu, seed = args
    mu = np.asarray(mu)
    rng = np.random.default_rng([20261124, 3, seed])
    K, sv, I, om, kf = stats(mu)
    cands = [("absK", A.absm(K)), ("absKT", A.absm(K.T)), ("K", None)]
    Fs = {"halving": np.eye(3),
          "vertex": np.linalg.qr(np.array([[1, 1, 1], [0, 1, -1], [2, -1, -1]], float).T)[0],
          "edge": np.linalg.qr(np.array([[0, 1, 1], [0, 1, -1], [1, 0, 0]], float).T)[0],
          "vertex-edge": np.linalg.qr(np.array([[1, 1, 1], [0, 1, -1], [-2, 1, 1]], float).T)[0]}
    for fn, F in Fs.items():
        for p in itertools.permutations(range(3)):
            cands.append((fn + str(p), (F * sv[list(p)]) @ F.T))
    for i in range(10):
        F = rot(rng); cands.append(("random%d" % i, (F * sv) @ F.T))
    best = (-1e9, None, None)
    Jmu = A.J_of_K(K, 16)
    for name, M in cands:
        if M is None:
            continue
        J = A.J_of_K(M, 16)
        if J > best[0]:
            best = (J, name, M)
    J0, name, M = best
    for it in range(12):
        v = rng.standard_normal(3) * rng.choice([0.03, 0.1, 0.3])
        th = np.linalg.norm(v); a = v / th
        Ax = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + math.sin(th) * Ax + (1 - math.cos(th)) * Ax @ Ax
        M2 = R @ M @ R.T
        J = A.J_of_K(M2, 16)
        if J > J0:
            J0, M, name = J, M2, name + "+search"
    Jb19 = A.J_of_K(M, 19)
    Jmu19 = A.J_of_K(K, 19)
    Jmax = max(Jb19, Jmu19)
    return {"I": I, "sv": sv.tolist(), "offmass": om, "K_F": kf, "J_mu_19": Jmu19, "best_frame": name,
            "J_best_16": J0, "J_best_19": Jb19, "R_C_19": I / (A.S0 * Jmu19), "R_S_19": I / (A.S0 * Jmax),
            "mu": np.round(mu, 8).tolist()}


def corner(args):
    u, rank_one = args
    u = np.asarray(u) / np.linalg.norm(u)
    M = np.outer(u, u) if rank_one else np.eye(3) - np.outer(u, u)
    return A.J_of_K(M, 16)


def main():
    N = int(sys.argv[1]); procs = int(sys.argv[2])
    t0 = time.time()
    out = {"script": "paper1a/results/thresholdproof-c4-recheck/recheck_probe.py", "master_seed": 20261124, "N": N,
           "theta4": A.THETA4}
    rng = np.random.default_rng([20261124, 0, 0])
    worst_m = worst_a = worst_b = worst_I = np.inf; n0 = 0
    for i in range(20000):
        mu = rand_mu(rng)
        K, sv, I, om, kf = stats(mu)
        n0 += 1
        s3 = sv.min()
        if 1 - s3 ** 2 > 1e-12:
            worst_m = min(worst_m, 1.5 * (1 - s3 ** 2) / max(om, 1e-300))
        if 1e-9 < om <= 0.25:
            worst_a = min(worst_a, (1 - s3 ** 2) / ((8 / 3) * om * (1 - 4 * om)))
            worst_b = min(worst_b, om * math.log(3 * math.e / om) / max(A.LN4 - I, 1e-300))
        e = rng.random() * R0 / max(kf, 1e-12)
        if e < 1:
            nu = np.full((4, 4), 1 / 16) + e * (mu - 1 / 16)
            kn = float(np.linalg.norm(A.K_of_mu(nu)))
            if 0 < kn <= R0:
                worst_I = min(worst_I, A.I_of_mu(nu) / (kn ** 2 / (2 * (1 + 4 * R0))))
    out["stage0"] = {"overlaps": n0, "min_ratio_recheckor_bound_m_le_1.5(1-s3^2)": worst_m,
                     "min_ratio_N_a": worst_a, "min_ratio_N_b": worst_b, "min_ratio_I_rate_bound_(few_overlaps_near_U)": worst_I}
    print("stage 0", out["stage0"], flush=True)
    rng = np.random.default_rng([20261124, 1, 1])
    mus = [rand_mu(rng) for _ in range(N)]
    for mu in mus:
        assert mu.min() >= -1e-12 and np.allclose(mu.sum(0), .25) and np.allclose(mu.sum(1), .25)
    with Pool(procs) as pool:
        res = pool.map(RC, [(mu, 16) for mu in mus], chunksize=8)
    Rs = np.array([r["R_C"] for r in res])
    outside = np.array([(r["offmass"] > MMAX and r["K_F"] > R0) for r in res])
    out["stage1"] = {"evaluated": len(res), "outside_N_and_I": int(outside.sum()),
                     "nonfinite_J": int(sum(not math.isfinite(r["J"]) for r in res)),
                     "min_R_C_outside": float(Rs[outside].min()), "count_below_theta4_outside": int((Rs[outside] < A.THETA4).sum()),
                     "min_R_C_all": float(Rs.min()), "count_below_theta4_all": int((Rs < A.THETA4).sum()),
                     "quantiles_outside": {q: float(np.quantile(Rs[outside], q)) for q in (0.001, 0.01, 0.1, 0.5)},
                     "seconds": round(time.time() - t0)}
    print("stage 1", out["stage1"], flush=True)
    below_all = [r for r in res if r["R_C"] < A.THETA4]
    out["stage1_below_theta4_all"] = [{k: r[k] for k in ("R_C", "offmass", "K_F", "sv", "I", "J")} for r in below_all[:50]]
    order = [i for i in np.argsort(Rs) if outside[i]][:16]
    with Pool(procs) as pool:
        re19 = pool.map(RC, [(res[i]["mu"], 19) for i in order], chunksize=1)
        ls = pool.map(local_search, [(res[i]["mu"], j, 30) for j, i in enumerate(order[:4])], chunksize=1)
        ls19 = pool.map(RC, [(r["mu"], 19) for r in ls], chunksize=1)
    out["stage2"] = {"worst30_at_2^19": [{k: r[k] for k in ("R_C", "offmass", "K_F", "sv", "I", "J")} for r in re19],
                     "min_R_C_worst30_at_2^19": min(r["R_C"] for r in re19),
                     "local_search_16": [r["R_C"] for r in ls], "local_search_at_2^19": [{k: r[k] for k in ("R_C", "offmass", "K_F", "sv", "I", "J", "mu")} for r in ls19],
                     "seconds": round(time.time() - t0)}
    print("stage 2 min", out["stage2"]["min_R_C_worst30_at_2^19"], [round(r["R_C"], 4) for r in ls19], flush=True)
    mu1 = np.zeros((4, 4)); mu1[0, 0] = .25; mu1[1:, 1:] = 1 / 12
    mu2 = np.zeros((4, 4)); mu2[0, 0] = mu2[1, 1] = .25; mu2[2:, 2:] = 1 / 8
    muh = np.zeros((4, 4)); muh[:2, :2] = 1 / 8; muh[2:, 2:] = 1 / 8
    named = [mu1, mu2, muh]
    for rho in (0.6, 0.9, 0.98):
        m_ = np.zeros((4, 4)); m_[0, 0] = m_[1, 1] = .25; m_[2:, 2:] = np.array([[1 + rho, 1 - rho], [1 - rho, 1 + rho]]) / 8
        named.append(m_)
    pool_s3 = named + [np.array(re19[i]["mu"]) for i in range(min(6, len(re19)))] + [np.array(r["mu"]) for r in ls19]
    rngm = np.random.default_rng([20261124, 3, 999])
    mids = [m for m in (rand_mu(rngm) for _ in range(3000)) if 0.13 < np.linalg.norm(A.K_of_mu(m)) < 0.6][:2]
    pool_s3 += mids
    with Pool(procs) as pool:
        s3 = pool.map(frames_J, [(m, i) for i, m in enumerate(pool_s3)], chunksize=1)
    out["stage3"] = {"evaluated": len(s3), "min_R_S_19": min(r["R_S_19"] for r in s3),
                     "rows": [{k: r[k] for k in ("R_C_19", "R_S_19", "best_frame", "J_mu_19", "J_best_19", "sv", "offmass", "K_F", "I")} for r in s3],
                     "seconds": round(time.time() - t0)}
    print("stage 3 min R_S", out["stage3"]["min_R_S_19"], flush=True)
    for r in s3:
        print("  R_C %.4f R_S %.4f sv %s m %.4f KF %.3f %s" % (r["R_C_19"], r["R_S_19"], np.round(r["sv"], 3), r["offmass"], r["K_F"], r["best_frame"]), flush=True)
    rng = np.random.default_rng([20261124, 4, 0])
    us = list(rng.standard_normal((100, 3))) + [np.array([1., 1, 1]), np.array([1., 0, 0]), np.array([0., 1, 1])]
    with Pool(procs) as pool:
        j1 = pool.map(corner, [(u, True) for u in us], chunksize=8)
        j2 = pool.map(corner, [(u, False) for u in us], chunksize=8)
    i1 = int(np.argmax(j1)); i2 = int(np.argmax(j2))
    u1 = us[i1] / np.linalg.norm(us[i1]); u2 = us[i2] / np.linalg.norm(us[i2])
    out["stage4"] = {"rank_one_max_16": j1[i1], "rank_one_argmax": u1.tolist(),
                     "rank_one_max_19": A.J_of_K(np.outer(u1, u1), 19),
                     "rank_one_vertex_19": A.J_of_K(np.ones((3, 3)) / 3, 19),
                     "corank_one_max_16": j2[i2], "corank_one_argmax": u2.tolist(),
                     "corank_one_max_19": A.J_of_K(np.eye(3) - np.outer(u2, u2), 19),
                     "corank_one_edge_19": A.J_of_K(np.eye(3) - np.outer([0, 1, 1], [0, 1, 1]) / 2, 19),
                     "allowed_100": 0.5623351446188083 * A.J41 / A.LN4, "allowed_110": 0.75 * A.LN4 * A.J41 / A.LN4}
    print("stage 4", out["stage4"], flush=True)
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(OUT / "recheck_probe.json", "w"), indent=1)
    print("done", out["seconds"])


if __name__ == "__main__":
    main()
