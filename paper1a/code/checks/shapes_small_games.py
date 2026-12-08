"""shapes_small_games.py -- small games with noise that is not normal: mirroring halvings, and the tilted test (any-shape rerun).

Purpose (checks that look for errors, not part of any proof).

Part A. For n = 16 and n = 20 members, T = round(theta n^(3/2)) markets, standard normal shocks, zero types and noise
of variance one with four laws (normal, uniform, Laplace, centred exponential), the share of simulated games in which
some cut into two halves mirrors the grand coalition in every market (|sum_i u_i z_it| <= |sum_i z_it| for all t), found
by enumerating all halvings. The note's Theorems M(c) and L2 say that the threshold of this event is the same constant
theta_low for all four laws as n grows, and Proposition Q that the laws differ at a fixed theta through the factor
exp(-(k4 - k3^2) theta s0 J_2/2) of the second-moment bound. What the check would detect: a threshold that moves with
the law (shares that differ by much more than their standard errors in a way that does not follow k4 - k3^2).
At these sizes the shares are far from their limits, so the comparison is between laws, not with the limit.

Part B. For a coalition of a share x of n = 400 members, the tilted probability of Step 2 of Proposition 27 (prop:linear),
E[1{X >= -a} exp(-b X)] with X the standardized deviation W(S), against its normal value exp(b^2/2) Phi(a - b)
(Lemma 3.2 of the note), for the same laws.

Part C (option --part-c-only, a separate record). The two cells of Part B with the largest differences, for centred
exponential noise, at n = 1600: the difference from the normal value should halve if it is of order n^(-1/2).

Part D (option --part-d-only, a separate record). Part A for the two-point noise eps = +-1. Proposition 10.2 of the note
(Part II) says that for lattice noise no cut into two halves mirrors the grand coalition in every market, with
probability tending to one, at every theta > 0: a market with |R_t| < 2 and an odd number of negative noises removes all
halvings at once. The shares should be far below those of Part A and fall as n grows at fixed theta.

Seeds: master seed 20261130; every stream is default_rng([20261130, part, law index, n, cell]). Each record carries its
seed. Runtime about seven minutes (Parts A and B), two minutes (Part C).
Run: python shapes_small_games.py [--out DIR] [--games 4000] [--part-c-only | --part-d-only]
"""
import argparse
import itertools
import json
import math
import os
import time

import numpy as np
from scipy.special import ndtr

MASTER = 20261130
LAWS = ["normal", "uniform", "laplace", "exponential"]
K34 = {"normal": (0.0, 0.0), "uniform": (0.0, -1.2), "laplace": (0.0, 3.0), "exponential": (2.0, 6.0),
       "two-point": (0.0, -2.0)}


def draw(rng, law, size):
    if law == "normal":
        return rng.standard_normal(size)
    if law == "uniform":
        return rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size)
    if law == "laplace":
        return rng.laplace(0.0, 1.0 / math.sqrt(2.0), size)
    if law == "exponential":
        return rng.exponential(1.0, size) - 1.0
    if law == "two-point":
        return rng.integers(0, 2, size).astype(np.float64) * 2.0 - 1.0
    raise ValueError(law)


def halvings(n):
    """All halvings as a +-1 matrix, member 0 always on the plus side (each cut once)."""
    rows = []
    for comb in itertools.combinations(range(1, n), n // 2 - 1):
        u = -np.ones(n, dtype=np.float32)
        u[0] = 1.0
        u[list(comb)] = 1.0
        rows.append(u)
    return np.array(rows, dtype=np.float32)


def part_a(games, out_rows, laws=None, tag="A", part_id=1):
    for n in (16, 20):
        U = halvings(n)
        for theta in (0.2, 0.4, 0.6):
            T = int(round(theta * n ** 1.5))
            for li, law in enumerate(LAWS if laws is None else laws):
                seed = [MASTER, part_id, li, n, int(round(theta * 100))]
                rng = np.random.default_rng(seed)
                hits = 0
                for _ in range(games):
                    a = rng.standard_normal(T)
                    eps = draw(rng, law, (n, T))
                    z = (a[None, :] + eps).astype(np.float32)
                    R = np.abs(z.sum(axis=0))
                    alive = np.ones(U.shape[0], dtype=bool)
                    for t in np.argsort(R):
                        idx = np.nonzero(alive)[0]
                        if idx.size == 0:
                            break
                        y = U[idx] @ z[:, t]
                        alive[idx[np.abs(y) > R[t]]] = False
                    hits += int(alive.any())
                share = hits / games
                se = math.sqrt(max(share * (1 - share), 1e-12) / games)
                out_rows.append({"part": tag, "n": n, "theta": theta, "T": T, "law": law, "games": games,
                                 "share": share, "se": se, "k3": K34[law][0], "k4": K34[law][1], "seed": seed})
                print("%s n=%d theta=%.1f T=%d %-11s share %.4f (se %.4f)" % (tag, n, theta, T, law, share, se),
                      flush=True)


def part_b(out_rows, reps=2_000_000, n=400, laws=None, cells=None, tag="B", part_id=2):
    for li, law in enumerate(LAWS):
        if laws is not None and law not in laws:
            continue
        for ci, (x, a, b) in enumerate([(0.5, 0.5, 0.5), (0.85, 1.0, 1.0), (0.85, 0.3, 2.0), (0.2, 1.0, 1.5)]):
            if cells is not None and ci not in cells:
                continue
            k = int(round(x * n))
            seed = [MASTER, part_id, li, n, ci]
            rng = np.random.default_rng(seed)
            vals = []
            chunk = 20000
            for _ in range(reps // chunk):
                eS = draw(rng, law, (chunk, k)).sum(axis=1)
                eC = draw(rng, law, (chunk, n - k)).sum(axis=1)
                X = ((1 - k / n) * eS - (k / n) * eC) / math.sqrt(n * (k / n) * (1 - k / n))
                vals.append(np.where(X >= -a, np.exp(-b * X), 0.0))
            v = np.concatenate(vals)
            est = float(v.mean())
            se = float(v.std(ddof=1) / math.sqrt(v.size))
            normal_value = math.exp(b * b / 2.0) * float(ndtr(a - b))
            out_rows.append({"part": tag, "n": n, "x": k / n, "a": a, "b": b, "law": law, "reps": int(v.size),
                             "estimate": est, "se": se, "normal_value": normal_value, "seed": seed})
            print("%s n=%d %-11s x=%.2f a=%.1f b=%.1f  %.5f (se %.5f)  normal %.5f" % (tag, n, law, k / n, a, b, est, se,
                                                                                normal_value), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "anyshape"))
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--part-c-only", action="store_true",
                    help="only Part C: the two skewed cells of Part B at n = 1600, exponential noise (about two minutes)")
    ap.add_argument("--part-d-only", action="store_true",
                    help="only Part D: Part A for the two-point noise +-1 (about one minute)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rows = []
    if args.part_c_only:
        part_b(rows, reps=600_000, n=1600, laws=["exponential"], cells=[1, 3], tag="C", part_id=3)
        path = os.path.join(args.out, "small_games_part_c.json")
    elif args.part_d_only:
        part_a(args.games, rows, laws=["two-point"], tag="D", part_id=4)
        path = os.path.join(args.out, "small_games_part_d.json")
    else:
        part_b(rows)
        part_a(args.games, rows)
        path = os.path.join(args.out, "small_games.json")
    with open(path, "w", newline="\n") as fh:
        json.dump({"script": "checks/shapes_small_games.py", "master_seed": MASTER, "rows": rows,
                   "numpy": np.__version__, "runtime_s": round(time.time() - t0, 1)}, fh, indent=1)
    print("written", path, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
