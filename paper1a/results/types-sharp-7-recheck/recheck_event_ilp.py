"""Independent check of a working note. Section 7: independent recheck, part 4 (the event of Theorem 3, small n).

Written by the independent checker. Instance k of configuration c draws its positions from numpy.random.SeedSequence(
[2026, 12, 2, 7, 40 + c, k]) (master seed [2026, 12, 2, 7]); the seed of every instance is in the output.

Model (Assumption 3 (ass:gauss)): z_it = a_t + b_i + eps_it, shocks a_t standard normal, noise standard normal (sigma = 1), so
s0 = phi(-bbar) -> 1/sqrt(2 pi) for types centred at zero, and theta_three = 0.7397... (certified record). Event of
Theorem 3: some partition into parts of floor(n/3) or ceil(n/3) members whose complements C_a have zero slack at the
market split in every market, i.e. Z_t(C_a) R_t >= 0 for all t and a (Lemma 28 (lem:slack)), equivalently
s_t Z_t(S_a) <= |R_t| with s_t the sign of R_t. Decided exactly by an integer program (scipy milp, HiGHS) over all
partitions of the stated sizes, and over the block family F_n of Section 7.2 only (blocks of 3 ell sorted by type,
ell = ceil(n^(1/8)) = 2 here, n = 18, 24, 30, theta = 0.4 and 0.6, 50 instances each). Types: zero; two-point +-1 (half each); uniform on [-1, 1]. A solver that stops at its
time limit (30 s) is reported as undecided and counted separately.

Run record: the run was stopped by the independent checker after the n = 30, theta = 0.4 cells (solver time);
the six cells n = 30, theta = 0.6 were planned and not run. recheck_event_ilp.json holds the 30 cells that ran.

What it can and cannot say: the theorem is asymptotic, and these n are small. The fractions are estimates of the model's
probability at these n, with standard errors; they are consistent or inconsistent with the theorem only in the weak
sense that types should not make the event much rarer than equal types at the same theta.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

OUT = Path(__file__).resolve().parent
MASTER = [2026, 12, 2, 7]


def solve(z, R, sizes, blocks=None, time_limit=30):
    n, T = z.shape
    nv = 3 * n
    rows, lo, hi = [], [], []

    def add(coefs, l, h):
        rows.append(coefs)
        lo.append(l)
        hi.append(h)
    for i in range(n):
        c = np.zeros(nv)
        c[3 * i:3 * i + 3] = 1
        add(c, 1, 1)
    for a in range(3):
        c = np.zeros(nv)
        c[a::3] = 1
        add(c, sizes[a], sizes[a])
    if blocks is not None:
        for members, nka in blocks:
            for a in range(3):
                c = np.zeros(nv)
                c[[3 * i + a for i in members]] = 1
                add(c, nka[a], nka[a])
    s = np.sign(R)
    for t in range(T):
        for a in range(3):
            c = np.zeros(nv)
            c[a::3] = s[t] * z[:, t]
            add(c, -np.inf, abs(R[t]))
    A = np.array(rows)
    r = milp(c=np.zeros(nv), constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv),
             bounds=Bounds(0, 1), options=dict(time_limit=time_limit, presolve=True))
    if r.status == 0:
        x = np.round(r.x).reshape(n, 3)
        ZS = x.T @ z
        ZC = R[None, :] - ZS
        ok = bool((ZC * R[None, :] >= -1e-9).all() and (x.sum(1) == 1).all())
        return "yes" if ok else "check-failed"
    if r.status == 2:
        return "no"
    return "undecided"


def block_family(n, order):
    ell = math.ceil(n ** 0.125 - 1e-12)
    Kb = n // (3 * ell)
    na = [n // 3 + (1 if a < n % 3 else 0) for a in range(3)]
    out, start = [], 0
    for k in range(Kb):
        size = 3 * ell if k < Kb - 1 else n - 3 * ell * (Kb - 1)
        nka = [ell] * 3 if k < Kb - 1 else [na[a] - ell * (Kb - 1) for a in range(3)]
        out.append((list(order[start:start + size]), nka))
        start += size
    return out, na


def run(config_index, n, theta, types, reps, family):
    T = math.ceil(theta * n ** 1.5)
    res = []
    for k in range(reps):
        seed = MASTER + [40 + config_index, k]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        if types == "zero":
            b = np.zeros(n)
        elif types == "two-point":
            b = np.where(np.arange(n) < n // 2, -1.0, 1.0)
        else:
            b = rng.uniform(-1, 1, n)
        a = rng.standard_normal(T)
        z = a[None, :] + b[:, None] + rng.standard_normal((n, T))
        R = z.sum(0)
        order = np.argsort(b, kind="stable")
        blocks, na = block_family(n, order)
        t0 = time.time()
        out = solve(z, R, na, blocks if family == "block" else None)
        res.append(dict(seed=seed, result=out, seconds=round(time.time() - t0, 2)))
    cnt = {v: sum(1 for x in res if x["result"] == v) for v in ("yes", "no", "undecided", "check-failed")}
    dec = cnt["yes"] + cnt["no"]
    p = cnt["yes"] / dec if dec else float("nan")
    return dict(n=n, theta=theta, T=T, types=types, family=family, reps=reps, counts=cnt,
                share_yes_of_decided=p, se=math.sqrt(p * (1 - p) / dec) if dec else None, instances=res)


if __name__ == "__main__":
    configs = []
    ci = 0
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    for n in (18, 24, 30):
        for theta in (0.4, 0.6):
            for types in ("zero", "two-point", "uniform"):
                for family in ("all", "block"):
                    configs.append((ci, n, theta, types, reps, family))
                    ci += 1
    results = []
    for cfg in configs:
        r = run(*cfg)
        results.append(r)
        print(r["n"], r["theta"], r["T"], r["types"], r["family"], r["counts"],
              round(r["share_yes_of_decided"], 3), r["se"] and round(r["se"], 3), flush=True)
        (OUT / "recheck_event_ilp.json").write_text(json.dumps(dict(master_seed=MASTER, grade="estimated", runs=results), indent=1))
