r"""pivotfloor_sharpen_sim.py: simulated ventures against the statements of a working note, at n = 10, where
all 1,022 groups can be listed and the exact budget F comes from a linear program over all groups.

For each simulated venture (z_it = a_t + eps_it, a_t ~ N(0, 1), eps_it ~ N(0, tau), price gap one, no storage) the
script computes iota(S) for every group, the pivot costs, g = p - x*, the exact r = F L/(2 Pi), and

  gamma_all  the largest gamma <= 1 with iota(N minus C) >= gamma pi(C) for every C with 2 <= |C| <= n - 1,
  cap        the best F0 of Proposition S1 with the caps gamma_all pi, by bisection, times L/(2 Pi),
  closed     gamma_all sum_i g_i^+ / sum_i max{g_i, gamma_all pi_i}            (Corollary S2),
  fixedK     gamma_all g(K)/(g(K) + gamma_all pi(K') + sum_{i in K} (gamma_all pi_i - g_i^+)^+)   (Corollary S2(c)).

Tests (each would fail if the statement were wrong in the direction named):
  T1  cap <= exact r (Proposition S1: a wrong cap certificate gives a budget above the exact one);
  T2  |cap - closed| small (Corollary S2: the best F0 has the closed form);
  T3  fixedK <= closed (Corollary S2(c));
  T4  part "fixed": with k = 5 weight-two members and the certified (gamma, theta, rho) of the record
      results/tightness-pivot-sharpened/fixed.jsonl, the event of Theorem S holds in at least 95 percent of the
      ventures (its certified probability), and on the event exact r >= gamma/(1 + gamma rho) in every venture;
  T5  part "random": weights drawn uniformly from {1, 2} for each venture, the certified floors f(k) of
      random.jsonl: exact r >= f(k) whenever the event holds, and the share of ventures with k outside KK or
      r below f(k) is compared with 0.05.

Numbers are ESTIMATED (means over simulated ventures, with standard errors). Master seed 20261122; the seed of a
cell is [20261122, part, n, T, tau numerator, tau denominator], written into every output line.
Usage: python pivotfloor_sharpen_sim.py fixed|random REPS        (appends to results/tightness-pivot-sharpened/sim_<part>.jsonl
       and rewrites sim_<part>.txt; about 0.25 s per venture)
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
REC = HERE.parents[1] / "results" / "tightness-pivot-sharpened"
MASTER = 20261122
VERSION = 1
N = 10


def venture(n, T, tau, w, rng):
    z = rng.standard_normal(T)[:, None] + math.sqrt(tau) * rng.standard_normal((T, n))
    ZN = z.sum(axis=1)
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    iota = np.zeros(2 ** n)
    for lo in range(0, T, 1000):
        ZS = z[lo:lo + 1000] @ masks.T
        iota += (np.abs(ZS) * (ZS * ZN[lo:lo + 1000, None] < 0)).sum(axis=0)
    full = 2 ** n - 1
    idx = np.arange(2 ** n)
    size = masks.sum(axis=1).astype(int)
    xstar = iota[1 << np.arange(n)]
    pi = iota[full - (1 << np.arange(n))]
    V = xstar.sum()
    p = V * w / w.sum()
    g = p - xstar
    prop = (size >= 1) & (size <= n - 1)
    M = masks[prop]
    vS = M @ xstar - iota[prop]
    pS = M @ p
    A_ub = np.vstack([np.hstack([-M, np.zeros((M.shape[0], 1))]), np.hstack([-M, (pS - vS)[:, None]])])
    b_ub = np.concatenate([-vS, -vS])
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=A_ub, b_ub=b_ub, A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[V],
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    assert res.status == 0
    F = res.x[-1]
    ok = (size >= 2) & (size <= n - 1)
    ratio = iota[full - idx[ok]] / (masks[ok] @ pi)
    return dict(pi=pi, g=g, F=F, L=np.abs(g).sum(), Pi=pi.sum(), gamma_all=min(1.0, ratio.min()))


def cap_F(pi, g, gam):
    """The largest F0 with phi >= 0 on [0, F0], phi(F0) = sum_i min{gam pi_i, (gam pi_i - F0 g_i)/(1 - F0)}."""
    c = gam * pi
    phi = lambda F0: np.minimum(c, (c - F0 * g) / (1 - F0)).sum()
    if phi(1 - 1e-12) >= 0:
        return 1.0
    grid = np.linspace(0, 1 - 1e-9, 4001)
    bad = [i for i, x in enumerate(grid) if phi(x) < 0]
    if not bad or bad[0] == 0:
        return 0.0 if bad else 1.0
    lo, hi = grid[bad[0] - 1], grid[bad[0]]
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if phi(mid) >= 0 else (lo, mid)
    return lo


def measures(v, K):
    gam = v["gamma_all"]
    pi, g = v["pi"], v["g"]
    r = v["F"] * v["L"] / (2 * v["Pi"])
    cap = cap_F(pi, g, gam) * v["L"] / (2 * v["Pi"])
    closed = gam * np.maximum(g, 0).sum() / np.maximum(g, gam * pi).sum()
    Kc = np.setdiff1d(np.arange(len(g)), K)
    G = g[K].sum()
    EK = gam * pi[Kc].sum() + np.maximum(gam * pi[K] - np.maximum(g[K], 0), 0).sum()
    fixedK = gam * G / (G + EK) if G > 0 else 0.0
    return r, cap, closed, fixedK


def event_S(v, K, gam, th, rho):
    pi, g = v["pi"], v["g"]
    Kc = np.setdiff1d(np.arange(len(g)), K)
    return bool(v["gamma_all"] > gam and rho * g[K].sum() - pi[Kc].sum() - (1 - th) * pi[K].sum() > 0
                and (th == 0 or (g[K] > th * gam * pi[K]).all()))


def main():
    import runmeta
    part, reps = sys.argv[1], int(sys.argv[2])
    REC.mkdir(parents=True, exist_ok=True)
    meta = runmeta.start(__file__, VERSION, master_seed=MASTER,
                         seeds="default_rng([20261122, part (0 fixed, 1 random), n, T, tau numerator, tau denominator])",
                         repetitions=dict(ventures_per_cell=reps), settings=dict(n=N, lp="scipy linprog (HiGHS), defaults"))
    lines, rows = [], []
    cert = {(r["n"], r["T"], r["tau"]): r for r in map(json.loads, (REC / f"{part}.jsonl").read_text().splitlines())}
    cells = sorted(k for k in cert if k[0] == N)
    for (n, T, tau_s) in cells:
        c = cert[(n, T, tau_s)]
        tau = Fraction(tau_s)
        seed = [MASTER, 0 if part == "fixed" else 1, n, T, tau.numerator, tau.denominator]
        rng = np.random.default_rng(seed)
        acc = []
        if part == "fixed":
            if c.get("floor") is None:
                continue
            gam, th, rho = float(Fraction(c["gamma"])), float(Fraction(c["theta"])), float(Fraction(c["rho"]))
            floor = gam / (1 + gam * rho)
        else:
            if "per_k" not in c:
                continue
            gam = float(Fraction(c["gamma"]))
            perk = {d["k"]: d for d in c["per_k"] if d.get("floor") is not None}
        for _ in range(reps):
            if part == "fixed":
                k = n // 2
            else:
                k = int(rng.binomial(n, 0.5))
            w = np.where(np.arange(n) < k, 2.0, 1.0)
            K = np.arange(k)
            v = venture(n, T, float(tau), w, rng)
            if 1 <= k <= n - 1:
                r, cap, closed, fixedK = measures(v, K)
            else:
                r, cap, closed, fixedK = 0.0, 0.0, 0.0, 0.0
            if part == "random":
                if k in perk:
                    th, rho = float(Fraction(perk[k]["theta"])), float(Fraction(perk[k]["rho"]))
                    floor = gam / (1 + gam * rho)
                    ev, inside = event_S(v, K, gam, th, rho), 1.0
                else:
                    floor, ev, inside = float("nan"), False, 0.0
            else:
                ev, inside = event_S(v, K, gam, th, rho), 1.0
            acc.append((r, cap, closed, fixedK, float(ev), inside, float(inside and r >= floor), float(ev and r < floor),
                        v["gamma_all"], k))
        a = np.array(acc)
        m, se = a.mean(axis=0), a.std(axis=0, ddof=1) / math.sqrt(reps)
        row = dict(part=part, n=n, T=T, tau=tau_s, seed=seed, reps=reps, run_id=meta["run_id"],
                   mean_r=m[0], se_r=se[0], min_r=a[:, 0].min(), mean_cap=m[1], se_cap=se[1], mean_fixedK=m[3],
                   se_fixedK=se[3], mean_gamma_all=m[8], se_gamma_all=se[8],
                   T1_cap_above_exact=int((a[:, 1] > a[:, 0] + 1e-7).sum()),
                   T2_max_abs_cap_minus_closed=float(np.abs(a[:, 1] - a[:, 2]).max()),
                   T3_fixedK_above_closed=int((a[:, 3] > a[:, 2] + 1e-9).sum()),
                   event=int(a[:, 4].sum()), k_in_KK=int(a[:, 5].sum()), r_at_least_floor=int(a[:, 6].sum()),
                   event_but_r_below_floor=int(a[:, 7].sum()))
        if part == "fixed":
            row.update(gamma=gam, theta=th, rho=rho, floor=floor)
        rows.append(row)
        lines.append(f"{part} n={n} T={T} tau={tau_s} reps={reps}: exact r {m[0]:.3f} ({se[0]:.3f}), min {a[:, 0].min():.3f}; "
                     f"cap certificate {m[1]:.3f} ({se[1]:.3f}); with the fixed K {m[3]:.3f} ({se[3]:.3f}); gamma_all "
                     f"{m[8]:.3f} ({se[8]:.3f}); T1 violations {row['T1_cap_above_exact']}; T2 max difference "
                     f"{row['T2_max_abs_cap_minus_closed']:.1e}; T3 violations {row['T3_fixedK_above_closed']}; "
                     + (f"certified gamma {gam:.3f}, theta {th}, rho {rho:.4f}, floor {floor:.4f}; " if part == "fixed"
                        else f"certified gamma {gam:.3f}, k in KK in {row['k_in_KK']}; ")
                     + f"event in {row['event']} of {reps}; exact r at least the floor in {row['r_at_least_floor']} of "
                     f"{row['k_in_KK']}; event with r below the floor: {row['event_but_r_below_floor']}")
        print(lines[-1], flush=True)
    with open(REC / f"sim_{part}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    (REC / f"sim_{part}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    meta = runmeta.finish(meta, completed=len(rows), failed=0)
    (REC / f"sim_{part}.jsonl.run.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
