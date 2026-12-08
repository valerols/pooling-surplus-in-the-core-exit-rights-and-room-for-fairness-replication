"""Independent check of Theorem 7(b) (thm:floor(b)) of Paper 1A: try to break the slack floor of every proper coalition.

What it computes. Part (b) of Theorem 7 (thm:floor) (paper1a/theory/t4-large.tex) says that under Assumption 2 (ass:markets), for
T >= C n (sqrt n + ln(n/delta) + 1/delta), with probability at least 1 - delta, every proper coalition S has slack
iota_{x*}(S) >= c T side(S)/n at the market split, with c = f0 sigma0^2/8 (Step 3 of the proof in
paper1a/theory/a-floor-proofs.tex). This script was written by the independent checker without reading the author's own check
(floor_slack_every_cut.py). It has five parts.

  A. Lemma 28 (lem:slack) from the definition. For random games it computes x*(S) - v(S) from (B1) and the market split
     directly and compares it with sum_t |Z_t(S)| 1{Z_t(S) Z_t(N) < 0}, over every proper coalition.
  B. Steps 1 and 2 and Lemma 30 (lem:distance) in exact rational arithmetic. Noise takes three values {-h, 0, h} with
     probabilities 1/8, 3/4, 1/8 (so mu4 = 4, K = 4, C4 = 9, all rational), the shock density is piecewise constant and
     equal to f0 on [-a_f, a_f] with the rest of its mass far away, and (B5) holds with almost no margin. For every
     proper coalition of n <= 6 members it computes, by enumerating every noise vector, the exact mean slack mu1(S), the
     exact E Delta^2, E Delta^4, Pr(G^c) and mu2(S), and checks each inequality of Steps 1 and 2.
  C. The arithmetic of Steps 2 and 3. It checks the two integer inequalities behind side(S) for n <= 3000, the bound
     max_k sqrt(k) ln(en/k) < 1.22 sqrt(n), and that the union bound at the Step 3 threshold is at most delta/4.
  D. Monte Carlo of part (b) itself, at the smallest T that Step 3 of the proof admits,
     T*(n, delta) = ceil(n (2.5 sqrt n + ln(4n/delta)) / c6), and at T*/10, T*/100, ... as a control that the test can
     see failures. Shocks uniform on [-a_f, a_f] or a mixture with most of the mass far from balance, noises Gaussian,
     Laplace or Student t with 5 degrees of freedom (scaled to the variances), equal or extreme types, equal or unequal
     variances. For each game it computes iota(S) for every proper coalition and records min_S iota(S)/(c T side(S)/n).
  E. The degenerate case sigma0 = 0, which (B3) as printed does not exclude: equal types and no noise give zero slack
     for every coalition, so part (b) fails for every c > 0.

How to run.  python3 paper1a/code/checks/recheck_floor_slack_cold.py [--out DIR] [--quick]
Reads nothing. Writes, when --out is given, DIR/recheck_floor_slack_cold.json with every number printed. Needs numpy.
Seed. Master seed 20261207. Part A and Part D derive one child seed per configuration with numpy's SeedSequence(master)
.spawn, and each child seed's entropy and spawn key are written into the output.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction as Fr

import numpy as np

MASTER_SEED = 20261207


def proper(n):
    return [S for k in range(1, n) for S in itertools.combinations(range(n), k)]


def side(n, s):
    return min(s, n - s)


def part_a(rng, reps=200):
    worst = 0.0
    for _ in range(reps):
        n = int(rng.integers(2, 7))
        T = int(rng.integers(1, 30))
        z = rng.normal(size=(T, n)) * rng.uniform(0.1, 3) + rng.normal(size=(1, n)) + rng.normal(size=(T, 1)) * 2
        ZN = z.sum(1)
        zp, zm = np.maximum(z, 0), np.maximum(-z, 0)
        xstar = np.where((ZN < 0)[:, None], zp, zm)
        for S in proper(n):
            S = list(S)
            v = np.minimum(zp[:, S].sum(1), zm[:, S].sum(1)).sum()
            direct = xstar[:, S].sum() - v
            ZS = z[:, S].sum(1)
            formula = (np.abs(ZS) * (ZS * ZN < 0)).sum()
            worst = max(worst, abs(direct - formula))
    return {"reps": reps, "max_abs_difference": float(worst), "ok": bool(worst < 1e-9)}


class PiecewiseDensity:
    """Density equal to d_j on [u_j, v_j), zero elsewhere; all numbers Fractions."""

    def __init__(self, pieces):
        self.pieces = pieces
        assert sum(d * (v - u) for u, v, d in pieces) == 1

    def moment(self, lo, hi, c, power):
        """int_lo^hi |a - c|^power f(a) da, where c is lo or hi (so a - c keeps one sign on [lo, hi])."""
        tot = Fr(0)
        for u, v, d in self.pieces:
            a, b = max(u, lo), min(v, hi)
            if a < b:
                tot += d * abs((b - c) ** (power + 1) - (a - c) ** (power + 1)) / (power + 1)
        return tot


def part_b():
    out = []
    configs = []
    for n in (2, 3, 4, 5, 6):
        configs.append(dict(n=n, types="equal 0", b=[Fr(0)] * n, h=[Fr(2)] * n, bmax=Fr(1, 2), af=Fr(9), q=Fr(1)))
        configs.append(dict(n=n, types="all at +b_max", b=[Fr(1, 2)] * n, h=[Fr(2)] * n, bmax=Fr(1, 2),
                            af=Fr(17, 2) + Fr(1, 2), q=Fr(1, 5)))
        if n <= 5:
            hs = [Fr(2)] * (n // 2) + [Fr(3)] * (n - n // 2)
            bs = [Fr(1, 2) if i % 2 == 0 else -Fr(1, 2) for i in range(n)]
            configs.append(dict(n=n, types="alternating +-b_max, unequal variances", b=bs, h=hs, bmax=Fr(1, 2),
                                af=Fr(1, 2) + Fr(51, 4), q=Fr(1, 5)))
    for cf in configs:
        n, b, h, bmax, af, q = cf["n"], cf["b"], cf["h"], cf["bmax"], cf["af"], cf["q"]
        sig2 = [hi * hi / 4 for hi in h]
        s0, s1 = min(sig2), max(sig2)
        K, C4 = Fr(4), Fr(9)
        assert all(Fr(h_i ** 4) / 4 <= 4 * (hh) ** 2 for h_i, hh in zip(h, sig2))
        b5 = (af - bmax) ** 2 >= 8 * s1 * C4 and af - bmax > 0
        f0 = q / (2 * af)
        far = Fr(1000)
        width = (1 - q) / f0 if q < 1 else Fr(0)
        pieces = [(-af, af, f0)] + ([(far, far + width, f0)] if q < 1 else [])
        dens = PiecewiseDensity(pieces)
        f1 = f0
        vals = [(-1, Fr(1, 8)), (0, Fr(3, 4)), (1, Fr(1, 8))]
        rows = []
        all_ok = True
        for S in proper(n):
            s = len(S)
            notS = [i for i in range(n) if i not in S]
            mu1 = m2 = ED2 = ED4 = PGc = ED2G = Fr(0)
            for combo in itertools.product(vals, repeat=n):
                pr = Fr(1)
                eps = []
                for i, (sg, pp) in enumerate(combo):
                    pr *= pp
                    eps.append(sg * h[i])
                aS = -sum(b[i] + eps[i] for i in S) / s
                aN = -sum(b[i] + eps[i] for i in range(n)) / n
                D = aN - aS
                lo, hi = min(aS, aN), max(aS, aN)
                mu1 += pr * s * dens.moment(lo, hi, aS, 1)
                m2 += pr * s * s * dens.moment(lo, hi, aS, 2)
                ED2 += pr * D * D
                ED4 += pr * D ** 4
                inG = (-af <= aS <= af) and (-af <= aN <= af)
                if not inG:
                    PGc += pr
                else:
                    ED2G += pr * D * D
            sd = side(n, s)
            Db = sum(b[i] for i in S) / s - sum(b) / n
            checks = {
                "lem_distance_var": ED2 >= s0 * Fr(n - s, n * s) + Db * Db,
                "lem_distance_4th": ED4 <= C4 * ED2 * ED2,
                "lem_distance_Gc": PGc <= 2 * s1 / (af - bmax) ** 2,
                "step1_PGc": PGc <= 1 / (4 * C4),
                "step1_ED2G": ED2G >= ED2 / 2,
                "step1_mu1": mu1 >= Fr(1, 4) * f0 * s0 * Fr(n - s, n),
                "step1_side": mu1 >= Fr(1, 4) * f0 * s0 * Fr(sd, n),
                "step2_mu2": float(m2) <= float(Fr(1, 3) * f1 * s * s) * float(C4) ** 0.75 * float(ED2) ** 1.5 + 1e-12,
            }
            all_ok &= all(checks.values())
            rows.append(dict(S=list(S), mu1_over_bound=float(mu1 / (Fr(1, 4) * f0 * s0 * Fr(sd, n))),
                             mu2_over_U=float(m2) / (float(Fr(1, 3) * f1 * s * s) * 9 ** 0.75 * float(ED2) ** 1.5),
                             **{k: bool(v) for k, v in checks.items()}))
        out.append(dict(n=n, types=cf["types"], q_central_mass=str(q), a_f=str(af), b_max=str(bmax),
                        sigma0_sq=str(s0), sigma1_sq=str(s1), B5_holds=bool(b5),
                        min_mu1_over_side_bound=min(r["mu1_over_bound"] for r in rows),
                        max_mu2_over_U=max(r["mu2_over_U"] for r in rows), all_checks_hold=bool(all_ok)))
    return out


def part_c():
    res = {}
    ok1 = all(n - s >= side(n, s) and n * (n - s) >= s * side(n, s)
              for n in range(2, 3001) for s in range(1, n))
    res["side_inequalities_n_le_3000"] = ok1
    worst = 0.0
    for n in list(range(2, 2001)) + [10 ** 4, 10 ** 5]:
        ks = np.arange(1, n // 2 + 1)
        worst = max(worst, float(np.max(np.sqrt(ks) * np.log(math.e * n / ks)) / math.sqrt(n)))
    res["max_sqrtk_ln_en_over_k_over_sqrtn"] = worst
    res["below_1.22"] = worst < 1.22
    worst_ratio = 0.0
    for n in [2, 3, 4, 5, 8, 13, 50, 200, 1000, 5000]:
        for delta in [0.999, 0.5, 0.1, 1e-3, 1e-9]:
            a = 2.5 * math.sqrt(n) + math.log(4 * n / delta)
            tot = 0.0
            for k in range(1, n // 2 + 1):
                cnt = math.comb(n, k) * (1 if 2 * k == n else 2)
                tot += math.exp(math.log(cnt) - a * math.sqrt(k))
            worst_ratio = max(worst_ratio, tot / (delta / 4))
    res["max_union_sum_over_delta_quarter"] = worst_ratio
    res["union_ok"] = worst_ratio <= 1.0
    return res


def noise(rng, kind, shape, sig):
    if kind == "gauss":
        e = rng.standard_normal(shape)
    elif kind == "laplace":
        e = rng.laplace(size=shape) / math.sqrt(2.0)
    elif kind == "t5":
        e = rng.standard_t(5, size=shape) / math.sqrt(5 / 3)
    return e * sig[None, :]


MU4 = {"gauss": 3.0, "laplace": 6.0, "t5": 9.0}


def setup(n, kind, types, var, shock, bmax=0.5):
    sig = np.ones(n) if var == "equal" else np.where(np.arange(n) % 2 == 0, 1.0, 2.0)
    s0, s1 = sig.min(), sig.max()
    C4 = (1 + math.sqrt(max(MU4[kind], 3.0))) ** 2
    af = bmax + 2 * s1 * math.sqrt(2 * C4) * 1.0000001
    q = 1.0 if shock == "uniform" else 0.2
    f0 = q / (2 * af)
    f1 = f0
    if types == "equal":
        b = np.zeros(n)
    elif types == "all +b_max":
        b = np.full(n, bmax)
    else:
        b = np.where(np.arange(n) % 2 == 0, bmax, -bmax)
    c = f0 * s0 ** 2 / 8
    c6 = 3 * f0 ** 2 / (16 * f1 * C4 ** 0.75) * s0 / 8
    return dict(sig=sig, af=af, q=q, f0=f0, b=b, c=c, c6=c6)


def draw_shock(rng, T, af, q):
    a = rng.uniform(-af, af, size=T)
    if q < 1:
        far = rng.random(T) >= q
        width = 2 * af * (1 - q) / q
        a[far] = 1000.0 + rng.uniform(0, width, size=far.sum())
    return a


def min_ratio(rng, n, T, P, kind, chunk=50000):
    subsets = proper(n)
    M = np.zeros((n, len(subsets)))
    for j, S in enumerate(subsets):
        M[list(S), j] = 1.0
    sides = np.array([side(n, len(S)) for S in subsets], float)
    iota = np.zeros(len(subsets))
    done = 0
    while done < T:
        m = min(chunk, T - done)
        a = draw_shock(rng, m, P["af"], P["q"])
        z = a[:, None] + P["b"][None, :] + noise(rng, kind, (m, n), P["sig"])
        ZN = z.sum(1)
        ZS = z @ M
        iota += (np.abs(ZS) * (ZS * ZN[:, None] < 0)).sum(0)
        done += m
    ratio = iota / (P["c"] * T * sides / n)
    return float(ratio.min())


def part_d(seq, quick):
    out = []
    ns = (2, 3, 4, 6, 8) if quick else (2, 3, 4, 6, 8, 10)
    reps = 3 if quick else 10
    combos = [("gauss", "equal", "equal", "uniform"), ("t5", "equal", "equal", "mixture"),
              ("laplace", "all +b_max", "unequal", "mixture"), ("gauss", "alternating", "unequal", "uniform")]
    children = seq.spawn(len(ns) * len(combos))
    idx = 0
    for n in ns:
        for kind, types, var, shock in combos:
            child = children[idx]
            idx += 1
            rng = np.random.default_rng(child)
            P = setup(n, kind, types, var, shock)
            delta = 0.5
            Tstar = math.ceil(n * (2.5 * math.sqrt(n) + math.log(4 * n / delta)) / P["c6"])
            row = dict(n=n, noise=kind, types=types, variances=var, shock=shock, delta=delta, c=P["c"],
                       c6=P["c6"], T_star=Tstar, seed_entropy=str(child.entropy), spawn_key=list(child.spawn_key))
            if Tstar * (2 ** n) > (8e9 if not quick else 1e9):
                Tstar_run = None
            else:
                Tstar_run = Tstar
            rs = []
            if Tstar_run is not None:
                for _ in range(reps):
                    rs.append(min_ratio(rng, n, Tstar_run, P, kind))
            row["reps_at_T_star"] = len(rs)
            row["min_over_reps_of_min_ratio_at_T_star"] = min(rs) if rs else None
            row["failures_at_T_star"] = sum(r < 1 for r in rs)
            ctrl = {}
            for div in (10, 100, 1000, 10 ** 4, 10 ** 5):
                T = max(1, Tstar // div)
                rr = [min_ratio(rng, n, T, P, kind) for _ in range(reps)]
                ctrl[str(T)] = dict(min_ratio=min(rr), failures=sum(r < 1 for r in rr), reps=reps)
            row["control_smaller_T"] = ctrl
            out.append(row)
            print("  D", n, kind, types, var, shock, "T*=", Tstar, "min ratio at T*:",
                  row["min_over_reps_of_min_ratio_at_T_star"], "fails:", row["failures_at_T_star"],
                  "| smaller T fails:", {k: v["failures"] for k, v in ctrl.items()}, flush=True)
    return out


def part_e():
    n, T = 2, 1000
    rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED).spawn(1)[0])
    a = rng.uniform(-5, 5, size=T)
    z = np.repeat(a[:, None], n, axis=1)
    ZN = z.sum(1)
    sl = [float((np.abs(z[:, list(S)].sum(1)) * (z[:, list(S)].sum(1) * ZN < 0)).sum()) for S in proper(n)]
    return {"n": n, "T": T, "slacks": sl, "every_slack_zero": all(x == 0 for x in sl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    seq = np.random.SeedSequence(MASTER_SEED)
    sa, sd = seq.spawn(2)
    res = {"master_seed": MASTER_SEED}
    res["A_lem_slack"] = part_a(np.random.default_rng(sa))
    print("A lem:slack from (B1):", res["A_lem_slack"], flush=True)
    res["B_exact_steps_1_2"] = part_b()
    for r in res["B_exact_steps_1_2"]:
        print("B", {k: r[k] for k in ("n", "types", "q_central_mass", "B5_holds", "min_mu1_over_side_bound",
                                       "max_mu2_over_U", "all_checks_hold")}, flush=True)
    res["C_arithmetic"] = part_c()
    print("C", res["C_arithmetic"], flush=True)
    res["D_monte_carlo"] = part_d(sd, args.quick)
    res["E_sigma0_zero"] = part_e()
    print("E", res["E_sigma0_zero"], flush=True)
    ok = (res["A_lem_slack"]["ok"] and all(r["all_checks_hold"] and r["B5_holds"] for r in res["B_exact_steps_1_2"])
          and res["C_arithmetic"]["side_inequalities_n_le_3000"] and res["C_arithmetic"]["below_1.22"]
          and res["C_arithmetic"]["union_ok"]
          and all(r["failures_at_T_star"] == 0 for r in res["D_monte_carlo"]))
    res["no_counterexample_under_the_proof_conditions"] = bool(ok)
    res["seconds"] = round(time.time() - t0, 1)
    print("no counterexample under the proof's conditions:", ok, "| seconds:", res["seconds"])
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "recheck_floor_slack_cold.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
