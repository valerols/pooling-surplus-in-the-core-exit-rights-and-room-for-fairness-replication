"""check_general.py: numerical checks of a working note.

The checks look for errors in the note's statements; the mathematics decides (working rules). Nothing here is cited
as a proof. Master seed MASTER = 20261123; every draw uses numpy.random.default_rng([MASTER, part, ...]) and each
output record carries its own seed list.

Model of the checks (a market with K price systems in valuation coordinates, v(S) = min_k q_k(S)):
    q_ik = A_k + b_ik + e_ik,   A_k = base + G_k,   G_k i.i.d. with a density on [-1, 1],
    e_ik i.i.d. uniform on [-h, h], b_ik fixed types (zero in the one-type model).
Laws of G: "uniform" on [-1, 1], and "beta" (2 Beta(2, 3) - 1).

Parts:
  identities  exact integer games (K = 2, 3, 4; n <= 7): slack formula, pair bound (Lemma 1), the sandwich
              Y~ <= iota <= Y^, the double-tie condition whenever iota > Y~ (Lemma 6), Pi = sum_i iota(N minus i)
              and the formula of Lemma 2 (lem:vertex).
  pilimit     estimated E Pi_t against the limit c0 of Proposition C (K = 3 and K = 2, both laws, with and without
              types), and against the count that ignores the top-two restriction (which the check must reject).
  slack       estimated E iota_t(S) / (c0 (1 - s/n)) for coalitions of several sizes (Proposition I).
  budget      exact budgets F by linear program over all coalitions for n = 6 to 12 and T = theta n^(3/2):
              F <= 2 Pi / L (Theorem 4 (thm:pivot)), F >= alpha-bar(x*) (Theorem 5 (thm:band)), the cut constant of x* (Theorem A),
              F L / (2 Pi) and n F MAD against 2 c0 / (vbar MAD) (Theorem D).
Usage: python3 check_general.py <part|all> <output folder> [--quick]
"""
import itertools
import json
import platform
import sys
import time
from fractions import Fraction

import numpy as np
import scipy
from scipy.optimize import linprog

VERSION = "1.0"
MASTER = 20261123
PARTS = {"identities": 1, "pilimit": 2, "slack": 3, "budget": 4}


def draw_G(rng, law, size):
    if law == "uniform":
        return rng.uniform(-1.0, 1.0, size)
    if law == "beta":
        return 2.0 * rng.beta(2.0, 3.0, size) - 1.0
    raise ValueError(law)


def g_density(law, x):
    x = np.asarray(x, float)
    if law == "uniform":
        return np.where(np.abs(x) <= 1, 0.5, 0.0)
    u = (x + 1) / 2
    return np.where((u >= 0) & (u <= 1), 12 * u * (1 - u) ** 2 / 2, 0.0)


def g_sf(law, x):
    """P(G > x)."""
    x = np.clip(np.asarray(x, float), -1, 1)
    if law == "uniform":
        return (1 - x) / 2
    u = (x + 1) / 2
    cdf = 6 * u ** 2 - 8 * u ** 3 + 3 * u ** 4
    return 1 - cdf


def tie_densities(law, K, shift=None, m=200001):
    """f_jk for i.i.d. coordinates G_k and type means shift (K,): the density of ties A_j + c_j = A_k + c_k among
    states where every other A_l + c_l is larger. Two quadratures (trapezoid on m and on (m+1)/2 points).
    Returns {(j,k): (value, coarse value)} and the same for the density of ties without the restriction."""
    shift = np.zeros(K) if shift is None else np.asarray(shift, float)
    out, full = {}, {}
    for j, k in itertools.combinations(range(K), 2):
        vals = []
        fulls = []
        for mm in (m, (m + 1) // 2):
            x = np.linspace(-1.5, 1.5, mm)
            w = g_density(law, x - shift[j]) * g_density(law, x - shift[k])
            fulls.append(np.trapezoid(w, x))
            for l in range(K):
                if l not in (j, k):
                    w = w * g_sf(law, x - shift[l])
            vals.append(np.trapezoid(w, x))
        out[(j, k)] = tuple(vals)
        full[(j, k)] = tuple(fulls)
    return out, full


def min_mean(law, K, m=400001):
    """E min_k G_k for i.i.d. coordinates, by quadrature of the survival function."""
    x = np.linspace(-1, 1, m)
    return -1.0 + np.trapezoid(g_sf(law, x) ** K, x)


def pivotal_surplus(q):
    Y = q.sum(axis=1)
    ks = Y.argmin(axis=1)
    B = q.shape[0]
    qs = q[np.arange(B), :, ks]
    Ys = Y[np.arange(B), ks]
    d = (q - qs[:, :, None]) - (Y - Ys[:, None])[:, None, :]
    return np.clip(d.max(axis=2), 0, None).sum(axis=1)


def slack_of(q, S):
    """iota(S) = q_k*(S) - min_k q_k(S) for the coalition of the first S members."""
    Y = q.sum(axis=1)
    ks = Y.argmin(axis=1)
    qS = q[:, :S, :].sum(axis=1)
    B = q.shape[0]
    return qS[np.arange(B), ks] - qS.min(axis=1)


def draw_market(rng, law, B, n, K, h, base, types=None):
    A = base + draw_G(rng, law, (B, 1, K))
    e = rng.uniform(-h, h, (B, n, K))
    q = A + e
    if types is not None:
        q = q + types[None, :, :]
    return q


def part_identities(quick):
    """Exact integer games. Every inequality is checked in exact integer arithmetic."""
    seed = [MASTER, PARTS["identities"]]
    rng = np.random.default_rng(seed)
    n_games = 300 if quick else 3000
    counts = dict(games=0, skipped_ties=0, coalitions=0, pair_bound_fail=0, lower_fail=0, upper_fail=0,
                  excess_cases=0, excess_condition_fail=0, pi_sum_fail=0, vertex_formula_fail=0, core_fail=0,
                  strict_excess_K2=0)
    for g in range(n_games):
        K = int(rng.integers(2, 5))
        n = int(rng.integers(3, 8))
        q = rng.integers(0, 13, size=(n, K))
        Y = q.sum(axis=0)
        if len(set(Y.tolist())) < K:
            counts["skipped_ties"] += 1
            continue
        counts["games"] += 1
        ks = int(Y.argmin())
        V = int(Y.min())
        order = np.argsort(Y)
        top2 = (int(order[0]), int(order[1]))
        xs = q[:, ks]
        pairs = list(itertools.combinations(range(K), 2))
        v_of = {}
        for mask in range(1, 2 ** n - 1):
            mem = [i for i in range(n) if mask >> i & 1]
            qS = q[mem].sum(axis=0)
            vS = int(qS.min())
            v_of[mask] = vS
            iota = int(xs[mem].sum()) - vS
            counts["coalitions"] += 1
            if iota < 0:
                counts["core_fail"] += 1
            if iota != max(int(qS[ks] - qS[k]) for k in range(K)):
                counts["lower_fail"] += 1
            ylow, yup = 0, 0
            for (j, k) in pairs:
                DS, DN = int(qS[k] - qS[j]), int(Y[k] - Y[j])
                opp = DS * DN < 0
                if ks in (j, k) and opp and iota < abs(DS):
                    counts["pair_bound_fail"] += 1
                if opp:
                    yup += abs(DS)
                    if set((j, k)) == set(top2):
                        ylow += abs(DS)
            if ylow > iota:
                counts["lower_fail"] += 1
            if iota > yup:
                counts["upper_fail"] += 1
            if iota > ylow:
                counts["excess_cases"] += 1
                if K == 2:
                    counts["strict_excess_K2"] += 1
                ok = False
                for k in range(K):
                    if k != ks and int(qS[ks] - qS[k]) == iota and iota > 0:
                        for l in range(K):
                            if l not in (ks, k) and 0 <= int(Y[l] - Y[ks]) <= int(Y[k] - Y[ks]):
                                ok = True
                if not ok:
                    counts["excess_condition_fail"] += 1
        full = 2 ** n - 1
        Pi_M = sum((V - v_of[full ^ (1 << i)]) - int(xs[i]) for i in range(n))
        Pi_vertex = sum(max(0, max(int((q[i, k] - q[i, ks]) - (Y[k] - Y[ks])) for k in range(K))) for i in range(n))
        if Pi_M != Pi_vertex:
            counts["vertex_formula_fail"] += 1
        Pi_iota = sum(int(xs.sum() - xs[i]) - v_of[full ^ (1 << i)] for i in range(n))
        if Pi_iota != Pi_M:
            counts["pi_sum_fail"] += 1
    return dict(part="identities", seed=seed, planned_games=n_games, **counts)


def part_pilimit(quick):
    """E Pi_t against c0 = (1/2) sum_{j<k} f_jk (sigma_jk^2 + s_b,jk^2)."""
    out = []
    h, base = 0.5, 2.5
    ns = [5, 10, 20, 40, 80, 160]
    Mtot = 200_000 if quick else 2_000_000
    cells = [("uniform", 3, False), ("beta", 3, False), ("uniform", 3, True), ("uniform", 2, False),
             ("beta", 4, False)]
    for ci, (law, K, with_types) in enumerate(cells):
        for n in ns:
            seed = [MASTER, PARTS["pilimit"], ci, n]
            rng = np.random.default_rng(seed)
            types = None
            s_b = {pk: 0.0 for pk in itertools.combinations(range(K), 2)}
            shift = np.zeros(K)
            if with_types:
                tb = np.random.default_rng([MASTER, PARTS["pilimit"], ci, n, 99]).uniform(-0.4, 0.4, (n, K))
                types = tb - tb.mean(axis=0)
                for (j, k) in s_b:
                    d = types[:, k] - types[:, j]
                    s_b[(j, k)] = float(np.mean(d ** 2))
            f, ffull = tie_densities(law, K, shift)
            sig2 = 2 * h * h / 3
            c0 = 0.5 * sum(f[pk][0] * (sig2 + s_b[pk]) for pk in f)
            c0_coarse = 0.5 * sum(f[pk][1] * (sig2 + s_b[pk]) for pk in f)
            c_naive = 0.5 * sum(ffull[pk][0] * (sig2 + s_b[pk]) for pk in f)
            B = max(1, min(Mtot, 2_000_000 // (n * K)))
            done, s1, s2 = 0, 0.0, 0.0
            while done < Mtot:
                b = min(B, Mtot - done)
                P = pivotal_surplus(draw_market(rng, law, b, n, K, h, base, types))
                s1 += P.sum()
                s2 += (P ** 2).sum()
                done += b
            mean = s1 / Mtot
            var = s2 / Mtot - mean ** 2
            se = (var / Mtot) ** 0.5
            out.append(dict(part="pilimit", seed=seed, law=law, K=K, types=with_types, n=n, markets=Mtot,
                            mean_Pi=mean, se=se, var_Pi_over_n=var / n, c0=c0, c0_coarse_quadrature=c0_coarse,
                            c0_without_top_two=c_naive, ratio=mean / c0, ratio_se=se / c0,
                            z_against_c0=(mean - c0) / se, z_against_naive=(mean - c_naive) / se))
            print(json.dumps(out[-1]), flush=True)
    return out


def part_slack(quick):
    """E iota_t(S) / (c0 q), q = 1 - s/n, one type."""
    out = []
    h, base = 0.5, 2.5
    Mtot = 200_000 if quick else 1_000_000
    for ci, (law, K) in enumerate([("uniform", 3), ("beta", 3)]):
        f, _ = tie_densities(law, K)
        c0 = 0.5 * sum(v[0] for v in f.values()) * (2 * h * h / 3)
        for n in (16, 64):
            for s in sorted(set([1, 2, n // 8, n // 4, n // 2, 3 * n // 4, n - 2, n - 1])):
                seed = [MASTER, PARTS["slack"], ci, n, s]
                rng = np.random.default_rng(seed)
                B = max(1, min(Mtot, 2_000_000 // (n * K)))
                done, s1, s2 = 0, 0.0, 0.0
                while done < Mtot:
                    b = min(B, Mtot - done)
                    Yv = slack_of(draw_market(rng, law, b, n, K, h, base), s)
                    s1 += Yv.sum()
                    s2 += (Yv ** 2).sum()
                    done += b
                mean = s1 / Mtot
                se = ((s2 / Mtot - mean ** 2) / Mtot) ** 0.5
                qq = 1 - s / n
                out.append(dict(part="slack", seed=seed, law=law, K=K, n=n, s=s, markets=Mtot, mean_iota=mean, se=se,
                                c0q=c0 * qq, ratio=mean / (c0 * qq), ratio_se=se / (c0 * qq),
                                second_moment_over_s12q32=(s2 / Mtot) / (s ** 0.5 * qq ** 1.5)))
                print(json.dumps(out[-1]), flush=True)
    return out


def budget_lp(v, p, n):
    """F = max alpha with y(S) + alpha v(S) >= v(S), y(S) + alpha p(S) >= v(S) for proper S, y(N) + alpha V = V,
    over all 2^n - 2 proper coalitions (y = (1 - alpha) r). Returns F and the solver status."""
    full = 2 ** n - 1
    masks = np.arange(1, full)
    Mem = ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    vS = v[masks]
    pS = Mem @ p
    A_ub = np.vstack([np.hstack([-Mem, -vS[:, None]]), np.hstack([-Mem, -pS[:, None]])])
    b_ub = np.concatenate([-vS, -vS])
    A_eq = np.hstack([np.ones((1, n)), [[v[full]]]])
    b_eq = [v[full]]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(None, None)] * n + [(0, 1)],
                  method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    return (float(res.x[-1]) if res.status == 0 else float("nan")), int(res.status)


def part_budget(quick):
    out = []
    h, base = 0.5, 2.5
    cells = []
    for (law, K) in [("uniform", 3), ("uniform", 2), ("beta", 3)]:
        for n in ([6, 8] if quick else [6, 8, 10, 12]):
            for theta in ([20] if quick else [25, 100, 400]):
                cells.append((law, K, n, theta))
    reps = 4 if quick else 12
    for ci, (law, K, n, theta) in enumerate(cells):
        f, _ = tie_densities(law, K)
        sig2 = 2 * h * h / 3
        c0 = 0.5 * sum(v[0] for v in f.values()) * sig2
        vbar = base + min_mean(law, K)
        T = int(round(theta * n ** 1.5))
        w = np.where(np.arange(n) % 2 == 0, 1.0, 2.0)
        W = w.sum()
        mad = float(np.abs(w / W - 1 / n).sum())
        full = 2 ** n - 1
        masks = np.arange(0, full + 1)
        Mem = ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        side = np.minimum(Mem.sum(1), n - Mem.sum(1))
        for r in range(reps):
            seed = [MASTER, PARTS["budget"], ci, r]
            rng = np.random.default_rng(seed)
            v = np.zeros(full + 1)
            xs = np.zeros(n)
            done = 0
            while done < T:
                b = min(200, T - done)
                q = draw_market(rng, law, b, n, K, h, base)
                Y = q.sum(axis=1)
                ks = Y.argmin(axis=1)
                xs += q[np.arange(b), :, ks].sum(axis=0)
                qS = np.einsum("sn,bnk->bsk", Mem, q)
                v += qS.min(axis=2).sum(axis=0)
                done += b
            V = v[full]
            p = V * w / W
            F, status = budget_lp(v, p, n)
            M = V - v[full ^ (1 << np.arange(n))]
            Pi = float((M - xs).sum())
            L = float(np.abs(p - xs).sum())
            iota = Mem @ xs - v
            prop = (masks > 0) & (masks < full)
            gap = Mem @ (xs - p)
            pos = prop & (gap > 1e-9)
            abar = min(1.0, float((iota[pos] / gap[pos]).min())) if pos.any() else 1.0
            rho = float((iota[pos] / side[pos]).min()) if pos.any() else float("inf")
            rho1 = float((iota[prop] / (n - Mem[prop].sum(1))).min())
            out.append(dict(part="budget", seed=seed, law=law, K=K, n=n, theta=theta, T=T, rep=r, lp_status=status,
                            F=F, Pi=Pi, L=L, V=V, mad=mad, FL_over_2Pi=F * L / (2 * Pi) if Pi > 0 else None,
                            nF_mad=n * F * mad, limit_2c0_over_vbar=2 * c0 / vbar,
                            Pi_over_T=Pi / T, c0=c0, V_over_nT=V / (n * T), vbar=vbar,
                            alpha_bar_xstar=abar, cut_constant_n_over_T=rho * n / T, rho1_n_over_T=rho1 * n / T,
                            min_slack=float(iota[prop].min()),
                            pivot_bound_violated=bool(F * L > 2 * Pi * (1 + 1e-7) + 1e-7),
                            band_violated=bool(F < abar - 1e-7)))
            print(json.dumps(out[-1]), flush=True)
    return out


def main():
    part = sys.argv[1]
    folder = sys.argv[2]
    quick = "--quick" in sys.argv
    run = dict(script="check_general.py", version=VERSION, command=" ".join(sys.argv), master_seed=MASTER,
               seed_rule="numpy.random.default_rng([MASTER, part, ...]); each record carries its seed list",
               quick=quick, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               solver="scipy.optimize.linprog, method highs, feasibility tolerances 1e-10 (budget part only)")
    t0 = time.time()
    todo = list(PARTS) if part == "all" else [part]
    for name in todo:
        t1 = time.time()
        res = globals()["part_" + name](quick)
        rec = dict(run=dict(run, part=name, seconds=round(time.time() - t1, 1),
                            ended=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), records=res)
        suffix = "_quick" if quick else ""
        with open(f"{folder}/general_{name}{suffix}.json", "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
            fh.write("\n")
        print(f"part {name}: {time.time() - t1:.1f} s", flush=True)
    print(f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
