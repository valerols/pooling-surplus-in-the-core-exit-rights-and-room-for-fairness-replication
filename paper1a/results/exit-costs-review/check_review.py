"""Independent checks of the independent check of Appendix E.7 (exit costs).

    python check_review.py            (numpy and scipy; about a minute)

Written from the statements of E.7 only; it imports nothing from the scripts of the notes or their independent checks.
Every budget is the value of a linear program over all groups (scipy HiGHS), in floating point:
maximize a over (s, a) with s(N) + a u(N) = u(N), s(S) + a u(S) >= u(S) and s(S) + a p(S) >= u(S) for every proper S,
0 <= a <= 1. Here s = (1 - a) r for the anchor r, so this is Definition 1 of the paper made linear.
Checks (each a falsification test of a proved statement, not a proof):
  small two-sided ventures, cost per group (G) and fee per member (M):
    P37a  the floored core is the core without the floor cut to nonnegative splits (via budgets: floored budget equals
          the budget of the game without the floor with costs min{c, v}, Prop. 37(b));
    P37c  floored budget equals the budget of the game with no cost on single members (Prop. 37(c));
    P37d  F(v) <= F_fl <= F (Prop. 37(d));  P37e  same cap;  P38  F_fl <= Z (Prop. 38);
    T16a  F/(2 - F) <= F_fl for form G (Thm. 16(a));  L51c  F = 1 once the fee reaches max_i (x*_i - p_i) (Lemma 51(c));
    P36   the cut bound at the realised needs divide Q = {i: p_i > x*_i} (Prop. 36, second display).
  limit game (h of Lemma gn(a)), n = 3..8, forms G, M and the concave schedule a sqrt(s):
    T12a  LP budget = min over cuts by need (Thm. 12(a));  T15b  floored LP budget = min{Fbar, Zbar} (Thm. 15(b));
    T16b  Fbar/(2 - Fbar) <= Fbar_fl (Thm. 16(b));  T17a  no gap for kbar <= kbar_fl, form G (Thm. 17(a));
    L52   phi_n(s) = s xbar - h(s) = c0 (1 - s/n) kappa_s;  h(n)/n >= beta/(2 sqrt(2 pi)) for n >= tau/beta;
          c0 <= Pibar (1 + tau/(n - 1)) for n - 1 >= tau (Lemma 52(a), (b)).
Master seed 20261117 + 900 (this review); the seed of every venture is written into the output.
"""
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

MASTER = 20262017
OUT = Path(__file__).resolve().parent / "check_review_out.json"
TOL = 1e-7


def groups(n):
    return [S for r in range(1, n) for S in itertools.combinations(range(n), r)]


def budget(n, u, uN, p):
    """Largest share a with an anchor and a mix in the core of the game u (dict on proper groups), u(N) = uN."""
    G = groups(n)
    A, b = [], []
    for S in G:
        row = np.zeros(n + 1)
        row[list(S)] = -1.0
        row[n] = -u[S]
        A.append(row.copy()); b.append(-u[S])
        row2 = np.zeros(n + 1)
        row2[list(S)] = -1.0
        row2[n] = -sum(p[i] for i in S)
        A.append(row2); b.append(-u[S])
    Aeq = [np.r_[np.ones(n), uN]]
    beq = [uN]
    c = np.zeros(n + 1); c[n] = -1.0
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=np.array(Aeq), b_eq=np.array(beq),
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    assert res.status == 0, res.message
    return res.x[n]


def two_sided(rng, n, T):
    z = rng.integers(-3, 4, size=(n, T)).astype(float)
    def val(S):
        zs = z[list(S)]
        return float(np.minimum(np.clip(zs, 0, None).sum(0), np.clip(-zs, 0, None).sum(0)).sum())
    v = {S: val(S) for S in groups(n)}
    V = val(tuple(range(n)))
    x = np.zeros(n)
    for t in range(T):
        sup = np.clip(z[:, t], 0, None); dem = np.clip(-z[:, t], 0, None)
        m = min(sup.sum(), dem.sum())
        if m == 0:
            continue
        if sup.sum() <= dem.sum():
            x += sup
        else:
            x += dem
    return v, V, x


def small_checks(rng, stats, fails, seeds_used):
    for rep in range(60):
        n = int(rng.integers(3, 6)); T = int(rng.integers(1, 4))
        seed = int(rng.integers(0, 2**31)); seeds_used.append(seed)
        r2 = np.random.default_rng(seed)
        v, V, xs = two_sided(r2, n, T)
        if V <= 0:
            continue
        w = r2.uniform(1, 4, size=n)
        p = V * w / w.sum()
        F0 = budget(n, v, V, p)
        if F0 >= 1 - 1e-9:
            continue
        cap_G = max(v[S] - p[list(S)].sum() for S in groups(n))
        kc = max(0.0, float(max(xs - p)))
        uc = {S: v[S] - kc * len(S) for S in groups(n)}
        stats["L51c"] = stats.get("L51c", 0) + 1
        if budget(n, uc, V, p) < 1 - TOL:
            fails.append(dict(check="L51c", seed=seed, k=kc))
        for form in ("G", "M"):
            for frac in (0.1, 0.3, 0.6, 0.9, 1.0):
                if form == "G":
                    k = frac * cap_G
                    c = {S: k for S in groups(n)}
                else:
                    k = frac * max((v[S] - p[list(S)].sum()) / len(S) for S in groups(n))
                    c = {S: k * len(S) for S in groups(n)}
                u = {S: v[S] - c[S] for S in groups(n)}
                ufl = {S: max(v[S] - c[S], 0.0) for S in groups(n)}
                uc0 = {S: (v[S] - c[S]) if len(S) >= 2 else 0.0 for S in groups(n)}
                F = budget(n, u, V, p); Ffl = budget(n, ufl, V, p); Fc0 = budget(n, uc0, V, p)
                Z = min((V - max(v[tuple(sorted(set(range(n)) - set(Q)))] - c[tuple(sorted(set(range(n)) - set(Q)))], 0.0))
                        / p[list(Q)].sum() for Q in groups(n))
                stats["small_pairs"] += 1
                def chk(name, ok):
                    stats.setdefault(name, 0); stats[name] += 1
                    if not ok:
                        fails.append(dict(check=name, seed=seed, form=form, frac=frac, F=F, Ffl=Ffl, Fc0=Fc0, Z=Z, F0=F0))
                chk("P37c", abs(Ffl - Fc0) <= TOL)
                chk("P37d", F0 <= Ffl + TOL and Ffl <= F + TOL)
                chk("P37e", (Ffl >= 1 - TOL) == (F >= 1 - TOL))
                chk("P38", Ffl <= Z + TOL)
                if form == "G":
                    chk("T16a", Ffl >= F / (2 - F) - TOL)
                    stats["max_gap_G"] = max(stats.get("max_gap_G", 0.0), F - Ffl)
                else:
                    if k >= max(xs - p) - 1e-12:
                        chk("L51c", F >= 1 - TOL)
                Q = tuple(i for i in range(n) if p[i] > xs[i] + 1e-12)
                if 0 < len(Q) < n:
                    Qc = tuple(sorted(set(range(n)) - set(Q)))
                    L = float(np.abs(p - xs).sum())
                    EQ = V - v[Q] - v[Qc]
                    bound = 2 * (EQ + c[Q] + c[Qc]) / (L + 2 * c[Q])
                    chk("P36", F <= bound + TOL)
                ucp = {S: v[S] - min(c[S], v[S]) for S in groups(n)}
                chk("P37b", abs(budget(n, ucp, V, p) - Ffl) <= TOL)


def hfun(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)


def limit_checks(stats, fails):
    for tau in (1 / 16, 1.0, 4.0):
        beta = math.sqrt(1 + tau) - 1
        c0 = tau / (2 * math.sqrt(2 * math.pi))
        for n in range(3, 9):
            h = [hfun(s, tau) for s in range(n + 1)]
            xbar = h[n] / n
            for s in range(1, n):
                kap = 2 / (math.sqrt(1 + tau / s) + math.sqrt(1 + tau / n))
                stats["L52a_phi"] = stats.get("L52a_phi", 0) + 1
                if abs((s * xbar - h[s]) - c0 * (1 - s / n) * kap) > 1e-12:
                    fails.append(dict(check="L52a_phi", n=n, s=s, tau=tau))
            Pibar = (n - 1) * h[n] - n * h[n - 1]
            if n - 1 >= tau:
                stats["L52a_c0"] = stats.get("L52a_c0", 0) + 1
                if c0 > Pibar * (1 + tau / (n - 1)) + 1e-12:
                    fails.append(dict(check="L52a_c0", n=n, tau=tau))
            if n >= tau / beta:
                stats["L52b"] = stats.get("L52b", 0) + 1
                if xbar < beta / (2 * math.sqrt(2 * math.pi)) - 1e-12:
                    fails.append(dict(check="L52b", n=n, tau=tau))
            for prof in ("one8", "quarter10", "half2", "ladder"):
                if prof == "one8":
                    w = np.array([8.0] + [1.0] * (n - 1))
                elif prof == "quarter10":
                    w = np.array([10.0] * max(1, n // 4) + [1.0] * (n - max(1, n // 4)))
                elif prof == "half2":
                    w = np.array([2.0] * (n // 2) + [1.0] * (n - n // 2))
                else:
                    w = np.arange(1, n + 1, dtype=float)
                w = np.sort(w)[::-1]
                pbar = h[n] * w / w.sum()
                P = np.r_[0, np.cumsum(pbar)]
                d = pbar - xbar
                Lbar = float(np.abs(d).sum())
                om = w.max() / w.mean()
                kfl = (Lbar / 2 - om * c0) / (om - 1)
                capG = max(h[s] - (h[n] - P[n - s]) for s in range(1, n))
                if capG <= 0:
                    stats["limit_skipped_stable_target"] = stats.get("limit_skipped_stable_target", 0) + 1
                    continue
                for form in ("G", "M", "S"):
                    for frac in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25):
                        kb = frac * capG if form != "M" else frac * capG / max(1, n // 2)
                        gam = np.zeros(n + 1)
                        for s in range(1, n):
                            gam[s] = kb if form == "G" else (kb * s if form == "M" else kb * math.sqrt(s))
                        u = {S: h[len(S)] - gam[len(S)] for S in groups(n)}
                        ufl = {S: max(h[len(S)] - gam[len(S)], 0.0) for S in groups(n)}
                        Flp = budget(n, u, h[n], pbar); Ffllp = budget(n, ufl, h[n], pbar)
                        Ebar = lambda t: h[n] - h[t] - h[n - t]
                        Dbar = lambda t: P[t] - h[t]
                        Rs = [(Ebar(t) + gam[t] + gam[n - t]) / (Dbar(t) + gam[t]) for t in range(1, n)]
                        Fform = min(1.0, min(Rs))
                        zeta = [(h[n] - max(h[n - t] - gam[n - t], 0.0)) / P[t] for t in range(1, n)]
                        Zbar = min(zeta)
                        stats["limit_cells"] = stats.get("limit_cells", 0) + 1
                        for name, ok in (("T12a", abs(Flp - Fform) <= 1e-7),
                                         ("T15b", abs(Ffllp - min(Fform, Zbar)) <= 1e-7),
                                         ("T16b", Ffllp >= Flp / (2 - Flp) - 1e-7 and Ffllp <= Flp + 1e-7)):
                            stats[name] = stats.get(name, 0) + 1
                            if not ok:
                                fails.append(dict(check=name, n=n, tau=tau, prof=prof, form=form, frac=frac,
                                                  Flp=Flp, Fform=Fform, Ffllp=Ffllp, Zbar=Zbar))
                        if Ffllp < Flp - 1e-7:
                            stats["limit_floor_binds"] = stats.get("limit_floor_binds", 0) + 1
                        if form == "G" and 0 <= kb <= kfl:
                            stats["T17a"] = stats.get("T17a", 0) + 1
                            if abs(Ffllp - Flp) > 1e-7:
                                fails.append(dict(check="T17a", n=n, tau=tau, prof=prof, frac=frac))


def main():
    t0 = time.time()
    rng = np.random.default_rng(MASTER)
    stats = {"small_pairs": 0}
    fails = []
    seeds = []
    small_checks(rng, stats, fails, seeds)
    limit_checks(stats, fails)
    out = dict(master_seed=MASTER, venture_seeds=seeds, stats=stats, failures=fails,
               runtime_s=round(time.time() - t0, 1), tolerance=TOL)
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(stats=stats, n_failures=len(fails), runtime_s=out["runtime_s"]), indent=1))
    if fails:
        print(json.dumps(fails[:10], indent=1))


if __name__ == "__main__":
    main()
