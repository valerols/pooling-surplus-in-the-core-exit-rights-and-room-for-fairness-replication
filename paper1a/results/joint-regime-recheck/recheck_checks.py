"""Independent checks of the independent check of a working note.

Written by the independent checker from the note's statements only. It imports nothing from the note's scripts.

Master seed 20261171. Every random draw uses numpy.random.default_rng([MASTER, part, case]) and the seed list is
written into the output records.

Parts
  A  Proposition 4 on games of my own: random real-valued games with a nonempty core (not two-sided, values of
     both signs), games with a one-point core, arbitrary splits x with x(N) = v(N) (inside or outside the core),
     random targets p >= 0, and two-sided ventures of the model with the market split. Every nonempty proper Q.
  B  Minimal balanced collections for n = 3, 4, 5 by enumeration (independence test), and Lemmas E and F at tied
     games: which collections bind, F0 against the budget, the count of the family.
  C  Lemma G(b) and the inequality of Proposition 6 on random cost functions.
  E  Proposition 4 with M_Q read as a cover (>=) minimum instead of a fractional partition, and a Monte Carlo
     check of the exact bound E f_1(A)^2 <= 2 phi_U(0) E[V+^3]/(3(1 - a/n)) used in the recheck's repair of Section 8.
  F  The closed form F-hat for the heavy class in model ventures at small T (n = 3, 4, 5, T = 5, 20, 100).
  D  Theorem 2: F against F-hat in model ventures at n = 4, 5, 6 (budget by linear program over all groups), and
     Theorem 2(a) near tied points.
Truth source: linear programs (HiGHS through SciPy) over all groups, cross-checked against the duality formula over
the enumerated minimal balanced collections for n <= 5.
"""
import itertools, json, sys, time
import numpy as np
from scipy.optimize import linprog

MASTER = 20261171
TOL = 1e-9
OUT = {}


def groups(n):
    return [S for r in range(1, n) for S in itertools.combinations(range(n), r)]


def budget_lp(n, v, p):
    """Largest alpha in [0,1] with r in core and (1-alpha) r + alpha p in core. v: dict over tuples incl. N.
    Variables a = (1-alpha) r (n of them) and alpha. Returns None if infeasible (empty core)."""
    N = tuple(range(n))
    A_ub, b_ub = [], []
    for S in groups(n):
        row = np.zeros(n + 1)
        row[list(S)] = -1.0
        r1 = row.copy(); r1[n] = -v[S]          # a(S) + alpha v(S) >= v(S)
        A_ub.append(r1); b_ub.append(-v[S])
        r2 = row.copy(); r2[n] = -sum(p[i] for i in S)   # a(S) + alpha p(S) >= v(S)
        A_ub.append(r2); b_ub.append(-v[S])
    A_eq = [np.r_[np.ones(n), v[N]]]
    b_eq = [v[N]]
    c = np.zeros(n + 1); c[n] = -1
    res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq,
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    if res.status != 0:
        return None
    return res.x[n]


def cover_min(Q, g):
    """M_Q(g): min over fractional partitions of Q (weights on nonempty subsets, each member covered exactly once)."""
    subs = [A for r in range(1, len(Q) + 1) for A in itertools.combinations(Q, r)]
    if len(Q) == 1:
        return g[subs[0]]
    A_eq = np.array([[1.0 if i in A else 0.0 for A in subs] for i in Q])
    res = linprog([g[A] for A in subs], A_eq=A_eq, b_eq=np.ones(len(Q)), bounds=[(0, None)] * len(subs),
                  method="highs")
    assert res.status == 0
    return res.fun


def prop4_terms(n, v, p, x, Q):
    N = tuple(range(n))
    Qp = tuple(i for i in N if i not in Q)
    c = {S: sum(x[i] for i in S) - v[S] for S in groups(n)}
    def comp(A):
        return tuple(i for i in N if i not in A)
    f = lambda A: c[comp(A)]
    subsQ = {A: f(A) for r in range(1, len(Q) + 1) for A in itertools.combinations(Q, r)}
    subsQp = {A: f(A) for r in range(1, len(Qp) + 1) for A in itertools.combinations(Qp, r)}
    MQ = cover_min(Q, subsQ)
    MQp = cover_min(Qp, subsQp)
    dQ = sum(p[i] - x[i] for i in Q)
    return dQ, MQ, MQp


def model_venture(n, T, tau, rng):
    a = rng.standard_normal(T)
    z = a[None, :] + np.sqrt(tau) * rng.standard_normal((n, T))
    v = {}
    for S in groups(n) + [tuple(range(n))]:
        zs = z[list(S)]
        zp = np.clip(zs, 0, None).sum(0); zm = np.clip(-zs, 0, None).sum(0)
        v[S] = float(np.minimum(zp, zm).sum())
    ZN = z.sum(0)
    sig = np.sign(ZN)
    xi = (np.abs(z) - sig[None, :] * z) / 2.0
    x = xi.sum(1)
    return v, x


# ------------------------------------------------------------------ Part A
def part_A():
    rec = {"cases": 0, "pairs": 0, "max_violation": -np.inf, "bad_denominator_pairs": 0,
           "bad_denominator_F_above_ratio": 0, "example_bad_denominator": None, "by_kind": {}}
    kinds = ["random_core", "thin_core", "x_outside_core", "model_market_split"]
    for kind in kinds:
        kr = {"cases": 0, "max_violation": -np.inf, "Fhat_min_equals_F": 0, "bad_den_F_above_formula": 0}
        for n in (3, 4, 5):
            ncase = {3: 120, 4: 80, 5: 40}[n] if kind != "model_market_split" else {3: 30, 4: 30, 5: 20}[n]
            for case in range(ncase):
                seed = [MASTER, 1, kinds.index(kind), n, case]
                rng = np.random.default_rng(seed)
                N = tuple(range(n))
                if kind == "model_market_split":
                    T = int(rng.choice([50, 500, 5000]))
                    v, x = model_venture(n, T, float(rng.choice([1 / 16, 1.0])), rng)
                    w = rng.choice([1.0, 2.0], size=n)
                    if rng.random() < 0.3:
                        w = rng.uniform(0.5, 3, size=n)
                    p = v[N] * w / w.sum()
                else:
                    x0 = rng.normal(0, 1, n)
                    v = {}
                    for S in groups(n):
                        e = 0.0 if rng.random() < 0.25 else rng.exponential(0.7)
                        v[S] = float(sum(x0[i] for i in S) - e)
                    v[N] = float(x0.sum())
                    if kind == "thin_core":
                        for i in N:
                            S = tuple(j for j in N if j != i)
                            v[S] = float(sum(x0[j] for j in S))
                    if kind == "x_outside_core":
                        x = x0 + rng.normal(0, 1.5, n); x += (v[N] - x.sum()) / n
                    else:
                        x = x0.copy()
                    # target p >= 0 with p(N) = v(N): requires v(N) >= 0
                    if v[N] <= 0:
                        shift = -v[N] + rng.exponential(1.0)
                        # add an additive game (keeps the core nonempty, shifts it)
                        add = np.full(n, shift / n)
                        for S in groups(n):
                            v[S] += float(add[list(S)].sum())
                        v[N] += float(add.sum())
                        x = x + add
                    p = rng.dirichlet(np.ones(n) * 0.7) * v[N]
                F = budget_lp(n, v, p)
                assert F is not None, (kind, n, case)
                rec["cases"] += 1; kr["cases"] += 1
                fh_min = 1.0
                for Q in groups(n):
                    dQ, MQ, MQp = prop4_terms(n, v, p, x, Q)
                    viol = F * (dQ + MQp) - (MQp + MQ)
                    scale = 1 + abs(dQ) + abs(MQ) + abs(MQp)
                    rec["pairs"] += 1
                    rec["max_violation"] = max(rec["max_violation"], viol / scale)
                    kr["max_violation"] = max(kr["max_violation"], viol / scale)
                    den = dQ + MQp
                    if den > TOL:
                        fh_min = min(fh_min, (MQp + MQ) / den)
                    else:
                        rec["bad_denominator_pairs"] += 1
                        ratio = (MQp + MQ) / den if abs(den) > TOL else float("nan")
                        if np.isfinite(ratio) and F > min(1.0, ratio) + 1e-9:
                            rec["bad_denominator_F_above_ratio"] += 1
                            kr["bad_den_F_above_formula"] += 1
                            if rec["example_bad_denominator"] is None:
                                rec["example_bad_denominator"] = {"kind": kind, "n": n, "seed": seed, "Q": Q,
                                                                  "F": F, "d(Q)": dQ, "M_Q": MQ, "M_Q'": MQp,
                                                                  "formula": min(1.0, ratio)}
                if abs(fh_min - F) < 1e-7:
                    kr["Fhat_min_equals_F"] += 1
        rec["by_kind"][kind] = kr
    OUT["A"] = rec
    print("Part A", json.dumps(rec, default=str, indent=1))


# ------------------------------------------------------------------ Part B
def min_balanced(n):
    G = groups(n)
    M = np.array([[1.0 if i in S else 0.0 for i in range(n)] for S in G])
    out = []
    for r in range(1, n + 1):
        for idx in itertools.combinations(range(len(G)), r):
            A = M[list(idx)].T  # n x r
            if np.linalg.matrix_rank(A) < r:
                continue
            lam, *_ = np.linalg.lstsq(A, np.ones(n), rcond=None)
            if np.max(np.abs(A @ lam - 1)) > 1e-9 or lam.min() <= 1e-12:
                continue
            out.append(({G[j]: lam[k] for k, j in enumerate(idx)}))
    return out


def part_B():
    rec = {}
    mbc = {n: min_balanced(n) for n in (3, 4, 5)}
    rec["counts"] = {n: len(mbc[n]) for n in mbc}
    print("Minimal balanced collections:", rec["counts"])
    cases = []
    for n in (3, 4, 5):
        N = tuple(range(n))
        for k in range(1, n):
            for variant in range(4):
                seed = [MASTER, 2, n, k, variant]
                rng = np.random.default_rng(seed)
                gamma = float(rng.uniform(0.2, 1.5))
                y0 = rng.uniform(0.5, 3, n)
                if variant < 2:   # two-valued d0
                    hi = gamma * (1 + rng.uniform(0.05, 3))
                    d0 = np.r_[np.full(k, hi), np.zeros(n - k)]
                    lo = -hi * k / (n - k)
                    d0[k:] = lo
                    if lo >= gamma:
                        continue
                else:            # general d0 with exactly k entries above gamma
                    hi = gamma * (1 + rng.uniform(0.05, 3, k))
                    lo = rng.uniform(-2, 0.95, n - k) * gamma
                    d0 = np.r_[hi, lo]
                    d0[k:] -= (d0.sum()) / (n - k)
                    if np.any(d0[k:] >= gamma):
                        continue
                perm = rng.permutation(n)
                d0 = d0[perm]
                H = tuple(sorted(int(i) for i in np.where(d0 > gamma)[0]))
                Lt = tuple(i for i in N if i not in H)
                p0 = y0 + d0
                if p0.min() < 0:
                    y0 = y0 - p0.min() + 0.1; p0 = y0 + d0
                v = {S: float(y0[list(S)].sum() - gamma * (n - len(S))) for S in groups(n)}
                v[N] = float(y0.sum())
                F_lp = budget_lp(n, v, p0)
                F0 = n * gamma / (n * gamma + float(np.sum(d0[list(H)] - gamma)))
                fam = lambda S: set(H) <= set(S) or set(Lt) <= set(S)
                dis = 0; nbind = 0; nfam = 0; ratios = []
                for lam in mbc[n]:
                    E = sum(l * (y0[list(S)].sum() - v[S]) for S, l in lam.items())
                    D = sum(l * max(0.0, p0[list(S)].sum() - v[S]) for S, l in lam.items())
                    if D > 1e-12:
                        ratios.append(E / D)
                    binds = D > 1e-12 and abs(E - F0 * D) <= 1e-9 * (1 + abs(E))
                    infam = all(fam(S) for S in lam)
                    nbind += binds; nfam += infam
                    if binds != infam:
                        dis += 1
                F_dual = min(1.0, min(ratios))
                cases.append({"n": n, "k": k, "variant": variant, "seed": seed, "F_lp": F_lp, "F0": F0,
                              "F_dual": F_dual, "binding": nbind, "family": nfam, "disagreements": dis})
    rec["cases"] = cases
    rec["max_|F_lp-F0|"] = max(abs(c["F_lp"] - c["F0"]) for c in cases)
    rec["max_|F_dual-F0|"] = max(abs(c["F_dual"] - c["F0"]) for c in cases)
    rec["total_disagreements"] = sum(c["disagreements"] for c in cases)
    # vertex counts of fractional partitions of q members: 1 + number of MBCs of q members (q >= 2)
    vert = {1: 1, 2: 1 + 1, 3: 1 + rec["counts"][3], 4: 1 + rec["counts"][4]}
    rec["family_equals_product"] = all(c["family"] == vert[c["k"]] * vert[c["n"] - c["k"]] for c in cases)
    OUT["B"] = rec
    print("Part B: cases", len(cases), "disagreements", rec["total_disagreements"], "max|F_lp-F0|",
          rec["max_|F_lp-F0|"], "max|F_dual-F0|", rec["max_|F_dual-F0|"], "family=product",
          rec["family_equals_product"])
    for c in cases:
        print("  ", c["n"], c["k"], c["variant"], "bind", c["binding"], "fam", c["family"], "dis", c["disagreements"])
    return mbc


# ------------------------------------------------------------------ Part C
def Delta(Q, g):
    return g[Q] - cover_min(Q, g)


def part_C():
    rec = {"lemmaG_viol": 0, "prop6_viol": 0, "trials": 0, "max_lemmaG_excess": -np.inf}
    for q in (2, 3, 4, 5):
        Q = tuple(range(q))
        subs = [A for r in range(1, q + 1) for A in itertools.combinations(Q, r)]
        for case in range(60):
            seed = [MASTER, 3, q, case]
            rng = np.random.default_rng(seed)
            # strictly concave phi with phi(0)=0 on 0..q
            a = np.sort(rng.uniform(0.1, 2, q))[::-1]  # decreasing increments
            phi = np.r_[0, np.cumsum(a)]
            phibar = {A: phi[len(A)] for A in subs}
            Gam = q * phi[1] - phi[q]
            g = {A: float(rng.normal(0, rng.choice([0.01, 0.3, 3]))) for A in subs}
            s = {A: phibar[A] + g[A] for A in subs}
            d_g = Delta(Q, g); d_s = Delta(Q, s)
            ok = (d_g - Gam - 1e-9 <= d_s <= d_g + 1e-9)
            rec["lemmaG_viol"] += (not ok)
            rec["max_lemmaG_excess"] = max(rec["max_lemmaG_excess"], d_s - d_g, d_g - Gam - d_s)
            ub = sum(max(g[Q] / q - g[A] / len(A) for A in subs if i in A) for i in Q)
            rec["prop6_viol"] += (d_g > ub + 1e-9)
            rec["trials"] += 1
    OUT["C"] = rec
    print("Part C", rec)


# ------------------------------------------------------------------ Part D
def hfun(s, tau):
    return (s * np.sqrt(1 + tau) - np.sqrt(s * s + s * tau)) / np.sqrt(2 * np.pi)


def part_D():
    rec = {"model": [], "tied_perturbed": []}
    tau = 1 / 16
    for n in (4, 5, 6):
        h = lambda s: hfun(s, tau)
        Pibar = (n - 1) * h(n) - n * h(n - 1)
        phi1 = Pibar / n
        for k in range(1, n):
            w = np.r_[np.full(k, 2.0), np.ones(n - k)]
            dbar_h = h(n) * (2 / w.sum() - 1 / n)
            S_holds = dbar_h > phi1
            for T in (10**3, 10**4, 10**5):
                nrep = 6
                exact = 0; viol = 0; maxgap = 0.0
                for rep in range(nrep):
                    seed = [MASTER, 4, n, k, T, rep]
                    rng = np.random.default_rng(seed)
                    v, x = model_venture(n, T, tau, rng)
                    N = tuple(range(n))
                    p = v[N] * w / w.sum()
                    F = budget_lp(n, v, p)
                    H = tuple(range(k))
                    dH, MH, MLt = prop4_terms(n, v, p, x, H)
                    Fh = min(1.0, (MLt + MH) / (dH + MLt))
                    viol += F > Fh + 1e-9
                    exact += abs(F - Fh) <= 1e-7
                    maxgap = max(maxgap, Fh - F)
                rec["model"].append({"n": n, "k": k, "T": T, "S": bool(S_holds),
                                     "dbar_h/phi1": float(dbar_h / phi1), "reps": nrep, "exact": exact,
                                     "violations": viol, "max_Fhat_minus_F": maxgap})
                print("  D model n", n, "k", k, "T", T, "(S)", S_holds, "exact", exact, "/", nrep, "viol", viol,
                      "max gap %.2e" % maxgap)
    # Theorem 2(a): perturbations of tied points
    for n in (4, 5):
        N = tuple(range(n))
        for k in range(1, n):
            for case in range(3):
                seed = [MASTER, 5, n, k, case]
                rng = np.random.default_rng(seed)
                gamma = 1.0
                y0 = rng.uniform(2, 4, n)
                d0 = np.r_[np.full(k, 1.5 + rng.uniform(0, 2)), np.zeros(n - k)]
                d0[k:] = -d0[:k].sum() / (n - k)
                res = []
                for eps in (1e-1, 1e-2, 1e-3):
                    u = {S: float(y0[list(S)].sum() - gamma * (n - len(S)) + eps * rng.normal()) for S in groups(n)}
                    u[N] = float(y0.sum())
                    p = y0 + d0
                    F = budget_lp(n, u, p)
                    H = tuple(range(k))
                    dH, MH, MLt = prop4_terms(n, u, p, y0, H)
                    Fh = min(1.0, (MLt + MH) / (dH + MLt))
                    res.append((eps, F, Fh))
                rec["tied_perturbed"].append({"n": n, "k": k, "seed": seed,
                                              "eps_F_Fhat": [(e, f, g) for e, f, g in res]})
                print("  D tied n", n, "k", k, ["eps %.0e: F-Fhat %.1e" % (e, f - g) for e, f, g in res])
    OUT["D"] = rec


# ------------------------------------------------------------------ Part E
def cover_min_geq(Q, g):
    """The 'cover' reading: each member covered at least once (>=). Not the note's definition."""
    subs = [A for r in range(1, len(Q) + 1) for A in itertools.combinations(Q, r)]
    A_ub = -np.array([[1.0 if i in A else 0.0 for A in subs] for i in Q])
    res = linprog([g[A] for A in subs], A_ub=A_ub, b_ub=-np.ones(len(Q)), bounds=[(0, None)] * len(subs),
                  method="highs")
    return res.fun if res.status == 0 else -np.inf


def part_E():
    """Does Proposition 4 survive if M_Q is read as a cover (>=) minimum? Model ventures, market split."""
    rec = {"pairs": 0, "violations_partition": 0, "violations_cover": 0, "example": None,
           "Esq_vs_bound": []}
    for n in (3, 4, 5):
        for case in range(40):
            seed = [MASTER, 6, n, case]
            rng = np.random.default_rng(seed)
            T = int(rng.choice([30, 300, 3000]))
            v, x = model_venture(n, T, float(rng.choice([1 / 16, 1.0])), rng)
            N = tuple(range(n))
            w = rng.uniform(0.5, 3, size=n)
            p = v[N] * w / w.sum()
            if case % 2 == 1:  # odd cases: arbitrary x with x(N) = v(N), pivot costs may be negative
                x = x + rng.normal(0, 0.3 * abs(v[N]) / n + 1e-9, n); x += (v[N] - x.sum()) / n
            F = budget_lp(n, v, p)
            c = {S: sum(x[i] for i in S) - v[S] for S in groups(n)}
            comp = lambda A: tuple(i for i in N if i not in A)
            for Q in groups(n):
                Qp = comp(Q)
                gQ = {A: c[comp(A)] for r in range(1, len(Q) + 1) for A in itertools.combinations(Q, r)}
                gQp = {A: c[comp(A)] for r in range(1, len(Qp) + 1) for A in itertools.combinations(Qp, r)}
                dQ = sum(p[i] - x[i] for i in Q)
                for name, fn in (("partition", cover_min), ("cover", cover_min_geq)):
                    MQ, MQp = fn(Q, gQ), fn(Qp, gQp)
                    if not (np.isfinite(MQ) and np.isfinite(MQp)):
                        rec["cover_unbounded"] = rec.get("cover_unbounded", 0) + 1
                        continue
                    viol = F * (dQ + MQp) - (MQp + MQ)
                    if viol > 1e-9 * (1 + abs(dQ) + abs(MQ) + abs(MQp)):
                        rec["violations_" + name] += 1
                        if name == "cover" and rec["example"] is None:
                            rec["example"] = {"n": n, "seed": seed, "Q": Q, "F": F, "dQ": dQ, "MQ": MQ, "MQp": MQp}
                rec["pairs"] += 1
    # Monte Carlo check of the exact inequality E f_1(A)^2 <= 2 phi_U(0) E[V+^3] / (3 (1 - a/n))
    for n, tau in ((10, 1 / 16), (20, 1 / 16), (10, 1.0)):
        rng = np.random.default_rng([MASTER, 7, n, int(tau * 16)])
        M = 400000
        a_t = rng.standard_normal(M)
        eps = np.sqrt(tau) * rng.standard_normal((n, M))
        z = a_t[None, :] + eps
        U = z.sum(0); sig = np.sign(U)
        for a in (1, 2, n // 2, n - 1):
            ZA = z[:a].sum(0)
            f = np.clip(sig * ZA - np.abs(U), 0, None)
            s3 = (tau * a * (1 - a / n)) ** 1.5
            bound = 2 / np.sqrt(2 * np.pi * (n * n + n * tau)) * s3 * np.sqrt(2 / np.pi) / (3 * (1 - a / n))
            Ef2 = float(np.mean(f * f)); se = float(np.std(f * f) / np.sqrt(M))
            rec["Esq_vs_bound"].append({"n": n, "tau": tau, "a": a, "E_f2": Ef2, "se": se, "bound": bound,
                                        "ratio": Ef2 / bound})
    OUT["E"] = rec
    print("Part E", json.dumps(rec, default=str, indent=1))


# ------------------------------------------------------------------ Part F
def part_F():
    """Model ventures with Q = H, the heavy class, at small T: how often is d(H) + M_Lt < 0, and does the closed
    form min{1, (M_Lt + M_H)/(d(H) + M_Lt)} then fall below the budget?"""
    rec = {"ventures": 0, "negative_denominator": 0, "F_above_formula": 0, "example": None}
    for n in (3, 4, 5):
        for k in range(1, n):
            for T in (5, 20, 100):
                for rep in range(40):
                    seed = [MASTER, 8, n, k, T, rep]
                    rng = np.random.default_rng(seed)
                    v, x = model_venture(n, T, 1 / 16, rng)
                    N = tuple(range(n))
                    w = np.r_[np.full(k, 2.0), np.ones(n - k)]
                    p = v[N] * w / w.sum()
                    dH, MH, MLt = prop4_terms(n, v, p, x, tuple(range(k)))
                    rec["ventures"] += 1
                    if dH + MLt < -1e-9:
                        rec["negative_denominator"] += 1
                        F = budget_lp(n, v, p)
                        formula = min(1.0, (MLt + MH) / (dH + MLt))
                        if F > formula + 1e-9:
                            rec["F_above_formula"] += 1
                            if rec["example"] is None or T > rec["example"]["T"]:
                                rec["example"] = {"seed": seed, "n": n, "k": k, "T": T, "F": F, "d(H)": dH,
                                                  "M_Lt": MLt, "M_H": MH, "formula": formula}
    OUT["F"] = rec
    print("Part F", json.dumps(rec, default=str, indent=1))


if __name__ == "__main__":
    t0 = time.time()
    parts = sys.argv[1:] or ["A", "B", "C", "D", "E", "F"]
    for P in parts:
        globals()["part_" + P]()
    OUT["runtime_s"] = time.time() - t0
    OUT["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                       "scipy": __import__("scipy").__version__}
    OUT["master_seed"] = MASTER
    with open(__file__.replace("recheck_checks.py", "recheck_checks_%s.json" % "".join(parts)), "w") as fh:
        json.dump(OUT, fh, default=str, indent=1)
