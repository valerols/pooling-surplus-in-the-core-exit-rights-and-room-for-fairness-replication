"""Independent check of a working note, check 1: the binding collections of the limit game (Lemma B).

Written by the independent checker. It imports nothing from the note's scripts (r17_*.py).

What it does, for n = 2 to 5:
  1. lists every minimal balanced collection of proper groups (a set of groups whose incidence columns are
     linearly independent and whose unique balancing weights are positive);
  2. for a list of weight profiles and noise variances tau, evaluates the limit game hbar(S) = h(|S|),
     h(s) = (s sqrt(1+tau) - sqrt(s^2 + s tau))/sqrt(2 pi), and its target pbar = h(n) w/W;
  3. computes the budget F_inf two independent ways: the duality formula over the list of step 1, and the
     primal linear program of the definition (largest alpha with an anchor y/(1-alpha) in the core and the mix
     y + alpha pbar in the core), which does not use duality;
  4. when F_inf < 1, lists every minimal balanced collection whose ratio is within TOL of F_inf and tests
     Lemma B: each must be a cut {Q, N minus Q} with Q an upper set (every member of Q strictly heavier than
     every member outside) and pbar(Q) > h(n) - h(n - |Q|).  It also records the smallest gap between F_inf
     and the ratio of any collection that is not such a cut.

Random draws: master seed 20261117 (the independent checker's own; the note uses 20261116).  Each random profile uses
numpy.random.default_rng([MASTER, n, j]) and the seed triple is written into the output.

What a failure would look like: a line "VIOLATION" in the text output and a nonzero count in the json.
"""
import itertools, json, math, sys, time
import numpy as np
from scipy.optimize import linprog, brentq

MASTER = 20261117
TOL = 1e-10

def h(s, tau):
    return (s * math.sqrt(1 + tau) - math.sqrt(s * s + s * tau)) / math.sqrt(2 * math.pi)

def groups(n):
    return [frozenset(c) for k in range(1, n) for c in itertools.combinations(range(n), k)]

def minimal_balanced(n):
    G = groups(n)
    cols = {g: np.array([1.0 if i in g else 0.0 for i in range(n)]) for g in G}
    out = []
    for k in range(2, n + 1):
        for sub in itertools.combinations(G, k):
            A = np.column_stack([cols[g] for g in sub])
            if np.linalg.matrix_rank(A) < k:
                continue
            lam, res, rk, sv = np.linalg.lstsq(A, np.ones(n), rcond=None)
            if np.max(np.abs(A @ lam - 1)) > 1e-9:
                continue
            if np.min(lam) <= 1e-9:
                continue
            out.append((sub, lam))
    return out

def primal_budget(n, w, tau):
    """Max alpha s.t. y(S) >= (1-alpha) h(|S|), y(N) = (1-alpha) h(n), y(S) + alpha pbar(S) >= h(|S|)."""
    W = sum(w); hn = h(n, tau)
    p = [hn * wi / W for wi in w]
    G = groups(n)
    A_ub = []; b_ub = []
    for g in G:
        row = [0.0] * (n + 1)
        for i in g: row[i] = -1.0
        hs = h(len(g), tau)
        r1 = row[:]; r1[n] = -hs; A_ub.append(r1); b_ub.append(-hs)
        r2 = row[:]; r2[n] = -sum(p[i] for i in g); A_ub.append(r2); b_ub.append(-hs)
    A_eq = [[1.0] * n + [hn]]; b_eq = [hn]
    res = linprog(c=[0.0] * n + [-1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(None, None)] * n + [(0, 1)], method="highs")
    assert res.status == 0
    return res.x[n]

def analyse(n, w, tau, MB):
    W = sum(w); hn = h(n, tau)
    pS = lambda g: hn * sum(w[i] for i in g) / W
    best = 1.0; ratios = []
    for sub, lam in MB:
        E = hn - sum(l * h(len(g), tau) for g, l in zip(sub, lam))
        D = sum(l * max(pS(g) - h(len(g), tau), 0.0) for g, l in zip(sub, lam))
        assert E > 0
        if D > 1e-14:
            ratios.append((E / D, sub))
    F = min([1.0] + [r for r, _ in ratios])
    def good_cut(sub):
        if len(sub) != 2 or sub[0] | sub[1] != frozenset(range(n)) or sub[0] & sub[1]:
            return False
        for Q in sub:
            O = frozenset(range(n)) - Q
            if min(w[i] for i in Q) > max(w[j] for j in O) + 1e-12 and pS(Q) > hn - h(n - len(Q), tau) + 1e-13:
                return True
        return False
    binding = [sub for r, sub in ratios if r <= F + TOL]
    viol = [sub for sub in binding if not good_cut(sub)] if F < 1 - TOL else []
    gap_other = min([r - F for r, sub in ratios if not good_cut(sub)] + [float("inf")])
    Z = [sorted(g) for g in groups(n) if abs(pS(g) - h(len(g), tau)) < 1e-12]
    return F, binding, viol, gap_other, Z

def rho(Q, n, w, tau):
    W = sum(w); hn = h(n, tau); q = len(Q)
    return (hn - h(n - q, tau) - h(q, tau)) / (hn * sum(w[i] for i in Q) / W - h(q, tau))

def main():
    t0 = time.time()
    out = {"master_seed": MASTER, "tol": TOL, "cases": [], "counts": {}}
    lines = []
    nviol = 0; ncase = 0; nlt1 = 0; maxdiff = 0.0; mingap = float("inf"); mingap_case = None; nmulti = 0
    for n in range(2, 6):
        MB = minimal_balanced(n)
        out["counts"][str(n)] = len(MB)
        lines.append(f"n = {n}: {len(MB)} minimal balanced collections")
        profs = []
        for ms in itertools.combinations_with_replacement([3.0, 2.0, 1.0], n):
            profs.append(("multiset{1,2,3}", list(ms), None))
        if n >= 3:
            base = [float(n - i) for i in range(n)]
            profs.append(("ladder", base, None))
            profs.append(("mean-member", [5.0] + [3.0] * (n - 2) + [1.0], None))
        for j in range(40):
            seed = [MASTER, n, j]
            rng = np.random.default_rng(seed)
            profs.append(("random-real", sorted(rng.uniform(0.5, 4.0, n).tolist(), reverse=True), seed))
        for j in range(20):
            seed = [MASTER, n, 1000 + j]
            rng = np.random.default_rng(seed)
            profs.append(("random-heavy-tail", sorted(np.exp(rng.normal(0, 1.2, n)).tolist(), reverse=True), seed))
        taus = [1 / 16, 1 / 4, 1.0, 4.0]
        cases = [(lab, w, tau, seed) for lab, w, seed in profs for tau in taus]
        if n >= 4:
            for tau in taus:
                for w1 in (3.0, 4.0, 6.0):
                    f = lambda x: rho([0], n, [w1, x] + [1.0] * (n - 2), tau) - rho([0, 1], n, [w1, x] + [1.0] * (n - 2), tau)
                    xs = np.linspace(1.001, w1 - 1e-3, 400)
                    vals = [f(x) for x in xs]
                    for a, b, fa, fb in zip(xs[:-1], xs[1:], vals[:-1], vals[1:]):
                        if fa * fb < 0:
                            x = brentq(f, a, b, xtol=1e-15, rtol=1e-15)
                            cases.append(("forced-tie-by-weight", [w1, x] + [1.0] * (n - 2), tau, None))
                            break
        if n >= 4:
            for w in ([3.0, 2.0] + [1.0] * (n - 2), [4.0, 3.0] + [1.0] * (n - 2), [5.0, 2.0, 2.0] + [1.0] * (n - 3)):
                tops = [list(range(t)) for t in range(1, n) if w[t - 1] > w[t]]
                for U1, U2 in itertools.combinations(tops, 2):
                    f = lambda lt: rho(U1, n, w, math.exp(lt)) - rho(U2, n, w, math.exp(lt))
                    xs = np.linspace(math.log(1e-3), math.log(1e3), 600)
                    vals = [f(x) for x in xs]
                    for a, b, fa, fb in zip(xs[:-1], xs[1:], vals[:-1], vals[1:]):
                        if fa * fb < 0:
                            lt = brentq(f, a, b, xtol=1e-15, rtol=1e-15)
                            cases.append(("forced-tie-by-tau", w, math.exp(lt), None))
        for tau in taus:
            for k in range(1, n):
                c = 1 - h(n - k, tau) / h(n, tau)
                if 0 < c < 1:
                    x = c * (n - k) / (k * (1 - c))
                    if x > 1:
                        cases.append(("boundary-two-values", [x] * k + [1.0] * (n - k), tau, None))
        for lab, w, tau, seed in cases:
            F, binding, viol, gap_other, Z = analyse(n, w, tau, MB)
            Fp = primal_budget(n, w, tau)
            maxdiff = max(maxdiff, abs(F - Fp))
            ncase += 1
            if F < 1 - TOL:
                nlt1 += 1
                if len(binding) > 1: nmulti += 1
                if gap_other < mingap:
                    mingap = gap_other; mingap_case = (n, w, tau)
            if viol:
                nviol += 1
                lines.append(f"VIOLATION n={n} w={w} tau={tau}: {viol}")
            rec = {"n": n, "kind": lab, "w": w, "tau": tau, "seed": seed, "F_dual": F, "F_primal": Fp,
                   "binding": [[sorted(g) for g in sub] for sub in binding] if F < 1 - TOL else None,
                   "gap_to_nearest_other_collection": gap_other if F < 1 - TOL else None, "Z": Z}
            out["cases"].append(rec)
            if lab.startswith("forced") or lab.startswith("boundary") or lab in ("ladder", "mean-member"):
                lines.append(f"  {lab:22s} n={n} tau={tau:.6g} w={[round(x, 6) for x in w]} F_inf={F:.10f} "
                             f"binding={[[sorted(g) for g in sub] for sub in binding] if F < 1 - TOL else 'cap'} Z={Z}")
    out["summary"] = {"cases": ncase, "cases_with_F_below_one": nlt1, "violations_of_Lemma_B": nviol,
                      "cases_with_more_than_one_binding_collection": nmulti,
                      "max_abs_diff_duality_vs_primal_LP": maxdiff,
                      "smallest_gap_F_to_a_collection_not_of_Lemma_B": mingap, "at": mingap_case,
                      "seconds": time.time() - t0}
    lines.append("")
    for k, v in out["summary"].items():
        lines.append(f"{k}: {v}")
    open("structure_recheck.json", "w").write(json.dumps(out, indent=1))
    open("structure_recheck.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))

if __name__ == "__main__":
    main()
